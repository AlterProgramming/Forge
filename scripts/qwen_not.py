"""One bounded NoT-inspired Qwen3-0.6B attention replacement experiment.
No modification to the source checkpoint. Research prototype, not a full conversion.
"""
import os, json, time, math, random, argparse, copy
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

P = argparse.ArgumentParser()
P.add_argument('--model',default='Qwen/Qwen3-0.6B')
P.add_argument('--out',default='qwen_not_results.json')
P.add_argument('--steps',type=int,default=80)
P.add_argument('--train-n',type=int,default=80)
P.add_argument('--test-n',type=int,default=8)
P.add_argument('--state',type=int,default=128)
P.add_argument('--length',type=int,default=48)
P.add_argument('--threads',type=int,default=4)
args=P.parse_args()
torch.set_num_threads(args.threads)
torch.manual_seed(0)
torch.set_grad_enabled(False)
out=Path(args.out)
result={'config':vars(args),'status':'started','experiments':[]}
def save():
    out.write_text(json.dumps(result,indent=2,allow_nan=False))
    print('RESULTS',json.dumps(result,allow_nan=False),flush=True)
save()
start=time.perf_counter()
tok=AutoTokenizer.from_pretrained(args.model)
model=AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.float32,attn_implementation='sdpa').eval()
model.requires_grad_(False)
core=model.model
layers=core.layers
d=model.config.hidden_size
result['guide']={'id':args.model,'layers':len(layers),'width':d,'parameters':sum(p.numel() for p in model.parameters()),'load_seconds':time.perf_counter()-start}
save()

# Fixed disjoint generated corpora; no held-out text reused for fitting.
def corpus(n,L,seed,split):
    rng=random.Random(seed)
    train_names=['Dara','Mira','Soren','Asha','Nico','Iris','Tariq','Uma']
    test_names=['Pavel','Lina','Hugo','Sana','Emil','Yara','Noel','Mei']
    names=train_names if split=='train' else test_names
    words=['copper','garden','river','violet','clock','bridge','paper','winter','cloud','cedar','planet','window']
    texts=[]
    while len(texts)<n:
        a,b=rng.sample(names,2); w,z=rng.sample(words,2); v=rng.randrange(100,999); k=rng.randrange(2,13)
        snippets=[
          f'{a} placed a {w} object in box {v}. {b} placed a {z} object in box {v+1}. A note recalls which box holds the {w} object. The number is {v}.',
          f'Given integers {v} and {k}, compute the remainder when {v} is divided by {k}. The quotient is {v//k} and the remainder is {v%k}.',
          f'def remainder_{k}(value):\n    return value % {k}\n\nresult = remainder_{k}({v})\n# expected result: {v%k}',
          f'The {w} and the {z} are two different things. {a} describes a repeated pattern, and {b} asks why it persists over time. They record the observation in a journal.'
        ]
        text='\n'.join(rng.sample(snippets,len(snippets))*3)
        ids=tok.encode(text,add_special_tokens=False)
        texts.append(ids[:L])
    return torch.tensor(texts)
train=corpus(args.train_n,args.length,101,'train')
test=corpus(args.test_n,args.length,202,'test')
test_long=corpus(args.test_n,args.length*2,303,'test')

def cka(a,b):
    a,b=a.flatten(0,1),b.flatten(0,1)
    # Equal token count, deterministic subsampling to bound Gram size.
    if len(a)>384:
        idx=torch.linspace(0,len(a)-1,384).long()
        a,b=a[idx],b[idx]
    a,b=a-a.mean(0),b-b.mean(0)
    ka,kb=a@a.T,b@b.T
    return (ka*kb).sum()/((ka.square().sum()*kb.square().sum()).clamp_min(1e-30).sqrt())

class StopCapture(Exception): pass
def capture(ids, layer, guide_attention=None, batch=4):
    xx,yy=[],[]
    attn=guide_attention if guide_attention is not None else layers[layer].self_attn
    def hook(module, inputs, kwargs, outputs):
        x=kwargs.get('hidden_states',inputs[0] if len(inputs) else None)
        y=outputs[0] if isinstance(outputs,tuple) else outputs
        xx.append(x.detach().float().clone())
        yy.append(y.detach().float().clone())
        raise StopCapture()
    handle=attn.register_forward_hook(hook,with_kwargs=True)
    try:
        for z in ids.split(batch):
            try: core(input_ids=z,use_cache=False)
            except StopCapture: pass
    finally: handle.remove()
    assert len(xx)==math.ceil(len(ids)/batch), 'attention hook never executed'
    return torch.cat(xx),torch.cat(yy)

class Student(nn.Module):
    def __init__(self,kind,h,xscale,yscale):
        super().__init__()
        self.kind=kind
        self.h=h
        self.inp=nn.Linear(d,h)
        self.out=nn.Linear(h,d)
        self.register_buffer('xscale',torch.as_tensor(xscale))
        self.register_buffer('yscale',torch.as_tensor(yscale))
        if kind!='tokenwise':
            self.decay=nn.Parameter(torch.zeros(h))
        if kind=='rank8':
            self.u=nn.Linear(h,8,bias=False)
            self.v=nn.Linear(8,h,bias=False)
            nn.init.normal_(self.u.weight,std=.02)
            nn.init.zeros_(self.v.weight)
        if kind=='dense':
            self.recur=nn.Linear(h,h,bias=False)
            nn.init.zeros_(self.recur.weight)
    def scan(self,x):
        q=self.inp(x.float()/self.xscale)
        if self.kind=='tokenwise':
            return self.out(q)*self.yscale
        z=torch.zeros_like(q[:,0])
        decay=torch.sigmoid(self.decay)
        states=[]
        for p in q.unbind(1):
            extra=0.
            if self.kind=='rank8': extra=.1*torch.tanh(self.v(self.u(z)))
            elif self.kind=='dense': extra=.1*torch.tanh(self.recur(z))
            z=decay*z+(1-decay)*p+extra
            states.append(z)
        return self.out(torch.stack(states,dim=1))*self.yscale
    def forward(self,hidden_states,**kwargs):
        # Exact full-sequence recurrence. Deliberately no KV-cache support.
        assert kwargs.get('past_key_values') is None and kwargs.get('past_key_value') is None, 'use_cache=False only'
        return self.scan(hidden_states).to(hidden_states.dtype),None

def measures(p,y):
    return {'nmse':float((p-y).square().mean()/y.square().mean().clamp_min(1e-12)), 'cka':float(cka(p,y)), 'cos':float(F.cosine_similarity(p.flatten(0,1),y.flatten(0,1)).mean())}

def score_lm(ids):
    # Use 6 positions per sequence; avoid full-vocabulary logits at all tokens.
    pos=torch.linspace(0,ids.shape[1]-2,6).long()
    logits=[]
    target=[]
    t0=time.perf_counter()
    for z in ids.split(2):
        h=core(input_ids=z,use_cache=False).last_hidden_state[:,pos]
        logits.append(model.lm_head(h).float().cpu())
        target.append(z[:,pos+1])
    logits=torch.cat(logits)
    target=torch.cat(target)
    return logits,target,time.perf_counter()-t0

def lm_metrics(logits,target,ref):
    p=F.log_softmax(logits,dim=-1)
    q=F.log_softmax(ref,dim=-1)
    return {'heldout_ce':float(F.nll_loss(p.flatten(0,1),target.flatten())),
        'teacher_kl':float((q.exp()*(q-p)).sum(-1).mean()),
        'teacher_top1_agreement':float((p.argmax(-1)==q.argmax(-1)).float().mean()),
        'next_token_accuracy':float((p.argmax(-1)==target).float().mean())}

def cost(attn,student):
    h=student.h
    macs=2*d*h
    if student.kind!='tokenwise': macs+=h
    if student.kind=='rank8': macs+=2*h*8
    if student.kind=='dense': macs+=h*h
    base=sum(int(m.weight.numel()) for m in [attn.q_proj,attn.k_proj,attn.v_proj,attn.o_proj])
    kv=2*attn.k_proj.out_features
    q=attn.q_proj.out_features
    return {'student_params':sum(p.numel() for p in student.parameters()),
      'teacher_attention_params':sum(p.numel() for p in attn.parameters()),
      'teacher_projection_macs_per_token':base,
      'teacher_attention_macs_per_generated_token_len48':base+2*q*48,
      'student_macs_per_token':macs,
      'projection_mac_ratio':base/macs,'student_state_floats':0 if student.kind=='tokenwise' else h,
      'teacher_kv_floats_at_len48':kv*48}

def train_one(kind,seed,x,y,tx,ty,ltx,lty,attn,alignment=True):
    torch.manual_seed(seed)
    xs=x.square().mean().sqrt().clamp_min(1e-6)
    ys=y.square().mean().sqrt().clamp_min(1e-6)
    s=Student(kind,args.state,xs,ys)
    initial=measures(s.scan(tx),ty)
    traces=[]
    t0=time.perf_counter()
    with torch.enable_grad():
        opt=torch.optim.AdamW(s.parameters(),lr=.003,weight_decay=1e-4)
        for step in range(args.steps):
            idx=torch.randint(len(x),(4,))
            pred=s.scan(x[idx]); tgt=y[idx]
            nmse=(pred-tgt).square().mean()/ys.square()
            # CKA is rotation invariant; normalized MSE additionally enforces original coordinate system.
            loss=nmse+.25*(1-cka(pred,tgt)) if alignment else nmse
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(s.parameters(),1.)
            opt.step()
            if step in (0,args.steps//2,args.steps-1): traces.append({'step':step+1,'loss':float(loss.detach()),'train_nmse':float(nmse.detach())})
    training_seconds=time.perf_counter()-t0
    return s,{'kind':kind,'seed':seed,'loss':'nmse+cka' if alignment else 'nmse_only',
              'initial':initial,'heldout':measures(s.scan(tx),ty),'long_heldout':measures(s.scan(ltx),lty),
              'training_seconds':training_seconds,'training_steps':args.steps,'trace':traces,'cost':cost(attn,s)}

first=layers[0].self_attn
x,y=capture(train,0)
tx,ty=capture(test,0)
ltx,lty=capture(test_long,0)
result['teacher_activation_rms']=float(y.square().mean().sqrt())
ref,tgt,teacher_sec=score_lm(test)
result['teacher_lm']=lm_metrics(ref,tgt,ref)
result['teacher_lm_eval_seconds']=teacher_sec
result['eval_positions']=int(tgt.numel())
save()
rank8_seed0=None
for kind,seed,align in [('tokenwise',0,True),('diagonal',0,True),('rank8',0,True),('dense',0,True),
                         ('tokenwise',1,True),('diagonal',1,True),('rank8',1,True),('dense',1,True),
                         ('rank8',0,False)]:
    s,r=train_one(kind,seed,x,y,tx,ty,ltx,lty,first,align)
    try:
        layers[0].self_attn=s
        logits,target,sec=score_lm(test)
        r['lm']=lm_metrics(logits,target,ref)
        r['lm_eval_seconds']=sec
    finally: layers[0].self_attn=first
    result['experiments'].append(r)
    if kind=='rank8' and seed==0 and align:
        rank8_seed0=s
        torch.save({'kind':kind,'state':s.state_dict(),'width':d,'state_width':args.state},out.with_suffix('.pt'))
    save()

# Stage 2: predetermined rank8 seed0, no held-out selection.
# Train the next replacement using hybrid input but original guide target.
second=layers[1].self_attn
_,y2=capture(train,1)
_,ty2=capture(test,1)
_,ly2=capture(test_long,1)
try:
    layers[0].self_attn=rank8_seed0
    x2,_=capture(train,1)
    tx2,_=capture(test,1)
    lx2,_=capture(test_long,1)
    s2,r2=train_one('rank8',0,x2,y2,tx2,ty2,lx2,ly2,second,True)
    layers[1].self_attn=s2
    logits,target,sec=score_lm(test)
    r2['lm']=lm_metrics(logits,target,ref)
    r2['lm_eval_seconds']=sec
    result['progressive_stage2']=r2
    torch.save({'width':d,'state_width':args.state,'stage1':rank8_seed0.state_dict(),'stage2':s2.state_dict()},out.with_name('qwen_not_two_layers.pt'))
finally:
    layers[0].self_attn=first
    layers[1].self_attn=second
result['status']='completed'
result['elapsed_seconds']=time.perf_counter()-start
save()
