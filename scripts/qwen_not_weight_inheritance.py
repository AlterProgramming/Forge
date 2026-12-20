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
    def state_sequence(self,x):
        q=self.inp(x.float()/self.xscale)
        if self.kind=='tokenwise':
            return q
        z=torch.zeros_like(q[:,0])
        decay=torch.sigmoid(self.decay)
        states=[]
        for p in q.unbind(1):
            extra=0.
            if self.kind=='rank8': extra=.1*torch.tanh(self.v(self.u(z)))
            elif self.kind=='dense': extra=.1*torch.tanh(self.recur(z))
            z=decay*z+(1-decay)*p+extra
            states.append(z)
        return torch.stack(states,dim=1)
    def scan(self,x):
        return self.out(self.state_sequence(x))*self.yscale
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
# Compose the existing Qwen value and output matrices. This is the exact
# value path for the current token if attention assigns it all probability.
kvheads=model.config.num_key_value_heads
qheads=model.config.num_attention_heads
head_dim=first.v_proj.out_features//kvheads
v=first.v_proj.weight.detach().reshape(kvheads,head_dim,d).repeat_interleave(qheads//kvheads,dim=0).reshape(-1,d)
tic=time.perf_counter()
U,S,Vh=torch.linalg.svd(first.o_proj.weight.detach()@v,full_matrices=False)
result['weight_composition_svd_seconds']=time.perf_counter()-tic
result['experiments']=[]
save()

def inherited(kind,width):
    xs=x.square().mean().sqrt().clamp_min(1e-6)
    ys=y.square().mean().sqrt().clamp_min(1e-6)
    s=Student(kind,width,xs,ys)
    root=S[:width].sqrt()
    s.inp.weight.copy_(root[:,None]*Vh[:width]*xs)
    s.out.weight.copy_(U[:,:width]*root[None,:]/ys)
    s.inp.bias.zero_(); s.out.bias.zero_()
    if kind!='tokenwise':
        # Preserve a fast value path initially; learning may lengthen memory.
        s.decay.fill_(math.log(.07/.93))
    return s

def ridge_fit(s):
    t0=time.perf_counter()
    z=s.state_sequence(x).flatten(0,1)
    z=torch.cat([z,torch.ones_like(z[:,:1])],dim=-1)
    target=y.flatten(0,1)/s.yscale
    gram=z.T@z
    ridge=.001*torch.trace(gram)/len(gram)
    w=torch.linalg.solve(gram+ridge*torch.eye(len(gram)),z.T@target)
    s.out.weight.copy_(w[:-1].T)
    s.out.bias.copy_(w[-1])
    return time.perf_counter()-t0

def evaluate(s,mode,width,seed,fit_seconds):
    r={'kind':s.kind,'mode':mode,'width':width,'seed':seed,'heldout':measures(s.scan(tx),ty),'long_heldout':measures(s.scan(ltx),lty),'fit_seconds':fit_seconds,'cost':cost(first,s)}
    try:
        layers[0].self_attn=s
        logits,target,sec=score_lm(test)
        r['lm']=lm_metrics(logits,target,ref);r['lm_eval_seconds']=sec
    finally:layers[0].self_attn=first
    result['experiments'].append(r);save()

def fit(s,seed):
    t0=time.perf_counter()
    generator=torch.Generator().manual_seed(seed)
    with torch.enable_grad():
        opt=torch.optim.AdamW(s.parameters(),lr=.002,weight_decay=1e-4)
        for step in range(args.steps):
            idx=torch.randint(len(x),(4,),generator=generator)
            pred=s.scan(x[idx]); target=y[idx]
            loss=(pred-target).square().mean()/s.yscale.square()
            opt.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(s.parameters(),1.)
            opt.step()
    return time.perf_counter()-t0

# Fixed width sweep, same corpus and step budget. No held-out selection.
for width in [64,128,256]:
    torch.manual_seed(0)
    s=inherited('diagonal',width)
    evaluate(s,'inherited_only',width,0,0.)
    t=ridge_fit(s)
    evaluate(s,'inherited_ridge',width,0,t)
    for seed in [0,1]:
        torch.manual_seed(seed)
        s=inherited('rank8',width)
        t=fit(s,seed)
        evaluate(s,'inherited_fit',width,seed,t)
# Compare random initialization at the same width and optimization budget.
for seed in [0,1]:
    torch.manual_seed(seed)
    s=Student('rank8',128,x.square().mean().sqrt(),y.square().mean().sqrt())
    t=fit(s,seed)
    evaluate(s,'random_fit',128,seed,t)
result['status']='completed'
result['elapsed_seconds']=time.perf_counter()-start
save()
