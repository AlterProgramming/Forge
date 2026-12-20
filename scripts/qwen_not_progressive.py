"""NoT-inspired, layer-resolved, adaptive-width progressive Qwen3 conversion.
Frozen guide; closed-form ridge on inherited V/O state features; validation-only
selection and untouched test metrics. No claim of lossless or full conversion.
"""
import argparse, json, math, time, random, statistics, os
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

p=argparse.ArgumentParser()
p.add_argument('--model',default='Qwen/Qwen3-0.6B')
p.add_argument('--out',default='progressive_results.json')
p.add_argument('--train-n',type=int,default=48)
p.add_argument('--val-n',type=int,default=8)
p.add_argument('--test-n',type=int,default=16)
p.add_argument('--length',type=int,default=64)
p.add_argument('--threads',type=int,default=4)
p.add_argument('--max-progressive',type=int,default=12)
p.add_argument('--max-kl',type=float,default=.30)
p.add_argument('--max-ce-rise',type=float,default=.30)
p.add_argument('--min-agreement',type=float,default=.75)
p.add_argument('--widths',type=int,nargs='+',default=[128,256])
a=p.parse_args()
torch.set_num_threads(a.threads)
torch.manual_seed(0)
torch.set_grad_enabled(False)
start=time.perf_counter()
out=Path(a.out)
res={'status':'started','config':vars(a),'scout':[],'progressive':[]}
def save():
    out.write_text(json.dumps(res,indent=2,allow_nan=False))
    print('RESULTS '+json.dumps(res,allow_nan=False),flush=True)
save()
tok=AutoTokenizer.from_pretrained(a.model)
model=AutoModelForCausalLM.from_pretrained(a.model,torch_dtype=torch.float32,attn_implementation='sdpa').eval()
model.requires_grad_(False)
core=model.model
layers=core.layers
original=[l.self_attn for l in layers]
d=model.config.hidden_size
n_layers=len(layers)
res['guide']={'id':a.model,'layers':n_layers,'hidden':d,'params':sum(x.numel() for x in model.parameters()),'load_seconds':time.perf_counter()-start}
save()

def wiki_windows(ds,n,L,seed):
    r=random.Random(seed)
    # Draw contiguous token windows from independent split's natural text.
    token_stream=[]
    for row in ds:
        t=row['text']
        if t.strip(): token_stream.extend(tok.encode(t+'\n',add_special_tokens=False))
    if len(token_stream)<n*L*2:raise ValueError('not enough corpus')
    starts=r.sample(range(0,len(token_stream)-L,L),n)
    return torch.tensor([token_stream[i:i+L] for i in starts])
def synthetic(n,L,seed,split):
    rng=random.Random(seed)
    ns={'train':['Dara','Mira','Soren','Asha'],'val':['Pavel','Lina','Hugo','Mei'],'test':['Jules','Tara','Amin','Nora']}[split]
    texts=[]
    for i in range(n):
        x,y=rng.sample(ns,2); v=rng.randint(110,999); k=rng.randint(3,13)
        lines=[f'{x} stored {v} pages of notes. {y} organized them into groups of {k}, leaving {v%k} pages. The original document was titled Notes on the river.',
               f'At the station the conductor looked at the timetable. A passenger asked about the next train, and the conductor pointed toward the sign. {x} continued reading.',
               f'def remainder(value):\n    return value % {k}\nresult = remainder({v})\n# output: {v%k}']
        ids=tok.encode(('\n'.join(lines)+'\n')*5,add_special_tokens=False)
        texts.append(ids[:L])
    return torch.tensor(texts)
try:
    from datasets import load_dataset
    ds=load_dataset('Salesforce/wikitext','wikitext-2-raw-v1')
    train=wiki_windows(ds['train'],a.train_n,a.length,101)
    val=wiki_windows(ds['validation'],a.val_n,a.length,202)
    test=wiki_windows(ds['test'].select(range(len(ds['test'])//2)),a.test_n,a.length,303)
    # Separate nonoverlapping long windows from later half of test split.
    longtest=wiki_windows(ds['test'].select(range(len(ds['test'])//2,len(ds['test']))),a.test_n,a.length*2,404)
    res['data']={'source':'Salesforce/wikitext wikitext-2-raw-v1','train_tokens':int(train.numel()),'val_tokens':int(val.numel()),'test_tokens':int(test.numel()),'long_tokens':int(longtest.numel())}
except Exception as e:
    print('WIKITEXT_FALLBACK',type(e).__name__,str(e)[:500],flush=True)
    train=synthetic(a.train_n,a.length,101,'train');val=synthetic(a.val_n,a.length,202,'val')
    test=synthetic(a.test_n,a.length,303,'test');longtest=synthetic(a.test_n,a.length*2,404,'test')
    res['data']={'source':'synthetic_fallback','reason':str(e)[:500],'train_tokens':int(train.numel()),'val_tokens':int(val.numel()),'test_tokens':int(test.numel()),'long_tokens':int(longtest.numel())}
save()

# One teacher pass collects all layer input/attention-output pairs. Float16
# cache halves RAM; fitting and evaluation are FP32.
def capture_all(ids):
    xs={i:[] for i in range(n_layers)}; ys={i:[] for i in range(n_layers)}
    def make_hook(i):
        def hook(module,ins,kwargs,outputs):
            x=kwargs.get('hidden_states',ins[0] if len(ins) else None)
            y=outputs[0] if isinstance(outputs,tuple) else outputs
            xs[i].append(x.detach().half().cpu());ys[i].append(y.detach().half().cpu())
        return hook
    hh=[original[i].register_forward_hook(make_hook(i),with_kwargs=True) for i in range(n_layers)]
    try:
        for z in ids.split(4):core(input_ids=z,use_cache=False)
    finally:
        for h in hh:h.remove()
    return {i:(torch.cat(xs[i]),torch.cat(ys[i])) for i in range(n_layers)}

class CaptureStop(Exception):pass
def capture_input(ids,i):
    x=[]
    def hook(module,ins,kwargs):
        h=kwargs.get('hidden_states',ins[0] if len(ins) else None)
        x.append(h.detach().half().cpu())
        raise CaptureStop()
    h=original[i].register_forward_pre_hook(hook,with_kwargs=True)
    try:
        for z in ids.split(4):
            try:core(input_ids=z,use_cache=False)
            except CaptureStop:pass
    finally:h.remove()
    assert sum(len(v) for v in x)==len(ids)
    return torch.cat(x)

t0=time.perf_counter();cache=capture_all(train);res['teacher_capture_seconds']=time.perf_counter()-t0
save()

class Diagonal(nn.Module):
    def __init__(self, wi, wo, decay):
        super().__init__()
        self.register_buffer('wi',wi.contiguous());self.register_buffer('wo',wo.contiguous())
        self.register_buffer('bias',torch.zeros(wo.shape[0]))
        self.register_buffer('decay',decay.contiguous())
    def step(self,x,state):
        q=x.float()@self.wi.T
        state=self.decay*state+(1-self.decay)*q
        return state@self.wo.T+self.bias,state
    def features(self,x):
        q=x.float()@self.wi.T
        z=torch.zeros_like(q[:,0]);rr=[]
        for u in q.unbind(1):
            z=self.decay*z+(1-self.decay)*u;rr.append(z)
        return torch.stack(rr,1)
    def forward(self,hidden_states,**kwargs):
        assert kwargs.get('past_key_values') is None and kwargs.get('past_key_value') is None,'full sequence only'
        return (self.features(hidden_states)@self.wo.T+self.bias).to(hidden_states.dtype),None

def factor(i):
    attn=original[i]
    kv=model.config.num_key_value_heads;qh=model.config.num_attention_heads
    hd=attn.v_proj.out_features//kv
    v=attn.v_proj.weight.detach().reshape(kv,hd,d).repeat_interleave(qh//kv,0).reshape(-1,d)
    return torch.linalg.svd(attn.o_proj.weight.detach()@v,full_matrices=False)
def build(factors,h,decay_mode):
    U,S,Vh=factors
    root=S[:h].clamp_min(0).sqrt()
    wi=root[:,None]*Vh[:h];wo=U[:,:h]*root[None,:]
    decay=torch.full((h,),.07)
    if decay_mode=='bank':
        decay=torch.tensor([.03,.3,.7,.95]).repeat(math.ceil(h/4))[:h]
    return Diagonal(wi,wo,decay)
def fit(s,x,y):
    t=time.perf_counter()
    z=s.features(x.float()).flatten(0,1)
    z=torch.cat([z,torch.ones_like(z[:,:1])],dim=-1)
    target=y.float().flatten(0,1)
    gram=z.T@z;ridge=.001*torch.trace(gram)/len(gram)
    w=torch.linalg.solve(gram+ridge*torch.eye(len(gram)),z.T@target)
    s.wo.copy_(w[:-1].T);s.bias.copy_(w[-1])
    pred=z@w
    nmse=float((pred-target).square().mean()/target.square().mean().clamp_min(1e-12))
    return time.perf_counter()-t,nmse
def lm(ids):
    pos=torch.linspace(0,ids.shape[1]-2,6).long()
    logits=[];tar=[];t=time.perf_counter()
    for z in ids.split(4):
        h=core(input_ids=z,use_cache=False).last_hidden_state[:,pos]
        logits.append(model.lm_head(h).float());tar.append(z[:,pos+1])
    return torch.cat(logits),torch.cat(tar),time.perf_counter()-t
def metrics(logits,tar,guide):
    p=F.log_softmax(logits,dim=-1);q=F.log_softmax(guide,dim=-1)
    return {'ce':float(F.nll_loss(p.flatten(0,1),tar.flatten())),
        'kl':float((q.exp()*(q-p)).sum(-1).mean()),
        'agreement':float((p.argmax(-1)==q.argmax(-1)).float().mean()),
        'accuracy':float((p.argmax(-1)==tar).float().mean())}
def evaluate(ids,ref):
    l,t,seconds=lm(ids);m=metrics(l,t,ref);m['seconds']=seconds;return m
def acceptable(m):
    return m['kl']<=a.max_kl and m['ce']-res['baseline']['val']['ce']<=a.max_ce_rise and m['agreement']>=a.min_agreement

ref_val,tv,sv=lm(val);ref_test,tt,st=lm(test);ref_long,tl,sl=lm(longtest)
res['baseline']={'val':{**metrics(ref_val,tv,ref_val),'seconds':sv},'test':{**metrics(ref_test,tt,ref_test),'seconds':st},'long':{**metrics(ref_long,tl,ref_long),'seconds':sl}}
res['eval_positions']={'val':int(tv.numel()),'test':int(tt.numel()),'long':int(tl.numel())}
save()

# 28-layer survey. Evaluate both fixed widths on validation only, never test.
# Layer 0 also compares multiscale decay to fixed decay as an explicit control.
# Keep the original guide intact between every single-layer trial.
best={}
for i in range(n_layers):
    t=time.perf_counter();f=factor(i);factor_sec=time.perf_counter()-t
    x,y=cache[i]
    for width in a.widths:
        for mode in (['fast','bank'] if i in [0,n_layers//2,n_layers-1] else ['fast']):
            s=build(f,width,mode)
            sec,nmse=fit(s,x,y)
            layers[i].self_attn=s
            try:m=evaluate(val,ref_val)
            finally:layers[i].self_attn=original[i]
            row={'layer':i,'width':width,'decay':mode,'svd_seconds':factor_sec,'fit_seconds':sec,'train_nmse':nmse,'val':m,'accept':acceptable(m),'macs':2*d*width+width}
            res['scout'].append(row)
            print('SCOUT',i,width,mode,'KL',m['kl'],'agreement',m['agreement'],flush=True)
    choices=[r for r in res['scout'] if r['layer']==i]
    passed=[r for r in choices if r['accept']]
    # Prefer smallest viable width, then lowest KL; otherwise best KL for ranking.
    best[i]=min(passed,key=lambda r:(r['width'],r['val']['kl'])) if passed else min(choices,key=lambda r:r['val']['kl'])
    save()

# Rank only by validated single-layer output KL; choose adaptive width.
# Progressive stage retrains the new module on the *current hybrid* inputs
# with original guide attention output targets; previously accepted layers frozen.
order=sorted(range(n_layers),key=lambda i:best[i]['val']['kl'])
res['order']=order
res['best_single']=[best[i] for i in range(n_layers)]
save()
accepted={}
for i in order[:a.max_progressive]:
    b=best[i]
    f=factor(i)
    # Half of training windows for progressive fit (all stages same budget).
    nfit=min(24,len(train))
    t=time.perf_counter();hybrid_x=capture_input(train[:nfit],i);capture_sec=time.perf_counter()-t
    y=cache[i][1][:nfit]
    # Try chosen configuration then a larger width rescue if it fails.
    widths=sorted(set([b['width'],max(256,b['width']),512]))
    for width in widths:
        s=build(f,width,b['decay'])
        sec,nmse=fit(s,hybrid_x,y)
        layers[i].self_attn=s
        m=evaluate(val,ref_val)
        keep=acceptable(m)
        row={'layer':i,'width':width,'decay':b['decay'],'current_layers':sorted(accepted),'capture_seconds':capture_sec,'fit_seconds':sec,'train_nmse':nmse,'val':m,'accepted':keep}
        if keep:
            # Verify the recurrent state implementation agrees with full scan.
            x0=hybrid_x[0:1,:8].float()
            z=torch.zeros(1,width);seq=[]
            for u in x0.unbind(1): y0,z=s.step(u,z);seq.append(y0)
            scan=s.features(x0)@s.wo.T+s.bias
            row['step_scan_max_abs_diff']=float((torch.stack(seq,1)-scan).abs().max())
            accepted[i]={'width':width,'decay':b['decay'],'state_dict':s.state_dict()}
            # A fixed heldout audit after each accepted stage; never used to choose.
            row['test']=evaluate(test,ref_test)
            res['progressive'].append(row)
            # Save a portable checkpoint after each accepted stage.
            torch.save({'model':a.model,'hidden':d,'layers':accepted},out.with_name('progressive_checkpoint.pt'))
            save()
            break
        layers[i].self_attn=original[i]
        res['progressive'].append(row);save()
    print('STAGE',i,'accepted',i in accepted,'total',len(accepted),flush=True)

# Final untouched long evaluation and actual full-prefill timing, same sequence.
res['accepted_layers']=[{'layer':i,'width':z['width'],'decay':z['decay']} for i,z in sorted(accepted.items())]
res['final_test']=evaluate(test,ref_test)
res['final_long']=evaluate(longtest,ref_long)
sample=longtest[:2]
def time_prefill():
    core(input_ids=sample,use_cache=False)
    times=[]
    for _ in range(3):
        t=time.perf_counter();core(input_ids=sample,use_cache=False);times.append(time.perf_counter()-t)
    return {'median_seconds':statistics.median(times),'samples':times,'tokens':int(sample.numel())}
res['timing_hybrid']=time_prefill()
for i in accepted:layers[i].self_attn=original[i]
res['timing_guide']=time_prefill()
base=sum(int(z.weight.numel()) for z in [original[0].q_proj,original[0].k_proj,original[0].v_proj,original[0].o_proj])
res['cost']={'original_attention_projection_macs_per_token':base*n_layers,
             'hybrid_attention_projection_macs_per_token':base*(n_layers-len(accepted))+sum(2*d*z['width']+z['width'] for z in accepted.values()),
             'replaced_original_projection_macs':base*len(accepted),
             'replacement_projection_macs':sum(2*d*z['width']+z['width'] for z in accepted.values()),
             'persistent_recurrent_state_floats':sum(z['width'] for z in accepted.values()),
             'removed_kv_cache_floats_at_context64':2*original[0].k_proj.out_features*64*len(accepted)}
res['status']='completed';res['elapsed_seconds']=time.perf_counter()-start;save()
