"""Paired developmental-arrest probe using actual frozen Qwen3-0.6B features/head."""
import json, time, random, copy, os, argparse, math
import torch
from torch import nn
from transformers import AutoTokenizer, AutoModelForCausalLM
p=argparse.ArgumentParser()
p.add_argument('--model',default='Qwen/Qwen3-0.6B')
p.add_argument('--out',default='degeneracy_results.json')
p.add_argument('--n',type=int,default=384)
p.add_argument('--seeds',type=int,default=8)
args=p.parse_args()
torch.set_num_threads(4)
start=time.time()
tok=AutoTokenizer.from_pretrained(args.model)
tok.padding_side='left'
if tok.pad_token_id is None: tok.pad_token=tok.eos_token
model=AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.float32).eval()
for q in model.parameters(): q.requires_grad_(False)
digits=[tok.encode(str(i),add_special_tokens=False) for i in range(10)]
assert all(len(x)==1 for x in digits), digits
head=model.get_output_embeddings().weight.detach()[[x[0] for x in digits]].clone()
D=head.shape[1]
# Independent prompts drawn without replacement, shared across all interventions.
# Three tasks probe immediate digit copying, arithmetic transfer, and comparison.
rng=random.Random(81283)
pairs=[(a,b) for a in range(100) for b in range(100)]
rng.shuffle(pairs)
assert 3*args.n+384<=len(pairs)
splits={}
for k,task in enumerate(['copy','sum','compare']):
    rows=[]
    for a,b in pairs[k*(args.n+128):(k+1)*(args.n+128)]:
        if task=='copy': prompt=f'First number: {a}. Second number: {b}. Last digit of the first number:'; y=a%10
        elif task=='sum': prompt=f'First number: {a}. Second number: {b}. Last digit of their sum:'; y=(a+b)%10
        else: prompt=f'First number: {a}. Second number: {b}. Is the first larger? Answer 1 for yes, 0 for no:'; y=int(a>b)
        rows.append((prompt,y,a,b))
    chunks=[]
    with torch.inference_mode():
        for j in range(0,len(rows),24):
            batch=tok([r[0] for r in rows[j:j+24]],return_tensors='pt',padding=True)
            # Last hidden state (post-final RMSNorm), not generated answers.
            h=model.model(**batch,use_cache=False).last_hidden_state[:,-1,:].float()
            chunks.append(h.clone())
    x=torch.cat(chunks); y=torch.tensor([r[1] for r in rows])
    splits[task]=(x[:args.n],y[:args.n],x[args.n:],y[args.n:])
    print('encoded',task,len(rows),flush=True)
del model
class Workspace(nn.Module):
    def __init__(self):
        super().__init__()
        self.down=nn.Linear(2*D,64)
        self.up=nn.Linear(64,D)
        nn.init.normal_(self.up.weight,std=.005)
        nn.init.zeros_(self.up.bias)
    def op(self,x,z):
        return z+0.2*self.up(torch.tanh(self.down(torch.cat((x,z),-1))))
    def forward(self,x,mode,gate=None):
        z=x
        for k in range(4):
            # All modes execute four identical-cost operations; bypass removes
            # intermediate recurrence rather than skipping FLOPs.
            if k==0 or mode=='full': z=self.op(x,z)
            elif mode=='bypass': z=self.op(x,x)
            elif mode=='random':
                v=self.op(x,z); w=self.op(x,x)
                # one operation per example via gated input instead:
                # replaced below with a single op in actual random branch.
                z=torch.where(gate[:,k:k+1],v,w)
            else: raise ValueError(mode)
        return z @ head.T
# Single operation for random gating, to match budget.
def forward(self,x,mode,gate=None):
    z=x
    for k in range(4):
        source=z if k==0 or mode=='full' else x if mode=='bypass' else torch.where(gate[:,k:k+1],z,x)
        z=self.op(x,source)
    return z @ head.T
Workspace.forward=forward
def evaluate(m,task,mode='full'):
    x,y=splits[task][2:]
    with torch.no_grad():
        g=torch.rand((len(x),4),generator=torch.Generator().manual_seed(991))<.5
        logits=m(x,mode,g)
        if task=='compare': logits=logits[:,:2]
        return {'acc':float((logits.argmax(-1)==y).float().mean()),'nll':float(nn.functional.cross_entropy(logits,y))}
def train(m,task,mode,orders,lr=.001):
    x,y=splits[task][:2]
    opt=torch.optim.AdamW(m.parameters(),lr=lr)
    g=torch.Generator().manual_seed(4821)
    trajectory=[]
    for step,idx in enumerate(orders,1):
        gate=torch.rand((len(idx),4),generator=g)<.5
        logits=m(x[idx],mode,gate)
        if task=='compare': logits=logits[:,:2]
        loss=nn.functional.cross_entropy(logits,y[idx])
        opt.zero_grad(); loss.backward(); opt.step()
        if step in (1,8,16,32,64,128,256):
            trajectory.append({'step':step,**evaluate(m,task,mode)})
    return trajectory
def order(seed,nsteps):
    g=torch.Generator().manual_seed(seed)
    return [torch.randperm(args.n,generator=g)[:32] for _ in range(nsteps)]
results={'model':args.model,'n_train_per_task':args.n,'n_test_per_task':128,'seeds':args.seeds,'design':'paired initial adapter, phase A 128 steps copy, phase B reset optimizer and restore full recurrence for 256 steps on independent sum or compare branches; 4 op calls per forward; frozen Qwen encoder and head; not full weight training','split_seed':81283,'rows':[]}
def save():
    results['elapsed_seconds']=time.time()-start
    with open(args.out,'w') as f: json.dump(results,f,indent=2)
for seed in range(args.seeds):
    torch.manual_seed(seed)
    initial=Workspace().state_dict()
    aorders=order(1000+seed,128)
    for arm in ['full','bypass','random']:
        m=Workspace(); m.load_state_dict(initial)
        a=train(m,'copy',arm,aorders)
        phase_a=copy.deepcopy(m.state_dict())
        row={'seed':seed,'arm':arm,'phase_a':a,'copy_native':evaluate(m,'copy',arm),'copy_restored':evaluate(m,'copy'),'future':{}}
        for j,task in enumerate(['sum','compare']):
            m.load_state_dict(phase_a)
            before=evaluate(m,task)
            tr=train(m,task,'full',order(2000+seed+100*j,256))
            row['future'][task]={'before':before,'trajectory':tr,'after':evaluate(m,task),'copy_retention':evaluate(m,'copy')}
        results['rows'].append(row); save()
        print(json.dumps(row),flush=True)
# Paired bootstrap across independent initializations; report both directions and all seeds.
for task in ['sum','compare']:
    for arm in ['bypass','random']:
        ds=[]
        for s in range(args.seeds):
            a=next(r for r in results['rows'] if r['seed']==s and r['arm']==arm)
            b=next(r for r in results['rows'] if r['seed']==s and r['arm']=='full')
            ds.append(a['future'][task]['after']['acc']-b['future'][task]['after']['acc'])
        rr=random.Random(392); boots=sorted(sum(rr.choices(ds,k=len(ds)))/len(ds) for _ in range(4000))
        results.setdefault('summary',[]).append({'task':task,'arm_minus_full':arm,'paired_accuracy_deltas':ds,'mean':sum(ds)/len(ds),'bootstrap_95':[boots[100],boots[3899]]})
save()
print(json.dumps(results['summary'],indent=2),flush=True)
