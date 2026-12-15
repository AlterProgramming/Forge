"""Neural specialists + learned, sparse, bidirectional all-layer communication.
Scratch experiment, not a continuation of the long-lived native checkpoints.
All specialist knowledge is acquired by gradient training. No runtime answer lookup.
"""
import argparse, json, pathlib, time, math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

p=argparse.ArgumentParser()
p.add_argument('--seed',type=int,default=17)
p.add_argument('--steps',type=int,default=600)
p.add_argument('--ticks',type=int,default=12)
a=p.parse_args()
torch.set_num_threads(2)
torch.manual_seed(a.seed)
rng=np.random.default_rng(a.seed)
start=time.time()
R,L,E,H,M,C=6,2,12,16,4,8
out=pathlib.Path('learned_all_to_all');out.mkdir(exist_ok=True)

# Six disjoint domains of 64 genuinely distinct modulo examples.
# Balanced remainder classes, no answer or ownership bits in the input.
pairs=[]; owners=[]; labels=[]; train_idx=[]; test_idx=[]; used=set()
for r in range(R):
    for y in range(C):
        for j in range(8):
            while True:
                d=int(rng.integers(max(2,y+1),17))
                n=int(rng.integers(1,65536//d))*d+y
                if n<65536 and (n,d) not in used:break
            used.add((n,d));idx=len(pairs);pairs.append((n,d));owners.append(r);labels.append(n%d)
            (train_idx if j<4 else test_idx).append(idx)
assert len(used)==384
pairs=np.array(pairs); owner=torch.tensor(owners); y=torch.tensor(labels)
tr=torch.tensor(train_idx); te=torch.tensor(test_idx)
x=torch.tensor(np.concatenate([(pairs[:,0,None]>>np.arange(16))&1,((pairs[:,1,None]-1)>>np.arange(4))&1],axis=1),dtype=torch.float32)*2-1

class Specialist(nn.Module):
    def __init__(self):
        super().__init__()
        self.first=nn.Linear(20,64);self.second=nn.Linear(64,64);self.head=nn.Linear(64,C+1)
    def forward(self,x):
        h1=torch.tanh(self.first(x));h2=torch.tanh(self.second(h1));z=self.head(h2)
        return h1,h2,z

experts=nn.ModuleList([Specialist() for _ in range(R)])
specialist_stats=[]
for r,m in enumerate(experts):
    mask=owner==r; target=torch.where(mask,y,torch.full_like(y,C))
    opt=torch.optim.Adam(m.parameters(),lr=.008)
    for step in range(1000):
        z=m(x)[2]
        loss=F.cross_entropy(z[mask],target[mask])+F.cross_entropy(z[~mask],target[~mask])
        opt.zero_grad();loss.backward();opt.step()
        if step%20==0:
            with torch.no_grad():
                pred=m(x)[2].argmax(-1)
                if (pred[mask]==target[mask]).all() and (pred[~mask]==C).all() and loss.item()<.04:break
    with torch.no_grad():
        z=m(x)[2];prob=z.softmax(-1);pred=z.argmax(-1)
        conf,guess=prob[:,:C].max(-1)
        correct=guess==y
        ece=0.
        for lo in torch.arange(0.,1.,.1):
            b=(conf>=lo)&(conf<(lo+.1) if lo<.89 else conf<=1.)
            if b.any():ece+=float(b.float().mean()*(correct[b].float().mean()-conf[b].mean()).abs())
        row=dict(region=r+1,steps=step+1,owned_exact=float((pred[mask]==y[mask]).float().mean()),
            owned_protocol_holdout_exact=float((pred[te][owner[te]==r]==y[te][owner[te]==r]).float().mean()),
            nonowner_abstention=float((pred[~mask]==C).float().mean()),
            nonowner_guess_exact=float(correct[~mask].float().mean()),
            mean_owned_confidence=float(conf[mask].mean()),mean_nonowner_confidence=float(conf[~mask].mean()),
            ece_on_known_union=ece)
        specialist_stats.append(row);print('SPECIALIST',json.dumps(row),flush=True)
    for par in m.parameters():par.requires_grad_(False)
experts.eval()
assert all(s['owned_exact']==1. for s in specialist_stats), 'not a complete knowledge union'
# Both layer activations, local answer probabilities incl abstention. No answers injected.
with torch.no_grad():
    fs=[]
    for m in experts:
        h1,h2,z=m(x);prob=z.softmax(-1)
        fs.extend([torch.cat([h1,torch.zeros_like(prob)],-1),torch.cat([h2,prob],-1)])
    feat=torch.stack(fs,1).detach()
    local_prob=torch.stack([m(x)[2].softmax(-1) for m in experts],1)
    local_guess=local_prob[:,:,:C].argmax(-1)
    local_conf=local_prob[:,:,:C].amax(-1)
    oracle=local_guess[torch.arange(len(y)),owner]

# V2: explicitly learn a transportable belief, not a problem-specific shortcut.
# Each endpoint has a local evolving distribution and recurrent dialogue state.
# Codec targets are model predictions only; no correct answers are passed into forward.
class Codec(nn.Module):
    def __init__(self):
        super().__init__()
        self.edge=nn.Parameter(torch.randn(E,E,8)*.1)
        self.enc=nn.Sequential(nn.Linear(C+1+8,32),nn.Tanh(),nn.Linear(32,M),nn.Tanh())
        self.dec=nn.Sequential(nn.Linear(M+8,48),nn.Tanh(),nn.Linear(48,C+1))
    def forward(self,p,edge):
        m=self.enc(torch.cat([p,edge],-1))
        return m,self.dec(torch.cat([m,edge],-1))
    def all(self,p,mode):
        b=p.shape[0]
        edge=self.edge[None].expand(b,-1,-1,-1)
        m=self.enc(torch.cat([p[:,:,None,:].expand(-1,-1,E,-1),edge],-1))
        if mode=='shuffle_payload':m=m.roll(1,0)
        if mode=='zero_payload':m=torch.zeros_like(m)
        return m,self.dec(torch.cat([m,edge],-1)).softmax(-1)

# Only communication-training examples' frozen beliefs are used to learn the codec.
torch.manual_seed(a.seed+200)
codec=Codec()
opt=torch.optim.Adam(codec.parameters(),lr=.006)
pool=local_prob[tr].reshape(-1,C+1)
crng=torch.Generator().manual_seed(a.seed+300)
for step in range(1100):
    n=384
    p1=pool[torch.randint(len(pool),(n,),generator=crng)]
    p2=pool[torch.randint(len(pool),(n,),generator=crng)]
    alpha=torch.rand(n,1,generator=crng)
    belief=torch.where((torch.rand(n,1,generator=crng)<.6),p1,alpha*p1+(1-alpha)*p2)
    i=torch.randint(E,(n,),generator=crng);j=torch.randint(E,(n,),generator=crng)
    _,z=codec(belief,codec.edge[i,j])
    loss=-(belief*z.log_softmax(-1)).sum(-1).mean()
    opt.zero_grad();loss.backward();opt.step()
with torch.no_grad():
    testbelief=local_prob[te].repeat_interleave(L,1)
    _,dec=codec.all(testbelief,'intact')
    mask=(torch.arange(E)[:,None]//L!=torch.arange(E)[None,:]//L)
    target=testbelief[:,:,None,:].expand_as(dec)
    codec_exact=float((dec.argmax(-1)==target.argmax(-1))[:,mask].float().mean())
    codec_mae=float((dec-target).abs()[:,mask].mean())
print('CODEC',json.dumps(dict(exact=codec_exact,mae=codec_mae)),flush=True)
for p in codec.parameters():p.requires_grad_(False)

class Protocol(nn.Module):
    def __init__(self):
        super().__init__()
        self.codec=copy_codec()
        self.addr=nn.Parameter(torch.randn(E,8)*.2)
        self.key=nn.Parameter(torch.randn(E,12)*.2)
        self.query=nn.Sequential(nn.Linear(C+1+8+8+2,32),nn.Tanh(),nn.Linear(32,12))
        self.silent=nn.Linear(2*(C+1+8)+2,1)
        self.rb=nn.Parameter(torch.zeros(E,E))
        # Gate is allowed to learn agreement, rejection, or replacing a belief.
        self.accept=nn.Sequential(nn.Linear(2*(C+1)+2*8+8+2,32),nn.Tanh(),nn.Linear(32,1))
        self.keep=nn.Sequential(nn.Linear(C+1+8+8+2,24),nn.Tanh(),nn.Linear(24,1))
        self.local=nn.Sequential(nn.Linear(2*(C+1)+8,24),nn.Tanh(),nn.Linear(24,1))
        self.dialogue=nn.GRUCell(2*(C+1)+2+1,8)
        self.register_buffer('invalid',torch.arange(E)[:,None]//L==torch.arange(E)[None,:]//L)
        self.register_buffer('partner',torch.arange(E)^1)
        self.register_buffer('period',torch.tensor([3,3,5,5,7,7,3,3,5,5,7,7],dtype=torch.float32))
    def forward(self,belief,ticks,mode='intact',record=False):
        b=belief.shape[0]
        # Both layer endpoints share their specialist's initial belief but evolve separately.
        p=belief.repeat_interleave(L,1);ctx=p.new_zeros(b,E,8)
        addr=self.addr[None].expand(b,-1,-1)
        outs=[];routes=[];accepts=[]
        for tick in range(1,ticks+1):
            phase=torch.stack([(2*math.pi*tick/self.period).sin(),(2*math.pi*tick/self.period).cos()],-1)[None].expand(b,-1,-1)
            local=torch.cat([p,ctx,addr,phase],-1)
            score=self.query(local)@self.key.T/math.sqrt(12)+self.rb
            score=score.masked_fill(self.invalid,-1e9).reshape(b,R,L*E)
            silent=self.silent(torch.cat([torch.cat([p,ctx],-1).reshape(b,R,-1),phase[:,::L]],-1))
            choices=torch.cat([score,silent],-1)
            if self.training and mode=='intact':
                route=F.gumbel_softmax(choices,tau=.8,hard=True,dim=-1)
            else:route=F.one_hot(choices.argmax(-1),L*E+1).to(p.dtype)
            sel=route[:,:,:-1].reshape(b,E,E)
            if mode=='blocked':sel=sel*0.
            msg,decoded=self.codec.all(p,mode)
            dest=p[:,None,:,:].expand(-1,E,-1,-1)
            dctx=ctx[:,None,:,:].expand(-1,E,-1,-1)
            saddr=addr[:,:,None,:].expand(-1,-1,E,-1)
            daddr=addr[:,None,:,:].expand(-1,E,-1,-1)
            dphase=phase[:,None,:,:].expand(-1,E,-1,-1)
            accept=self.accept(torch.cat([decoded,dest,saddr,daddr,dctx,dphase],-1)).squeeze(-1)
            # Positive weights with learned magnitude; an unselected edge contributes exactly zero.
            weight=sel*torch.exp(accept.clamp(-3,3))
            keep=torch.exp(self.keep(local).clamp(-3,3))
            lp=p[:,self.partner]
            lw=torch.exp(self.local(torch.cat([p,lp,ctx],-1)).clamp(-3,3))
            denom=keep+lw+weight.sum(1).unsqueeze(-1)
            newp=(keep*p+lw*lp+(weight.unsqueeze(-1)*decoded).sum(1))/denom
            incoming=(weight.unsqueeze(-1)*decoded).sum(1)/(weight.sum(1).unsqueeze(-1)+1.)
            mass=sel.sum(1).unsqueeze(-1)
            u=torch.cat([p,incoming,phase,mass],-1)
            ctx=self.dialogue(u.reshape(b*E,-1),ctx.reshape(b*E,-1)).reshape(b,E,-1)
            p=newp
            # Local only, no global readout.
            outs.append(p.reshape(b,R,L,C+1).mean(2))
            routes.append(sel)
            if record:accepts.append(weight/denom.squeeze(-1)[:,None,:])
        return torch.stack(outs,1),torch.stack(routes,1),torch.stack(accepts,1) if record else None

def copy_codec():
    c=Codec();c.load_state_dict(codec.state_dict())
    for p in c.parameters():p.requires_grad_(False)
    return c

@torch.no_grad()
def assess(net,idx,ticks,mode='intact',save=False):
    net.eval()
    z,route,accept=net(local_prob[idx],ticks,mode,True)
    pred=z.argmax(-1);hit=pred==y[idx,None,None]
    remote=(torch.arange(R)[None,:]!=owner[idx,None])
    per_sender=route.reshape(len(idx),ticks,R,L,E).sum((-1,-2))
    assert per_sender.max()<=1.000001
    own=~remote
    rg=route.reshape(len(idx),ticks,R,L,R,L).sum((3,5))
    ever=rg.sum(1)>0
    result=dict(remote_by_tick=[float(hit[:,t,:][remote].float().mean()) for t in range(ticks)],
        all_receivers_exact_by_tick=hit.all(-1).float().mean(0).tolist(),
        remote_ever_exact=float(hit.any(1)[remote].float().mean()),
        remote_final_correct_count=int(hit[:,-1,:][remote].sum()),
        remote_total=int(remote.sum()),
        all_final_correct_count=int(hit[:,-1,:].all(-1).sum()),
        mean_messages_per_region_tick=float(per_sender.mean()),
        mean_owner_send_rate=float(per_sender.mean(1)[own].mean()),
        mean_other_send_rate=float(per_sender.mean(1)[remote].mean()),
        unique_directed_layer_edges=int((route.sum((0,1))>0).sum()),
        mean_reciprocal_region_pairs=float(((ever&ever.transpose(-1,-2)).sum((-1,-2)).float()/2).mean()),
        max_messages_per_region_tick=float(per_sender.max()),
        mean_confidence_correct=float(z.max(-1).values[hit].mean()) if hit.any() else None)
    if save:
        np.savez_compressed(out/('v2_trace_'+mode+'.npz'),indices=idx.numpy(),pred=pred.numpy(),route=route.numpy(),accept=accept.numpy(),belief=z.numpy())
    return result

torch.manual_seed(a.seed+500)
net=Protocol()
opt=torch.optim.Adam([p for p in net.parameters() if p.requires_grad],lr=.003)
brng=torch.Generator().manual_seed(a.seed+600)
history=[]
for step in range(1,a.steps+1):
    idx=tr[torch.randint(len(tr),(48,),generator=brng)]
    net.train();z,route,_=net(local_prob[idx],a.ticks)
    target=y[idx,None,None,None].expand(-1,a.ticks,R,1)
    nll=-z.gather(-1,target).squeeze(-1).clamp_min(1e-8).log()
    weight=torch.linspace(.15,1.,a.ticks)
    # Modest transmission price: silence is genuinely available, no prescribed edges.
    loss=(nll*weight[None,:,None]).mean()+.012*route.sum((-1,-2)).mean()/R
    assert torch.isfinite(loss), ('nonfinite_loss',step)
    opt.zero_grad();loss.backward();gn=nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
    if step in (1,100,200,400,600,900,a.steps):
        v=assess(net,te,a.ticks)
        row=dict(step=step,loss=float(loss),remote_final=v['remote_by_tick'][-1],all_final=v['all_receivers_exact_by_tick'][-1],messages=v['mean_messages_per_region_tick'])
        history.append(row);print('V2_TRAIN',json.dumps(row),flush=True)
tests={mode:assess(net,te,a.ticks,mode,True) for mode in ('intact','blocked','zero_payload','shuffle_payload')}
tests['extended_intact']=assess(net,te,a.ticks*2)
tests['training_intact']=assess(net,tr,a.ticks)
summary=dict(seed=a.seed,codec_exact=codec_exact,codec_mae=codec_mae,specialists=specialist_stats,
    union_oracle_exact=float((oracle==y).float().mean()),protocol_train_count=len(tr),protocol_holdout_count=len(te),
    history=history,tests=tests,elapsed_seconds=time.time()-start,
    limitations=['semantic posterior codec is a new inductive bias, not spontaneous latent language','two endpoints per region share initial belief, no raw specialist layer states in protocol','receiver updates constrained to learned convex belief mixing','fresh per-example state, not native long-lived kernel','codec pretrained on frozen specialist predictions and mixtures, not on ground-truth labels','routing learned using straight-through Gumbel estimator'])
(out/'summary_v2.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
torch.save(net.state_dict(),out/'protocol_v2.pt')
torch.save(experts.state_dict(),out/'specialists.pt')
np.savez_compressed(out/'dataset.npz',pairs=pairs,owners=owner.numpy(),labels=y.numpy(),protocol_train=tr.numpy(),protocol_holdout=te.numpy(),local_belief=local_prob.numpy())
print('V2_RESULT',json.dumps(summary,allow_nan=False),flush=True)
