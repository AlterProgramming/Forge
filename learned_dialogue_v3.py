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

# V3: local pair memory, dynamic payloads, and matched memory-reset controls.
# No shared pair state and no free acknowledgements: replies consume normal packets.
class Dialogue(nn.Module):
    def __init__(self):
        super().__init__()
        self.codec=Codec();self.codec.load_state_dict(codec.state_dict())
        for p in self.codec.parameters():p.requires_grad_(False)
        self.addr=nn.Parameter(torch.randn(E,8)*.1)
        self.route=nn.Sequential(nn.Linear(C+1+8+8+8+2,32),nn.Tanh(),nn.Linear(32,1))
        self.silent=nn.Sequential(nn.Linear(2*(C+1)+2,16),nn.Tanh(),nn.Linear(16,1))
        self.modify=nn.Sequential(nn.Linear(C+1+8,24),nn.Tanh(),nn.Linear(24,M))
        self.interpret=nn.Sequential(nn.Linear(M+8,24),nn.Tanh(),nn.Linear(24,C+1))
        self.accept=nn.Sequential(nn.Linear(3*(C+1)+8,32),nn.Tanh(),nn.Linear(32,1))
        self.keep=nn.Sequential(nn.Linear(2*(C+1),24),nn.Tanh(),nn.Linear(24,1))
        self.pair_update=nn.Sequential(nn.Linear(8+M+M+C+1+2,32),nn.Tanh(),nn.Linear(32,8),nn.Tanh())
        self.pair_gate=nn.Linear(8+M+M+C+1+2,8)
        self.local=nn.Sequential(nn.Linear(2*(C+1),24),nn.Tanh(),nn.Linear(24,1))
        self.anchor=nn.Sequential(nn.Linear(2*(C+1),24),nn.Tanh(),nn.Linear(24,1))
        self.register_buffer('invalid',torch.arange(E)[:,None]//L==torch.arange(E)[None,:]//L)
        self.register_buffer('partner',torch.arange(E)^1)
        self.register_buffer('period',torch.tensor([3,3,5,5,7,7,3,3,5,5,7,7],dtype=torch.float32))
    def forward(self,belief,ticks,mode='intact',remember=True,noise=0.,record=False):
        b=belief.shape[0];initial=belief.repeat_interleave(L,1);p=initial
        hist=p.new_zeros(b,E,E,8)
        addr=self.addr[None].expand(b,-1,-1)
        saddr=addr[:,:,None,:].expand(-1,-1,E,-1);daddr=addr[:,None,:,:].expand(-1,E,-1,-1)
        edge=self.codec.edge[None].expand(b,-1,-1,-1)
        outs=[];routes=[];payloads=[];histnorm=[];distill=[];soft_routes=[];changes=[]
        for t in range(1,ticks+1):
            if not remember or mode=='reset_memory':hist=hist*0.
            phase=torch.stack([(2*math.pi*t/self.period).sin(),(2*math.pi*t/self.period).cos()],-1)[None].expand(b,-1,-1)
            ps=p[:,:,None,:].expand(-1,-1,E,-1)
            pd=p[:,None,:,:].expand(-1,E,-1,-1)
            ph=phase[:,:,None,:].expand(-1,-1,E,-1)
            score=self.route(torch.cat([ps,hist,saddr,daddr,ph],-1)).squeeze(-1)
            score=score.masked_fill(self.invalid,-1e4).reshape(b,R,L*E)
            silent=self.silent(torch.cat([p.reshape(b,R,-1),phase[:,::L]],-1))
            choices=torch.cat([score,silent],-1)
            if self.training:
                # Soft gradient with a true one-packet forward pass. Anneal exploration.
                perturbed=choices
                if noise>0:
                    u=torch.rand_like(choices).clamp(1e-5,1-1e-5)
                    perturbed=choices-noise*torch.log(-torch.log(u))
                soft=(perturbed/.7).softmax(-1)
                hard=F.one_hot(perturbed.argmax(-1),L*E+1).to(p.dtype)
                route=hard+(soft-soft.detach())
            else:
                route=F.one_hot(choices.argmax(-1),L*E+1).to(p.dtype)
                soft=choices.softmax(-1)
            sel=route[:,:,:-1].reshape(b,E,E)
            if mode=='blocked':sel=sel*0.
            base=self.codec.enc(torch.cat([ps,edge],-1))
            # Same belief and same edge can produce different packets as local history changes.
            mod=.20*torch.tanh(self.modify(torch.cat([ps,hist],-1)))
            msg=(base+mod).clamp(-1,1)
            if mode=='fixed_payload':msg=base
            if mode=='shuffle_payload':msg=msg.roll(1,0)
            if mode=='zero_payload':msg=torch.zeros_like(msg)
            # Recipient only sees its OWN history of this counterpart, not sender's private history.
            recv_hist=hist.transpose(1,2)
            z=self.codec.dec(torch.cat([msg,edge],-1))+.5*torch.tanh(self.interpret(torch.cat([msg,recv_hist],-1)))
            decoded=z.softmax(-1)
            # Explicitly constrain semantics to sender's current belief, without providing truth at runtime.
            kl=-(ps.detach()*z.log_softmax(-1)).sum(-1)
            distill.append((sel*kl).sum()/max(1,b*R))
            initdest=initial[:,None,:,:].expand_as(pd)
            ac=self.accept(torch.cat([decoded,pd,initdest,recv_hist],-1)).squeeze(-1)
            # Bounded weights, no zero-denominator gradients, immutable local evidence stays available.
            w=sel*torch.exp(ac.clamp(-5,5))
            keep=torch.exp(self.keep(torch.cat([p,initial],-1)).clamp(-5,5))
            lp=p[:,self.partner]
            lw=torch.exp(self.local(torch.cat([p,lp],-1)).clamp(-5,5))
            aw=torch.exp(self.anchor(torch.cat([p,initial],-1)).clamp(-5,5))
            # Learned gates can downweight abstention; no hard acceptance rule.
            weighted=keep*p+lw*lp+aw*initial+(w.unsqueeze(-1)*decoded).sum(1)
            nextp=weighted/(keep+lw+aw+w.sum(1).unsqueeze(-1))
            # Local history updated ONLY by selected outgoing and incoming actual packet events.
            # No automatic feedback: reverse packet must be independently chosen next tick.
            send=sel;receive=sel.transpose(1,2)
            sent=msg*send.unsqueeze(-1);got=msg.transpose(1,2)*receive.unsqueeze(-1)
            localbelief=nextp[:,:,None,:].expand_as(ps)
            u=torch.cat([hist,sent,got,localbelief,send.unsqueeze(-1),receive.unsqueeze(-1)],-1)
            gate=torch.sigmoid(self.pair_gate(u))
            candidate=self.pair_update(u)
            active=(send+receive).clamp(0,1).unsqueeze(-1)
            hist=hist+active*gate*(candidate-hist)
            p=nextp
            outs.append(p.reshape(b,R,L,C+1).mean(2))
            routes.append(sel);soft_routes.append(soft)
            if record:
                payloads.append(msg*sel.unsqueeze(-1));histnorm.append(hist.norm(dim=-1));changes.append(mod.norm(dim=-1)*sel)
        return torch.stack(outs,1),torch.stack(routes,1),torch.stack(distill).mean(),torch.stack(soft_routes,1), (torch.stack(payloads,1),torch.stack(histnorm,1),torch.stack(changes,1)) if record else None

@torch.no_grad()
def assess(net,idx,ticks,mode='intact',remember=True,save=False):
    net.eval();z,route,_,_,rec=net(local_prob[idx],ticks,mode,remember,record=True)
    packets,hist,mods=rec
    pred=z.argmax(-1);hit=pred==y[idx,None,None]
    remote=(torch.arange(R)[None,:]!=owner[idx,None])
    per_sender=route.reshape(len(idx),ticks,R,L,E).sum((-1,-2))
    assert per_sender.max()<=1.000001
    # Compare successive actual packets on the same directed edge, even across gaps.
    prev=torch.zeros_like(packets[:,0]);seen=torch.zeros_like(route[:,0],dtype=torch.bool)
    deltas=[];counts=[]
    for t in range(ticks):
        active=route[:,t]>.5;repeat=active&seen
        if repeat.any():deltas.append((packets[:,t]-prev).norm(dim=-1)[repeat])
        counts.append(int(repeat.sum()))
        prev=torch.where(active.unsqueeze(-1),packets[:,t],prev);seen=seen|active
    d=torch.cat(deltas) if deltas else torch.zeros(0)
    rg=route.reshape(len(idx),ticks,R,L,R,L).sum((3,5));ever=rg.sum(1)>0
    # Correctness retention and stable onset: requires the answer remain correct to end.
    retained=(hit[:,:-1]&hit[:,1:]);prior=hit[:,:-1]
    r=dict(remote_by_tick=[float(hit[:,t,:][remote].float().mean()) for t in range(ticks)],
       all_receivers_exact_by_tick=hit.all(-1).float().mean(0).tolist(),
       remote_final_count=int(hit[:,-1,:][remote].sum()),remote_total=int(remote.sum()),
       all_final_count=int(hit[:,-1,:].all(-1).sum()),remote_ever_exact=float(hit.any(1)[remote].float().mean()),
       owner_final_exact=float(hit[:,-1,:][~remote].float().mean()),
       retention=float(retained.sum()/prior.sum().clamp_min(1)),
       remote_retention=float(retained.transpose(1,2)[remote].sum()/prior.transpose(1,2)[remote].sum().clamp_min(1)),
       mean_messages_per_region_tick=float(per_sender.mean()),max_messages_per_region_tick=float(per_sender.max()),
       owner_send=float(per_sender.mean(1)[~remote].mean()),other_send=float(per_sender.mean(1)[remote].mean()),
       unique_edges=int((route.sum((0,1))>0).sum()),
       reciprocal_pairs=float(((ever&ever.transpose(-1,-2)).sum((-1,-2)).float()/2).mean()),
       repeated_edge_packets=int(d.numel()),changed_repeated_packet_fraction=float((d>1e-4).float().mean()) if d.numel() else None,
       mean_repeated_packet_delta=float(d.mean()) if d.numel() else None,
       mean_history_modulation=float(mods.sum()/route.sum().clamp_min(1)),
       pair_history_mean=float(hist.mean()))
    if save:np.savez_compressed(out/('v3_'+mode+'.npz'),indices=idx.numpy(),pred=pred.numpy(),route=route.numpy(),packets=packets.numpy(),history_norm=hist.numpy(),belief=z.numpy())
    return r

torch.manual_seed(a.seed+500)
initial_net=Dialogue()
models={};history={}
for condition in ('memory','reset'):
    remember=condition=='memory';net=Dialogue();net.load_state_dict(initial_net.state_dict())
    opt=torch.optim.Adam([p for p in net.parameters() if p.requires_grad],lr=.0015)
    brng=torch.Generator().manual_seed(a.seed+600);torch.manual_seed(a.seed+800)
    history[condition]=[]
    for step in range(1,a.steps+1):
        idx=tr[torch.randint(len(tr),(32,),generator=brng)]
        net.train();noise=max(.02,.8*(1-step/(a.steps*.7)))
        z,route,kl,soft,_=net(local_prob[idx],a.ticks,remember=remember,noise=noise)
        target=y[idx,None,None,None].expand(-1,a.ticks,R,1)
        nll=-z.gather(-1,target).squeeze(-1).clamp_min(1e-6).log()
        weight=torch.linspace(.2,1.,a.ticks)
        # Auxiliary retention: do not degrade a correct belief in the very next tick.
        truep=z.gather(-1,target).squeeze(-1)
        retention=(truep[:,:-1].detach()-truep[:,1:]).clamp_min(0).mean()
        loss=(nll*weight[None,:,None]).mean()+.10*kl+.20*retention+.025*route.sum((-1,-2)).mean()/R
        assert torch.isfinite(loss),('loss',condition,step)
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
        if step in (1,50,100,200,300,400,600,a.steps):
            v=assess(net,te,a.ticks,remember=remember)
            row=dict(step=step,loss=float(loss),remote=v['remote_by_tick'][-1],all=v['all_receivers_exact_by_tick'][-1],retention=v['remote_retention'],messages=v['mean_messages_per_region_tick'])
            history[condition].append(row);print('V3_TRAIN',condition,json.dumps(row),flush=True)
    models[condition]=net
    torch.save(net.state_dict(),out/('dialogue_'+condition+'.pt'))
net=models['memory']
tests={mode:assess(net,te,a.ticks,mode,save=True) for mode in ('intact','reset_memory','fixed_payload','blocked','shuffle_payload','zero_payload')}
tests['trained_reset']=assess(models['reset'],te,a.ticks,remember=False)
tests['extended_intact']=assess(net,te,a.ticks*4)
tests['extended_reset']=assess(net,te,a.ticks*4,'reset_memory')
summary=dict(seed=a.seed,codec_exact=codec_exact,codec_mae=codec_mae,union_oracle_exact=float((oracle==y).float().mean()),history=history,tests=tests,elapsed_seconds=time.time()-start,
limitations=['scratch belief-based system not native lifetime architecture','pair histories reset per problem','retention auxiliary uses training labels, not inference labels','fixed initial local evidence is an architectural prior','no free acknowledgments; recipient must route a real return packet','all candidate edges evaluated computationally although forward selects one outgoing packet per region per tick'])
(out/'summary_v3.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
torch.save(experts.state_dict(),out/'specialists.pt')
print('V3_RESULT',json.dumps(summary,allow_nan=False),flush=True)
