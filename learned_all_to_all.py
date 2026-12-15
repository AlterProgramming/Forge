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

class Communication(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed=nn.Parameter(torch.randn(E,H)*.15)
        self.init=nn.Linear(64+C+1,H)
        self.query=nn.Linear(H+2,H)
        self.key=nn.Parameter(torch.randn(E,H)*.3)
        self.route_bias=nn.Parameter(torch.zeros(E,E))
        self.silence=nn.Linear(2*H+2,1)
        self.send=nn.Linear(H+2,M)
        self.send_scale=nn.Parameter(torch.ones(E,E,M)+torch.randn(E,E,M)*.1)
        self.send_bias=nn.Parameter(torch.randn(E,E,M)*.05)
        self.receive_scale=nn.Parameter(torch.ones(E,E,M)+torch.randn(E,E,M)*.1)
        self.receive_bias=nn.Parameter(torch.zeros(E,E,M))
        self.accept_msg=nn.Linear(M,1,bias=False)
        self.accept_local=nn.Linear(H,1)
        self.accept_edge=nn.Parameter(torch.zeros(E,E))
        self.inproj=nn.Linear(M,H,bias=False)
        self.gru=nn.GRUCell(3*H+2,H)
        self.read=nn.Sequential(nn.Linear(2*H,H*2),nn.Tanh(),nn.Linear(H*2,C))
        reg=torch.arange(E)//L
        self.register_buffer('invalid',reg[:,None]==reg[None,:])
        self.register_buffer('partner',torch.arange(E)^1)
        self.register_buffer('period',torch.tensor([3,3,5,5,7,7,3,3,5,5,7,7],dtype=torch.float32))
    def forward(self,f,ticks,mode='intact',record=False):
        b=f.shape[0]
        base=torch.tanh(self.init(f)+self.embed)
        h=base
        logits=[];route_rows=[];accept_rows=[];payload_rows=[]
        for tick in range(1,ticks+1):
            angle=2*math.pi*tick/self.period
            phase=torch.stack([angle.sin(),angle.cos()],-1).expand(b,-1,-1)
            local=torch.cat([h,phase],-1)
            # Sender sees only its own two layers and static address keys.
            scores=self.query(local)@self.key.T/math.sqrt(H)+self.route_bias
            scores=scores.masked_fill(self.invalid,-1e9).reshape(b,R,L*E)
            silent=self.silence(torch.cat([h.reshape(b,R,2*H),phase[:,::L]],-1))
            choices=torch.cat([scores,silent],-1)
            if self.training and mode=='intact':
                route=F.gumbel_softmax(choices,tau=.75,hard=True,dim=-1)
            else:
                route=F.one_hot(choices.argmax(-1),L*E+1).to(h.dtype)
            sel=route[:,:,:-1].reshape(b,E,E)
            # A different learned representation is possible on each directed layer pair.
            # Hard forward routing: only one candidate per region can be transmitted.
            msg=torch.tanh(self.send(local)[:,:,None,:]*self.send_scale+self.send_bias)
            if mode=='shuffle_payload':
                msg=msg.roll(1,0)
            if mode=='zero_payload':
                msg=torch.zeros_like(msg)
            if mode=='blocked':
                sel=sel*0.
            # Reception is conditional on the recipient's own state and the message.
            acceptance=torch.sigmoid(self.accept_msg(msg).squeeze(-1)+self.accept_local(h).squeeze(-1)[:,None,:]+self.accept_edge)
            received=torch.tanh(msg*self.receive_scale+self.receive_bias)
            incoming=(received*(sel*acceptance).unsqueeze(-1)).sum(1)
            # No global state, all unaddressed messages are exactly masked.
            u=torch.cat([base,h[:,self.partner],self.inproj(incoming),phase],-1)
            h=self.gru(u.reshape(b*E,-1),h.reshape(b*E,H)).reshape(b,E,H)
            logits.append(self.read(h.reshape(b,R,2*H)))
            if record:
                route_rows.append(sel.detach().cpu())
                accept_rows.append((sel*acceptance).detach().cpu())
                payload_rows.append((msg*sel.unsqueeze(-1)).detach().cpu())
        return torch.stack(logits,1),route_rows,accept_rows,payload_rows

@torch.no_grad()
def evaluate(net,idx,ticks,mode='intact',details=False):
    net.eval();z,route,accept,payload=net(feat[idx],ticks,mode,details)
    pred=z.argmax(-1);hit=pred==y[idx,None,None]
    remote=(torch.arange(R)[None,:]!=owner[idx,None])
    result=dict(exact_by_tick=hit.float().mean((0,2)).tolist(),
        remote_by_tick=[float(hit[:,t,:][remote].float().mean()) for t in range(ticks)],
        all_receivers_exact_by_tick=hit.all(-1).float().mean(0).tolist(),
        per_receiver_final=hit[:,-1].float().mean(0).tolist(),
        per_owner_remote_final=[float(hit[owner[idx]==r,-1,:][:,torch.arange(R)!=r].float().mean()) for r in range(R)])
    if details:
        routes=torch.stack(route,1);accepted=torch.stack(accept,1);packets=torch.stack(payload,1)
        per_sender=routes.reshape(len(idx),ticks,R,L,E).sum((-1,-2))
        assert per_sender.max()<=1.000001
        edges=routes.sum((0,1));mass=accepted.sum((0,1))
        # Count both directions occurring within a single example's trajectory.
        rg=routes.reshape(len(idx),ticks,R,L,R,L).sum((3,5))
        ever=rg.sum(1)>0
        reciprocal=(ever&ever.transpose(-1,-2)).sum((-1,-2)).float()/2
        result.update(messages_per_region_tick=float(per_sender.mean()),
          max_messages_per_region_tick=float(per_sender.max()),edge_counts=edges.tolist(),
          accepted_mass=mass.tolist(),unique_directed_layer_edges=int((edges>0).sum()),
          mean_reciprocal_region_pairs=float(reciprocal.mean()),
          per_tick_message_count=per_sender.sum((0,2)).tolist())
        np.savez_compressed(out/('trace_'+mode+'.npz'),indices=idx.numpy(),pred=pred.numpy(),routes=routes.numpy(),accepted=accepted.numpy(),packets=packets.numpy())
    return result

torch.manual_seed(a.seed+1000)
initial=Communication()
models={}
history={}
for condition in ('intact','blocked'):
    net=Communication();net.load_state_dict(initial.state_dict());opt=torch.optim.Adam(net.parameters(),lr=.003)
    history[condition]=[]
    # Same initial parameters, same sequence of examples, same optimizer and tick budget.
    batch_rng=torch.Generator().manual_seed(a.seed+2000)
    for step in range(1,a.steps+1):
        idx=tr[torch.randint(len(tr),(48,),generator=batch_rng)]
        net.train();z,*_=net(feat[idx],a.ticks,condition)
        target=y[idx,None,None].expand(-1,a.ticks,R)
        loss=F.cross_entropy(z.reshape(-1,C),target.reshape(-1),reduction='none').reshape(len(idx),a.ticks,R)
        # Train on final and intermediate answers, no target routes or partner assignments.
        weight=torch.linspace(.1,1.,a.ticks)
        loss=(loss*weight[None,:,None]).mean()
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        if step in (1,100,200,400,a.steps):
            metric=evaluate(net,te,a.ticks,condition)
            row=dict(step=step,loss=float(loss),remote_final=metric['remote_by_tick'][-1],all_final=metric['all_receivers_exact_by_tick'][-1])
            history[condition].append(row);print('TRAIN',condition,json.dumps(row),flush=True)
    models[condition]=net
    torch.save(net.state_dict(),out/('communication_'+condition+'.pt'))

intact=models['intact'];blocked=models['blocked']
tests={mode:evaluate(intact,te,a.ticks,mode,True) for mode in ('intact','blocked','zero_payload','shuffle_payload')}
tests['separately_trained_blocked']=evaluate(blocked,te,a.ticks,'blocked')
tests['extended_intact']=evaluate(intact,te,a.ticks*2,'intact')
tests['training_intact']=evaluate(intact,tr,a.ticks,'intact')
# Confidence is estimated from each model's own softmax; not an oracle or a forced message.
# Test confidence-related addressing without imposing semantics on the message.
trace=np.load(out/'trace_intact.npz')
routes=trace['routes'].reshape(len(te),a.ticks,R,L,E).sum((3,4))
conf=local_conf[te].numpy()
own=(owner[te,None].numpy()==np.arange(R)[None,:])
confidence_stats=dict(mean_send_rate_owned=float(routes.mean(1)[own].mean()),
    mean_send_rate_nonowner=float(routes.mean(1)[~own].mean()),
    confidence_send_correlation=float(np.corrcoef(conf.ravel(),routes.mean(1).ravel())[0,1]) if routes.std()>0 else None)
summary=dict(seed=a.seed,ticks=a.ticks,specialists=specialist_stats,
    union_oracle_exact=float((oracle==y).float().mean()),protocol_train_count=len(tr),protocol_holdout_count=len(te),
    budget='one outgoing packet per region per tick, silence allowed; 4 floats per packet',
    endpoint_state_width=H,endpoint_count=E,possible_directed_cross_region_layer_edges=120,
    history=history,tests=tests,confidence=confidence_stats,elapsed_seconds=time.time()-start,
    limitations=['scratch two-layer specialists, not native lifetime kernel','per-query reset; no long lifetime training',
    'specialists saw all membership labels but only their own remainder labels','confidence calibrated only on known union, not unseen problems',
    'straight-through categorical gradient estimator computes all candidate messages in parallel during training/inference',
    'receiver heads trained on protocol training examples; blocked and payload controls are needed to identify communication'])
(out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
torch.save(experts.state_dict(),out/'specialists.pt')
np.savez_compressed(out/'dataset.npz',pairs=pairs,owners=owner.numpy(),labels=y.numpy(),protocol_train=tr.numpy(),protocol_holdout=te.numpy(),local_confidence=local_conf.numpy())
# Compact results in job logs; full traces and summary in artifact.
print('RESULT',json.dumps({**summary,'tests':{name:{k:v for k,v in val.items() if k not in ('edge_counts','accepted_mass')} for name,val in tests.items()}},allow_nan=False),flush=True)
