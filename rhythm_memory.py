"""Random stream recall, CPU PyTorch. Run python memory.py SEED GROUP (0 or 1).
The primary comparison is rhythm minus flat at the same width. Fixed endpoint.
All 32 targets precede the current input. No feedback of targets into state.
"""
import torch, math,time,json,sys,os
from torch import nn
import torch.nn.functional as F
from pathlib import Path
torch.set_num_threads(1)
seed,group=map(int,sys.argv[1:3])
D=32;B=48;T=48;N=1000
out=Path('results');out.mkdir(exist_ok=True)
class Ring(nn.Module):
 def __init__(self,w,flat):
  super().__init__()
  # Same one-proposal ring as replicate.py, scalar stream instead of 10 bits.
  self.a=nn.Parameter(torch.empty(6,13,w).uniform_(-1/math.sqrt(13),1/math.sqrt(13)))
  self.b=nn.Parameter(torch.zeros(6,1,w))
  self.v=nn.Parameter(torch.empty(6,w,4).uniform_(-1/math.sqrt(w),1/math.sqrt(w)))
  self.c=nn.Parameter(torch.zeros(6,1,4))
  self.register_buffer('idx',torch.tensor([4*((r+d)%6)+k for r in range(6) for d in [0,-1,1] for k in range(4)]))
  g=torch.tensor([[.1*(t%p or p)/p for p in [3,5,7]*2] for t in range(1,106)])[:,:,None,None]
  self.register_buffer('g',g.mean(0,keepdim=True).repeat(105,1,1,1) if flat else g)
 def forward(self,x,s,t):
  z=s[:,self.idx].reshape(-1,6,12).transpose(0,1)
  z=torch.cat((x.expand(6,-1,-1),z),2)
  d=torch.bmm(torch.tanh(torch.bmm(z,self.a)+self.b),self.v)+self.c
  return .99*s+(d*self.g[t%105]).transpose(0,1).reshape(-1,24)
class Net(nn.Module):
 def __init__(self,name):
  super().__init__();self.name=name
  if name in ['RNN','GRU','LSTM']:
   self.core=getattr(nn,name+'Cell')(1,12 if name=='LSTM' else 24)
  else:self.core=Ring(int(name.split('_')[1]),name.startswith('flat'))
  self.head=nn.Linear(24,D)
 def step(self,x,s,t):
  if isinstance(self.core,Ring):return self.core(x,s,t)
  if self.name=='LSTM':return torch.cat(self.core(x,s.chunk(2,1)),1)
  return self.core(x,s)
def stream(n,b,sd):return torch.randint(2,(n,b,1),generator=torch.Generator().manual_seed(sd)).float()*2-1
def targets(x):return (x.squeeze(-1).unfold(0,D,1).flip(-1)+1)/2
def scores(z,y):
 ce=F.binary_cross_entropy_with_logits(z,y,reduction='none')/math.log(2)
 acc=((z>=0)==y.bool()).float()
 return dict(bits=float((1-ce.mean(0)).sum()),accuracy=acc.mean(0).tolist(),by_lag=(1-ce.mean(0)).tolist())
@torch.no_grad()
def panel(m,sd,b,intervene=False):
 x=stream(420,b,sd);s=torch.zeros(b,24);states=[]
 for t in range(420):
  s=m.step(x[t],s,t);states.append(s)
 y=targets(x)[315-D:420-D].flatten(0,1)
 h=torch.stack(states[315:]).flatten(0,1)
 phase=[];effects={}
 if intervene:
  for i in range(105):
   sl=slice(i*b,(i+1)*b);phase.append(scores(m.head(h[sl]),y[sl])['bits'])
  # Identical snapshots at 105 start phases. Compare 4 shifted ticks,
  # then 4 aligned ticks; also switch back from the original snapshot.
  for shift in [0,1,35]:
   zz=[[],[]];yy=[[],[]]
   for t in range(315,412):
    u=states[t]
    for j in range(1,9):
     u=m.step(x[t+j],u,t+j+(shift if j<=4 else 0))
     if j in [4,8]:
      k=j//4-1
      # Same 24 bits already in the snapshot (lags 1..24 at t).
      zz[k].append(m.head(u)[:,j:j+24]);yy[k].append(y[(t-315)*b:(t-314)*b,:24])
   effects[str(shift)]=[scores(torch.cat(z),torch.cat(q))['bits'] for z,q in zip(zz,yy)]
  # Exact reset check on a saved state, including unchanged future inputs.
  u=states[315].clone()
  for t in range(316,324):u=m.step(x[t],u,t)
  assert torch.equal(u,states[323])
 return h,y,phase,effects
def run(name):
 torch.manual_seed(seed);m=Net(name);opt=torch.optim.Adam(m.parameters(),lr=.003)
 x=stream(D+N*T,B,1000+seed);y=targets(x);s=torch.zeros(B,24);losses=[]
 for i in range(N):
  hist=[]
  for t in range(i*T,(i+1)*T):
   s=m.step(x[D+t],s,t);hist.append(s)
  z=m.head(torch.stack(hist));start=D if i==0 else 0
  loss=F.binary_cross_entropy_with_logits(z[start:],y[i*T+start:(i+1)*T])
  opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step();s=s.detach()
  if i in [0,49,99,249,499,749,999]:losses.append([i+1,float(loss.detach())]);print(name,losses[-1],flush=True)
 m.requires_grad_(False)
 # Independent readout trained on new streams, no recurrent weight updates.
 h,y,_,_=panel(m,20000+seed,96);mu=h.mean(0);std=h.std(0).clamp_min(1e-6)
 probe=nn.Linear(24,D);op=torch.optim.LBFGS(probe.parameters(),max_iter=100,line_search_fn='strong_wolfe')
 def closure():
  op.zero_grad();l=F.binary_cross_entropy_with_logits(probe((h-mu)/std),y)+1e-5*probe.weight.square().mean();l.backward();return l
 op.step(closure)
 h,y,ph,e=panel(m,40000+seed,128,True)
 r=dict(seed=seed,name=name,params=sum(p.numel() for p in m.parameters()),loss=losses,trained=scores(m.head(h),y),probe=scores(probe((h-mu)/std).detach(),y),phase=ph,shift=e,torch=torch.__version__)
 path=out/f'{name}-{seed}';path.with_suffix('.json').write_text(json.dumps(r,allow_nan=False))
 torch.save(dict(model=m.state_dict(),probe=probe.state_dict(),mu=mu,std=std),path.with_suffix('.pt'))
 print('RESULT',seed,name,r['trained']['bits'],r['probe']['bits'],e,flush=True)
for name in [['RNN','LSTM','flat_6','rhythm_6'],['GRU','flat_32','rhythm_32']][group]:
 run(name)
