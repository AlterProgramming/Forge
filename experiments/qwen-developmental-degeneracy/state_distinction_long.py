import torch, random, json, time, copy, hashlib, resource, argparse
from torch import nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--steps',type=int,default=640);a=p.parse_args()
torch.set_num_threads(4);torch.manual_seed(a.seed);start=time.time()
name='Qwen/Qwen3-0.6B'
q=AutoModelForCausalLM.from_pretrained(name,torch_dtype=torch.float32).eval()
for v in q.parameters():v.requires_grad_(False)
tok=AutoTokenizer.from_pretrained(name)
E=q.get_input_embeddings().weight.detach()[[tok.encode(str(i),add_special_tokens=False)[0] for i in range(10)]].clone()
D=E.shape[1];scale=E[:4].square().mean().sqrt()
def rms(x):return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)
calls=0;positions=0
def read(z,t,e):
 global calls,positions
 x=torch.stack([E[5+t],z*scale,E[e]],1);calls+=1;positions+=x.shape[0]*3
 return rms(q.model(inputs_embeds=x,use_cache=False).last_hidden_state[:,-1])
perms=((1,2,3,0),(1,0,2,3),(0,2,1,3),(0,1,3,2))
def labels(t,ev):
 s=0;out=[]
 for e in ev:
  s=(s+e)%4 if t==0 else perms[e][s]
  out.append(s)
 return out
def sample(t,L,n,rng,seen):
 out=[]
 while len(out)<n:
  ev=tuple(rng.randrange(4) for _ in range(L))
  if ev in seen:continue
  seen.add(ev);out.append((t,ev,labels(t,ev)))
 return out
train={};test={}
for t in range(2):
 seen=set()
 for L,n in [(3,40),(4,160),(5,640)]:train[t,L]=sample(t,L,n,random.Random(81000+t*10+L),seen)
 for L in (6,9,12,24,48,96,192):test[t,L]=sample(t,L,64 if L<=12 else 32,random.Random(991200+t*100+L),seen)
splits={'train':{str(k):v for k,v in train.items()},'test':{str(k):v for k,v in test.items()}}
with open('splits.json','w') as f:json.dump(splits,f)
def batch(rows):
 return torch.tensor([r[0] for r in rows]),torch.tensor([r[1] for r in rows]),torch.tensor([r[2] for r in rows])
class M(nn.Module):
 def __init__(self):
  super().__init__();self.down=nn.Linear(2*D,128);self.up=nn.Linear(128,D);self.head=nn.Linear(D,4)
 def forward(self,t,e,arm,ab='none'):
  z=torch.zeros(len(t),D);states=[];reads=[]
  for k in range(e.shape[1]):
   s=torch.zeros_like(z) if arm=='blind' else z
   h=read(s,t,e[:,k]);z=rms(s+.2*self.up(F.silu(self.down(torch.cat([s,h],-1)))))
   if k==e.shape[1]//2-1:
    if ab=='shuffle':z=z.roll(1,0)
    if ab=='erase':z=torch.zeros_like(z)
   states.append(z);reads.append(h)
  h=read(torch.zeros_like(z) if arm=='blind' else z,t,torch.full_like(t,7))
  return self.head(h),torch.stack(states,1),torch.stack(reads,1)
def diversity(z):
 z=z.flatten(0,1);return (z-z.mean(0)).square().mean()
def evaluate(m,rows,arm,ab='none'):
 pp=[];yy=[];zs=[];hs=[];loss=0
 with torch.no_grad():
  for j in range(0,len(rows),16):
   t,e,y=batch(rows[j:j+16]);o,z,h=m(t,e,arm,ab);pp+=o.argmax(-1).tolist();yy+=y[:,-1].tolist();zs.append(z);hs.append(h);loss+=float(F.cross_entropy(o,y[:,-1],reduction='sum'))
 z=torch.cat(zs);h=torch.cat(hs)
 return dict(correct=sum(x==y for x,y in zip(pp,yy)),n=len(yy),pred=pp,labels=yy,nll=loss/len(yy),state_variance=z.var(0,unbiased=False).mean(-1).tolist(),read_variance=h.var(0,unbiased=False).mean(-1).tolist())
r=dict(seed=a.seed,steps=a.steps,training_lengths=[3,4,5],test_lengths=[6,9,12,24,48,96,192],model=name,model_commit=getattr(q.config,'_commit_hash',None),split_sha=hashlib.sha256(open('splits.json','rb').read()).hexdigest(),rows=[])
def save():
 r.update(seconds=time.time()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,calls=calls,positions=positions)
 with open('results.json','w') as f:json.dump(r,f,indent=2)
initial=copy.deepcopy(M().state_dict());rng=random.Random(800+a.seed)
orders=[rng.sample(train[0,3+i%3]+train[1,3+i%3],12) for i in range(a.steps)]
for arm in ['outcome','distinction','blind']:
 m=M();m.load_state_dict(initial);opt=torch.optim.AdamW(m.parameters(),lr=.0003)
 row=dict(arm=arm,loss=[],snapshots={},eval={},params=sum(v.numel() for v in m.parameters()));r['rows'].append(row)
 c0=calls;p0=positions;st=time.time();fw=bw=0
 for i,rows in enumerate(orders):
  t,e,y=batch(rows);opt.zero_grad();tt=time.time();o,z,h=m(t,e,arm)
  # Label-free within-task variance floor, at each tick; no target states provided.
  penalty=sum(F.relu(.15-z[t==j].var(0,unbiased=False).mean()) for j in range(2) if (t==j).sum()>1)
  loss=F.cross_entropy(o,y[:,-1]);obj=loss+(.5 if arm=='distinction' else 0)*penalty;fw+=time.time()-tt
  tt=time.time();obj.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step();bw+=time.time()-tt
  row['loss'].append([float(loss.detach()),float(penalty.detach())])
  if i+1 in (1,20,80,160,320,640):
   row['snapshots'][str(i+1)]={str(k):evaluate(m,v,arm) for k,v in test.items() if k[1]==6 or (i+1 in (160,320,640) and k[1]==24)};save()
   if i+1 in (160,320,640):torch.save({'model':m.state_dict(),'optimizer':opt.state_dict(),'step':i+1},arm+'_step'+str(i+1)+'.pt')
   print('STEP',arm,i+1,row['loss'][-1],flush=True)
 for k,v in test.items():
  row['eval'][str(k)]=evaluate(m,v,arm)
  if k[1] in (6,24,96):
   for ab in ['shuffle','erase']:row['eval'][str(k)+ab]=evaluate(m,v,arm,ab)
 row['cost']=dict(forward_seconds=fw,backward_seconds=bw,wall_seconds=time.time()-st,calls=calls-c0,positions=positions-p0)
 torch.save(m.state_dict(),arm+'.pt');save()
 print('RESULT',arm,json.dumps({k:v['correct'] for k,v in row['eval'].items()}),flush=True)
