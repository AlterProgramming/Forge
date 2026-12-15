"""Collective sufficiency: exact private memories, ring positive control, frozen native probe.
No lifetime checkpoint changes. No answer-dependent selection by the receiver.
"""
import copy, hashlib, json, os, pathlib
import numpy as np
import torch
import oracle_kernel as k
from oracle_train import randoms, packet, init_special
from org_advance import encode
from torch import nn
torch.set_num_threads(1)
rng=np.random.default_rng(20261215)
root=pathlib.Path('.')
q=torch.load('parent_checkpoint.pt',weights_only=True,map_location='cpu')
src=torch.load('inherited_core.pt',weights_only=True,map_location='cpu')
meta=json.loads(root.joinpath('parent_summary.json').read_text())
assert q['runtime']['clock']==int(os.environ['TICKS'])==q['step']*105
assert hashlib.sha256(root.joinpath('parent_checkpoint.pt').read_bytes()).hexdigest()==meta['checkpoint_sha256']
assert q['rate']==float(os.environ['RATE'])
template=dict(src);template['model']=dict(q['model'])
for name in ('W','R'):template['model'][name]=q['model'][name][:,:22]
m=k.FastNetwork(template,False);m.head=nn.Linear(24,10);m.load_state_dict(q['model']);m.eval()
arr=k.arr;g=m.generator
W,b,V,c,R,rb,A,ab=map(arr,[getattr(m,n) for n in ('W','b','V','c','R','rb','A','ab')])
with np.load('dataset.npz') as d:
    pairs=np.unique(d['train'],axis=0)
pairs=pairs[(pairs[:,1]>1)&(pairs[:,0]%pairs[:,1]<64)]
rng.shuffle(pairs)
assert len(pairs)>=840
pairs=pairs[:840]
# Each region has 40 calibration and 100 test entries. Only its own dictionary is available.
owners=np.arange(840)%6
memories=[{tuple(map(int,p)):int(p[0])%int(p[1]) for p,o in zip(pairs,owners) if o==r} for r in range(6)]
def private_messages(p):
    key=tuple(map(int,p))
    return [table.get(key) for table in memories]
def wire(y):
    return np.array([1.,y/63.,-y/63.,0.],np.float32)
def unwire(s):
    return int(np.rint(float(s[1])*63)) if s[0]>.5 else -1
def relay(p,blocked=False,wrong=False):
    # Same four-float message width, six nodes and 3/5/7 tick cadences.
    # Sender ownership never enters receiving update; no global readout.
    messages=private_messages(p)
    s=np.zeros((6,4),np.float32)
    for t in range(1,106):
        nxt=s.copy()
        for r in range(6):
            if t%([3,5,7][r%3])!=0: continue
            if messages[r] is not None:
                y=messages[r];nxt[r]=wire((y+1)%64 if wrong else y)
            elif not blocked and s[(r-1)%6,0]>.5:
                nxt[r]=s[(r-1)%6]
        s=nxt
    return unwire(s[0])
# Native kernel instrument: same frozen learned transformations, clocks, routing, and
# delayed history. Only source state is clamped to the private answer packet.
code=root.joinpath('oracle_kernel.py').read_text().split('@njit(cache=True)\ndef backward')[0]
code=code.replace('import torch\n','').replace('from train import Network, REG\n','')
def once(a,b):
    global code
    assert code.count(a)==1,(a,code.count(a))
    code=code.replace(a,b)
once('def forward(', 'def probe(')
once('initial_memory,initial_mailbox):','initial_memory,initial_mailbox,owner,payload,blocked):')
once('inp[10:34]=public.reshape(24)/f(4);','inp[10:34]=public.reshape(24)/f(4) if not blocked else np.zeros(24,np.float32);')
once('z[22:26]=remote[t,r,choice]','z[22:26]=remote[t,r,choice]\n            if blocked:z[14:]=0')
once('        S[t+33]=sn','        if owner>=0:sn[owner]=payload\n        S[t+33]=sn')
root.joinpath('collective_kernel.py').write_text(code)
from collective_kernel import probe
st=init_special(m.init_runtime())
def inputs(pair):
    n,d=map(int,pair);clock=st['clock'];draw,ex=randoms(8202,clock,False)
    return (arr(encode(n,d)),arr(st['s']),arr(st['h']).reshape(48),arr(st['hist']),arr(st['age']),arr(st['avg']),clock,np.zeros((6,12),np.float32) if st['last'] is None else arr(st['last']).reshape(6,12),st['last'] is not None,arr(st['net']),W,b,V,c,R,rb,arr(m.gates),arr(g.core[0].weight).T.copy(),arr(g.core[0].bias),arr(g.core[2].weight).T.copy(),arr(g.core[2].bias),arr(g.x.weight).T.copy(),arr(g.x.bias),A,ab,True,packet(0),draw,ex,arr(st['cooldown']).copy(),-1.,False,np.zeros((32,4),np.float32),np.zeros(6,np.int64))
def equal(a,b):
    if isinstance(a,tuple):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return np.array_equal(a,b)
assert equal(k.forward(*inputs(pairs[0])),probe(*inputs(pairs[0]),-1,wire(0),False))
# Only the receiver's 4D state is observed; sample times fixed in advance.
times=[15,35,70,105]
def native(p,owner,y,blocked):
    out=probe(*inputs(p),int(owner),wire(y),blocked)
    return out[13][8][np.array(times)+32,0,:].astype(np.float64)
def features(a):
    # Separate decoder per tick, no global state or input/owner identity.
    return np.concatenate([a,np.ones((*a.shape[:-1],1))],axis=-1)
def fit(X,y):
    return np.stack([np.linalg.solve(X[:,j].T@X[:,j]+1e-4*np.eye(5),X[:,j].T@y) for j in range(len(times))])
def predict(X,w):
    return np.clip(np.rint(np.einsum('ntd,td->nt',X,w)),0,63).astype(int)
# Calibration randomizes payload independently of modulo input; use only remote owners.
cal=np.arange(240);cal=cal[owners[cal]!=0];test=np.arange(240,840)
labels=rng.integers(0,64,len(cal))
truth=np.array([int(p[0])%int(p[1]) for p in pairs[test]])
wrong=(truth+1)%64
remote=owners[test]!=0
summary={'ticks':q['runtime']['clock'],'rate':q['rate'],'baseline_bitwise_equal':True,
         'test_count':len(test),'remote_count':int(remote.sum()),'per_region_test_count':[int(sum(owners[test]==r)) for r in range(6)],
         'private_coverage':float(np.mean([sum(v is not None for v in private_messages(pairs[i]))==1 for i in test])),
         'private_exact':float(np.mean([private_messages(pairs[i])[owners[i]]==truth[j] for j,i in enumerate(test)])),
         'relay':{},'native':{}}
for name,blocked,bad in [('intact',False,False),('blocked',True,False),('wrong_payload',False,True)]:
    pred=np.array([relay(pairs[i],blocked,bad) for i in test])
    summary['relay'][name]={'exact':float(np.mean(pred==truth)),'remote_exact':float(np.mean(pred[remote]==truth[remote])),'wrong_payload_exact':float(np.mean(pred[remote]==wrong[remote])),'abstentions':int(sum(pred<0))}
assert summary['relay']['intact']['exact']==1.
assert summary['relay']['blocked']['remote_exact']==0.
assert summary['relay']['wrong_payload']['wrong_payload_exact']==1.
arrays={}
for blocked in (False,True):
    name='blocked' if blocked else 'intact'
    X=features(np.stack([native(pairs[i],owners[i],y,blocked) for i,y in zip(cal,labels)]))
    w=fit(X,labels)
    normal=np.stack([native(pairs[i],owners[i],truth[j],blocked) for j,i in enumerate(test) if remote[j]])
    altered=np.stack([native(pairs[i],owners[i],wrong[j],blocked) for j,i in enumerate(test) if remote[j]])
    a=predict(features(normal),w);bpred=predict(features(altered),w)
    y=truth[remote,None];z=wrong[remote,None]
    summary['native'][name]={'times':times,'remote_exact':np.mean(a==y,axis=0).tolist(),'altered_payload_exact':np.mean(bpred==z,axis=0).tolist(),'prediction_changes':np.mean(a!=bpred,axis=0).tolist(),'paired_state_delta_mean':np.mean(np.linalg.norm(normal-altered,axis=-1),axis=0).tolist(),'mae':np.mean(abs(a-y),axis=0).tolist()}
    arrays[name+'_normal']=normal;arrays[name+'_altered']=altered;arrays[name+'_pred']=a;arrays[name+'_altered_pred']=bpred
out=root/'collective_sufficiency';out.mkdir(exist_ok=True)
(out/'summary.json').write_text(json.dumps(summary,indent=2))
np.savez_compressed(out/'observations.npz',pairs=pairs,owners=owners,truth=truth,wrong=wrong,calibration_indices=cal,calibration_payloads=labels,**arrays)
print(json.dumps(summary,indent=2),flush=True)
