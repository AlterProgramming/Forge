"""Rare growth from emitted state-transition records; matched shuffled proposal.
No label, target, validation score, or gradient used in constructing an extension.
"""
import torch
import numpy as np
from train import REG
PERIOD=8*3*4096
PREP=3*4096
SAMPLES=32
STRIDE=PREP//SAMPLES

def collect(st,x):
    hist=st['hist'].reshape(33,6,4)
    before=hist[-2].clone(); after=hist[-1].clone()
    z=torch.cat([x.reshape(1,10).expand(6,10),before,st['last'].reshape(6,12)],dim=1)
    active=(st['cooldown']<=st['clock']) & (after.abs().sum(1)>0)
    return torch.cat([z, (after-.99*before)*active[:,None],active[:,None].float()],1).detach()

def blocks(records,kind,step):
    # 32 emitted transition records per region. Similarity detector and its paired contribution.
    a=torch.stack(records,1);assert a.shape==(6,32,31)
    z=a[:,:,:26];d=a[:,:,26:30];mask=a[:,:,30:31]
    # Same detectors and identical multiset of contribution vectors for both controls.
    # A shuffle breaks only the detector/contribution pairing within each region.
    n=z.norm(dim=2,keepdim=True).clamp_min(1.);w=(z/n).transpose(1,2).contiguous()*.25
    b=-(z/n*z).sum(2,keepdim=False)[:,None,:]*.125
    v=d*mask;v=v/(v.norm(dim=2,keepdim=True).clamp_min(.05))* .003
    if kind=='shuffled':
        rng=np.random.default_rng(np.random.SeedSequence([8023,step]));v=torch.stack([v[r,torch.from_numpy(rng.permutation(32))] for r in range(6)])
    return dict(W=w,b=b,V=v[:,None,:,:],c=torch.zeros(6,1,1,4),R=torch.zeros(6,26,1),rb=torch.zeros(6,1,1))

def append(m,mom,block):
    old=m.k
    for name in REG:
        p=getattr(m,name);q=block[name].to(p);dim=2 if name in ('W','b','R','rb') else 1
        setattr(m,name,torch.nn.Parameter(torch.cat([p.detach(),q],dim)))
        mom[name]=[torch.cat([v,torch.zeros_like(q)],dim) for v in mom[name]]
    m.k+=1;assert m.V.shape[1]==old+1

def restore(m,mom,k):
    while m.k<k:
        block={}
        for name in REG:
            p=getattr(m,name);dim=2 if name in ('W','b','R','rb') else 1;shape=list(p.shape);shape[dim]=32 if name in ('W','b') else 1;block[name]=torch.zeros(shape,dtype=p.dtype)
        append(m,mom,block)
