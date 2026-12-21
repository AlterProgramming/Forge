"""Frozen paired probes and matched continuation. Local Zero, one lineage."""
import pathlib,hashlib,json,math
from copy import deepcopy
import numpy as np
import torch
from torch.nn import functional as F
from numba import njit
import oracle_kernel as kernel
import candidate_kernels as native
from oracle_train import setup,restore,randoms,packet,START,pred,encode,target,REG
from train import detach
torch.set_num_threads(1)
torch.manual_seed(11)
P=pathlib.Path('.')
out=P/'gradient_results'
out.mkdir(exist_ok=True)
f=np.float32
@njit(cache=True)
def affine(x,w,b):
    y=b.copy()
    for i in range(len(x)):
        for j in range(len(y)): y[j]+=x[i]*w[i,j]
    return y
@njit(cache=True)
def contribution(z,W,b,V,c,R,rb,g):
    u=np.tanh(affine(z,W,b)); q=f(1)/(f(1)+np.exp(-affine(z,R,rb))); k=V.shape[0]
    d=c.copy(); out=np.zeros(4,np.float32)
    for m in range(k):
        for j in range(32):
            for a in range(4): d[m,a]+=u[m*32+j]*V[m,j,a]
        for a in range(4):out[a]+=d[m,a]*(f(1) if m==0 else q[m-1])
    return out*g,u,q,d
@njit(cache=True)
def forward_mix(x,s0,h0,hist,age0,avg0,clock,last0,haslast,net0,W,b,V,c,R,rb,gates,g0,g0b,g2,g2b,gx,gxb,A,ab,enabled,packet,draw,explore,cooldown,rate,mem_enabled,initial_memory,initial_mailbox,beta):
    k=V.shape[1]; S=np.zeros((138,6,4),np.float32);S[:33]=hist.reshape(33,6,4)
    h=h0.copy();age=age0.reshape(6,2).copy();avg=avg0.reshape(6).copy();last=last0.copy();net=net0.copy();s=s0.reshape(6,4).copy();integ=np.zeros(6,np.float32)
    Z=np.zeros((105,6,26),np.float32);U=np.zeros((105,6,k*32),np.float32);Q=np.zeros((105,6,k-1),np.float32);Y=np.zeros((105,6,k,4),np.float32);H=np.zeros((105,6,2),np.int64)
    P=np.zeros((105,6,6),np.float32); C=np.zeros((105,6),np.int64); F=np.zeros((105,6,7),np.float32); counts=np.zeros((6,6),np.int64); xx=x.copy()
    special=np.zeros((105,2,4),np.float32); memory=initial_memory.copy(); mailbox=initial_mailbox.copy()
    # opportunities, skipped, requests, grants, failed, policy requests, exploratory requests, oracle reads, memory reads, memory writes, first grant tick (1-based), nonempty memory reads
    stats=np.zeros(12,np.int64)
    # Private state is distinct from public history. Mask every communication path.
    visible=np.ones((138,6),np.bool_); active=np.ones((105,6),np.bool_); isolated=np.zeros((105,6),np.bool_); remote=np.zeros((105,6,6,4),np.float32); grants=np.zeros((105,6),np.bool_); denies=np.zeros((105,6),np.bool_); blackout=np.zeros(6,np.int64); mem_reads=np.zeros(6,np.int64); request_count=np.zeros(6,np.int64); fail_count=np.zeros(6,np.int64); grant_count=np.zeros(6,np.int64); policy_A=np.zeros_like(A); policy_b=np.zeros_like(ab); policy_n=np.zeros(6,np.int64)
    for j in range(33):
        for r in range(6):visible[j,r]=np.any(S[j,r]!=0)
    for t in range(105):
        sn=np.empty_like(s);a=np.zeros(6,np.float32);norm=np.zeros(6,np.float32);sender=np.zeros((6,2),np.float32)
        tick=clock+t+1
        eligible=tick%13==0
        memory_eligible=mem_enabled and tick%17==0 and np.any(memory!=0)

        # First decide all requests using only pre-tick ordinary state. No label enters scores.
        for r in range(6):
            feat=F[t,r];feat[:4]=s[r]/f(4)
            for j in range(3):
                period=3+2*j;feat[4+j]=f(2)*f((clock+t)%period)/f(period-1)-f(1)
            score=affine(feat,A[r],ab[r]);
            if tick<cooldown[r]:
                if eligible:stats[1]+=1
                active[t,r]=False;C[t,r]=0;counts[r,0]+=1;P[t,r,0]=1;blackout[r]+=1
                continue
            if eligible and rate>=0:stats[0]+=1
            if not eligible or rate<0:score[4]=f(-1e9)
            if not memory_eligible or mailbox[r]>0:score[5]=f(-1e9)
            prob=np.exp(score-np.max(score));prob/=np.sum(prob);P[t,r]=prob
            greedy=np.argmax(score);choice=greedy if enabled else 0
            sampled=False
            if enabled and explore[t,r]<1 and ((eligible and rate>=0) or (memory_eligible and mailbox[r]==0)):
                # Sample special-access decisions from the router. Log probability gradient for the ordinary task loss.
                cum=f(0);choice=5
                for j in range(6):
                    cum+=prob[j]
                    if explore[t,r]<cum:choice=j;break
                if score[choice]<f(-1e8):choice=greedy
                sampled=True;policy_n[r]+=1
                for j in range(6):
                    v=f(choice==j)-prob[j];policy_b[r,j]+=v
                    for aidx in range(7):policy_A[r,aidx,j]+=feat[aidx]*v
            C[t,r]=choice;counts[r,choice]+=1
            if choice==4:
                if choice==greedy:stats[5]+=1
                else:stats[6]+=1
        # Independent Bernoulli trials. A failed request costs the requesting region exactly 13 ticks, inclusive.
        for r in range(6):
            if C[t,r]==4:
                stats[2]+=1;request_count[r]+=1
                if draw[t,r]<rate:
                    grants[t,r]=True;stats[3]+=1;grant_count[r]+=1
                    if stats[10]==0:stats[10]=t+1
                else:
                    stats[4]+=1;fail_count[r]+=1;denies[t,r]=True;active[t,r]=False;cooldown[r]=tick+13;blackout[r]+=1
            elif C[t,r]==5:
                # One read per region per reset interval. Read is private; all communication is blocked for 17 ticks.
                mailbox[r]=1;cooldown[r]=tick+17;isolated[t,r]=True;mem_reads[r]+=1;stats[8]+=1;stats[11]+=1;blackout[r]+=1
                best=-1;score=f(-1e20)
                for j in range(memory.shape[0]):
                    if np.any(memory[j]!=0):
                        v=np.sum(s[r]*memory[j])/(np.sqrt(np.sum(s[r]*s[r])*np.sum(memory[j]*memory[j]))+f(1e-6))
                        if v>score:best=j;score=v
                if best>=0:remote[t,r,5]=memory[best]
        # Mask current public state for the generator, direct routes and all delayed incoming messages.
        public=s.copy()
        for r in range(6):
            if not active[t,r] or isolated[t,r]:public[r]=0
        event=(clock+t)%11==0
        if event:
            inp=np.zeros(37,np.float32);inp[:10]=x;inp[10:34]=public.reshape(24)/f(4);inp[34]=1
            hh=np.tanh(affine(np.tanh(affine(inp,g0,g0b)),g2,g2b));h=f(.5)*h+f(.5)*hh
        if t==0 or event:xx=np.minimum(f(1),np.maximum(f(-1),x+f(.5)*np.tanh(affine(h,gx,gxb))))
        for r in range(6):
            l=(r+5)%6;rr=(r+1)%6;dl=int(np.rint(age[r,0]));dr=int(np.rint(age[r,1]));li=t+32-dl;ri=t+32-dr
            if not active[t,r]:
                sn[r]=s[r];last[r]=0;net[r]=0
                continue
            H[t,r,0]=li;H[t,r,1]=ri;z=Z[t,r];z[:10]=x if isolated[t,r] else xx;z[10:14]=s[r];z[14:18]=S[li,l] if active[t,l] and not isolated[t,l] and not isolated[t,r] else np.zeros(4,np.float32);z[18:22]=S[ri,rr] if active[t,rr] and not isolated[t,rr] and not isolated[t,r] else np.zeros(4,np.float32)
            choice=C[t,r]
            if not isolated[t,r]:
                for j in range(1,4):remote[t,r,j]=public[(r+j+1)%6]
                if grants[t,r]:remote[t,r,4]=packet;stats[7]+=1
            z[22:26]=remote[t,r,choice]
            gate=gates[(clock+t)%105,r,0,0];live,u,q,d=contribution(z,W[r],b[r,0],V[r],c[r,:,0,:],R[r],rb[r,0],gate);U[t,r]=u;Q[t,r]=q;Y[t,r]=d
            sn[r]=f(.99)*s[r]+live
            if beta>0:
                for lag in (2,4,8,16,32,64):
                    if t>=lag and visible[t+33-lag,r]:
                        sn[r]+=beta*(S[t+33-lag,r]-s[r])
            effect=np.zeros(4,np.float32)
            if haslast:
                zz=z.copy();zz[14:]=last[r];old,_,_,_=contribution(zz,W[r],b[r,0],V[r],c[r,:,0,:],R[r],rb[r,0],gate);effect=live-old
            net[r]=f(.99)*net[r]+effect;integ[r]+=np.sqrt(np.sum(net[r]*net[r]));last[r]=z[14:]
            dif=sn[r]-s[r];a[r]=np.sqrt(np.sum(dif*dif));norm[r]=a[r]/(avg[r]+f(1e-6))
            dl2=dl-1 if dl==32 else dl+1;dr2=dr-1 if dr==32 else dr+1
            if active[t,l] and not isolated[t,l]:
                dif=S[li,l]-S[t+32-dl2,l];sender[r,0]=np.sqrt(np.sum(dif*dif))
            if active[t,rr] and not isolated[t,rr]:
                dif=S[ri,rr]-S[t+32-dr2,rr];sender[r,1]=np.sqrt(np.sum(dif*dif))
        avg=f(.99)*avg+f(.01)*a
        for r in range(6):
            if not active[t,r] or isolated[t,r]:continue
            sender[r,0]/=avg[(r+5)%6]+f(1e-6);sender[r,1]/=avg[(r+1)%6]+f(1e-6)
            for j in range(2):age[r,j]=min(f(32),max(f(0),age[r,j]+(sender[r,j]-norm[r])/(sender[r,j]+norm[r]+f(1e-6))))
        S[t+33]=sn
        for r in range(6):
            if not active[t,r] or isolated[t,r]:S[t+33,r]=0;visible[t+33,r]=False
        s=sn;haslast=True
    for r in range(6):
        if policy_n[r]>0:
            policy_A[r]/=f(policy_n[r]);policy_b[r]/=f(policy_n[r])
    final_public=S[137].reshape(1,24).copy()
    return s.reshape(1,24),h.reshape(1,48),S[105:].reshape(1,33,24),age.reshape(1,6,2),avg.reshape(1,6),last,net,integ/f(105),counts,stats,cooldown,memory,mailbox,(Z,U,Q,Y,H,P,C,F,S,remote,active,isolated,visible,denies),final_public,blackout,mem_reads,request_count,fail_count,grant_count,policy_A,policy_b
@njit(cache=True)
def backward_mix(ds,clock,W,V,R,gates,A,Z,U,Q,Y,H,P,C,F,S,remote,active,isolated,visible,denies,beta):
    k=V.shape[1];dw=np.zeros_like(W);db=np.zeros((6,1,k*32),np.float32);dv=np.zeros_like(V);dc=np.zeros((6,k,1,4),np.float32);dR=np.zeros_like(R);drb=np.zeros((6,1,k-1),np.float32);adj=np.zeros((138,6,4),np.float32);adj[137]=ds.reshape(6,4)
    for r in range(6):
        if not visible[137,r]:adj[137,r]=0
    dA=np.zeros_like(A);dab=np.zeros((6,6),np.float32)
    for t in range(104,-1,-1):
        for r in range(6):
            grad=adj[t+33,r];gate=gates[(clock+t)%105,r,0,0];z=Z[t,r];u=U[t,r];q=Q[t,r];d=Y[t,r];dz=np.zeros(26,np.float32)
            if not active[t,r]:
                if t>0:adj[t+32,r]+=grad
                # No fictitious gradient through a denied answer or through silence.
                continue
            if t>0:adj[t+32,r]+=f(.99)*grad
            if beta>0:
                for lag in (2,4,8,16,32,64):
                    if t>=lag and visible[t+33-lag,r]:
                        adj[t+33-lag,r]+=beta*grad
                        adj[t+32,r]-=beta*grad
            for m in range(k):
                g=f(1) if m==0 else q[m-1];dq=f(0)
                for a in range(4):
                    v=grad[a]*gate;dq+=v*d[m,a];dc[r,m,0,a]+=v*g
                if m>0:
                    v=dq*g*(f(1)-g);drb[r,0,m-1]+=v
                    for i in range(26):dR[r,i,m-1]+=v*z[i];dz[i]+=v*R[r,i,m-1]
                for j in range(32):
                    du=f(0);index=m*32+j
                    for a in range(4):
                        v=grad[a]*gate*g;dv[r,m,j,a]+=v*u[index];du+=v*V[r,m,j,a]
                    du*=f(1)-u[index]*u[index];db[r,0,index]+=du
                    for i in range(26):dw[r,i,index]+=du*z[i];dz[i]+=du*W[r,i,index]
            if t>0:adj[t+32,r]+=dz[10:14]
            li=H[t,r,0];ri=H[t,r,1]
            if li>=33 and visible[li,(r+5)%6] and active[t,(r+5)%6] and not isolated[t,(r+5)%6] and not isolated[t,r]:adj[li,(r+5)%6]+=dz[14:18]
            if ri>=33 and visible[ri,(r+1)%6] and active[t,(r+1)%6] and not isolated[t,(r+1)%6] and not isolated[t,r]:adj[ri,(r+1)%6]+=dz[18:22]
            choice=C[t,r];prob=P[t,r];val=np.zeros(6,np.float32)
            for j in range(1,6):val[j]=np.sum(dz[22:26]*remote[t,r,j])
            dscore=prob*(val-np.sum(prob*val))
            for j in range(6):
                dab[r,j]+=dscore[j]
                for a in range(7):dA[r,a,j]+=F[t,r,a]*dscore[j]
            if t>0:
                if 0<choice<4 and active[t,(r+choice+1)%6] and not isolated[t,(r+choice+1)%6] and not isolated[t,r]:adj[t+32,(r+choice+1)%6]+=dz[22:26]
                for a in range(4):adj[t+32,r,a]+=np.sum(A[r,a]*dscore)/f(4)
    return dw,db,dv,dc,dR,drb,dA,dab

@njit(cache=True)
def tick_vectors(ds,clock,W,V,R,gates,A,Z,U,Q,Y,H,P,C,F,S,remote,active,isolated,visible,denies,beta):
    k=V.shape[1];dw=np.zeros_like(W);db=np.zeros((6,1,k*32),np.float32);dv=np.zeros_like(V);dc=np.zeros((6,k,1,4),np.float32);dR=np.zeros_like(R);drb=np.zeros((6,1,k-1),np.float32);adj=np.zeros((138,6,4),np.float32);adj[137]=ds.reshape(6,4)
    for r in range(6):
        if not visible[137,r]:adj[137,r]=0
    dA=np.zeros_like(A);dab=np.zeros((6,6),np.float32)
    per_dw=np.zeros((105,)+dw.shape,np.float32)
    per_db=np.zeros((105,)+db.shape,np.float32)
    per_dv=np.zeros((105,)+dv.shape,np.float32)
    per_dc=np.zeros((105,)+dc.shape,np.float32)
    per_dR=np.zeros((105,)+dR.shape,np.float32)
    per_drb=np.zeros((105,)+drb.shape,np.float32)
    per_dA=np.zeros((105,)+dA.shape,np.float32)
    per_dab=np.zeros((105,)+dab.shape,np.float32)
    for t in range(104,-1,-1):
        for r in range(6):
            grad=adj[t+33,r];gate=gates[(clock+t)%105,r,0,0];z=Z[t,r];u=U[t,r];q=Q[t,r];d=Y[t,r];dz=np.zeros(26,np.float32)
            if not active[t,r]:
                if t>0:adj[t+32,r]+=grad
                # No fictitious gradient through a denied answer or through silence.
                continue
            if t>0:adj[t+32,r]+=f(.99)*grad
            if beta>0:
                for lag in (2,4,8,16,32,64):
                    if t>=lag and visible[t+33-lag,r]:
                        adj[t+33-lag,r]+=beta*grad
                        adj[t+32,r]-=beta*grad
            for m in range(k):
                g=f(1) if m==0 else q[m-1];dq=f(0)
                for a in range(4):
                    v=grad[a]*gate;dq+=v*d[m,a];per_dc[t,r,m,0,a]+=v*g
                if m>0:
                    v=dq*g*(f(1)-g);per_drb[t,r,0,m-1]+=v
                    for i in range(26):per_dR[t,r,i,m-1]+=v*z[i];dz[i]+=v*R[r,i,m-1]
                for j in range(32):
                    du=f(0);index=m*32+j
                    for a in range(4):
                        v=grad[a]*gate*g;per_dv[t,r,m,j,a]+=v*u[index];du+=v*V[r,m,j,a]
                    du*=f(1)-u[index]*u[index];per_db[t,r,0,index]+=du
                    for i in range(26):per_dw[t,r,i,index]+=du*z[i];dz[i]+=du*W[r,i,index]
            if t>0:adj[t+32,r]+=dz[10:14]
            li=H[t,r,0];ri=H[t,r,1]
            if li>=33 and visible[li,(r+5)%6] and active[t,(r+5)%6] and not isolated[t,(r+5)%6] and not isolated[t,r]:adj[li,(r+5)%6]+=dz[14:18]
            if ri>=33 and visible[ri,(r+1)%6] and active[t,(r+1)%6] and not isolated[t,(r+1)%6] and not isolated[t,r]:adj[ri,(r+1)%6]+=dz[18:22]
            choice=C[t,r];prob=P[t,r];val=np.zeros(6,np.float32)
            for j in range(1,6):val[j]=np.sum(dz[22:26]*remote[t,r,j])
            dscore=prob*(val-np.sum(prob*val))
            for j in range(6):
                per_dab[t,r,j]+=dscore[j]
                for a in range(7):per_dA[t,r,a,j]+=F[t,r,a]*dscore[j]
            if t>0:
                if 0<choice<4 and active[t,(r+choice+1)%6] and not isolated[t,(r+choice+1)%6] and not isolated[t,r]:adj[t+32,(r+choice+1)%6]+=dz[22:26]
                for a in range(4):adj[t+32,r,a]+=np.sum(A[r,a]*dscore)/f(4)
    return per_dw,per_db,per_dv,per_dc,per_dR,per_drb,per_dA,per_dab,adj[33:]

import os,time
arm=os.environ['ARM']
beta=f(.005 if arm in ('C','D') else 0)
uniform=arm in ('B','D')
def forward(*args):return forward_mix(*args,beta)
def ordinary(*args):return backward_mix(*args,beta)
kernel.forward=forward
kernel.backward=ordinary
print('CONFIG',arm,beta,uniform,flush=True)
# Validate the carry derivative independently, with all lag boundaries.
rng=np.random.default_rng(60)
for btest in (0.,.005):
    v=torch.tensor(rng.normal(size=(105,4)),requires_grad=True)
    states=[]
    for t in range(105):
        x=v[t] if not t else v[t]+.99*states[-1]
        for d in (2,4,8,16,32,64):
            if t>=d:x=x+btest*(states[t-d]-states[t-1])
        states.append(x)
    states[-1].sum().backward()
    g=np.zeros((105,4));g[-1]=1
    for t in range(104,0,-1):
        g[t-1]+=.99*g[t]
        for d in (2,4,8,16,32,64):
            if t>=d:g[t-d]+=btest*g[t];g[t-1]-=btest*g[t]
    assert np.allclose(g,v.grad.numpy(),rtol=1e-10,atol=1e-12)
print('CARRY_TEST_PASS')
def read(path):return torch.load(path,weights_only=True,map_location='cpu')
src=read('inherited_core.pt')
q0=read('run/checkpoint.pt')
with np.load('dataset.npz') as data:
    sets={k:data[k].copy() for k in ('train','seen_pairs','unseen_divisors','larger_n','larger_m')}
def checkpoint(folder,n):
    cp=P/folder/'checkpoint.pt'
    q=read(cp)
    assert q['step']*105==q['runtime']['clock']==n and q['rate']==0 and q['model']['V'].shape[1]==7
    assert hashlib.sha256(cp.read_bytes()).hexdigest()==json.loads((cp.parent/'night_summary.json').read_text())['checkpoint_sha256']
    return q
def build(q):
    m,mom,opt=setup(src,q0)
    restore(m,mom,7)
    m.load_state_dict(q['model'])
    opt.load_state_dict(deepcopy(q['optimizer']))
    return m,deepcopy(q['mom']),opt
latest=checkpoint('handoff',1196175015)
def stream(offset):
    j=latest['step']+offset-START
    return int(np.random.default_rng(np.random.SeedSequence([7021,j//4096])).permutation(4096)[j%4096])
# Same probes as earlier study. Training IDs may recur after 1024 steps.
used={stream(i) for i in range(1024)}
ids={g:[int(i) for i in np.random.default_rng(7251).permutation(len(d)) if g!='train' or int(i) not in used][:24] for g,d in sets.items()}
assert all(len(x)==24 for x in ids.values())
checks=[]
def extract(args):
    result=tick_vectors(*args,beta)
    native_g=tuple(ordinary(*args))
    pieces=result[:-1]
    assert len(pieces)==len(native_g)==8
    # Match native accumulation order; verify the full recurrent gradient.
    err=den=0.
    for a,b in zip(pieces,native_g):
        diff=a[::-1].sum(axis=0,dtype=np.float64)-b
        err+=float(np.sum(diff**2));den+=float(np.sum(b.astype(float)**2))
    rel=math.sqrt(err/max(den,1e-70))
    assert rel<1e-4,(rel,err,den)
    checks.append(rel)
    return pieces,native_g,result[-1]
def probe_backward(*args):
    global last
    pieces,grads,adj=extract(args)
    G=np.concatenate([x.reshape(105,-1) for x in pieces],axis=1)
    norms=np.sqrt(np.einsum('ij,ij->i',G,G,dtype='float64'))
    G/=np.where(norms>0,norms,1)[:,None]
    C=(G@G.T).astype(float)
    regional=sum(np.einsum('ijk,ijk->ij',x.reshape(105,6,-1),x.reshape(105,6,-1),dtype='float64') for x in pieces)
    shares=regional/np.maximum(regional.sum(axis=1,keepdims=True),1e-100)
    last=(C,norms,np.linalg.norm(adj.astype(float).reshape(105,-1),axis=1),G.shape[1],shares)
    return grads
def equal_backward(*args):
    pieces,grads,_=extract(args)
    norms=np.sqrt(sum(np.einsum('ij,ij->i',x.reshape(105,-1),x.reshape(105,-1),dtype='float64') for x in pieces))
    w=np.divide(1.,norms,out=np.zeros_like(norms),where=norms>0)
    raw=[(w.astype(np.float32)@x.reshape(105,-1)).reshape(b.shape) for x,b in zip(pieces,grads)]
    length=lambda arr:math.sqrt(sum(float(np.sum(x.astype(float)**2)) for x in arr))
    size=length(raw)
    if not size:return grads
    assert np.allclose(norms[norms>0]*w[norms>0],1.)
    # Keep the aggregate recurrent L2 budget identical on this tape.
    scale=length(grads)/size
    return tuple(np.ascontiguousarray(x*scale,dtype=np.float32) for x in raw)
def run_item(m,st,pair):
    n,d=map(int,pair);draw,ex=randoms(19419,st['clock'],True)
    z,st,drive=m.step(encode(n,d),st,packet(0),draw,ex,0.)
    assert int(st['stats'][3])==0
    loss=F.binary_cross_entropy_with_logits(z,target(n,d))
    m.zero_grad(set_to_none=True);loss.backward()
    return detach(st),drive,float(loss.item()),int(pred(z)==n%d)
def summarize(label,rows):
    C=np.stack([r[0] for r in rows]);N=np.stack([r[1] for r in rows]);S=np.stack([r[2] for r in rows])
    ok=N>0
    valid=ok[:,:,None]&ok[:,None,:]
    mask=valid&np.triu(np.ones((105,105),bool),1)
    v=C[mask]
    med=lambda x:float(np.median(x))
    M=np.nanmean(np.where(valid,C,np.nan),axis=0)
    lag=np.abs(np.subtract.outer(np.arange(105),np.arange(105)))
    a=C[mask&(lag>=53)]
    raw=np.linalg.norm(N,axis=1)
    U=N/np.maximum(raw[:,None],1e-100)
    sumsq=lambda x:np.maximum(0,np.einsum('bi,bij,bj->b',x,C,x))
    total=np.sqrt(sumsq(U));equal=np.sqrt(sumsq(ok.astype(float)))
    alignment=np.einsum('bi,bij,bj->b',U,C,ok.astype(float))/np.maximum(total*equal,1e-100)
    def frac(x):return float(np.mean(np.abs(x)<.1))
    def rank(x):return (np.trace(x,axis1=1,axis2=2)**2)/np.maximum(1e-100,(x*x).sum((1,2)))
    g=dict(n=len(rows),correct=sum(r[4] for r in rows),bce=float(np.mean([r[3] for r in rows])),pairs=len(v),valid_ticks=int(ok.sum()),width=rows[0][5],near=frac(v),near05=float(np.mean(abs(v)<.05)),near20=float(np.mean(abs(v)<.2)),opposed=float(np.mean(v<-.1)),aligned=float(np.mean(v>=.1)),neg=float(np.mean(v<0)),median=med(v),abs_cos=med(abs(v)),neighbor=med(C[mask&(lag==1)]),far=med(a),far_abs=med(abs(a)),far_near=frac(a),far_neg=float(np.mean(a<-.1)),lag33=med(C[mask&(lag==33)]),lag66=med(C[mask&(lag==66)]),rank=med(rank(C)),raw_rank=med(rank(C*U[:,:,None]*U[:,None,:])),net_over_sum=med(total/U.sum(1)),equal_net_over_sum=med(equal/ok.sum(1)),update_cos=med(alignment),state_ratio=med(S[S[:,-1]>0,0]/S[S[:,-1]>0,-1]),param_ratio=med(N[ok[:,-1],0]/N[ok[:,-1],-1]))
    R=np.stack([r[6] for r in rows])
    g['region_participation']=med(1/np.maximum((R[ok]**2).sum(1),1e-50))
    g['regional_shares']=R[ok].mean(0).tolist()
    g['active_tick_equivalent']=med(U.sum(1)**2)
    np.savetxt(out/(label+'.csv'),M,delimiter=',',fmt='%.7g')
    print('GEOMETRY',label,json.dumps({k:round(z,6) if isinstance(z,float) else z for k,z in g.items()}),flush=True)
    return g
reports={}
def probe(m,label):
    kernel.backward=probe_backward
    rows=[];meta=[]
    for group in sets:
        st=deepcopy(latest['runtime'])
        for item in ids[group]:
            st,_,loss,hit=run_item(m,st,sets[group][item])
            C,N,S,D,R=last
            rows.append((C,N,S,loss,hit,D,R));meta.append([group,item,loss,hit])
    np.savez_compressed(out/(label+'.npz'),shares=np.stack([r[6] for r in rows]),cos=np.stack([r[0] for r in rows]).astype('float32'),norms=np.stack([r[1] for r in rows]),state=np.stack([r[2] for r in rows]))
    (out/(label+'.json')).write_text(json.dumps(meta))
    for suffix,subset in [('train',rows[:24]),('held',rows[24:]),('wrong',[r for r in rows[24:] if not r[4]])]:
        if subset:reports[label+'_'+suffix]=summarize(label+'_'+suffix,subset)
    kernel.backward=ordinary
if True:
    q=latest
    m,mom,opt=build(q);st=deepcopy(q['runtime']);cnt=q['cnt'].clone();baseline=q['baseline']
    probe(m,arm+'0')
    print('PROBE_VERIFIED',max(checks),flush=True)
    history=[];begin=time.monotonic()
    for offset in range(9524):
        kernel.backward=equal_backward if uniform else ordinary
        st,drive,loss,hit=run_item(m,st,sets['train'][stream(offset)])
        adv=max(-1.,min(1.,loss-baseline));baseline=.995*baseline+.005*loss
        m.A.grad.add_(st['policy_A'],alpha=adv);m.ab.grad.add_(st['policy_b'],alpha=adv)
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        with torch.no_grad():
            proposal=st['phase']+src['alpha']*src['scale']*drive;due=proposal>=1;st['phase']=proposal-due.float();cnt+=due.long()
            for name in REG:
                par=getattr(m,name);ma,sq=mom[name]
                for j in due.nonzero().flatten().tolist():
                    g=par.grad[j];ma[j].mul_(.9).add_(g,alpha=.1);sq[j].mul_(.999).addcmul_(g,g,value=.001);t=int(cnt[j]);den=sq[j].sqrt()/math.sqrt(1-.999**t)+1e-8;par[j].addcdiv_(ma[j],den,value=-.0003/(1-.9**t))
            opt.step()
        history.append([loss,hit,float(st["s"].square().mean().sqrt()),int(due.sum())])
        assert torch.isfinite(st["s"]).all()
        if offset+1 in (1024,4762,9524):
            print('ONLINE',arm,offset+1,np.mean(history,axis=0).tolist(),flush=True)
            probe(m,arm+str(offset+1))
    assert st['clock']==1196175015+9524*105
    print('FINAL',arm,st['clock'],np.max(np.array(history)[:,2]),(9524*105)/(time.monotonic()-begin),flush=True)
    torch.save(dict(model=m.state_dict(),runtime=st,mom=mom,optimizer=opt.state_dict(),cnt=cnt,step=q['step']+9524,baseline=baseline,arm=arm),out/(arm+'.pt'))
    (out/(arm+'_online.json')).write_text(json.dumps(history))
print('VERIFIED',len(checks),max(checks),flush=True)
(out/'reports.json').write_text(json.dumps(reports,indent=2,allow_nan=False))
