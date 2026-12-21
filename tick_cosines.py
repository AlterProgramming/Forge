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
def tick_vectors(ds,clock,W,V,R,gates,A,Z,U,Q,Y,H,P,C,F,S,remote,active,isolated,visible,denies):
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

kernel.forward=native.forward_native
kernel.backward=native.backward_native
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
# Training probes are disjoint from the next 1024 positions by item ID.
used={stream(i) for i in range(1024)}
ids={g:[int(i) for i in np.random.default_rng(7251).permutation(len(d)) if g!='train' or int(i) not in used][:24] for g,d in sets.items()}
assert all(len(x)==24 for x in ids.values())
checks=[]
def extract(args):
    result=tick_vectors(*args)
    native_g=tuple(native.backward_native(*args))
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
    last=(C,norms,np.linalg.norm(adj.astype(float).reshape(105,-1),axis=1),G.shape[1])
    return grads
def equal_backward(*args):
    pieces,grads,_=extract(args)
    norms=np.sqrt(sum(np.einsum('ij,ij->i',x.reshape(105,-1),x.reshape(105,-1),dtype='float64') for x in pieces))
    w=np.divide(1.,norms,out=np.zeros_like(norms),where=norms>0)
    raw=[(w.astype(np.float32)@x.reshape(105,-1)).reshape(b.shape) for x,b in zip(pieces,grads)]
    length=lambda arr:math.sqrt(sum(float(np.sum(x.astype(float)**2)) for x in arr))
    size=length(raw)
    if not size:return grads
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
            C,N,S,D=last
            rows.append((C,N,S,loss,hit,D));meta.append([group,item,loss,hit])
    np.savez_compressed(out/(label+'.npz'),cos=np.stack([r[0] for r in rows]).astype('float32'),norms=np.stack([r[1] for r in rows]),state=np.stack([r[2] for r in rows]))
    (out/(label+'.json')).write_text(json.dumps(meta))
    for suffix,subset in [('train',rows[:24]),('held',rows[24:]),('wrong',[r for r in rows[24:] if not r[4]])]:
        if subset:reports[label+'_'+suffix]=summarize(label+'_'+suffix,subset)
    kernel.backward=native.backward_native
for folder,n in [('early',1000000050),('mid',1148175000),('handoff',1196175015)]:
    q=checkpoint(folder,n)
    m,_,_=build(q)
    probe(m,str(n))
    print('CHECK',n,max(checks),flush=True)

for arm in ('ordinary','uniform'):
    q=latest
    m,mom,opt=build(q);st=deepcopy(q['runtime']);cnt=q['cnt'].clone();baseline=q['baseline']
    history=[]
    for offset in range(1024):
        kernel.backward=equal_backward if arm=='uniform' else native.backward_native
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
        history.append([loss,hit])
        if offset+1 in (256,1024):
            print('ONLINE',arm,offset+1,np.mean(history,axis=0).tolist(),flush=True)
            probe(m,arm+str(offset+1))
    torch.save(dict(model=m.state_dict(),runtime=st,mom=mom,optimizer=opt.state_dict(),cnt=cnt,step=q['step']+1024,baseline=baseline,arm=arm),out/(arm+'.pt'))
    (out/(arm+'_online.json')).write_text(json.dumps(history))
print('VERIFIED',len(checks),max(checks),flush=True)
(out/'reports.json').write_text(json.dumps(reports,indent=2,allow_nan=False))
