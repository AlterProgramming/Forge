"""Compiled float32 CPU recurrence; same tick schedule, no cross-byte gradients."""
import numpy as np
from numba import njit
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
def forward(x,s0,h0,hist,age0,avg0,clock,last0,haslast,net0,W,b,V,c,R,rb,gates,g0,g0b,g2,g2b,gx,gxb,A,ab,enabled,packet,draw,explore,cooldown,rate,mem_enabled,initial_memory,initial_mailbox,anchor,mode,switch_to=None,switch_at=11,regional=None):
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
    inherited=anchor.copy()
    regional_x=np.zeros((6,10),np.float32)
    frame=0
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
        # Optional diagnostic pulse ends after switch_at ticks. The generator and history carry.
        switched=t==switch_at and switch_to is not None
        if t==switch_at and switch_to is not None:
            x=switch_to
            frame=1
        # Mask current public state for the generator, direct routes and all delayed incoming messages.
        public=s.copy()
        for r in range(6):
            if not active[t,r] or isolated[t,r]:public[r]=0
        event=(clock+t)%11==0
        if event:
            inp=np.zeros(37,np.float32);inp[:10]=x;inp[10:34]=public.reshape(24)/f(4);inp[34]=1
            hh=np.tanh(affine(np.tanh(affine(inp,g0,g0b)),g2,g2b));h=f(.5)*h+f(.5)*hh
        if t==0 or event or switched:
            adjust=f(.5)*np.tanh(affine(h,gx,gxb))
            xx=np.minimum(f(1),np.maximum(f(-1),x+adjust))
            if regional is not None:
                # Each row has magnitude <= 0.5, so no regional input is clipped.
                for region in range(6):
                    regional_x[region]=regional[frame,region]+adjust
        for r in range(6):
            l=(r+5)%6;rr=(r+1)%6;dl=int(np.rint(age[r,0]));dr=int(np.rint(age[r,1]));li=t+32-dl;ri=t+32-dr
            if not active[t,r]:
                sn[r]=s[r];last[r]=0;net[r]=0
                continue
            H[t,r,0]=li;H[t,r,1]=ri;z=Z[t,r];z[:10]=x if isolated[t,r] else xx;z[10:14]=s[r];z[14:18]=S[li,l] if active[t,l] and not isolated[t,l] and not isolated[t,r] else np.zeros(4,np.float32);z[18:22]=S[ri,rr] if active[t,rr] and not isolated[t,rr] and not isolated[t,r] else np.zeros(4,np.float32)
            if regional is not None and not isolated[t,r]:
                z[:10]=regional_x[r]
            choice=C[t,r]
            if not isolated[t,r]:
                for j in range(1,4):remote[t,r,j]=public[(r+j+1)%6]
                if grants[t,r]:remote[t,r,4]=packet;stats[7]+=1
            z[22:26]=remote[t,r,choice]
            gate=gates[(clock+t)%105,r,0,0];live,u,q,d=contribution(z,W[r],b[r,0],V[r],c[r,:,0,:],R[r],rb[r,0],gate);U[t,r]=u;Q[t,r]=q;Y[t,r]=d
            # Ordinary messages and routes stay active. Reuse the existing transform
            # a second time with separate new (self) and old (remote) inputs.
            # mode 2 rotates only the reference on the remote input by 3 regions.
            if mode:
                probe=z.copy()
                probe[10:14]=s[r]-inherited[r]
                probe[22:26]=inherited[r if mode==1 else (r+3)%6]
                split,_,_,_=contribution(probe,W[r],b[r,0],V[r],c[r,:,0,:],R[r],rb[r,0],gate)
                live=live+f(.10)*(split-live)
            sn[r]=f(.99)*s[r]+live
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
        inherited*=f(.99)
    for r in range(6):
        if policy_n[r]>0:
            policy_A[r]/=f(policy_n[r]);policy_b[r]/=f(policy_n[r])
    final_public=S[137].reshape(1,24).copy()
    return s.reshape(1,24),h.reshape(1,48),S[105:].reshape(1,33,24),age.reshape(1,6,2),avg.reshape(1,6),last,net,integ/f(105),counts,stats,cooldown,memory,mailbox,(Z,U,Q,Y,H,P,C,F,S,remote,active,isolated,visible,denies),final_public,blackout,mem_reads,request_count,fail_count,grant_count,policy_A,policy_b,inherited


