"""Extend the saved separate-state stream. Checkpoints contain all live recurrence inputs."""
import hashlib, io, json, os, pathlib, sys, time, zipfile
import numpy as np
from run import BITS, GROUPS, Lifetime, checkpoint, data, encode

START=651430080
PAIRS=(100_000_000+104)//105
SEED=710018
N=1024
OUT=pathlib.Path('stream')
STATE=('clock','s','h','hist','age','avg','last','net','cooldown','special_memory','special_mailbox')
DT=np.dtype([('id','u2'),('pred','u2'),('first','u1'),('correct_ticks','u1'),('episodes','u1'),
             ('high_ticks','u1'),('peak64','f4'),('end_norm','f4'),('mean_delay','f4'),
             ('routes','u1',(6,4)),('hit_mask','u1',(14,))])

def restore():
    q=checkpoint('parent.zip',16608408013)
    net=Lifetime(q,1)
    snap=OUT/'restart.npz'
    if snap.exists():
        with np.load(snap) as z:
            for k in STATE:
                net.st[k]=int(z[k]) if k=='clock' else z[k].copy()
            done=int(z['done'])
            rows=z['rows'].copy()
    else:
        with zipfile.ZipFile('previous.zip') as archive:
            raw=archive.read('separate.npz')
        assert hashlib.sha256(raw).hexdigest()=='0fae47b18764001f19f7b0d91dc062892dc8b3f4fc926c88b1f21bbbbcd5d4e1'
        with np.load(io.BytesIO(raw)) as z:
            for k in STATE:
                if 'end_'+k in z:
                    net.st[k]=int(z['end_'+k]) if k=='clock' else z['end_'+k].copy()
        done=0
        rows=np.empty(0,DT)
    assert done==len(rows) and net.st['clock']==START+105*done
    assert np.array_equal(net.st['s'][0],net.st['hist'][0,-1])
    return net,rows

def save(net,rows,tag):
    assert net.st['clock']==START+105*len(rows)
    tmp=OUT/'temp.npz'
    state={k:net.st[k] for k in STATE}
    np.savez(tmp,**state,done=len(rows),rows=rows)
    tmp.replace(OUT/'restart.npz')
    np.savez_compressed(OUT/('state-'+str(tag)+'.npz'),**state,done=len(rows))

def report(rows,pool,speed):
    truth=pool[:,0]%pool[:,1]
    seen=rows['first']>0
    final=rows['pred']==truth[rows['id']]
    def hitmean(s):
        return f'{s[s>0].mean():.2f}' if np.any(s) else '—'
    lines=['# Persistent modulo · one continuous lifetime','',
           f'**{len(rows)*105:,} of {PAIRS*105:,} additional ticks** · clock {START+len(rows)*105:,} · {speed:,.0f} ticks/s',
           '', 'Frozen weights, 10% separated update, 0.99 decay, no state resets or oracle. Each pass shuffles the same 1,024 evaluation pairs. The final block rounds the target up by five ticks.',
           '',f"Ever correct {seen.mean():.3%} · final exact {final.mean():.3%} · bit 64 active on {int(rows['high_ticks'].sum()):,} ticks · peak logit {rows['peak64'].max():.4f}",
           '', 'First hit averages include hits only. Route drift measures mean total variation across regions from the first window.',
           '', '| Added ticks | Ever correct | Final exact | Mean first hit | Correct ticks | Unique pairs hit to date | New pairs | Route drift | Mean delay |',
           '|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    ids=set()
    width=93*N
    for i in range(0,len(rows),width):
        j=min(i+width,len(rows))
        r=rows[i:j]
        hist=r['routes'].sum(0)/(len(r)*105)
        if i==0: base=hist
        drift=np.abs(hist-base).sum(1).mean()/2
        prev=len(ids)
        ids.update(r['id'][r['first']>0].tolist())
        lines.append(f"| {105*j:,} | {seen[i:j].mean():.3%} | {final[i:j].mean():.3%} | {hitmean(r['first'])} | {r['correct_ticks'].mean()/105:.3%} | {len(ids)} | {len(ids)-prev} | {drift:.5f} | {r['mean_delay'].mean():.2f} |")
    full=len(rows)//N
    if full>=2:
        ordered=np.sort(rows[:full*N].reshape(full,N),axis=1,order='id')
        assert np.all(ordered['id']==np.arange(N))
        f=ordered['first']
        before,after=f[:-1]>0,f[1:]>0
        gain=(~before&after).sum()
        loss=(before&~after).sum()
        both=before&after
        lines.extend(['',f'Across {full} complete passes, {gain:,} misses became hits and {loss:,} hits became misses on the next pass.'])
        if both.any():
            delta=(f[1:].astype(float)-f[:-1])[both].mean()
            lines.append(f'On consecutive hits, mean first-hit time changed by {delta:+.4f} ticks.')
        lines+=['','| Group | Ever correct | Final exact | Unique pairs hit |','|---|---:|---:|---:|']
        for k,name in enumerate(GROUPS):
            use=rows['id']//256==k
            lines.append(f"| {name} | {seen[use].mean():.3%} | {final[use].mean():.3%} | {len(set(rows['id'][use&seen]))}/256 |")
    lines+=['','The stream measures repeated exposure under frozen dynamics. Its time trend alone cannot establish learning. The restart archive stores all per-pair records in visit order, including little-endian packed correct-tick masks.']
    md='\n'.join(lines)+'\n'
    print(md,flush=True)
    (OUT/'summary.md').write_text(md)
    if os.environ.get('GITHUB_STEP_SUMMARY'):
        with open(os.environ['GITHUB_STEP_SUMMARY'],'a') as f: f.write(md)

def run(limit):
    OUT.mkdir(exist_ok=True)
    net,prev=restore()
    ds=data()
    pool=np.vstack([ds[g] for g in GROUPS])
    np.save(OUT/'pairs.npy',pool)
    xs=[encode(*p) for p in pool]
    rows=np.empty(limit,dtype=DT)
    begin=len(prev)
    rows[:begin]=prev
    started=time.monotonic()
    deadline=float(os.environ.get('STOP_AT','inf'))
    done=begin
    for epoch in range(begin//N,(limit+N-1)//N):
        order=np.random.default_rng([SEED,epoch]).permutation(N)
        for i in range(max(done,epoch*N),min(limit,(epoch+1)*N)):
            idx=order[i%N]
            states,z=net.advance(xs[idx],1)
            n,d=pool[idx]
            pred=(z>0)@BITS
            ok=pred==n%d
            runs=int(ok[0])+np.count_nonzero(ok[1:]&~ok[:-1])
            rows[i]=(idx,pred[-1],int(ok.argmax())+1 if ok.any() else 0,ok.sum(),runs,
                     (z[:,6]>0).sum(),z[:,6].max(),np.linalg.norm(states[-1]),
                     net.st['age'].mean(),net.route_counts,np.packbits(ok,bitorder='little'))
            done=i+1
        elapsed=time.monotonic()-started
        speed=105*(done-begin)/elapsed
        if (epoch+1)%10==0 or epoch==begin//N:
            print(f'{done*105:,} ticks · {speed:,.0f} ticks/s · estimated {(limit-done)*105/speed/60:.1f} min left',flush=True)
        if (epoch+1)%93==0:
            save(net,rows[:done],done)
        if time.time()>=deadline: break
    assert done>begin
    save(net,rows[:done],done)
    assert (rows['routes'][:done].sum(2)==105).all()
    report(rows[:done],pool,speed)
    if done<limit: sys.exit('Budget reached. Partial trajectory saved.')

if __name__=='__main__':
    run(N if sys.argv[1]=='start' else PAIRS)

