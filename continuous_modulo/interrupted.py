"""Offline paired counts plus a fixed-target replay of a delayed old-answer match."""
from pathlib import Path
import hashlib, io, zipfile
import numpy as np

OUT=Path('results')
OUT.mkdir(exist_ok=True)
lines=[]
def table(s):
    lines.extend(['','| '+s+' |','|'+'---|'*(1+s.count('|'))])
def row(*args):
    lines.append('| '+' | '.join(map(str,args))+' |')
def score(v):
    return f'{v.sum()}/{v.size} ({v.mean():.1%})'
def save():
    md='\n'.join(lines)+'\n'
    (OUT/'summary.md').write_text(md)
    print(md,flush=True)

def offline(a):
    p=a['pred']
    n,d,inc,_=a['tests'].T
    t=n%d
    old=(n+inc)%d
    use=t!=old
    assert use.sum()==376 and p.shape==(512,5,6,105)
    lines.extend(['# What returns after an interruption?', '',
        'Paired analysis of [the scaled run](https://github.com/AlterProgramming/Forge/actions/runs/50400344229). Each control starts at the same clock with the same history and receives only the new input during this block. Scores use the frozen binary output.','',
        '## Old answers during the first 35 ticks after a switch','',
        'The same 376 different-answer pairs appear at four switch times (3, 11, 35, 70). Each cell counts trials with at least one old-answer match, switched / control. Earlier matches are defined from the old branch before switching, identically for both columns. Observations across switch times are dependent.'])
    table('View | Old match before switch | Trials | +1 to +4 | +5 to +11 | +12 to +35 | Whole remainder through 105 | New then old through 105')
    for v,name in enumerate(a['views']):
        chunks=[]
        for j,k in enumerate(a['switches']):
            assert np.array_equal(p[:,v,j+2,:k],p[:,v,1,:k])
            pre=(p[:,v,1,:k]==old[:,None]).any(1)
            vals=[use,pre]
            for y in [p[:,v,j+2,k:],p[:,v,0,k:]]:
                x=y==old[:,None]
                vals.extend([x[:,:4].any(1),x[:,4:11].any(1),x[:,11:35].any(1),x.any(1),
                    (x & np.maximum.accumulate(y==t[:,None],axis=1)).any(1)])
            chunks.append(np.stack(vals))
        z=np.hstack(chunks)
        for seen in [False,True]:
            m=z[0] & (z[1]==seen)
            row(name,'Yes' if seen else 'No',m.sum(),*[f'{b[m].sum()} / {c[m].sum()}' for b,c in zip(z[2:7],z[7:])])
    lines.extend(['','## Could we just hold an answer?', '',
        'All 512 switches after tick 11. Freeze the first output repeated for five consecutive ticks after switching, using the last output if no such streak occurs. This rule never sees correctness. Any match uses hindsight.'])
    table('Input | First after switch | Hold first five-tick streak | Final | Any match | Saved by holding | Lost by holding')
    for v,name in enumerate(a['views']):
        y=p[:,v,3,11:]
        w=np.lib.stride_tricks.sliding_window_view(y,5,axis=1)
        r=w.min(-1)==w.max(-1)
        ix=np.where(r.any(1),r.argmax(1),y.shape[1]-1)
        hold=y[np.arange(len(y)),ix]==t
        final=y[:,-1]==t
        row(name,score(y[:,0]==t),score(hold),score(final),score((y==t[:,None]).any(1)),sum(hold&~final),sum(final&~hold))
    lines.extend(['','## Selected after inspecting the traces','',
        '521 mod 7 = 3 through tick 11, then 512 mod 7 = 1. Each interval below gives the inclusive ticks and the output. The distance compares the 24 public state coordinates at each tick to both uninterrupted branches.'])
    table('View | Input | Ticks and outputs | Closer to new from tick 36 through 44')
    for name in ['Mixed','Without-4']:
        v=list(a['views']).index(name)
        for j,label in [(0,'512 throughout'),(1,'521 throughout'),(3,'521 then 512')]:
            y=p[75,v,j]
            edges=np.r_[0,np.flatnonzero(np.diff(y))+1,105]
            seq=', '.join(f'{l+1}–{h} → {y[l]}' if l+1!=h else f'{h} → {y[l]}' for l,h in zip(edges,edges[1:]))
            z=a['dist'][75,v,1,35:44]
            row(name,label,seq,score(z[:,0]<z[:,1]) if j==3 else '—')
    assert np.array_equal(p[75,3,3],np.repeat([9,1,3,1],[13,22,9,61]))
    save()

def replay(a):
    from scale import Lifetime, start, step, frame, MAIN, schedule, VIEWS
    net=Lifetime(start(),1)
    cal,tests=schedule()
    assert np.array_equal(tests,a['tests'])
    pred=a['pred']
    for n,d in cal:
        step(net,net.st,frame(n,d,'Mixed'))
    rng=np.random.default_rng(7218)
    names=['Mixed','Without-4']
    rows=[]
    res=[]
    clocks=a['clocks']
    for i,(n,d,inc,_) in enumerate(tests):
        origin=net.st
        assert origin['clock']==clocks[i]
        _,y=step(net,origin,frame(n,d,'Mixed'))
        assert np.array_equal(y,pred[i,MAIN,0]),i
        keep=net.st
        if d==7:
            # Other targets use eight complete blocks of seven consecutive dividends.
            # Drop the new remainder symmetrically when comparing old labels.
            starts=np.arange(1024) if i==75 else (rng.choice(np.arange(1,146),8,replace=False)[:,None]*7+np.arange(7)).ravel()
            assert max(starts)<=1023
            for vi,name in enumerate(names):
                v=list(VIEWS).index(name)
                new=frame(n,d,name)
                if i==75:
                    assert n==512 and inc==9
                for m in starts:
                    _,y=step(net,origin,frame(m,d,name),new,11)
                    if i==75 and m==521:
                        assert np.array_equal(y,pred[i,v,3])
                    rows.append((i,vi,n,m))
                    res.append(y.astype(np.int16))
        net.st=keep
    r=np.array(rows)
    y=np.stack(res)
    np.savez_compressed(OUT/'replay.npz',cases=r,pred=y,names=names)
    i,v,n,m=r.T
    lines.extend(['','## Change only the previous dividend','',
        f'Replayed the 1,536-block continuous stream from the original endpoint and verified all 512 Mixed target traces. Then tested {len(r):,} matched branches on the way through, {105*len(r):,} additional branch ticks. Every branch keeps the new input and starting state fixed for its case. No branch updates the stream.',
        '', 'For the selected case every old dividend from 0 to 1023 was tried. If the output 3 at tick 36 specifically answers the old problem, it should favor old dividends with remainder 3.'])
    table('Input | Old remainder | Outputs 3 at tick 36 | Outputs 3 at least once, ticks 36–44')
    for vi,name in enumerate(names):
        for residue in range(7):
            w=y[(i==75)&(v==vi)&(m%7==residue)]
            row(name,residue,score(w[:,35]==3),score((w[:,35:44]==3).any(1)))
    lines.extend(['','## Does the output track which previous answer was correct?', '',
        'For the other 31 mod-7 target cases, eight blocks of seven consecutive old dividends per target give balanced remainders. Omit the new remainder. Compare a match to the actual old remainder with the mean over the five other possible old remainders on the very same trace. Each trial counts at most once per label in a window. The cases share one checkpoint. The selected example is excluded here.'])
    table('View | Post-switch window | Old answer seen | Other answer average | Difference | Targets above / tied / below')
    for vi,name in enumerate(names):
        sel=(v==vi)&(i!=75)&(n%7!=m%7)
        assert sel.sum()==31*8*6
        for lo,hi in [(1,4),(5,11),(12,35),(25,33),(36,94)]:
            w=y[sel,10+lo:11+hi]
            hit=(w[:,:,None]==np.arange(7)).any(1)
            actual=hit[np.arange(len(w)),m[sel]%7]
            other=hit.sum(1)-actual-hit[np.arange(len(w)),n[sel]%7]
            dif=5*actual-other
            q=np.array([dif[i[sel]==a].sum() for a in np.unique(i[sel])])
            row(name,f'+{lo} to +{hi}',score(actual),f'{other.mean()/5:.2%}',f'{dif.mean()*20:+.2f} pp',f'{sum(q>0)} / {sum(q==0)} / {sum(q<0)}')
    lines.extend(['','The +25 to +33 window overlaps +12 to +35 and was chosen from the example. These descriptive comparisons test whether the value follows the old remainder. A prior input can cause a later output without the network computing that remainder. Weights remain fixed.'])
    save()

if __name__=='__main__':
    raw=zipfile.ZipFile('scale.zip').read('traces.npz')
    assert hashlib.sha256(raw).hexdigest()=='cb48f9e2b0482f31998f40b60966772fafb5a78ace3e6aa7997b7d2f95e023e4'
    with np.load(io.BytesIO(raw)) as a:
        offline(a)
        replay(a)
