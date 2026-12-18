"""Single-input replacements at varying distances along the archived Mixed stream."""
from pathlib import Path
import io, zipfile, hashlib
import numpy as np
OUT=Path("results")
OUT.mkdir(exist_ok=True)
FOCUS=75
def collect():
    from scale import Lifetime, start, step, frame, MAIN, schedule
    raw=zipfile.ZipFile('scale.zip').read('traces.npz')
    assert hashlib.sha256(raw).hexdigest()=='cb48f9e2b0482f31998f40b60966772fafb5a78ace3e6aa7997b7d2f95e023e4'
    a=np.load(io.BytesIO(raw))
    cal,tests=schedule()
    assert np.array_equal(tests,a['tests'])
    net=Lifetime(start(),1)
    for n,d in cal:
        step(net,net.st,frame(n,d,'Mixed'))
    ref=a['pred'][:,MAIN,0]
    alt=a['pred'][:,MAIN,1]
    target=a['pred'][FOCUS,MAIN,3]
    assert np.array_equal(target,np.repeat([9,1,3,1],[13,22,9,61]))
    frames=[frame(n,d,'Mixed') for n,d,_,_ in tests]
    before=[]; states=[]; ticks=len(cal)*105
    for i,x in enumerate(frames):
        before.append(net.st)
        assert net.st['clock']==a['clocks'][i]
        s,y=step(net,net.st,x)
        ticks+=105
        states.append(s)
        assert np.array_equal(y,ref[i])
    print('Verified original stream',net.st['clock'],flush=True)
    starts=[]; preds=[]; dist=[]; focus=[]; meta=[]
    pulse=frame(521,7,'Mixed')
    def interrupted(state,lag,m):
        nonlocal ticks
        _,y=step(net,state,pulse,frames[FOCUS],11)
        ticks+=105
        focus.append(y.astype(np.int16));meta.append((lag,m))
    interrupted(before[FOCUS],0,0)
    assert np.array_equal(focus[0],target)
    for i,(n,d,delta,_) in enumerate(tests[:-1]):
        length=min(64 if i%8==0 and i+64<len(tests) else 16,len(tests)-1-i)
        _,y=step(net,before[i],frame(n+delta,d,'Mixed'))
        assert np.array_equal(y,alt[i])
        ticks+=105
        # Capture up to 64 predecessors of the interrupted example as a separate analysis.
        horizon=max(length,FOCUS-i-1 if 1<=FOCUS-i<=64 else 0)
        for lag in range(1,horizon+2):
            origin=net.st
            if i+lag==FOCUS and lag<=64:
                interrupted(origin,lag,n+delta)
            if lag>horizon:break
            s,y=step(net,origin,frames[i+lag])
            ticks+=105
            if lag<=length:
                starts.append((i,lag));preds.append(y.astype(np.int16))
                dist.append(np.linalg.norm(s-states[i+lag],axis=1))
        if i%64==0:print('source',i,'ticks',ticks,flush=True)
    # Broader replacements in the example only. Keep the divisor fixed.
    rng=np.random.default_rng(181275)
    for lag in range(1,9):
        i=FOCUS-lag
        n,d,delta,_=tests[i]
        options=np.setdiff1d(np.arange(d,1024),[n,n+delta])
        for m in rng.choice(options,31,replace=False):
            step(net,before[i],frame(m,d,'Mixed'))
            for x in frames[i+1:FOCUS]:step(net,net.st,x)
            ticks+=105*lag
            interrupted(net.st,lag,m)
    assert len(meta)==1+64+8*31
    np.savez_compressed(OUT/'history.npz',tests=tests,ref=ref,alt=alt,starts=starts,pred=preds,
                        dist=dist,focus=focus,meta=meta,ticks=ticks)
    print('Completed',ticks,'ticks',flush=True)
def report():
    a=np.load(OUT/'history.npz')
    tests=a['tests']; ref=a['ref']; alt=a['alt']
    i,k=a['starts'].T
    u=a['pred']; dist=a['dist']; v=ref[i+k]
    different=u!=v
    n,d,inc,_=tests.T
    true=n%d; other=(n+inc)%d
    L=['# Does a single previous problem still change later outputs?','',
       f"Replayed all 512 Mixed target traces and verified each of the 511 alternative sources against [the original](https://github.com/AlterProgramming/Forge/actions/runs/50400344229). {int(a['ticks']):,} evaluated ticks including branches. The main stream uses the frozen 100M endpoint and uninterrupted state. Only the dividend of one earlier 105-tick problem changes. The starting state, clock, divisor and every later input stay fixed.",
       '', '## Causal sensitivity of the output','',
       'Distance 1 is the next problem. Distance 16 means 15 full intervening problems. Beyond 16 the sample is every eighth source with 64 successors. Rows overlap and reflect one lifetime. An equal answer can hide a different state.']
    def table(s):L.extend(['','| '+s+' |','|'+'---|'*(s.count('|')+1)])
    def row(*args):L.append('| '+' | '.join(map(str,args))+' |')
    def pct(x):return f'{x.mean():.2%}'
    def count(x):return f'{x.sum()}/{x.size} ({pct(x)})'
    levels=(1,2,3,4,5,6,7,8,12,16,24,32,48,64)
    table('Distance | Any tick changed | Fraction of ticks changed | Changed at tick 36 | Changed at final tick | Correct gained / lost at end | Median final state distance')
    for h in levels:
        sel=k==h
        z=different[sel]
        ok1=v[sel,-1]==true[(i+k)[sel]]
        ok2=u[sel,-1]==true[(i+k)[sel]]
        row(h,count(z.any(1)),pct(z),pct(z[:,35]),count(z[:,-1]),f'{sum(ok2&~ok1)} / {sum(ok1&~ok2)}',f'{np.median(dist[sel,-1]):.3g}')
    L.extend(['','## Do later answers specifically match earlier values?','',
       'Compare each later trace with the answer from its own earlier problem, then score that same trace against the other branch’s earlier answer. Count if seen at least once. Both directions are included. Exclude equal answers and either value equal to the current target. Repeat using what the network actually emitted at the end of the earlier problem, even when wrong. Ties include common misses.'])
    table('Distance | Earlier value | Branch observations | Own seen | Other seen | Own only | Other only | Difference')
    for h in levels:
        for name,b,c in [('Correct',true[i],other[i]),('Emitted',ref[i,-1],alt[i,-1])]:
            sel=(k==h)&(b!=c)&(b!=true[i+k])&(c!=true[i+k])
            def hit(y,t):return (y[sel]==t[sel,None]).any(1)
            own=np.r_[hit(v,b),hit(u,c)]
            control=np.r_[hit(v,c),hit(u,b)]
            row(h,name,len(own),pct(own),pct(control),sum(own&~control),sum(control&~own),f'{(own.mean()-control.mean())*100:+.2f} pp')
    L.extend(['','## The 521 mod 7 to 512 mod 7 interruption','',
       'The 11-tick prefix of 521 and the 94 ticks of 512 are unchanged. Distance 1 is the last full problem before this prefix. The reference output is 9 through tick 13, 1 through tick 35, 3 through tick 44, then 1 through tick 105. Each of the eight recent distances uses the original alternative plus 31 random replacements. More distant positions use one paired alternative each.'])
    table('Distance | Source | True answer | Actual last output | Any change | Still 3 at 36 | Still 3 throughout 36–44 | Final still 1')
    lag,m=a['meta'].T
    f=a['focus']
    for h in [1,2,3,4,5,6,7,8,9,17,33]:
        j=FOCUS-h
        sel=lag==h if h<=8 else (lag>=h)&(lag<=(2*h-2))
        y=f[sel]
        row(h if h<=8 else f'{h}–{2*h-2}',f'{n[j]} mod {d[j]}' if h<=8 else 'Multiple',true[j] if h<=8 else '—',ref[j,-1] if h<=8 else '—',count((y!=f[0]).any(1)),count(y[:,35]==3),count((y[:,35:44]==3).all(1)),count(y[:,-1]==1))
    L.extend(['','These interventions measure sensitivity to a previous input. Matching an earlier answer can reflect shared numerical features, a repeated prediction or chance. The model has no feedback on correctness. No training or reset occurs.'])
    md='\n'.join(L)+'\n'
    (OUT/'summary.md').write_text(md)
    print(md,flush=True)
if __name__=='__main__':
    collect()
    report()
