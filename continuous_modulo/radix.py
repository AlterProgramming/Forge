"""Paired input radix intervention on the frozen 100M continuation."""
import hashlib, io, json, pathlib, zipfile
import numpy as np
from run import Lifetime, BITS, data, checkpoint, encode
from extend import STATE

OUT=pathlib.Path('results')
START=751430085
DIVISORS=(24,60,72,84,96,108,120)
SEED=20261218

def pairs():
    rng=np.random.default_rng(SEED)
    train=set(map(tuple,data()['train']))
    rows=[]
    # Multiples of 12 permit evaluating both congruences on the very same problems.
    # For direct mod 3 and mod 4, use identical dividends across the two divisors.
    for i in range(12):
        choices=[n for n in range(4,243) if n%12==i and (n,3) not in train and (n,4) not in train]
        rows.extend((int(n),d) for n in rng.choice(choices,8,replace=False) for d in (3,4))
        for d in DIVISORS:
            choices=[n for n in range(d,243) if n%12==i and (n,d) not in train]
            rows.extend((int(n),d) for n in rng.choice(choices,9,replace=False))
    assert len(set(rows))==len(rows)==948 and not train.intersection(rows)
    rng.shuffle(rows)
    return np.array(rows,dtype=int).T

def inputs(n,d,base):
    powers=base**np.arange(5)
    values=np.column_stack((n,d))
    digits=(values[:,:,None]//powers)%base
    assert np.array_equal(digits@powers,values)
    x=(2*digits/(base-1)-1).astype(np.float32).reshape(len(n),10)
    assert len(np.unique(x,axis=0))==len(n)
    if base==4:
        assert np.array_equal(x,np.stack([encode(a,b) for a,b in values]))
    return x

def start():
    model=checkpoint('parent.zip',16608408013)
    with zipfile.ZipFile('trace.zip') as z:
        raw=z.read('state-952381.npz')
    assert hashlib.sha256(raw).hexdigest()=='439f5db099fb9e91d9b8336514e51c2bf5408c026dbbc6ea4fe17d91653211a7'
    with np.load(io.BytesIO(raw)) as snap:
        model['runtime']={k:(int(snap[k]) if k=='clock' else snap[k].copy()) for k in STATE}
    model['step']=START//105
    st=model['runtime']
    assert st['clock']==START and np.array_equal(st['s'][0],st['hist'][0,-1])
    return model

def simulate(net,x):
    predictions=[]
    for v in x:
        _,z=net.advance(v,1)
        predictions.append((z>0)@BITS)
    assert net.st['clock']==START+len(x)*105
    return np.array(predictions,dtype=np.int16)

def report(n,d,outputs):
    t=n%d
    main=d%12==0
    assert main.sum()==756
    lines=['# Does changing input radix move the preserved factor?',
           '', 'One runner, 199,080 total ticks. Two continuous trajectories each start at 751,430,085. Same 948 problems and order, 105 ticks each. Weights frozen, 10% separated update, unchanged binary readout, no oracle or resets.',
           '', '## Shared test on 756 multiples-of-12 divisor problems',
           '', 'Each divisor has 108 distinct dividends, balanced across all 12 residues. A final prediction preserves factor k when its difference from the correct answer is divisible by k. Balanced reference rates for all predictions are 33.33% and 25.00%.',
           '', '| Input | Divisor | Pairs | Exact | Matches mod 3 | Matches mod 4 | Mod 3 on errors | Mod 4 on errors |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    def pct(v):
        return f'{np.mean(v):.2%}' if len(v) else '—'
    def metric(v):
        return ' | '.join(map(pct,v))
    def row(base,label,sel):
        a=outputs[base][sel,-1]-t[sel]
        miss=a[a!=0]
        values=[a==0,a%3==0,a%4==0,miss%3==0,miss%4==0]
        return f'| {base} | {label} | {len(a)} | '+metric(values)+' |'
    for k in (4,3):
        lines.append(row(k,'All',main))
    for group in DIVISORS:
        for k in (4,3):
            lines.append(row(k,group,d==group))
    common=main&(outputs[4][:,-1]!=t)&(outputs[3][:,-1]!=t)
    lines+=['','## Same error subset in both conditions','',
            '| Input | Both wrong | Mod 3 | Mod 4 |','|---|---:|---:|---:|']
    for k in (4,3):
        err=outputs[k][common,-1]-t[common]
        lines.append(f'| {k} | {len(err)} | {pct(err%3==0)} | {pct(err%4==0)} |')
    lines+=['','## Direct remainder problems','',
            '| Input | Divisor | Pairs | Final exact | Congruent | Correct at any tick |',
            '|---|---|---:|---:|---:|---:|']
    for div in (3,4):
        sel=d==div
        for k in (4,3):
            a=outputs[k][sel]-t[sel,None]
            lines.append(f'| {k} | {div} | {len(a)} | '+metric([a[:,-1]==0,a[:,-1]%div==0,(a==0).any(1)])+' |')
    lines+=['','## Time course on the shared test','',
            '| Input | Tick | Mod 3 | Mod 4 | Exact |','|---|---:|---:|---:|---:|']
    for j in (1,10,35,70,105):
        for k in (4,3):
            err=outputs[k][main,j-1]-t[main]
            lines.append(f'| {k} | {j} | '+metric([err%3==0,err%4==0,err==0])+' |')
    lines+=['','## Output low two bits given the final base-three digit of the dividend','',
            '| Input digit | 00 | 01 | 10 | 11 |','|---|---:|---:|---:|---:|']
    for j in range(3):
        y=outputs[3][main&(n%3==j),-1]%4
        lines.append(f'| {j} | '+metric([y==u for u in range(4)])+' |')
    lines+=['','Five digits per integer, least significant first, linearly mapped to [−1,1]. Both operands use the same radix. No truncation. All pairs excluded from original training. This measures immediate transfer from a base-four-trained state. It cannot determine what training in base three would produce.']
    return '\n'.join(lines)+'\n'

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    n,d=pairs()
    q=start()
    outputs={}
    for base in (4,3):
        net=Lifetime(q,1)
        assert net.st['clock']==START
        outputs[base]=simulate(net,inputs(n,d,base))
        np.savez_compressed(OUT/f'end-{base}.npz',**{k:net.st[k] for k in STATE})
    md=report(n,d,outputs)
    np.savez_compressed(OUT/'traces.npz',n=n,d=d,pred4=outputs[4],pred3=outputs[3])
    (OUT/'summary.md').write_text(md)
    print(md)

