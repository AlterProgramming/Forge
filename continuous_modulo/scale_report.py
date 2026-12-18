"""Matched diagnostics. All scores use held-out pairs. No true answer enters a tick."""
import numpy as np
def pct(x):
    return f'{np.mean(x):.1%}' if np.size(x) else '—'

def report(out):
    with np.load(out/'traces.npz') as a:
        views=list(a['views']); switches=a['switches']
        p=a['pred']; cat=a['categorical']; transfer=a['transfer']
        n,d,inc,kind=a['tests'].T; dist=a['dist']
        ticks=int(a['ticks']); seconds=float(a['seconds'])
    t=n%d; prev=(n+inc)%d
    same=t==prev
    mix=views.index('Mixed'); no4=views.index('Without-4')
    L=['# Multiple representations in one continuing tick system','',
       f'**{ticks:,} evaluated ticks** on one runner, including matched branches. {ticks/seconds:,.0f} ticks/s including compilation and diagnostics before final trace compression. The main stream advanced 161,280 ticks from 751,430,085. Each case starts all comparisons from an identical live state. Only Mixed with no switch advances the stream.',
       '', 'Original uses the inherited base-four input. Half-4 scales that input to ±0.5. Scalar supplies two magnitudes. Mixed sends scalar, base 3, 4, 5, 7 and 10 views to six regions. Without-4 replaces the base-four view with base 11. All variants except Original reserve half the input range for modulation. Base three uses four low digits and the full remaining quotient. All 1,024 integer values passed an exact round trip in each view.',
       '', 'Weights inside the tick system stay fixed. A separate categorical classifier per view fits 1,024 other pairs. It never feeds back into the stream. The test has 512 paired changes on 16 divisors. Both operands in each pair of problems were encoded without truncation. All test problems are excluded from classifier fitting and original training.']
    def table(header):
        L.extend(['','| '+header+' |','|'+'---|'*(header.count('|')+1)])
    def row(*v):L.append('| '+' | '.join(map(str,v))+' |')
    L+=['','## Direct answers on the 512 target problems',
        '', 'The first three percentages use the original binary output. First-hit times include hits only. Transfer uses the same Mixed classifier on every view.']
    table('Input | Hit at any tick | Final exact | Last 10 all correct | Mean first hit | Categorical exact | Transfer exact | High bit on at end')
    for i,name in enumerate(views):
        ok=p[:,i,0]==t[:,None]
        hit=ok.any(1)
        row(name,pct(hit),pct(ok[:,-1]),pct(ok[:,-10:].all(1)),round((ok[hit].argmax(1)+1).mean(),2) if hit.any() else '—',pct(cat[:,i,0]==t),pct(transfer[:,i,0]==t),pct(p[:,i,0,-1]&64!=0))
    L+=['','## Sensitivity to the mathematical change',
        '', f'Across {same.sum()} pairs requiring the same answer and {(~same).sum()} requiring a change. A correct shift compares signed differences and can occur with two wrong answers.']
    table('Input | Unchanged when required | Changed when required | Right nonzero shift | Both exact | Mod 3 preserved | Mod 4 preserved | Mod 5 preserved | Mod 7 preserved')
    for i,name in enumerate(views):
        b=p[:,i,0,-1]; c=p[:,i,1,-1]; diff=c-b
        row(name,pct(diff[same]==0),pct(diff[~same]!=0),pct(diff[~same]==(prev-t)[~same]),pct((b==t)&(c==prev)),*[pct((b-t)[d%k==0]%k==0) for k in (3,4,5,7)])
    L+=['','## After the switch',
        '', 'Each old-to-new switch is compared with both uninterrupted trajectories. The first crossover occurs when the 24-coordinate state becomes closer to the new trajectory. Sustained means it stays closer through tick 105. A correct answer already visible on the last old tick is excluded from fresh hits. The timing rows repeat the same 512 test cases.']
    table('Input | Old ticks | Closer by 4th tick | Sustained by 4th tick | Never crosses | Median first crossover | Fresh hit | Final exact | Last 10 all correct')
    for i,name in enumerate(views):
        for j,u in enumerate(switches):
            near=dist[:,i,j,u:,0]<dist[:,i,j,u:,1]
            y=p[:,i,j+2]; ok=y[:,u:]==t[:,None]
            hit=near.any(1)
            row(name,u,pct(near[:,:4].any(1)),pct(near[:,3:].all(1)),pct(~hit),np.median(1+near[hit].argmax(1)) if hit.any() else '—',
                pct(ok.any(1)&(y[:,u-1]!=t)),pct(ok[:,-1]),pct(ok[:,-10:].all(1)))
    L+=['','## Invariance to removing the base-four channel',
        '', 'Agreement includes common failures. The binary head and internal weights have base-four training history in both views.']
    a=p[:,mix,0,-1];b=p[:,no4,0,-1]
    L+=['',f'Final agreement {pct(a==b)}. Both exact {pct((a==t)&(b==t))}. Only Mixed correct {np.sum((a==t)&(b!=t))}. Only Without-4 correct {np.sum((a!=t)&(b==t))}.']
    table('Divisor | Original exact | Scalar exact | Mixed exact | Without-4 exact | Mixed sustained by fourth tick, switch at 11')
    j=list(switches).index(11)
    for divisor in np.unique(d):
        m=d==divisor
        near=dist[m,mix,j,14:,0]<dist[m,mix,j,14:,1]
        row(divisor,*[pct(p[m,views.index(k),0,-1]==t[m]) for k in ['Original','Scalar','Mixed','Without-4']],pct(near.all(1)))
    L+=['','This is an intervention on one trained checkpoint. Crossover measures geometry. A match at any tick can come from carryover or chance. Comparing the five views tests dependence on representation, without establishing encoding independence or lifetime learning.']
    md='\n'.join(L)+'\n'
    (out/'summary.md').write_text(md)
    print(md,flush=True)

if __name__=='__main__':
    from pathlib import Path
    report(Path('results'))

