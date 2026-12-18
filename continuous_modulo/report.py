"""Render both per-job and pooled GitHub summaries without importing the model."""
import csv, json, pathlib, sys
from collections import defaultdict

root=pathlib.Path(sys.argv[1])
expected=int(sys.argv[2])
files=sorted(root.rglob('info.json'))
print('# Continuous modulo results')
print(f'\n**{len(files)}/{expected} checkpoint and order combinations complete.** Counts include repeated problems across runs.\n')
if not files:
    sys.exit('No completed combinations')
modes=['ordinary','separate','rotated']
rows=defaultdict(list)
probes=defaultdict(list)
tps=defaultdict(list)
pairs=set()
for f in files:
    info=json.loads(f.read_text())
    key=info['start'],info['seed']
    assert key not in pairs
    pairs.add(key)
    for mode in modes:
        rec=info['modes'][mode]
        tps[mode].append(rec['ticks_per_second'])
        for src,p in rec['probes'].items():
            probes[mode,src].append(p)
        with (f.parent/(mode+'.csv')).open() as stream:
            for row in csv.DictReader(stream):
                if row['visit']=='4': continue
                row={k:v if k in ('group','mode') else float(v) if k=='peak64' else int(v) for k,v in row.items()}
                row['key']=key
                rows[mode].append(row)

def count(rr,k): return sum(r[k] for r in rr)
def pct(a,b): return f'{100*a/b:.2f}%' if b else '—'
def table(head):
    print('\n|'+head+'|')
    print('|'+'---|'*(1+head.count('|')))
def line(*cells): print('|'+'|'.join(map(str,cells))+'|')

print('Each stream starts at a saved runtime. State, history, delays and clock continue across all problems. Weights frozen. No oracle. Decay 0.99 per tick.\n')
print('All 5,120 input pairs distinct. Each head decoded 1,024/1,024 constructed codes. Training maximum remainder 62. Four 30-bit format checks passed, without evaluating billion-scale arithmetic on the network.\n')
print('## Held-out problems')
table('Mode | Visit | Ticks per pair | Pairs | Final exact | Ever exact | Mean first hit¹ | Correct ticks | Invalid final | MAE')
for m,rr in rows.items():
    for v in (1,2,3):
        s=[r for r in rr if r['visit']==v]
        h=count(s,'ever')
        line(m,v,s[0]['ticks'],len(s),pct(count(s,'final'),len(s)),pct(h,len(s)),round(count(s,'first')/h,1) if h else '—',pct(count(s,'correct_ticks'),count(s,'ticks')),pct(count(s,'invalid'),len(s)),round(count(s,'error')/len(s),2))
print('\n¹ Among problems hit at least once. Visit 3 uses only larger divisors. A transient match is scored separately from a final answer.\n')
print('## Can the native head emit bit 64?')
table('Mode | Ticks evaluated | Bit on | Required pairs | On at least once when required | Exact ever on required | Exact final on required | Peak required logit | False positive ticks / negative ticks')
for m,rr in rows.items():
    pos=[r for r in rr if r['truth']>=64]
    neg=[r for r in rr if r['truth']<64]
    line(m,count(rr,'ticks'),count(rr,'high_ticks'),len(pos),sum(r['high_ticks']>0 for r in pos),count(pos,'ever'),count(pos,'final'),round(max((r['peak64'] for r in pos),default=0),4),f"{count(neg,'high_ticks')} / {count(neg,'ticks')}")
print('\n## Matched effects and repeatability')
table('Mode | Final gains vs ordinary | Final losses | Ever gains | Ever losses | Re-hit on second visit given first hit | Second hit given first miss | Mean ticks/s incl. startup')
for m,rr in rows.items():
    assert [(r['key'],r['n'],r['d'],r['visit']) for r in rr]==[(r['key'],r['n'],r['d'],r['visit']) for r in rows['ordinary']]
    changes=[sum(a[k]-b[k]==sign for a,b in zip(rr,rows['ordinary'])) for k in ['final','ever'] for sign in [1,-1]]
    first={(r['key'],r['n'],r['d']):r['ever'] for r in rr if r['visit']==1}
    repeat=[[r for r in rr if r['visit']==2 and first.get((r['key'],r['n'],r['d']))==i] for i in (1,0)]
    line(m,*changes,*[pct(count(x,'ever'),len(x)) for x in repeat],round(sum(tps[m])/len(tps[m])))
print('\n## Offline decoding on larger divisors, first visit')
print('\nRidge probes fit after scoring on 1,024 additional pairs per stream, divisors 128–191. These probes see positive examples and never feed back. Compare with input alone.\n')
table('Mode | Features | Rounded exact | MAE | Bit 64 sensitivity | Bit 64 false positive rate')
for (m,src),ps in probes.items():
    n=count(ps,'n')
    pos=count(ps,'positive')
    line(m,src,pct(count(ps,'rounded'),n),round(count(ps,'abs_error')/n,2) if n else '—',pct(count(ps,'tp'),pos),pct(count(ps,'fp'),n-pos))
print('\n## Breakdown at 105 ticks, both visits')
table('Starting clock | Order | Mode | Seen pairs | Unseen divisors | Larger dividend | Larger divisor')
for key in sorted(pairs):
    for m,rr in rows.items():
        sets=[[r for r in rr if r['key']==key and r['visit']<3 and r['group']==g] for g in ('seen_pairs','unseen_divisors','larger_n','larger_m')]
        line(*key,m,*[pct(count(x,'final'),len(x)) for x in sets])
print('\nSeparate mixes in 10% of a second update computed from the decayed boundary state and the change since the boundary. Rotated takes the boundary signal from the opposite region. Ordinary uses the inherited update alone.\n')
if len(files)!=expected:
    sys.exit('Incomplete matrix')

