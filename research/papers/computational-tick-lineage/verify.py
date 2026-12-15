"""Check reported results against the included compact data, without network access.
Run with Python in its default mode (assertions enabled).
"""
from pathlib import Path
import numpy as np
import pandas as pd
if not __debug__:
    raise RuntimeError('Run without -O to enable the checks.')
D=Path(__file__).resolve().parent/'data'
p=pd.read_csv(D/'pairs.csv',float_precision='round_trip')
assert len(p)==384 and not p.duplicated(['cp','seed','case','amp']).any()
A,B=651000000,632730000
jobs=pd.read_csv(D/'jobs.csv')
assert len(jobs)==24 and (jobs['rows'].sum()==384+2688+3072)
assert len(jobs.dropna(subset=['native_ticks']))==8
assert jobs.native_ticks.sum()==107520
print('Ordinary ticks/s',jobs.native_ticks_per_second.agg(['min','max']).round(1).to_dict())
rout=[];delay=[];dist=[];move=[];ids=[]
for path in sorted((D/'ticks').glob('pairs-*.npz')):
    with np.load(path,allow_pickle=False) as v:
        ids.extend(v['pair'])
        dist.append(v['distance']);rout.append(v['nR']);delay.append(v['nH'])
        move.append(v['movement'])
assert ids==list(range(384))
d=np.vstack(dist);r=np.vstack(rout);h=np.vstack(delay);m=np.concatenate(move,axis=1)
assert d.shape==r.shape==h.shape==(384,1680) and np.isfinite(d).all()
assert m.shape==(4,384,1679)
assert np.all(r<=6) and np.all(h<=12)
for arr,col in ((r,'R'),(h,'H')):
    np.testing.assert_array_equal(arr.sum(axis=1),p['n'+col])
    t=np.where(arr.any(axis=1),(arr>0).argmax(axis=1)+1,np.nan)
    np.testing.assert_equal(t,p['t'+col].to_numpy())
np.testing.assert_allclose(d.max(axis=1),p.peak,rtol=1e-12)
np.testing.assert_allclose(d[:,-1],p.end,rtol=1e-12)
np.testing.assert_allclose(d.max(axis=1)/p.d0,p.gain,rtol=1e-12)
np.testing.assert_array_equal(d.argmax(axis=1)+1,p.peak_tick)
np.testing.assert_array_equal(m.sum(axis=2).T,p[['counter_steps','counter_1e5','counter_1e3','counter_1e2']].values)
assert not np.any(m[0] & (np.diff(d,axis=1)>=0))
local=p[p['mode']=='local'];hist=p[p['mode']=='natural']
assert len(local)==320 and len(hist)==64
assert (local.tH.isna()==local.tR.isna()).all()
a=local.dropna(subset=['tH']).copy()
a['lag']=a.tR-a.tH
assert len(a)==108 and a.groupby(['cp','seed','case']).ngroups==61
assert (a.lag.min(),a.lag.median(),a.lag.max())==(11,102.5,294)
assert (a.pre_event_min<a.d0).all() and (a.pre_event<a.d0).sum()==104
assert (a.tH>105).sum()==45
assert (hist.tH==1).all() and (hist.tR==1).sum()==29 and hist.tR.notna().all()
assert (hist.end<hist.d0).all()
for t,n in [(.01,108),(.1,105),(.2,84)]:
    hit=d[a.index]>=t
    assert hit.any(axis=1).all()
    assert ((hit.argmax(1)+1)<a.tR).sum()==n
    if t==.1:assert ((hit.argmax(1)+1)==a.tR).sum()==3
cnt=local.groupby(['amp','cp']).tH.count().unstack()[[A,B]]
assert cnt.values.tolist()==[[5,3],[2,4],[3,6],[13,12],[28,32]]
assert a.groupby('amp').tH.median().tolist()==[1103,481,657,202,47.5]
assert a.groupby('amp').lag.median().tolist()==[132,104.5,99,104,96.5]
grid=local.pivot(index=['cp','seed','case'],columns='amp',values='tH').notna().astype(int)
assert (grid.diff(axis=1)<0).any(axis=1).sum()==8
print('Table 2. Counts and conditional timing in ticks')
print(cnt.join(a.groupby('amp')[['tH','lag']].median()).to_string())
tiny=local[local.amp==1e-6]
assert (tiny.tH.dropna().min(),tiny.tH.dropna().max())==(305,1521)
assert tiny[tiny.tH.isna()].peak.max()<5.29e-6
assert tiny[tiny.tH.notna()].peak.min()>.881
assert round(tiny.gain.median(),2)==2.36 and round(tiny.gain.max())==2693408
assert (p.loc[271,['cp','seed','case','tH','tR','peak_tick']].to_list()==[B,832,5,305,376,867])
assert p.loc[271,'first_delay_detail']=='R4R:23>24'
assert hist.fall_steps.sum()==63696 and hist.counter_steps.sum()==58025
assert hist.counter_1e3.sum()==55579 and (hist.counter_1e3>0).all()
print('Table 3. Mean paired distance')
print(hist.groupby('cp')[['d0','d21','d105','d420','end']].mean().loc[[A,B]].to_string())
print('Dispersion, first and 105th ticks')
print(tiny.groupby('cp')[['H1','H105']].mean().loc[[A,B]].to_string())
with np.load(D/'zero_window.npz',allow_pickle=False) as f:
    same=(f['baseline'].view('uint32')==f['alternate'].view('uint32')).all((1,2))
    assert (np.flatnonzero(same)+1).tolist()==list(range(18,27))
    assert f['base_delay_indices'][26,4,0]==f['delay_indices'][26,4,0]==32
    assert np.flatnonzero((f['baseline'][26]!=f['alternate'][26]).any(1)).tolist()==[4]
    np.testing.assert_allclose(np.linalg.norm((f['alternate'].astype(float)-f['baseline']).reshape(35,24),axis=1),d[307,:35])
assert np.count_nonzero(d==0)==9
v=pd.read_csv(D/'receivers.csv')
assert (v.reads==1).sum()==107 and v.reads.sum()==109 and v.largest_in_receivers.sum()==107
assert v[v.largest_in_receivers==0].pair.tolist()==[47]
q=pd.read_csv(D/'replay.csv').join(p[['cp','seed','case','at_event','tH']],on='pair')
assert set(q.pair)==set(a[a.tH>420].index) and len(q)==23
assert q.groupby(['cp','seed','case']).ngroups==13 and q.refreshes.min()==38
np.testing.assert_allclose(q.actual,q.at_event)
assert (q.tick==q.tH).all() and max(q.err_A.max(),q.err_B.max())<1.03e-6
assert (q.restored_B/q.replay).max()<.00026
assert round(q.replay.median(),5)==.01575 and round(q.restored_B.median()*1e7,2)==7.97
with np.load(D/'replay_inputs.npz',allow_pickle=False) as f:
    for key,other in [('A','A_with_B_index'),('B','B_with_A_index')]:
        delta=f[key]-f[other]
        assert (delta[:,:,:14]==0).all() and (delta[:,:,22:]==0).all()
        assert np.any(delta[:,:,14:22]!=0,axis=(1,2)).all()
    np.testing.assert_allclose(np.linalg.norm((f['observed_A'].astype(float)-f['observed_B']).reshape(23,24),axis=1),q.actual)
    for col,first,second in [('replay','replay_A','replay_B'),('restored_B','replay_A','swapped_B'),
                             ('transplanted_A','replay_B','swapped_A'),('err_A','replay_A','observed_A'),
                             ('err_B','replay_B','observed_B')]:
        measured=np.linalg.norm((f[first]-f[second]).reshape(23,24),axis=1)
        np.testing.assert_allclose(measured,q[col],rtol=1e-8,atol=1e-15)
print('Medians for the two original choices and each exchange')
print(q[['replay','restored_B','transplanted_A']].median().to_string())
c=pd.read_csv(D/'input_checks.csv')
assert len(c)==1024 and c.error.max()<.001 and c.other_digit_error.min()>.8
y=pd.read_csv(D/'readout.csv').join(p[['cp','seed','case','mode','amp','tH','tR']],on='pair')
assert (y.n%y.d==y.target).all() and (y.min_margin>0).all()
assert (y.groupby('pair').tick.count()==16).all() and not y.duplicated(['pair','tick']).any()
assert (y.groupby(['seed','case','tick'])[['n','d']].nunique()==1).all().all()
y['change']=y.baseline!=y.alternate
y['before']=y.baseline==y.target
y['after']=y.alternate==y.target
y['gain']=y.after & ~y.before
y['loss']=y.before & ~y.after
z=y[y['mode']=='local']
assert z.groupby(['cp','seed','case','tick']).baseline.nunique().eq(1).all()
changed=z[z.change]
assert len(changed)==70 and changed.pair.nunique()==48
assert (changed.tick>=changed.tH).all() and (changed.tick<changed.tR).sum()==3
assert z.before.sum()==555 and z.after.sum()==553 and z.gain.sum()==2 and z.loss.sum()==4
assert z[z.gain][['n','d']].values.tolist()==[[37,9],[37,9]]
assert changed.groupby('amp').pair.nunique().tolist()==[1,3,3,8,33]
assert y[y['mode']=='natural'].change.sum()==73
assert changed.query('pair==271').sort_values('tick').iloc[0][['tick','n','d','target','baseline','alternate']].tolist()==[630,733,113,55,46,44]
print('Table 4. Local answers by presence of discrete changes')
print(z.groupby(z.tH.notna())[['change','before','after','gain','loss']].sum().to_string())
base=z[z.amp==1e-6]
for cp,other,restricted in [(A,28,13),(B,33,19)]:
    w=base[base.cp==cp]
    tr=w[w.in_train==1];u=w[w.in_train==0]
    samp=u[(u.n<512)&u.d.isin(tr.d)]
    assert len(tr)==tr.before.sum()==25 and len(u)==487 and u.before.sum()==other
    assert len(samp)==167 and samp.before.sum()==restricted
    assert (w.n>=1024).sum()==3
assert changed.n.max()<1024
s=pd.read_csv(D/'specificity.csv');o=pd.read_csv(D/'ordering.csv')
assert len(s)==2688 and len(o)==3072
np.testing.assert_allclose(s.crossed-s.matched,s.specificity,atol=1e-12)
tab=pd.concat([s.groupby('cp')[['reset_gain','specificity']].mean(),o.groupby('cp')[['remote','unrelated','reset']].mean()],axis=1).loc[[A,B]].T
np.testing.assert_allclose(tab.values,[[.078250,-.003049],[.003460,-.012249],[.005503,-.000203],[.000741,.003784],[-.022355,.042456]],atol=5e-7,rtol=0)
print('Table 5. Mean contrasts')
print(tab.to_string())
print('All compact-data checks passed.')

