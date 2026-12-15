"""Recompute paired trajectories and contrasts from the original 24 Forge archives.
Usage: python extract.py /path/to/archives
"""
from pathlib import Path
import sys, io, hashlib, json, zipfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'raw'
OUT = ROOT/'data'
OUT.mkdir(exist_ok=True)
T = 1680

def first(mask):
    ix = np.flatnonzero(mask)
    return int(ix[0]+1) if len(ix) else None

def pair(z, row, key):
    case,amp = row['case'],row['amplitude']
    suffix = 'natural' if amp is None else f'amp-{amp:.0e}'
    a=io.BytesIO(z.read(f'case-{case}-{suffix}.npz'))
    with np.load(a,allow_pickle=False) as v:
        if key==dict(cp=632730000,seed=833,case=3) and amp==1e-6:
            np.savez_compressed(OUT/'zero_window.npz',**{k:v[k][:35] for k in v.files if k!='delta'})
        delta=v['alternate'].astype('float64')-v['baseline'].astype('float64')
        assert np.array_equal(delta,v['delta']) and delta.shape==(T,6,4)
        r=(v['routes']!=v['base_routes'])
        h=(v['delay_indices']!=v['base_delay_indices'])
        assert r.shape==(T,6) and h.shape==(T,6,2)
        # Both use the same within-block offsets, so an index difference equals a lag difference.
        first_h=first(h.any(axis=(1,2)))
        first_r=first(r.any(axis=1))
        loc_h=loc_r=None
        if first_h:
            k=first_h-1
            loc_h=' '.join(f'R{i+1}{"LR"[j]}:{k%105+32-v["base_delay_indices"][k,i,j]}>{k%105+32-v["delay_indices"][k,i,j]}' for i,j in np.argwhere(h[k]))
        if first_r:
            k=first_r-1
            loc_r=' '.join(f'R{i+1}:{v["base_routes"][k,i]}>{v["routes"][k,i]}' for i in np.flatnonzero(r[k]))
    dr=np.linalg.norm(delta,axis=2)
    d=np.linalg.norm(delta.reshape(T,-1),axis=1)
    assert np.isfinite(d).all()
    d0=row['initial_norm']
    assert d0>0
    assert np.isclose(d.max(),row['peak_norm'],rtol=1e-12,atol=1e-15)
    assert np.isclose(d[-1],row['final_norm'],rtol=1e-12,atol=1e-15)
    assert np.isclose(d.max()/d0,row['peak_gain'],rtol=1e-12)
    assert int(d.argmax())+1==row['peak_tick']
    assert (r.sum(),h.sum())==(row['route_changes'],row['delay_index_changes'])
    e=dr**2
    share=np.divide(e,e.sum(1,keepdims=True),out=np.zeros_like(e),where=e.sum(1,keepdims=True)>0)
    entropy=-(share*np.log(np.where(share>0,share,1))).sum(1)/np.log(6)
    entropy[d==0]=np.nan
    u=delta.reshape(T,-1)
    cos=np.sum(u[:-1]*u[1:],axis=1)
    denom=d[:-1]*d[1:]
    cos=np.divide(cos,denom,out=np.full(T-1,np.nan),where=denom>0)
    zero=first(d==0)
    regrowth=d[zero:].max(initial=0.) if zero else None
    fall=(np.diff(d)<0)
    rise=(np.diff(dr,axis=0)>0).any(1)
    change=fall & rise
    # Sensitivity to using absolute change thresholds in both quantities.
    def moves(eps):
        return int(((np.diff(d)<-eps) & (np.diff(dr,axis=0)>eps).any(1)).sum())
    t=min([a for a in (first_h,first_r) if a is not None],default=None)
    out=dict(**key,mode=row['mode'],amp=amp,source=row['source'],d0=d0,peak=d.max(),peak_tick=d.argmax()+1,
        gain=d.max()/d0,end=d[-1],nR=r.sum(),nH=h.sum(),tR=first_r,tH=first_h,
        first_delay_detail=loc_h,first_route_detail=loc_r,
        t_event=t,pre_event=d[t-2] if t and t>1 else (d0 if t else None),
        pre_event_max=d[:t-1].max() if t and t>1 else None,
        pre_event_min=d[:t-1].min() if t and t>1 else None,
        at_event=d[t-1] if t else None,t_01=first(d>=.1),t_001=first(d>=.01),
        zero_tick=zero,peak_after_zero=regrowth,fall_steps=fall.sum(),
        counter_steps=change.sum(),counter_1e5=moves(1e-5),counter_1e3=moves(.001),
        counter_1e2=moves(.01),cosine=np.nanmean(cos))
    for i in (1,21,105,210,420,840,1680):
        out[f'd{i}']=d[i-1];out[f'H{i}']=entropy[i-1]
    return out,dict(distance=d,regional=dr,entropy=entropy,nH=h.sum((1,2)).astype('uint8'),nR=r.sum(1).astype('uint8'))

def process():
    obs=[];traces=[];specific=[];order=[];jobs=[]
    for m in sorted(json.loads((ROOT/'manifest.json').read_text()),key=lambda x:x['name']):
        f=RAW/(m['name']+'.zip')
        assert f.stat().st_size==m['size_in_bytes']
        assert 'sha256:'+hashlib.sha256(f.read_bytes()).hexdigest()==m['digest']
        with zipfile.ZipFile(f) as z:
            summary=json.loads(z.read('summary.json'))
            rows=json.loads(z.read('rows.json'))
            assert len(rows)==summary['rows']
            assert all(summary[x] for x in ('weights_unchanged','oracle_disabled','special_memory_disabled'))
            cp=summary['checkpoint_ticks'];seed=summary['seed']
            jobs.append(dict(archive=m['name'],run=m['run'],cp=cp,seed=seed,rows=len(rows),
                       **{k:summary.get(k) for k in ('native_ticks','native_seconds','native_ticks_per_second','elapsed_seconds','repeatability')}))
            for row in rows:
                key=dict(cp=cp,seed=seed,case=row['case'])
                if f.name.startswith('tick-'):
                    assert summary['repeatability']=='bitwise identical unperturbed trace'
                    out,trace=pair(z,row,key)
                    obs.append(out);traces.append(trace)
                elif f.name.startswith('temporal-specificity'):
                    a,b,c,d=row['results']
                    def mean2(x):return sum(t['bce'] for t in x)/2
                    ma=(a[0]['bce']+b[1]['bce'])/2
                    mi=(a[1]['bce']+b[0]['bce'])/2
                    assert np.isclose(mi-ma,row['bce_specificity'])
                    assert np.isclose(mean2(d)-ma,row['matched_vs_reset'])
                    exact=(a[0]['exact']+b[1]['exact']-a[1]['exact']-b[0]['exact'])/2
                    assert exact==row['exact_specificity']
                    specific.append(dict(**key,divisor=row['d'],dose=row['dose'],age=row['age'],distance=row['state_distance'],
                            specificity=mi-ma,matched=ma,crossed=mi,reset_gain=mean2(d)-ma,neutral_gain=mean2(c)-ma,
                            exact_gain=exact,exact_match=(a[0]['exact']+b[1]['exact'])/2,exact_cross=(a[1]['exact']+b[0]['exact'])/2))
                elif f.name.startswith('temporal-yield'):
                    sc=row['scores']
                    order.append(dict(**key,divisor=row['divisor'],dose=row['dose'],age=row['age'],probe=row['query_id'],
                           **{k:sc[k]['bce']-sc['recent']['bce'] for k in ['remote','unrelated','reset']},
                           **{'exact_'+k:s['exact'] for k,s in sc.items()}))
                else: raise ValueError(f)
    assert (len(obs),len(specific),len(order))==(384,2688,3072)
    for name,rows in [('pairs',obs),('specificity',specific),('ordering',order),('jobs',jobs)]:
        pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False)
    # Compact tick series. The pair ID is the zero-based row of pairs.csv.
    (OUT/'ticks').mkdir(exist_ok=True)
    for start in range(0,len(traces),48):
        ids=np.arange(start,start+48)
        block=traces[start:start+48]
        d=np.stack([t['distance'] for t in block])
        dr=np.stack([t['regional'] for t in block])
        r=np.stack([t['nR'] for t in block])
        h=np.stack([t['nH'] for t in block])
        dd=np.diff(d,axis=1)
        rise=np.diff(dr,axis=1).max(2)
        movement=np.stack([(dd < -eps) & (rise > eps) for eps in (0,1e-5,1e-3,1e-2)])
        np.savez_compressed(OUT/'ticks'/f'pairs-{start:03d}-{start+47:03d}.npz',
            pair=ids,distance=d,nR=r,nH=h,movement=movement)

    print('Passed SHA-256, trace, event and loss checks. Rows:',len(obs),len(specific),len(order))

if __name__=='__main__':process()
