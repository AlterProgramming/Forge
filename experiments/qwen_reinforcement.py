"""Fork the saved six-region contact branch at tick 105. No training, reset,
answer-dependent control, or committed tokens. Continue recurrent state across reads.
"""
import os, json, math, resource, time, hashlib
from pathlib import Path
import torch
import qwen_discovery as e
from qwen_discovery import (N,K,D,O,core,m,tok,donor,clock,w,lin,rms,rec,
                            outputs,emit,write,T,result)

# Gain on recurrent state removal, gain on prompt addition, interval, donor.
CONDS={'unchanged':(0,0,35,'own'), 'weak35':(.1,.1,35,'own'),
       'strong35':(.5,.5,35,'own'),'strong105':(.5,.5,105,'own'),
       'wrong35':(.5,.5,35,'wrong'),'decay35':(.5,0,35,'own'),
       'add35':(0,.5,35,'own')}
A=len(CONDS)
MODE=os.environ['PROMPT_MODE']
ROOT=Path('saved')
POINTS=[105,210,420,840,1679,1680,1785]
CONTACT=[106,421]
def report(rows,keys,seen):
    group=[]
    for off,width in [(0,1),(16,3)]:
        vals=rows[off:off+16];y=keys[off:off+16]
        group.append(dict(now=sum(g in v for g,v in zip(y,vals)),
           ever=sum(seen[off:off+16]),first=sum(g==v[0] for g,v in zip(y,vals)),
           correct=sum(g==a for g,v in zip(y,vals) for a in v),
           valid=sum(len(a)==width and a.isascii() and a.isdigit() for v in vals for a in v),
           variety=sum(len(set(v)) for v in vals)))
    return group

def run():
    started=T()
    old=json.loads((ROOT/'meta.json').read_text())
    assert old['arms'][1]=='pulse' and old['donor']==os.environ['DONOR_SHA']
    assert old['source_clock']==clock and old['revision']==m.config._commit_hash
    saved=torch.load(ROOT/'state-105.pt',weights_only=True,map_location='cpu')
    assert saved['tick']==105
    for name in ['s','delta','gh']:
        assert torch.equal(saved[name][:,0],saved[name][:,1])
    # Use the exact saved numeric state and prompt IDs. Reconstruct immutable keys only.
    ids=saved['ids'];mask=saved['mask']
    e.mask=mask;e.width=mask.size(1);e.length=mask.sum(1);e.last=ids[:,-1]
    pos=(mask.cumsum(1)-1).clamp_min(0)
    out=core(input_ids=ids,attention_mask=mask,position_ids=pos,use_cache=True,output_hidden_states=True)
    e.memory=[(l.keys[:,:,:-1].contiguous(),l.values[:,:,:-1].contiguous()) for l in out.past_key_values.layers]
    anchor=e.anchor=saved['anchor'];scale=saved['scale']
    err=float((anchor-out.hidden_states[21][:,-1]).abs().max())
    assert err<.002,err
    del out
    raw=rec(torch.arange(N),anchor)-anchor
    reference=raw/rms(raw)*scale
    def fork(key):return saved[key][:,1:2].expand(-1,A,-1,-1).clone()
    s,gh,delta=map(fork,('s','gh','delta'))
    ports=[]
    for k in range(K):
        q=torch.linalg.qr(torch.randn(D,58,generator=torch.Generator().manual_seed(1900+k))).Q
        ports.append(donor.P.T if k==0 else q[:,48:].T)
    ports=torch.stack(ports)
    gains=w['gates'].reshape(105,6).max(0).values.view(1,1,6,1)
    x=torch.tanh((anchor@donor.P)/scale)[:,None,None,:].expand(N,A,K,10)
    periods=torch.tensor([3,5,7,3,5,7])
    index=torch.arange(N)[:,None,None].expand(N,A,K)
    # Permute within format only. Match each recipient's own prompt RMS.
    perm=torch.arange(N).reshape(2,16).roll(5,1).flatten()
    other=anchor[perm]/rms(anchor[perm])*rms(anchor)
    cue=torch.stack([other if kind=='wrong' else anchor for dr,add,f,kind in CONDS.values()],1)[:,:,None,:]/.05
    params=torch.tensor([p[:3] for p in CONDS.values()])
    meta=dict(mode=MODE,run=os.environ['GITHUB_RUN_ID'],commit=os.environ['GITHUB_SHA'],parent=old,
        anchor_error=err,conditions=CONDS,perm=perm.tolist(),points=POINTS,contact=CONTACT,stop_stim=1680,
        start_tick=105,adapter_sha=donor.adapter_sha,checkpoint_sha=hashlib.sha256((ROOT/'state-105.pt').read_bytes()).hexdigest())
    write('meta.json',meta)
    torch.save(dict(ids=ids,mask=mask,anchor=anchor,scale=scale,reference=reference,ports=ports,cue=cue),O/'static.pt')
    emit('VERIFIED',[MODE,err,meta['checkpoint_sha']])
    before=json.loads((ROOT/'trace-105.json').read_text())
    native=0;last_t=105;native_s=read_s=0.;events=[];all_obs=[]
    for stop in POINTS:
        t0=T()
        for tick in range(last_t+1,stop+1):
            if (clock+tick-1)%11==0:
                private=torch.zeros(N,A,K,37);private[...,:10]=x;private[...,34]=1
                summary=(s@donor.B.T)/scale[:,None,None,:]
                summary=summary/rms(summary).clamp_min(1.)
                for k in range(K):private[:,:,k,10+4*k:14+4*k]=summary[:,:,k]
                gh=.5*gh+.5*torch.tanh(lin(torch.tanh(lin(private,'generator.core.0')),'generator.core.2'))
                xx=(x+.5*torch.tanh(lin(gh,'generator.x'))).clamp(-1,1)
                delta=torch.einsum('naki,kij->nakj',xx-x,ports)*math.sqrt(D/10)
            active=(tick%periods==0).nonzero().flatten()
            if len(active):
                prev=s[:,:,active]
                h=anchor[:,None,None]+prev+.05*scale[:,None,None]*delta[:,:,active]
                o=rec(index[:,:,active].reshape(-1),h.reshape(-1,D)).reshape_as(h)
                d=o-h
                nxt=.99*prev+gains[:,:,active]*(d/rms(d)*scale[:,None,None]-reference[:,None,None])
                s.mul_(.995);s[:,:,active]=nxt
                native+=len(active)
            else:s.mul_(.995)
            if tick in CONTACT:
                s.add_(.10*((s.sum(2,keepdim=True)-s)/5-s))
            if tick%35==0 and tick<=1680:
                pre=s.clone()
                gate=(tick%params[:,2]==0).float()
                retain=1-(params[:,0]*gate)[None,:,None,None]
                add=(params[:,1]*gate)[None,:,None,None]
                s=s*retain+add*cue
                assert torch.equal(pre[:,0],s[:,0])
                events.append([tick,gate.tolist()])
                if tick in (140,210,1680):
                    torch.save(dict(tick=tick,pre=pre,post=s,retain=retain,add=add),O/f'event-{tick}.pt')
        native_s+=T()-t0
        assert torch.isfinite(s).all()
        t0=T()
        ratio=(.05*rms(s)/rms(anchor)[:,None,None,:]).squeeze(-1)
        spread=rms(s-s.mean(2,keepdim=True)).mean(2).squeeze(-1)/scale
        recs={k:[] for k in CONDS}
        for start,nstep in [(0,1),(16,3)]:
            h=anchor[start:start+16,None,None]+.05*s[start:start+16]
            seq,probs=outputs(index[start:start+16].reshape(-1),h.reshape(-1,D),nstep)
            for i in range(start,start+16):
                for j,key in enumerate(CONDS):
                    lo=((i-start)*A+j)*K
                    tokens=seq[lo:lo+K];ans=result(tokens)
                    recs[key].append(dict(answers=ans,ids=tokens,p=probs[lo:lo+K],
                        ratio=ratio[i,j].tolist(),spread=float(spread[i,j])))
        read_s+=T()-t0
        if stop==105:
            assert all([v['answers'] for v in a]==[v['answers'] for v in recs['unchanged']] for a in recs.values())
            meta['match']=sum(u==v for a,b in zip(recs['unchanged'],before['task']) for u,v in zip(a['answers'],b['answers'][6:12]))
            write('meta.json',meta)
            emit('RESUME_MATCH',[meta['match'],N*K])
        row=dict(tick=stop,results=recs,updates_from_105=native,native_s=native_s,read_s=read_s,elapsed=T()-started,
                 rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
        all_obs.append(row);write(f'trace-{stop}.json',row)
        torch.save(dict(tick=stop,s=s,gh=gh,delta=delta,native=native),O/f'state-{stop}.pt')
        last_t=stop
        emit('OBS',[stop,native,round(row['elapsed'],2),round(row['rss'])])
    # Score only after the final read.
    keys=json.loads((ROOT/'labels.json').read_text());write('labels.json',keys)
    seen={k:[False]*N for k in CONDS}
    scores=[]
    for item in all_obs:
        tick=item['tick'];summary={}
        for k,rr in item['results'].items():
            ans=[r['answers'] for r in rr]
            seen[k]=[p or g in v for p,g,v in zip(seen[k],keys,ans)]
            summary[k]=report(ans,keys,seen[k])
        scores.append([tick,summary])
        emit('SCORE',[tick,{k:[sum(v[t] for v in pair) for t in ['now','ever','first','valid','correct','variety']] for k,pair in summary.items()}])
    write('summary.json',dict(scores=scores,events=events))
if __name__=='__main__':
    with torch.inference_mode():run()
