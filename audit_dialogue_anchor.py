"""Long frozen V3 inference; no retraining, resets or changes to dynamics within an episode."""
import hashlib, os
source=__import__('pathlib').Path('learned_dialogue_v3.py').read_text()
# Recover precisely the same seeded examples, but do not execute the training loops.
exec(source.split('specialist_stats=[]')[0],globals())
parent=pathlib.Path('parent')
out=pathlib.Path('anchor_audit');out.mkdir(exist_ok=True)
experts.load_state_dict(torch.load(parent/'specialists.pt',weights_only=True,map_location='cpu'))
experts.eval()
for param in experts.parameters():param.requires_grad_(False)
with torch.no_grad():
    local_prob=torch.stack([m(x)[2].softmax(-1) for m in experts],1)
exec(source[source.index('class Codec(nn.Module):'):source.index('# Only communication-training examples')],globals())
codec=Codec()
# Preserve the exact computation of V3; replace only trace accumulation by streaming yields.
cls=source[source.index('class Dialogue(nn.Module):'):source.index('@torch.no_grad()\ndef assess')]
assert cls.count('            p=nextp')==1
cls=cls[:cls.index('            p=nextp')]+'''            p=nextp
            yield p.reshape(b,R,L,C+1).mean(2),sel,msg,hist
'''
cls=cls.replace('            distill.append((sel*kl).sum()/max(1,b*R))','')
# Counterfactual changes to anchor only; no labels, owner identities, or new parameters.
anchor_line='            aw=torch.exp(self.anchor(torch.cat([p,initial],-1)).clamp(-5,5))'
assert cls.count(anchor_line)==1
cls=cls.replace(anchor_line,anchor_line+'''
            if t>12:
                if mode=='no_anchor_after12': aw=aw*0.
                elif mode=='weak_anchor_after12': aw=aw*.01
                elif mode=='silent_no_anchor_after12':
                    aw=aw*(sel.sum(1).unsqueeze(-1)>0).to(aw.dtype)
            if mode=='no_anchor_from_start': aw=aw*0.
''')
exec(cls,globals())
net=Dialogue()
net.load_state_dict(torch.load(parent/'dialogue_memory.pt',weights_only=True,map_location='cpu'))
net.eval()
old=np.load(parent/'v3_intact.npz')
assert np.array_equal(old['indices'],te.numpy())
assert torch.equal(local_prob[torch.arange(len(y)),owner].argmax(-1),y)
prev_summary=json.loads((parent/'summary_v3.json').read_text())
N=int(os.environ.get('HORIZON','10000'))
remote=(torch.arange(R)[None,:]!=owner[te,None])
checkpoints={1,3,6,9,12,16,24,48,64,96,128,256,512,1000,2000,4096,5000,8192,10000,N}
def run(mode,ticks):
    b=len(te);prev=torch.zeros(b,R,dtype=torch.bool);ever=prev.clone()
    prior_all=torch.zeros(b,dtype=torch.bool);ever_all=prior_all.clone()
    drops=torch.zeros(b,R,dtype=torch.int64);recoveries=drops.clone();first=torch.full_like(drops,-1);last=first.clone()
    last_drop=first.clone();max_wait=torch.zeros_like(drops);streak=torch.zeros_like(drops);longest=streak.clone()
    per_tick=[];packed=[];old_match=[];seen_edges=torch.zeros(E,E,dtype=torch.bool)
    best=-1;besttick=0;peak_all=-1;peak_all_tick=0;last_packet_tick=0
    prevhist=None
    previous_belief=None
    with torch.inference_mode():
        for tick,(belief,sel,msg,hist) in enumerate(net(local_prob[te],ticks,mode=mode),1):
            pred=belief.argmax(-1);hit=pred==y[te,None];allhit=hit.all(-1)
            if mode!='no_anchor_from_start' and tick<=12:old_match.append(float((pred.numpy()==old['pred'][:,tick-1]).mean()))
            if tick==1:prev=hit.clone()
            newdrop=prev&~hit;newrecover=~prev&hit&ever
            drops+=newdrop;recoveries+=newrecover
            last_drop=torch.where(newdrop,tick,last_drop)
            max_wait=torch.maximum(max_wait,torch.where(newrecover,tick-last_drop,0))
            first=torch.where(hit&(first<0),tick,first)
            last=torch.where(hit,tick,last)
            streak=torch.where(hit,streak+1,0);longest=torch.maximum(longest,streak)
            ever|=hit;ever_all|=allhit;prev=hit;prior_all=allhit
            remote_hit=int(hit[remote].sum());all_count=int(allhit.sum())
            if remote_hit>best:best=remote_hit;besttick=tick
            if all_count>peak_all:peak_all=all_count;peak_all_tick=tick
            packets=int(sel.sum())
            if packets:last_packet_tick=tick
            seen_edges|=sel.sum(0)>0
            hist_delta=float((hist-prevhist).abs().mean()) if prevhist is not None else 0.
            prevhist=hist.clone()
            belief_delta=float((belief-previous_belief).abs().mean()) if previous_belief is not None else 0.
            previous_belief=belief.clone()
            row=dict(tick=tick,remote=remote_hit,all=all_count,owner=int(hit[~remote].sum()),
              remote_ever=int(ever[remote].sum()),all_ever=int(ever_all.sum()),drops=int(newdrop[remote].sum()),
              recoveries=int(newrecover[remote].sum()),packets=packets,history_delta=hist_delta,belief_delta=belief_delta,remote_abstain=int((pred[remote]==C).sum()),remote_true_probability=float(belief.gather(-1,y[te,None,None].expand(-1,R,1)).squeeze(-1)[remote].mean()),remote_max_probability=float(belief.max(-1).values[remote].mean()))
            per_tick.append(row);packed.append(np.packbits(hit.numpy(),axis=None))
            if tick in checkpoints:print('LONG_TICK',mode,json.dumps(row),flush=True)
    report=dict(mode=mode,ticks=ticks,remote_total=int(remote.sum()),problem_total=b,
      best_remote_count=best,best_remote_tick=besttick,best_all_count=peak_all,best_all_tick=peak_all_tick,
      cumulative_remote=int(ever[remote].sum()),cumulative_all=int(ever_all.sum()),
      final=per_tick[-1],remote_drop_events=int(drops[remote].sum()),remote_recovery_events=int(recoveries[remote].sum()),
      remote_receivers_recovered_after_drop=int((recoveries[remote]>0).sum()),
      max_completed_recovery_interval=int(max_wait[remote].max()),
      longest_correct_streak=int(longest[remote].max()),last_nonzero_message_tick=last_packet_tick,
      unique_edges=int(seen_edges.sum()),mean_remote_accuracy=float(np.mean([r['remote'] for r in per_tick])/int(remote.sum())),
      window_means={str(k):float(np.mean([r['remote'] for r in per_tick[k-1:min(k+999,ticks)]])/int(remote.sum())) for k in range(1,ticks+1,1000)},
      selected_ticks=[r for r in per_tick if r['tick'] in checkpoints],first12_prediction_agreement=old_match)
    if mode=='intact':
        ref=prev_summary['tests']['extended_intact']['remote_by_tick']
        report['first48_remote_count_max_difference']=max(abs(per_tick[i]['remote']-round(ref[i]*int(remote.sum()))) for i in range(48))
    (out/(mode+'_ticks.json')).write_text(json.dumps(per_tick))
    np.savez_compressed(out/(mode+'_cases.npz'),packed_correctness=np.stack(packed),indices=te.numpy(),
       remote_mask=remote.numpy(),first_correct=first.numpy(),last_correct=last.numpy(),drops=drops.numpy(),
       recoveries=recoveries.numpy(),longest_streak=longest.numpy(),max_completed_recovery_interval=max_wait.numpy())
    print('ANCHOR_RESULT',json.dumps(report,allow_nan=False),flush=True)
    return report
modes=['intact','no_anchor_after12','weak_anchor_after12','silent_no_anchor_after12','no_anchor_from_start']
results={'seed':a.seed,'checkpoint_sha256':hashlib.sha256((parent/'dialogue_memory.pt').read_bytes()).hexdigest()}
for mode in modes:
    results[mode]=run(mode,N)
    if mode!='no_anchor_from_start':
        assert all(v==1 for v in results[mode]['first12_prediction_agreement']), (mode,results[mode]['first12_prediction_agreement'])
    (out/'summary.json').write_text(json.dumps(results,indent=2,allow_nan=False))
