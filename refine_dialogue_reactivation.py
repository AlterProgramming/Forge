"""Long frozen V3 inference; no retraining, resets or changes to dynamics within an episode."""
import hashlib, os
source=__import__('pathlib').Path('learned_dialogue_v3.py').read_text()
# Recover precisely the same seeded examples, but do not execute the training loops.
exec(source.split('specialist_stats=[]')[0],globals())
parent=pathlib.Path('parent')
out=pathlib.Path('dialogue_refinement');out.mkdir(exist_ok=True)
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
            if mode=='intact' and tick<=12:old_match.append(float((pred.numpy()==old['pred'][:,tick-1]).mean()))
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
# Corrected frozen baseline first; then test distinct tasks in one continuous relationship trajectory.
results={'seed':a.seed,'checkpoint_sha256':hashlib.sha256((parent/'dialogue_memory.pt').read_bytes()).hexdigest()}


# Use only the original protocol holdout set. Each lane changes both owner and answer
# at every boundary; those metadata are used to construct the test, never supplied to the network.
assert len(te)==192
grid=te.reshape(R,C,4)
assert torch.equal(owner[grid],torch.arange(R)[:,None,None].expand_as(grid))
assert torch.equal(y[grid],torch.arange(C)[None,:,None].expand_as(grid))
episodes=64;span=128
schedule=torch.stack([grid.roll(shifts=(-k,-k,-(k//8)),dims=(0,1,2)).reshape(-1) for k in range(episodes)])
assert (y[schedule[1:]]!=y[schedule[:-1]]).all()
assert (owner[schedule[1:]]!=owner[schedule[:-1]]).all()
# Dynamic generator uses the same V3 operations with the anchor removed.
# Fresh local specialist observations supplied once per problem, not on every tick.
# Only the input-boundary handling differs between the three matched interventions.
seqcls=cls.replace('class Dialogue(nn.Module):','class ContinuousDialogue(nn.Module):')
seqcls=seqcls.replace("def forward(self,belief,ticks,mode='intact',remember=True,noise=0.,record=False):","def forward(self,belief,ticks,mode='no_anchor_from_start',remember=True,noise=0.,record=False,observations=None,boundary=128,policy='carry'):")
seqcls=seqcls.replace('        for t in range(1,ticks+1):','''        for t in range(1,ticks+1):
            if t>1 and (t-1)%boundary==0:
                initial=observations[(t-1)//boundary].repeat_interleave(L,1)
                if policy=='blend':
                    p=.5*p+.5*initial
                else:
                    p=initial
                if policy=='reset':
                    hist=torch.zeros_like(hist)
''')
# No problem-boundary signal enters these interventions; only normal local belief
# trajectories and actual packet events. The reset policy remains an external control.
seqcls=seqcls.replace('        hist=p.new_zeros(b,E,E,8)','''        hist=p.new_zeros(b,E,E,8)
        reference=p[:,:,None,:].expand(-1,-1,E,-1).clone()
        age=p.new_zeros(b,E,E)
''')
seqcls=seqcls.replace('            ps=p[:,:,None,:].expand(-1,-1,E,-1)','''            ps=p[:,:,None,:].expand(-1,-1,E,-1)
            novelty=.5*(ps-reference).abs().sum(-1)
            # Read attenuation is local and continuous. The stored state is not erased.
            factor=.03+.97*torch.exp(-8.*novelty)
            route_hist=hist
            semantic_hist=hist
            if policy in ('context_route','context_all','context_rewrite'):
                route_hist=hist*factor.unsqueeze(-1)
            if policy in ('context_all','context_rewrite'):
                semantic_hist=route_hist
''')
seqcls=seqcls.replace('torch.cat([ps,hist,saddr,daddr,ph],-1)','torch.cat([ps,route_hist,saddr,daddr,ph],-1)')
seqcls=seqcls.replace('torch.cat([ps,hist],-1)','torch.cat([ps,semantic_hist],-1)')
seqcls=seqcls.replace('recv_hist=hist.transpose(1,2)','recv_hist=semantic_hist.transpose(1,2)')
seqcls=seqcls.replace('            u=torch.cat([hist,sent,got,localbelief,send.unsqueeze(-1),receive.unsqueeze(-1)],-1)','''            update_hist=semantic_hist if policy=='context_rewrite' else hist
            u=torch.cat([update_hist,sent,got,localbelief,send.unsqueeze(-1),receive.unsqueeze(-1)],-1)
''')
seqcls=seqcls.replace('            hist=hist+active*gate*(candidate-hist)','''            hist=hist+active*gate*(candidate-hist)
            # Last local belief associated with an actual exchange. No remote belief access.
            reference=torch.where(active.bool(),localbelief,reference)
            age=torch.where(active.squeeze(-1).bool(),torch.zeros_like(age),age+1)
            if policy=='idle_decay_98':
                hist=hist*torch.where(active.bool(),1.,.98)
            elif policy=='idle_decay_995':
                hist=hist*torch.where(active.bool(),1.,.995)
            elif policy=='idle_decay_90':
                hist=hist*torch.where(active.bool(),1.,.90)
''')
seqcls=seqcls.replace('yield p.reshape(b,R,L,C+1).mean(2),sel,msg,hist','yield p.reshape(b,R,L,C+1).mean(2),sel,msg,hist,novelty,factor,age')
exec(seqcls,globals())
continuous=ContinuousDialogue();continuous.load_state_dict(net.state_dict());continuous.eval()
@torch.no_grad()
def sequence(policy):
    obs=local_prob[schedule]
    metrics=[];previous_end=None
    all_first=[];all_final=[];all_ever=[]
    for absolute,(belief,sel,msg,hist,novelty,factor,age) in enumerate(continuous(obs[0],episodes*span,observations=obs,boundary=span,policy=policy),1):
        ep=(absolute-1)//span;local=(absolute-1)%span+1
        idx=schedule[ep];truth=y[idx]
        rem=(torch.arange(R)[None,:]!=owner[idx,None])
        hit=belief.argmax(-1)==truth[:,None];sim=hit.all(-1)
        if local==1:
            first=torch.full((len(te),),-1,dtype=torch.long)
            ever=sim.clone();packets=0
            firstpacket=None;curve=[];remote_ever=hit.clone()
            starting_history=float(hist.norm(dim=-1).mean())
            starting_novelty=float(novelty.mean()); starting_factor=float(factor.mean()); starting_age=float(age.mean())
        first=torch.where(sim&(first<0),local,first)
        ever|=sim;remote_ever|=hit
        transmitted=int(sel.sum());packets+=transmitted
        if transmitted and firstpacket is None:firstpacket=local
        if local in (1,3,6,9,12,16,24,48,64,96,128):
            stale=float((belief.argmax(-1)==y[schedule[ep-1]][:,None])[rem].float().mean()) if ep else None
            curve.append(dict(tick=local,remote=float(hit[rem].float().mean()),all=float(sim.float().mean()),stale_answer=stale,packets=transmitted,owner=float(hit[~rem].float().mean())))
        if local==span:
            row=dict(episode=ep+1,final_remote=float(hit[rem].float().mean()),final_all=int(sim.sum()),ever_all=int(ever.sum()),ever_remote=float(remote_ever[rem].float().mean()),first_all_median=float(first[first>0].float().median()) if (first>0).any() else None,first_packet_tick=firstpacket,packets=packets,end_packets=transmitted,history_start=starting_history,novelty_start=starting_novelty,read_factor_start=starting_factor,age_start=starting_age,history_end=float(hist.norm(dim=-1).mean()),curve=curve)
            metrics.append(row);all_first.append(first.numpy());all_final.append(sim.numpy());all_ever.append(ever.numpy())
            if ep in (0,1,2,3,7,15,31,63):print('SEQUENCE_EPISODE',policy,json.dumps(row),flush=True)
    result=dict(policy=policy,episodes=episodes,ticks_per_episode=span,problem_occurrences=episodes*len(te),final_all_count=sum(r['final_all'] for r in metrics),ever_all_count=sum(r['ever_all'] for r in metrics),mean_final_remote=float(np.mean([r['final_remote'] for r in metrics])),complete_episodes=sum(r['final_all']==len(te) for r in metrics),mean_messages_per_region_tick=sum(r['packets'] for r in metrics)/(episodes*span*len(te)*R),selected_episodes=[metrics[i] for i in (0,1,2,3,7,15,31,63)])
    (out/('sequence_'+policy+'.json')).write_text(json.dumps(metrics,indent=2))
    np.savez_compressed(out/('sequence_'+policy+'.npz'),schedule=schedule.numpy(),first_all=np.stack(all_first),final_all=np.stack(all_final),ever_all=np.stack(all_ever))
    print('REFINE_RESULT',json.dumps(result,allow_nan=False),flush=True)
    return result
for policy in ('context_route','context_all','context_rewrite','idle_decay_995','idle_decay_98','idle_decay_90'):
    results[policy]=sequence(policy)
    (out/'summary.json').write_text(json.dumps(results,indent=2,allow_nan=False))
