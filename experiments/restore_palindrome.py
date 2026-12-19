"""Restore live tick 101220 from the timeout artifact, without model replay."""
import json
from pathlib import Path

def controls(r, p):
    n=p["ticks"]
    groups={}
    for rec in r["rhythm_log"]:
        groups.setdefault(rec["tick"],[]).append(rec)
    periods=r["periods"][:]; due=periods[:]; calls=[0]*6; stable=[0]*6
    for tick in range(1,n+2):
        eligible={k for k in range(6) if tick>=due[k]}
        for k in eligible: due[k]=tick+periods[k]
        if tick==n+1: break
        for k in eligible: calls[k]+=1
        for row in groups.get(tick,[]):
            k=row["region"]; old=periods[k]
            assert row["previous_period"]==old
            if row["drift"]<.15 and row["novelty"] is not None and row["novelty"]<.025: stable[k]+=1
            else: stable[k]=0
            if old!=row["period"]:
                periods[k]=row["period"]; due[k]=max(tick+1,due[k]-old+periods[k]); stable[k]=0
    assert calls==r["per_region_calls"] and sum(calls)==20790
    assert due==p["next_due"] and periods==p["periods"]==r["final_periods"]
    last=[-1]*6; counts=[0]*6
    for row in r["impact_log"]:
        last[row["receiver"]]=(row["tick"]-1)//105
        counts[row["sender"]]+=1
    assert counts==r["causal_samples"]
    assert groups[n] and len(groups[n])==6
    return eligible,calls,stable,last,counts

def patch_engine(path):
    p=Path(path); s=p.read_text()
    def replace(a,b):
        nonlocal s
        assert s.count(a)==1,(a,s.count(a))
        s=s.replace(a,b)
    replace('from standard_math import grade, SUFFIX','from standard_math import grade, SUFFIX\nfrom restore_palindrome import controls')
    replace('    old=[message(r) for r in rings]', '''    prior=torch.load("timeout/final.pt",map_location="cpu",weights_only=True)
    oldreport=json.loads(Path("timeout/report.json").read_text())
    resume_tick=prior["ticks"]
    assert resume_tick==101220 and prior["source_clock"]==clock==1000000050
    assert oldreport["case_id"]==case["id"]=="test/number_theory/488.json"
    assert oldreport["finish_reason"]=="wall_time" and oldreport["identity"]==identity
    prior_text=prior["expression"]
    assert prior_text==oldreport["output"] and prior_text.endswith("25×3=75,\\\\")
    assert prior["emissions"]==oldreport["emissions"]
    assert len(prior["emissions"])==964 and prior["emissions"][-1]["tick"]==resume_tick
    age=prior["age"].clone(); avg=prior["avg"].clone(); gh=prior["generator"].clone()
    hist=[[m.clone() for m in h] for h in prior["history"]]
    x=prior["terminal_input"].clone(); xx=prior["modulated_input"].clone()
    for k,r in enumerate(rings):
        rebind_one(r,prior_text)
        assert r.s.shape==prior["states"][k].shape and torch.isfinite(prior["states"][k]).all()
        r.s=prior["states"][k].clone()
        assert torch.allclose(message(r),prior["messages"][k],rtol=1e-5,atol=1e-7)
    pending,restored_calls,restored_stable,restored_last,restored_counts=controls(oldreport,prior)
    old=[message(r) for r in rings]''')
    replace('    sched=range(a.ticks_per_token*a.tokens)', '''    periods=prior["periods"][:]; due=prior["next_due"][:]
    actual=restored_calls[:]; last_calls=restored_calls[:]; stable=restored_stable
    impact=prior["credit"][:]; impact_count=restored_counts; last_credit_epoch=restored_last
    checked={v["receiver"] for v in oldreport["causal_probes"]}
    edges=torch.tensor(oldreport["communication_edges"],dtype=torch.long)
    sched=range(resume_tick,a.ticks_per_token*a.tokens)''')
    replace('    anchor=local_reference() if adaptive else None\n    previous=None', '''    # Rebuild frozen caches from saved rows. The old boundary's previous readout
    # preceded the partial-tick decay. Its full probability vector was not saved.
    # Reconstruct it without mutating the stored post-decay terminal values.
    for k,r in enumerate(rings):
        if k not in pending: r.s[:,-1:]/=.995
    anchor=local_reference()
    restart_row,previous=observe(rings)
    for k,r in enumerate(rings): r.s[:,-1:]=prior["states"][k][:,-1:]
    assert all(torch.equal(r.s,prior["states"][k]) for k,r in enumerate(rings))
    last_base=oldreport["readouts"][-1]
    assert last_base["offset"]==0 and last_base["tick"]==resume_tick
    print("RESUME_VERIFIED",json.dumps(dict(tick=resume_tick,absolute_clock=clock+resume_tick,
        layer_calls=sum(actual),pending_eligible=sorted(pending),states_bit_exact=True,
        full_text_preserved=True,history_preserved=True,cache_rebuilt=True,previous_readout_reconstructed=True,
        old_readout=last_base["choice"],rebuilt_readout=restart_row["choice"])),flush=True)''')
    replace('    continuation=prior_text;emissions=[];matrix=[];token_index=0;finished="running"',
            '    continuation=prior_text;emissions=prior["emissions"][:];matrix=[];token_index=len(emissions);finished="running"')
    replace('    base,baseline=observe(rings);base.update(tick=origin,offset=0,token_index=0,layer_calls=0);readouts.append(base)',
            '    base=restart_row;baseline=previous;readouts.append(base);base.update(tick=resume_tick,offset=0,token_index=token_index,layer_calls=sum(actual))')
    replace('    start=time.perf_counter();layer_seconds=0.;counterfactual_calls=0;done=0;feedback=[]',
            '    start=time.perf_counter();layer_seconds=0.;counterfactual_calls=oldreport["counterfactual_layer_calls"];done=resume_tick;feedback=[]')
    replace('    measure(origin,0,0)','    measure(resume_tick,0,token_index)')
    a=s.index('        eligible=set() if a.arm=="static"'); b=s.index('        # All computations',a)
    s=s[:a]+'''        # Time limits only at completed token boundaries, before any mutation.
        # The first tick already ran its eligibility/decay stage before timeout.
        if t!=resume_tick and t%105==0 and time.perf_counter()-start>=a.wall_cap:
            finished="wall_time";break
        if t==resume_tick:
            eligible=pending
        else:
            eligible={k for k in range(6) if t+1>=due[k]}
            for k in eligible: due[k]=t+1+periods[k]
            for k,r in enumerate(rings):
                if k not in eligible:r.s[:,-1:]*=.995
'''+s[b:]
    replace('native_ticks=origin+done,new_ticks=done,start_tick=origin,start_mode=a.start,',
            'native_ticks=origin+done,new_ticks=done-resume_tick,start_tick=resume_tick,start_mode="timeout-state",')
    # Save at a true completed token boundary. In particular, no new end state
    # depends on reconstructing a partially applied timeout tick.
    replace('    save()\n    for t in sched:', '''    def save_resume(next_tick, terminal):
        tmp=OUT/"resume_state.tmp"
        torch.save(dict(ticks=next_tick,source_clock=clock,states=[r.s for r in rings],
            ids=[r.ids for r in rings],frozen_hidden=[r.h0 for r in rings],
            reference=[r.reference for r in rings],history=torch.stack([torch.stack(h) for h in hist]),
            generator=gh,age=age,avg=avg,terminal_input=x,modulated_input=xx,
            periods=periods,next_due=due,actual=actual,credit=impact,impact_count=impact_count,
            last_credit_epoch=last_credit_epoch,last_calls=last_calls,stable=stable,
            anchor=anchor,previous=previous,baseline=baseline,
            expression=continuation,emissions=emissions,token_index=token_index,
            terminal=terminal,finish_reason=finished),tmp)
        tmp.replace(OUT/"resume_state.pt")
    save()
    for t in sched:''')
    replace('            if token_index==a.tokens:finished="length";save();break\n','')
    replace('            if token_index%64==0:save()\n    save()','''            if (token_index-len(prior["emissions"]))%32==0: save_resume(done,False)
            if token_index==a.tokens:finished="length";break
    save_resume(done,finished=="eos")
    save()''')
    a=s.index('    import collections\n    def summarize'); b=s.index('if __name__',a)
    s=s[:a]+'''    assert done>resume_tick and continuation.startswith(prior_text)
    brief={k:result[k] for k in ("case_id","correct","extracted","gold","native_ticks","new_ticks","start_tick","layer_calls","finish_reason","seconds")}
    brief["added_output"]=continuation[len(prior_text):]
    brief["added_layer_calls"]=sum(actual)-sum(restored_calls)
    brief["full_output"]=continuation
    (OUT/"continuation.json").write_text(json.dumps(brief,indent=2))
    print("CONTINUATION_RESULT",json.dumps(brief),flush=True)
'''+s[b:]
    compile(s,str(p),"exec");p.write_text(s)

if __name__=="__main__":
    import sys
    patch_engine(sys.argv[1])
