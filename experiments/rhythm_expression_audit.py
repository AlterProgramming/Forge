"""Read-only expression audit of the inherited six-backbone tick system.
Record the actual probability pooling inputs, rejected vocabulary mass,
leave-one-backbone-out counterfactual choices, and within-token readouts.
No change to actual choice, recurrence, routing, or commitment cadence.
"""
import json
import sys
import time
from pathlib import Path
import torch
import rhythm_centered_math as centered
import rhythm_accelerated_math as bench
import rhythm_wse_accelerator as acc
from rhythm_whole_system import canonical, pick, add_evidence

OUT = Path("accelerated_math_results")
OUT.mkdir(exist_ok=True)
original_pool = bench.pool
original_advance = bench.Session.advance
actual_choices = []
model_choices = [[] for _ in range(6)]
first_cycle = None
observations = 0
probe_seconds = 0.

def cycle(seq):
    # Suffix periodicity of emitted *fragments*, not model tokenizer IDs.
    for period in range(1,17):
        if len(seq)>=4*period and all(seq[-period:]==seq[-j*period:-(j-1)*period] for j in range(2,5)):
            return period
    return None

def collect(sess, zs, decision, phase):
    global observations, first_cycle
    anchor = sess.rings[3].tok
    ac = {}
    maps, info = [], []
    for k,(r,z) in enumerate(zip(sess.rings,zs)):
        p = z.float().softmax(-1).mean(0)
        v, ids = p.topk(64)
        rows=[]
        for prob, ix in zip(v.tolist(),ids.tolist()):
            key=canonical(r,ix,anchor,ac)
            rows.append(dict(id=ix,fragment=r.tok.decode([ix],skip_special_tokens=False,clean_up_tokenization_spaces=False),
                             canonical=key,p=prob))
        mp={}
        add_evidence(mp,r,z,1.,anchor,ac)
        maps.append(mp)
        solo=pick(mp)
        info.append(dict(model=r.model.config._name_or_path,entropy=float(-(p*p.clamp_min(1e-30).log()).sum()),
                         top64_mass=float(v.sum()),accepted_top64_mass=sum(mp.values()),
                         rejected_top64_mass=sum(x["p"] for x in rows if x["canonical"] is None),
                         native_top64=rows,solo_choice=solo[0],solo_margin=solo[2],
                         regional_top1_ids=z.argmax(-1).tolist(),
                         terminal_state_rms=float(r.s[:,-1:].square().mean().sqrt())))
    union=set().union(*(m.keys() for m in maps))
    # Match the actual equal-weight pooling; no renormalization of discarded mass.
    total={}
    for r,z in zip(sess.rings,zs):add_evidence(total,r,z,1/6,anchor,ac)
    winner,score,margin,top=pick(total)
    if decision is not None:
        assert winner==decision["choice"] and abs(score-decision["score"])<1e-9
        assert abs(margin-decision["margin"])<1e-9
    for k,row in enumerate(info):
        row["winner_support"]=maps[k].get(winner,0.)
        row["winner_in_accepted_top64"]=winner in maps[k]
        row["winner_rank_accepted"]=next((i+1 for i,(w,_) in enumerate(sorted(maps[k].items(),key=lambda q:(-q[1],q[0]))) if w==winner),None)
        reduced={w:sum(m.get(w,0.) for j,m in enumerate(maps) if j!=k)/5 for w in union if any(w in m for j,m in enumerate(maps) if j!=k)}
        row["leave_one_out_choice"]=pick(reduced)[0]
    event=dict(phase=phase,emission_index=sess.emissions,native_tick=sess.ticks,layer_calls=sess.calls,
               pooled_choice=winner,pooled_score=score,pooled_margin=margin,pooled_top5=top,
               pooled_accepted_mass=sum(total.values()),models=info)
    if phase=="commit":
        actual_choices.append(winner)
        for k,row in enumerate(info):
            model_choices[k].append(row["solo_choice"])
            row["conditional_solo_suffix_period"]=cycle(model_choices[k])
        event["collective_suffix_period"]=cycle(actual_choices)
        if first_cycle is None and event["collective_suffix_period"] is not None:
            first_cycle=dict(emission_index=sess.emissions,native_tick=sess.ticks,period=event["collective_suffix_period"])
        compact=dict(emission_index=sess.emissions,tick=sess.ticks,winner=winner,margin=margin,
                     period=event["collective_suffix_period"],solo=[r["solo_choice"] for r in info],
                     support=[r["winner_support"] for r in info],rejected_mass=[r["rejected_top64_mass"] for r in info],
                     leave_one_out=[r["leave_one_out_choice"] for r in info])
        print("EXPRESSION_COMMIT",json.dumps(compact,allow_nan=False),flush=True)
    with (OUT/"expression_trace.jsonl").open("a") as f:
        f.write(json.dumps(event,allow_nan=False)+"\n")
    observations+=1

def measured_pool(sess,mode):
    zs,decision=original_pool(sess,mode)
    collect(sess,zs,decision,"commit")
    return zs,decision

def measured_advance(sess,n):
    global probe_seconds
    # Observe the first 128 emissions densely, then every sixteenth.
    # Each native 105-tick span is the exact existing scheduling unit.
    if n!=525 or not (sess.emissions<128 or sess.emissions%16==0):
        return original_advance(sess,n)
    # Keep diagnostic suffix caches completely separate from production caches.
    obs_banks=[None]*len(sess.rings)
    for span in range(5):
        original_advance(sess,105)
        if span==4:continue
        started=time.perf_counter()
        zs=[]
        for k,r in enumerate(sess.rings):
            had=hasattr(r,"suffix_bank")
            previous=getattr(r,"suffix_bank",None)
            try:
                if had:delattr(r,"suffix_bank")
                if obs_banks[k] is not None:r.suffix_bank=obs_banks[k]
                z=acc.cached_read(r,r.h0+.05*r.s)
                assert torch.isfinite(z).all()
                zs.append(z)
                obs_banks[k]=r.suffix_bank
            finally:
                if hasattr(r,"suffix_bank"):delattr(r,"suffix_bank")
                if had:r.suffix_bank=previous
        collect(sess,zs,None,"within_token")
        probe_seconds+=time.perf_counter()-started

def main():
    bench.pool=measured_pool
    bench.Session.advance=measured_advance
    try:
        centered.main()
    finally:
        summary=dict(observations=observations,emission_decisions=len(actual_choices),first_detected_cycle=first_cycle,
                     extra_probe_seconds=probe_seconds,
                     diagnostic="solo winners conditioned on shared emitted prefix, not autonomous generations",
                     limitations=["top64 truncation retained","cycle criterion four repeated blocks of 1-16 emitted fragments",
                                  "within-token probes sampled, not every native tick",
                                  "no causal inference from conditional solo choices alone"])
        (OUT/"expression_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
        print("EXPRESSION_SUMMARY",json.dumps(summary,allow_nan=False),flush=True)
if __name__=="__main__":main()
