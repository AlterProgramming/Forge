"""Expression-boundary intervention, isolated from scheduler/readout changes.
No answer-conditioned intervention, no repetition penalty, no architecture growth.
"""
import argparse, json
import torch
import rhythm_wse_accelerator as acc
import rhythm_accelerated_math as bench
from rhythm_whole_system import EOS, add_evidence
from pathlib import Path

original_bind = acc.shared_bind
original_pool = bench.pool
MODE = "carry"
OUT = Path("accelerated_math_results")
OUT.mkdir(exist_ok=True)
stats = []
def bind(r, continuation, carry):
    old_ids = getattr(r, "_prefix_ids", None)
    old_n = 0 if old_ids is None else old_ids.shape[1]
    original_bind(r, continuation, carry)
    if not carry:
        return
    n = r._prefix_ids.shape[1]
    common = r._common
    before = float(r.s[:, -1:].square().mean().sqrt())
    if MODE == "fresh_tail":
        # Preserve states at unchanged token positions, but do not duplicate
        # the previously active state into a newly created/retokenized position.
        r.s[:, common:] = 0
    elif MODE == "zero_all":
        # Diagnostic control only; not a proposed permanent state policy.
        r.s.zero_()
        # Frozen historical positions have changed, so invalidate both banks.
        for bank in ("rec_bank", "suffix_bank"):
            if hasattr(r, bank):
                delattr(r, bank)
    after = float(r.s[:, -1:].square().mean().sqrt())
    stats.append(dict(model=r.model.config._name_or_path,old_n=old_n,new_n=n,common=common,
                      old_rewritten=old_n-common,new_positions=n-common,tail_before=before,tail_after=after))
def pool(sess, mode):
    zs, decision = original_pool(sess,mode)
    if sess.emissions < 32 or sess.emissions % 8 == 0:
        anchor = sess.rings[3].tok
        rows=[]
        for r,z in zip(sess.rings,zs):
            p=z.float().softmax(-1).mean(0)
            mp={}
            add_evidence(mp,r,z,1.,anchor,{})
            ids=[i for i in r.eos if i is not None and 0<=i<p.numel()]
            rows.append(dict(model=r.model.config._name_or_path,native_eos=sum(float(p[i]) for i in ids),
                             accepted_eos=mp.get(EOS,0.),accepted_mass=sum(mp.values()),
                             native_top=r.tok.decode([int(p.argmax())],skip_special_tokens=False),
                             winner_support=mp.get(decision["choice"],0.)))
        event=dict(emission=sess.emissions,tick=sess.ticks,choice=decision["choice"],top=decision["top"],
                   models=rows,last_bind=stats[-6:])
        with (OUT/"expression_boundary.jsonl").open("a") as f:
            f.write(json.dumps(event,allow_nan=False)+"\n")
        print("BOUNDARY",json.dumps(event,allow_nan=False),flush=True)
    return zs,decision

def main():
    global MODE
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=["carry","fresh_tail","zero_all"],required=True)
    p.add_argument("--shard",type=int,required=True)
    p.add_argument("--manifest",required=True)
    p.add_argument("--budget",type=int,default=256)
    a=p.parse_args()
    MODE=a.mode
    acc.shared_bind=bind
    bench.pool=pool
    try:
        bench.main(a.shard,"routed","bf16",a.manifest,a.budget,525,105,7200)
    finally:
        (OUT/"boundary_binds.json").write_text(json.dumps(stats,allow_nan=False))
        print("BOUNDARY_SUMMARY",json.dumps(dict(mode=MODE,binds=len(stats),
            rewritten=sum(x["old_rewritten"] for x in stats),
            created=sum(x["new_positions"] for x in stats),
            unchanged_bind=sum(x["new_positions"]==0 for x in stats))),flush=True)
if __name__=="__main__":
    main()
