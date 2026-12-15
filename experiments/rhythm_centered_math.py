"""Matched six-model recurrence experiment; no change to the native kernel,
frozen backbones, routing, or vocabulary readout. Center normalized residuals
against an unperturbed prompt/continuation anchor at each binding.
"""
import argparse
import inspect
import json
from pathlib import Path
import torch
import rhythm_wse_accelerator as acc
import rhythm_accelerated_math as bench

STATS = {}
def center_delta(r, d):
    # shared_bind assigns a fresh _prefix_ids tensor on each token boundary.
    # Recompute the reference only when the context is rebound; do not
    # reset the evolving state or include communication in the reference.
    if getattr(r, "_center_ids", None) is not r._prefix_ids:
        assert not hasattr(r, "center_reference_bank")
        try:
            h = r.h0
            ref = acc.cached_layers(r, h, "center_reference_bank", [r.layer]).float() - h[:, -1:]
            ref = ref / ref.square().mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-6) * r.scale
        finally:
            if hasattr(r, "center_reference_bank"):
                delattr(r, "center_reference_bank")
        assert ref.shape == d.shape and torch.isfinite(ref).all()
        r._center_reference = ref.detach().clone()
        r._center_ids = r._prefix_ids
    reference = r._center_reference
    delta = d - reference
    assert torch.isfinite(delta).all()
    name = str(getattr(r.model.config, "_name_or_path", type(r.model).__name__))
    key = str(id(r))
    s = STATS.setdefault(key, dict(model=name, calls=0, raw_rms_sum=0., reference_rms_sum=0., centered_rms_sum=0., pre_update_state_rms_sum=0.))
    s["calls"] += 1
    for field, value in (("raw_rms_sum", d), ("reference_rms_sum", reference), ("centered_rms_sum", delta), ("pre_update_state_rms_sum", r.s[:, -1:])):
        s[field] += float(value.square().mean().sqrt())
    if s["calls"] == 1 or s["calls"] % 100 == 0:
        print("CENTER_DIAGNOSTIC", json.dumps(s), flush=True)
    return delta

def enable_centering():
    # Patch only the normalized residual in the inherited accelerated update.
    source = inspect.getsource(acc.update_tail)
    target = ".99*s+g[:,None,None]*d"
    assert source.count(target) == 1, "unexpected baseline recurrence"
    changed = source.replace(target, ".99*s+g[:,None,None]*center_delta(r,d)")
    ns = dict(vars(acc), center_delta=center_delta)
    exec(compile(changed, "<centered-update-tail>", "exec"), ns)
    acc.update_tail = ns["update_tail"]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["original", "centered"], required=True)
    p.add_argument("--arm", choices=["routed", "disconnected"], required=True)
    p.add_argument("--shard", type=int, required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--budget", type=int, default=512)
    p.add_argument("--ticks", type=int, default=525)
    p.add_argument("--stride", type=int, default=105)
    p.add_argument("--wall-cap", type=int, default=12600)
    a = p.parse_args()
    assert a.budget > 24
    if a.variant == "centered":
        enable_centering()
    print("CENTER_EXPERIMENT", json.dumps(vars(a)), flush=True)
    try:
        bench.main(a.shard, a.arm, "bf16", a.manifest, a.budget, a.ticks, a.stride, a.wall_cap)
    finally:
        out = Path("accelerated_math_results")
        out.mkdir(exist_ok=True)
        meta = dict(variant=a.variant, arm=a.arm, shard=a.shard,
                    reference="normalized unperturbed terminal residual per context binding",
                    reference_uses_communication=False,
                    state_reset_at_emission=False,
                    native_schedule_unchanged=True,
                    readout_unchanged=True,
                    per_ring_diagnostics=list(STATS.values()))
        (out/"centering.json").write_text(json.dumps(meta, indent=2, allow_nan=False))
        print("CENTER_RESULT", json.dumps(meta, allow_nan=False), flush=True)

if __name__ == "__main__":
    main()
