"""CPU smoke: genuine six-state Qwen recurrence at the 14-layer boundary.
Original rhythm-memory Ring schedule and decay; untrained latent coupling.
Not a continuation of a modulo lifetime or a production WSE implementation.
"""
import hashlib, json, math, resource, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

torch.set_num_threads(2)
torch.manual_seed(512)
root=Path("six_rhythm_results")
root.mkdir(exist_ok=True)
name="Qwen/Qwen3-0.6B"
adapter=Path("models/qwen3-0.6b-communication-lora-v2")
sha=hashlib.sha256((adapter/"adapter_model.safetensors").read_bytes()).hexdigest()
assert sha=="4ea165d25f8e4e11f8a306ddee3d27558043051699e969cd13ad251db6e8143f"
started=time.perf_counter()
tok=AutoTokenizer.from_pretrained(name)
base=AutoModelForCausalLM.from_pretrained(name,torch_dtype=torch.float32,attn_implementation="eager")
model=PeftModel.from_pretrained(base,str(adapter)).eval().requires_grad_(False)
layer=model.get_base_model().model.layers[14]
periods=torch.tensor([3,5,7,3,5,7],dtype=torch.float32)
prompt="The capital of France is"
ids=tok(prompt,return_tensors="pt").input_ids.repeat(6,1)
saved={}
def capture(mod,args,kwargs):
    saved["args"]=args
    saved["kwargs"]=kwargs.copy()
handle=layer.register_forward_pre_hook(capture,with_kwargs=True)
def logits():
    return model(input_ids=ids,use_cache=False).logits[:,-1,:].float()
def unpack(v):
    return v[0] if isinstance(v,(tuple,list)) else v
def rms(v):
    return v.square().mean().sqrt().item()
def by_region(v):
    return v.square().mean(dim=(1,2)).sqrt().tolist()
def readout(h):
    def inject(mod,args,kwargs):
        if args:
            return (h,*args[1:]),kwargs
        return args,{**kwargs,"hidden_states":h}
    hook=layer.register_forward_pre_hook(inject,with_kwargs=True)
    try: return logits()
    finally: hook.remove()
@torch.no_grad()
def main():
    z=logits()
    handle.remove()
    args,kwargs=saved["args"],saved["kwargs"]
    h0=(args[0] if args else kwargs["hidden_states"]).detach().clone()
    def block(h):
        if args: return unpack(layer(h,*args[1:],**kwargs))
        return unpack(layer(**{**kwargs,"hidden_states":h}))
    zero=readout(h0)
    err=(zero-z).abs().max().item()
    assert torch.allclose(z,zero,atol=1e-5,rtol=1e-5),err
    scale=h0.square().mean().sqrt().clamp_min(1e-5)
    perturb=torch.zeros_like(h0)
    perturb[0]=torch.randn_like(h0[0])*scale*.05
    def run(coupling,perturbed,flat=False):
        s=perturb.clone() if perturbed else torch.zeros_like(h0)
        hist=[]
        for t in range(8):
            # Exact schedule of the recovered rhythm_memory.py Ring; t=0 is tick 1.
            g=.1*((t%periods)+1)/periods
            # Original schedule is (tick % p or p) / p, not (t % p + 1) / p at arbitrary phase.
            # At t=0..7, tick=t+1; these expressions coincide.
            if flat: g=(.1*(periods+1)/(2*periods))
            neighbor=(s.roll(1,0)+s.roll(-1,0))*.5
            x=h0+s+coupling*neighbor
            d=block(x)-x
            d=d/(d.square().mean(dim=(1,2),keepdim=True).sqrt().clamp_min(1e-6))*scale
            s=.99*s+g[:,None,None]*d
            hist.append(s.clone())
        return torch.stack(hist)
    tests={}
    for name,coupling,flat in [("ring",.25,False),("disconnected",0.,False),("flat",.25,True)]:
        a,b=run(coupling,False,flat),run(coupling,True,flat)
        diff=b-a
        za=readout(h0+.05*a[-1])
        tests[name]={"state_rms_by_tick":[by_region(q) for q in a],
                     "perturbation_rms_by_tick":[by_region(q) for q in diff],
                     "readout_kl":torch.nn.functional.kl_div(za.log_softmax(-1),z.softmax(-1),reduction="batchmean").item(),
                     "next_tokens":[tok.decode([int(k)]) for k in za.argmax(-1)],
                     "logit_max_shift":(za-z).abs().max().item()}
        torch.save({"states":a,"perturbed":b},root/(name+".pt"))
    assert max(tests["disconnected"]["perturbation_rms_by_tick"][-1][1:])<1e-5
    assert tests["ring"]["perturbation_rms_by_tick"][-1][1]>1e-7
    out={"model": "Qwen/Qwen3-0.6B","adapter_sha256":sha,"prompt":prompt,"input_tokens":ids[0].tolist(),
         "regions":6,"boundary_after_layers":14,"recurrent_block":15,"ticks":8,"block_calls":48,"token_emissions_during_ticks":0,
         "zero_interface_max_logit_error":err,"ordinary_next_tokens":[tok.decode([int(k)]) for k in z.argmax(-1)],
         "tests":tests,"runtime_seconds":time.perf_counter()-started,"peak_rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
         "limitations":["untrained interface","one prompt","same frozen weights","older recovered Ring schedule; no latest modulo checkpoint migration","WSE archive/reconstruction not integrated","no language performance or throughput claim"],
         "bootstrap":{"mode":"connector","registries_read":["memory/registry.json","capabilities/registry.json","sessions/registry.json"],"capability":"capability.qwen-execution-recovery.v1","runbook":"docs/QWEN_EXECUTION_SETUP.md","WSE":"docs/WORKING_STATE_ENGINE.md"}}
    (root/"results.json").write_text(json.dumps(out,indent=2,allow_nan=False))
    print(json.dumps(out,indent=2),flush=True)
if __name__=="__main__": main()
