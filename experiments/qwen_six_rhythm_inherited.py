"""Matched checkpoint transfer probe; actual frozen local-silence kernel.
One-way source trace -> Qwen bridge, not a trained or bidirectional alignment.
"""
import copy, hashlib, json, math, resource, sys, time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
sys.path.insert(0,str(Path("source/experiment").resolve()))
from oracle_kernel import forward as original_forward
torch.set_num_threads(2)
torch.manual_seed(512)
out=Path("six_inherited_results");out.mkdir(exist_ok=True)
start=time.perf_counter()
cp=Path("checkpoint/checkpoint.pt")
q=torch.load(cp,weights_only=True,map_location="cpu")
assert q["runtime"]["clock"]==463365000==q["step"]*105 and q["rate"]==0
weights=q["model"]; runtime=q["runtime"]
assert runtime["s"].numel()==24 and weights["gates"].shape[0]==105
for group in (weights,runtime):
    assert all(torch.isfinite(v).all() for v in group.values() if torch.is_tensor(v) and v.is_floating_point())
def arr(t):return t.detach().contiguous().numpy().copy()
def w(k):return arr(weights[k])
def trace(x,reset):
    st=copy.deepcopy(runtime)
    if reset:
        for k in ["s","h","hist","age","net","special_memory","cooldown","special_mailbox"]:
            st[k].zero_()
        st["last"]=None
        # Preserve phase and activity calibration; remove retained state/history.
    last=st["last"]
    draw=np.ones((105,6),np.float32)
    a=original_forward(arr(x),arr(st["s"]),arr(st["h"]).reshape(48),arr(st["hist"]),arr(st["age"]),arr(st["avg"]),int(st["clock"]),
      np.zeros((6,12),np.float32) if last is None else arr(last).reshape(6,12),last is not None,arr(st["net"]),
      *[w(k) for k in ("W","b","V","c","R","rb","gates")],
      w("generator.core.0.weight").T.copy(),w("generator.core.0.bias"),w("generator.core.2.weight").T.copy(),w("generator.core.2.bias"),
      w("generator.x.weight").T.copy(),w("generator.x.bias"),w("A"),w("ab"),True,np.zeros(4,np.float32),draw,draw,arr(st["cooldown"]),0.,True,arr(st["special_memory"]),arr(st["special_mailbox"]))
    tape=a[13]
    return torch.from_numpy(tape[8][33:].copy()),torch.from_numpy(tape[10].copy()),torch.from_numpy(tape[11].copy()),a[9].tolist()
name="Qwen/Qwen3-0.6B"
adapter=Path("models/qwen3-0.6b-communication-lora-v2")
adapter_sha=hashlib.sha256((adapter/"adapter_model.safetensors").read_bytes()).hexdigest()
assert adapter_sha=="4ea165d25f8e4e11f8a306ddee3d27558043051699e969cd13ad251db6e8143f"
tok=AutoTokenizer.from_pretrained(name)
model=PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(name,torch_dtype=torch.float32,attn_implementation="eager"),str(adapter)).eval().requires_grad_(False)
layer=model.get_base_model().model.layers[14]
gen=torch.Generator().manual_seed(817)
# Fixed random, shared, approximately orthogonal projections; no language targets in bridge.
P=torch.linalg.qr(torch.randn(1024,10,generator=gen)).Q
B=torch.linalg.qr(torch.randn(1024,4,generator=gen)).Q.T
periods=torch.tensor([3,5,7,3,5,7],dtype=torch.float32)
def rms(x):return x.square().mean(dim=(1,2)).sqrt().tolist()
def summarize(z,baseline,target):
    lp=z.log_softmax(-1); p=lp.exp()
    v,ix=p.topk(20,dim=-1)
    bp=baseline.softmax(-1)
    return dict(entropy=(-(p*lp).sum(-1)).tolist(),kl_from_baseline=(bp*(baseline.log_softmax(-1)-lp)).sum(-1).tolist(),
      target_probability=p[:,target].tolist(),top20=[[{"id":int(k),"token":tok.decode([int(k)]),"p":float(x)} for k,x in zip(ks,vs)] for ks,vs in zip(ix,v)])
@torch.no_grad()
def main():
    results=[]
    for pi,(prompt,answer) in enumerate([("The capital of France is"," Paris"),("The capital of Japan is"," Tokyo")]):
        ids=tok(prompt,return_tensors="pt").input_ids.repeat(6,1)
        target=tok.encode(answer,add_special_tokens=False)[0]
        saved={}
        def capture(mod,args,kwargs):saved.update(args=args,kwargs=kwargs.copy())
        hook=layer.register_forward_pre_hook(capture,with_kwargs=True)
        def logits():return model(input_ids=ids,use_cache=False).logits[:,-1,:].float()
        try:z=logits()
        finally:hook.remove()
        args,kw=saved["args"],saved["kwargs"]
        h0=(args[0] if args else kw["hidden_states"]).detach().clone()
        scale=h0.square().mean().sqrt().clamp_min(1e-5)
        def block(h):
            o=layer(h,*args[1:],**kw) if args else layer(**{**kw,"hidden_states":h})
            return o[0] if isinstance(o,(tuple,list)) else o
        def read(h):
            def inject(mod,a,k):
                return ((h,*a[1:]),k) if a else (a,{**k,"hidden_states":h})
            hook=layer.register_forward_pre_hook(inject,with_kwargs=True)
            try:return logits()
            finally:hook.remove()
        assert torch.equal(read(h0),z)
        x=torch.tanh((h0[0,-1]@P)/scale)
        traces={k:trace(x,k=="reset_checkpoint") for k in ("inherited_checkpoint","reset_checkpoint")}
        row=dict(prompt=prompt,target=answer,target_token_id=target,input_ids=ids[0].tolist(),source_input=x.tolist(),baseline=summarize(z,z,target),arms={})
        for arm in ["fresh_ring","inherited_checkpoint","reset_checkpoint"]:
            s=torch.zeros_like(h0); records=[]; probs=[z.softmax(-1).numpy()]
            if arm in traces:
                states,active,isolated,counts=traces[arm]
                # Preserve original trace as evidence. 105 source ticks computed, first 8 consumed.
                torch.save(dict(states=states,active=active,isolated=isolated,counts=counts),out/f"{pi}-{arm}-source.pt")
            for t in range(8):
                g=.1*((t%periods)+1)/periods
                bridge=torch.zeros_like(h0)
                if arm in traces:
                    # Bound projected source activity to avoid exploding raw residual magnitudes.
                    bridge=(torch.tanh(states[t]/4)@B)*math.sqrt(1024/4)*scale*.05
                    bridge=bridge[:,None,:].expand_as(h0)
                    public=active[t]&~isolated[t]
                    neighbor=(s.roll(1,0)*public.roll(1)[:,None,None]+s.roll(-1,0)*public.roll(-1)[:,None,None])*.5
                    neighbor=neighbor*public[:,None,None]
                    g=weights["gates"][(int(runtime["clock"])+t)%105].reshape(6).float()
                else:neighbor=(s.roll(1,0)+s.roll(-1,0))*.5
                h=h0+s+.25*neighbor+bridge
                d=block(h)-h
                d=d/d.square().mean(dim=(1,2),keepdim=True).sqrt().clamp_min(1e-6)*scale
                nxt=.99*s+g[:,None,None]*d
                if arm in traces:nxt=torch.where(active[t][:,None,None],nxt,s)
                s=nxt
                za=read(h0+.05*s)
                assert torch.isfinite(za).all()
                probs.append(za.softmax(-1).numpy())
                m=summarize(za,z,target);m.update(tick=t+1,state_rms=rms(s),bridge_rms=rms(bridge))
                if arm in traces:m.update(active=active[t].tolist(),isolated=isolated[t].tolist(),source_state=states[t].tolist())
                records.append(m)
            np.save(out/f"{pi}-{arm}-probabilities.npy",np.stack(probs))
            row["arms"][arm]=records
            print("SUMMARY",json.dumps(dict(prompt=prompt,arm=arm,ticks=[dict(tick=m["tick"],entropy=m["entropy"],kl=m["kl_from_baseline"],target_p=m["target_probability"],top1=[v[0] for v in m["top20"]]) for m in records])),flush=True)
        results.append(row)
    report=dict(checkpoint_ticks=runtime["clock"],checkpoint_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),source_artifact=16522559795,source_ref="e23e680d134968ad8eaf5b7717b45be8ce868f26",adapter_sha256=adapter_sha,source_runtime_keys=list(runtime),source_model_keys=list(weights),model=name,regions=6,ticks=8,token_emissions=0,projections_seed=817,readout_gain=.05,source_gain=.05,results=results,seconds=time.perf_counter()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,limitations=["one-way projected source trace; not bidirectional integration","reset retains clock, learned weights and avg calibration","two short completion prompts; first target token only","untrained projection; no claimed language improvement","source trace computes 105 ticks, only first 8 consumed; original checkpoint is immutable","not full WSE integration"])
    (out/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    torch.save(dict(input_projection=P,output_projection=B),out/"projection.pt")
    print("COMPLETE",json.dumps({k:v for k,v in report.items() if k!="results"}),flush=True)
if __name__=="__main__":main()
