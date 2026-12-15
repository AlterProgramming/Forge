"""One native-tick same-checkpoint regional transposition; fixed-prompt probe."""
import os, json, math, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL=os.environ.get("MODEL_ID","Qwen/Qwen3-4B")
OUT=Path("self_transposition_results"); OUT.mkdir(exist_ok=True)
torch.set_num_threads(2)
torch.manual_seed(20261215)
TASKS=[
 ("A train travels 48 km in 40 minutes. At the same speed how far in 25 minutes?", "30 km", "32 km"),
 ("A tank contains 36 liters. One third is removed, then one fourth of the remainder is removed. How much remains?", "18 liters","21 liters"),
 ("A rectangle has perimeter 42 and length 13. What is its area?", "104","117"),
 ("A price is reduced by 20 percent then increased by 25 percent. What is its final value relative to the original?", "100 percent","105 percent"),
]
def rms(x): return x.float().square().mean().sqrt().clamp_min(1e-12)
def unit(x): return x.float()/rms(x)
def tensor(o): return o[0] if isinstance(o,(tuple,list)) else o

@torch.inference_mode()
def main():
    t=time.perf_counter()
    tok=AutoTokenizer.from_pretrained(MODEL)
    model=AutoModelForCausalLM.from_pretrained(MODEL,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,attn_implementation="eager").eval().requires_grad_(False)
    layer_idx=3*len(model.model.layers)//4
    layer=model.model.layers[layer_idx]
    results=[]
    report=dict(model=MODEL,revision=getattr(model.config,"_commit_hash",None),layers=len(model.model.layers),layer=layer_idx,periods=[3,5],transfer_tick=10,donor_last_tick=9,followup_tick=15,load_seconds=time.perf_counter()-t,rows=results,limitations=["One shared frozen checkpoint; independent regional states, not independent weight copies.","Local centered decoder recurrence with fixed prefix; no inherited router, delay, generator or 463M-tick state.","Single additive direct same-layer innovation, not exchange of token text or full hidden state.","Synthetic state seed; fixed-prompt two-choice readout, not free generation or proof of compositional learning."])
    def save():
        report["seconds"]=time.perf_counter()-t
        (OUT/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
        print("SELF_TRANSPOSE",json.dumps(report),flush=True)
    def prompt(task,i):
        q,right,wrong=task
        a,b=(right,wrong) if i%2==0 else (wrong,right)
        return f"Solve the problem. Choose the correct option; respond with A or B only.\n{q}\nA. {a}\nB. {b}\nAnswer:"
    def tokens(s):
        return tok(s,return_tensors="pt",add_special_tokens=False)
    def score(logits,correct):
        p=logits.float().softmax(-1)
        ids={c:sorted({x[0] for v in [c," "+c] if len(x:=tok.encode(v,add_special_tokens=False))==1}) for c in ["A","B"]}
        assert ids["A"] and ids["B"] and not set(ids["A"])&set(ids["B"])
        pp={c:float(p[0,-1,ix].sum()) for c,ix in ids.items()}
        wrong="B" if correct=="A" else "A"
        return dict(correct_mass=pp[correct],wrong_mass=pp[wrong],log_odds=math.log(max(pp[correct],1e-30)/max(pp[wrong],1e-30)),top_token=tok.decode([int(p[0,-1].argmax())]))
    def anchor(text):
        box={}
        def pre(mod,args,kwargs):
            box["args"]=args;box["kwargs"]=dict(kwargs)
            box["h"]=(args[0] if args else kwargs["hidden_states"]).detach()
        def post(mod,args,out): box["y"]=tensor(out).detach()
        p=layer.register_forward_pre_hook(pre,with_kwargs=True)
        q=layer.register_forward_hook(post)
        try: out=model(**tokens(text),use_cache=False,logits_to_keep=1).logits
        finally:p.remove();q.remove()
        box["scale"]=rms(box["h"][:,-1:])
        box["d0"]=box["y"][:,-1:].float()-box["h"][:,-1:].float()
        box["base_logits"]=out
        box["text"]=text
        return box
    def changed(h,s):
        v=h.clone();v[:,-1:]=(v[:,-1:].float()+s).to(v.dtype);return v
    def local(a,s):
        h=changed(a["h"],s);args=a["args"];kw=dict(a["kwargs"])
        if args: args=(h,)+args[1:]
        else: kw["hidden_states"]=h
        y=tensor(layer(*args,**kw))[:,-1:].float()
        d=y-h[:,-1:].float()
        nxt=.99*s+.2*(d-a["d0"])
        return nxt*(.25*a["scale"]/rms(nxt)).clamp_max(1.)
    def read(a,s,correct):
        def patch(mod,args,kwargs):
            if args:return ((changed(args[0],s),)+args[1:],kwargs)
            kw=dict(kwargs);kw["hidden_states"]=changed(kw["hidden_states"],s);return args,kw
        h=layer.register_forward_pre_hook(patch,with_kwargs=True)
        try: return score(model(**tokens(a["text"]),use_cache=False,logits_to_keep=1).logits,correct)
        finally:h.remove()
    for i,task in enumerate(TASKS):
        a=anchor(prompt(task,i));b=anchor(prompt(TASKS[(i+1)%len(TASKS)],(i+1)%2))
        correct="A" if i%2==0 else "B"
        shape=a["h"][:,-1:].shape
        gen=torch.Generator().manual_seed(1000+i)
        seed=unit(torch.randn(shape,generator=gen))
        recv=.08*a["scale"]*unit(torch.randn(shape,generator=gen))
        source0=.08*a["scale"]*seed
        donor=source0.clone();wrong=.08*b["scale"]*seed
        # Counterfactual donor uses same seed and frequency but different problem.
        for tick in range(1,10):
            if tick%3==0: donor=local(a,donor);wrong=local(b,wrong)
            if tick%5==0: recv=local(a,recv)
        magnitude=rms(donor)
        random=unit(torch.randn(shape,generator=gen))*magnitude
        # Match injected RMS exactly for all nonzero donor arms.
        arms={"sham":torch.zeros_like(donor),"same_problem_tick9":donor,
              "wrong_problem_tick9":unit(wrong)*magnitude,
              "same_problem_tick0":unit(source0)*magnitude,
              "random_equal_rms":random,
              "receiver_own_equal_rms":unit(recv)*magnitude}
        row=dict(task=i,prompt=a["text"],correct=correct,base=score(a["base_logits"],correct),
                 pre_transfer=read(a,recv,correct),donor_tick9_rms=float(magnitude/a["scale"]),
                 donor_change=float(rms(donor-source0)/a["scale"]),
                 wrong_source_cos=float(torch.nn.functional.cosine_similarity(donor.flatten(),wrong.flatten(),dim=0)),arms={})
        sham10=local(a,recv);sham15=local(a,sham10)
        for name,msg in arms.items():
            state10=local(a,recv+msg)
            state15=local(a,state10)
            row["arms"][name]={"tick10":read(a,state10,correct),"tick15":read(a,state15,correct),
                 "injected_rms":float(msg.square().mean().sqrt()/a["scale"]),
                 "state_difference_tick10":float((state10-sham10).square().mean().sqrt()/a["scale"]),
                 "state_difference_tick15":float((state15-sham15).square().mean().sqrt()/a["scale"])}
        results.append(row);save()
    for row in results:
        for name,arm in row["arms"].items():
            for tick in ["tick10","tick15"]:
                arm[tick]["delta_log_odds_vs_sham"]=arm[tick]["log_odds"]-row["arms"]["sham"][tick]["log_odds"]
    report["summary"]={name:{tick:sum(row["arms"][name][tick]["delta_log_odds_vs_sham"] for row in results)/len(results) for tick in ["tick10","tick15"]} for name in results[0]["arms"]}
    save()
if __name__=="__main__":main()
