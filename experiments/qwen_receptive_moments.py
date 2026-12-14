"""Sparse single-pulse recipient-fork experiment with frozen-readout gates.
The sender is fixed at its native initial state across all fork times.
No training, answer-directed updates, or new model parameters.
"""
import os, json, math, time, argparse
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(4)
torch.manual_seed(42)
NAME="Qwen/Qwen3-0.6B"
LAYER=14
EPS=.02
CAL=[(1,5),(1,6),(2,5),(2,6),(3,5),(3,6),(5,1),(6,2)]
TEST=[(a,b) for b in (1,2,3,4) for a in (1,2,3,4)]
CANDIDATES=("equation","compact","line","fewshot","chat","chat_answer","chat_is")
MOMENTS=(0,2,4,8,16,32,64,128)
HORIZONS=(0,1,2,4,8,16,32)
ROOT=Path("receptive_results")
ROOT.mkdir(exist_ok=True)

def write(path,data):
    (ROOT/path).write_text(json.dumps(data,indent=2,allow_nan=False))

def log(tag,data):
    print(tag,json.dumps(data,allow_nan=False),flush=True)

class Frozen:
    def __init__(self,revision=None):
        self.model=AutoModelForCausalLM.from_pretrained(NAME,revision=revision,torch_dtype=torch.float32,
            attn_implementation="eager").eval().requires_grad_(False)
        self.tok=AutoTokenizer.from_pretrained(NAME,revision=revision)
        self.layer=self.model.model.layers[LAYER]
        self.revision=self.model.config._commit_hash
        self.rotary={}
        self.digits={}
        for d in range(10):
            ids=set()
            for prefix in (""," ","\n"):
                enc=self.encode(prefix+str(d))
                for token in enc[-1:]:
                    if self.tok.decode([token]).strip()==str(d):ids.add(token)
            assert ids,(d,"no single digit token")
            self.digits[d]=sorted(ids)
        assert len(set(x for v in self.digits.values() for x in v))==sum(map(len,self.digits.values()))
        self.token_digit={x:d for d,v in self.digits.items() for x in v}
    def encode(self,s):
        return self.tok(s,add_special_tokens=False).input_ids
    def prompt(self,c,a,b):
        if c=="equation":s=f"{a} + {b} = "
        elif c=="compact":s=f"{a}+{b}="
        elif c=="line":s=f"A = {a}\nB = {b}\nA + B = "
        elif c=="fewshot":s=f"5 + 2 = 7\n4 + 5 = 9\n{a} + {b} = "
        else:
            user=f"Calculate {a} + {b}. Respond with only the resulting single digit."
            s=self.tok.apply_chat_template([{"role":"user","content":user}],tokenize=False,
                    add_generation_prompt=True,enable_thinking=False)
            if c=="chat_answer":s+="Answer: "
            elif c=="chat_is":s+="The answer is "
        return self.encode(s)
    def wrong(self,a,b):
        # Fixed permutation on the evaluation domain; calibration only needs distinct alternatives.
        return a%4+1 if 1<=a<=4 else (a+1)%7+1
    def variants(self,c,missing,pairs):
        forms={
          "full":[(a,b) for a,b in pairs],
          "receiver":[(missing,b) for a,b in pairs],
          "donor":[(a,missing) for a,b in pairs],
          "wrong":[(self.wrong(a,b),missing) for a,b in pairs],
          "neutral":[(missing,missing) for a,b in pairs]}
        encoded={k:[self.prompt(c,a,b) for a,b in values] for k,values in forms.items()}
        lengths={len(x) for rows in encoded.values() for x in rows}
        if len(lengths)!=1:return None
        return {k:torch.tensor(v,dtype=torch.long) for k,v in encoded.items()}
    @torch.inference_mode()
    def hidden(self,ids):
        return torch.cat([self.model(input_ids=q,use_cache=False,output_hidden_states=True,logits_to_keep=1)
                    .hidden_states[LAYER].float().clone() for q in ids.split(8)],0)
    @torch.inference_mode()
    def read(self,ids,state=None):
        out=[]
        for j in range(0,len(ids),8):
            x=ids[j:j+8]
            hook=None
            if state is not None:
                v=state[j:j+8]
                def inject(mod,args,kwargs):
                    if args:return (v,*args[1:]),kwargs
                    return args,{**kwargs,"hidden_states":v}
                hook=self.layer.register_forward_pre_hook(inject,with_kwargs=True)
            try:
                z=self.model(input_ids=x,use_cache=False,logits_to_keep=1).logits[:,-1,:].float()
                out.append(z.softmax(-1))
            finally:
                if hook is not None:hook.remove()
        return torch.cat(out,0)
    @staticmethod
    def rms(x):
        return x.square().mean(dim=(-2,-1),keepdim=True).sqrt()
    def norm(self,x,target):
        return x*target/self.rms(x).clamp_min(1e-12)
    @torch.inference_mode()
    def advance(self,x,target):
        out=[]
        for q in x.split(32):
            B,T,D=q.shape
            key=(B,T)
            if key not in self.rotary:
                pos=torch.arange(T).unsqueeze(0).expand(B,-1)
                mask=torch.full((B,1,T,T),float("-inf")).triu(1)
                pe=self.model.model.rotary_emb(q,pos)
                self.rotary[key]=(pos,mask,pe)
            pos,mask,pe=self.rotary[key]
            y=self.layer(q,attention_mask=mask,position_ids=pos,use_cache=False,position_embeddings=pe)
            y=y[0] if isinstance(y,(tuple,list)) else y
            out.append(self.norm(y.float(),target))
        return torch.cat(out,0)
    def scores(self,p,pairs):
        mass=torch.stack([p[:,self.digits[d]].sum(-1) for d in range(10)],-1)
        results=[]
        for i,(a,b) in enumerate(pairs):
            y=a+b;w=self.wrong(a,b)+b
            assert 0<=y<=9 and y!=w,(a,b,y,w)
            true=float(mass[i,y])
            alt=float(mass[i,w]) if 0<=w<=9 else None
            top=int(p[i].argmax())
            results.append(dict(a=a,b=b,target=y,wrong_target=w,prob=true,
                alternative_prob=alt,margin=math.log(max(true,1e-30))-math.log(max(alt,1e-30)) if alt is not None else None,
                digit_top=int(mass[i].argmax()),token_top=self.token_digit.get(top,-1),
                token_text=self.tok.decode([top]),all_digit_mass=float(mass[i].sum()),
                donor_copy_probability=float(mass[i,a]),receiver_copy_probability=float(mass[i,b])))
        return results
    def summarize(self,rows):
        return dict(n=len(rows),correct_token=sum(r["token_top"]==r["target"] for r in rows),
            correct_digit=sum(r["digit_top"]==r["target"] for r in rows),
            mean_target_probability=sum(r["prob"] for r in rows)/len(rows),
            mean_digit_mass=sum(r["all_digit_mass"] for r in rows)/len(rows),
            mean_margin=sum(r["margin"] for r in rows if r["margin"] is not None)/max(1,sum(r["margin"] is not None for r in rows)))
    def gate(self,s):
        return s["correct_token"]>=math.ceil(.8*s["n"]) and s["mean_target_probability"]>=.10

@torch.inference_mode()
def calibrate(f):
    rows=[]
    for c in CANDIDATES:
        valid_variant=None
        for missing in ("?","0"):
            v=f.variants(c,missing,CAL)
            # Only structural shape checks on evaluation examples; no evaluation scores used to choose template.
            if v is not None and f.variants(c,missing,TEST) is not None:
                valid_variant=(missing,v);break
        if valid_variant is None:
            log("CALIBRATION_SKIP",dict(candidate=c,reason="incompatible token shapes"));continue
        missing,v=valid_variant
        h=f.hidden(v["full"])
        r=f.hidden(v["receiver"])
        target=r.square().mean().sqrt()
        native=f.read(v["full"])
        injected=f.read(v["receiver"],h)
        error=float((native-injected).abs().max())
        assert error<2e-4,(c,error,"unmodified injection not equivalent")
        normalized=f.read(v["receiver"],f.norm(h,target))
        raw=f.summarize(f.scores(native,CAL))
        norm=f.summarize(f.scores(normalized,CAL))
        row=dict(candidate=c,missing=missing,sequence_length=int(v["full"].shape[1]),
                 native=raw,normalized=norm,injection_max_probability_error=error,
                 gate=f.gate(raw) and f.gate(norm))
        rows.append(row);log("CALIBRATION",row)
    if not rows:
        selected=None
    else:
        selected=max(rows,key=lambda x:(x["gate"],min(x["native"]["correct_token"],x["normalized"]["correct_token"]),
                 min(x["native"]["mean_target_probability"],x["normalized"]["mean_target_probability"])))
    gate=bool(selected and selected["gate"])
    write("calibration.json",dict(model=NAME,revision=f.revision,calibration_pairs=CAL,
        evaluation_pairs=TEST,candidates=rows,selected=selected,gate=gate,
        criteria="At least 80% correct unrestricted next tokens and mean target probability >= .10 both natively and after normalized injection."))
    log("CALIBRATION_COMPLETE",dict(gate=gate,selected=selected,revision=f.revision))
    if os.getenv("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"],"a") as o:
            o.write("valid="+str(gate).lower()+"\n")
            o.write("revision="+str(f.revision)+"\n")
            if selected:
                o.write("candidate="+selected["candidate"]+"\n")
                o.write("missing="+selected["missing"]+"\n")

@torch.inference_mode()
def fork(f,c,missing,tick):
    start=time.perf_counter()
    v=f.variants(c,missing,TEST)
    assert v is not None
    N=len(TEST)
    h={k:f.hidden(x) for k,x in v.items()}
    target=h["receiver"].square().mean().sqrt()
    native=f.read(v["full"])
    injected=f.read(v["receiver"],h["full"])
    injection_error=float((native-injected).abs().max())
    assert injection_error<2e-4,injection_error
    raw=f.summarize(f.scores(native,TEST))
    norm={k:f.norm(x,target) for k,x in h.items()}
    normed=f.summarize(f.scores(f.read(v["receiver"],norm["full"]),TEST))
    heldout_valid=f.gate(raw) and f.gate(normed)
    log("HELDOUT_ORACLE",dict(fork_tick=tick,native=raw,normalized=normed,
        gate=heldout_valid,injection_error=injection_error))
    # A single independent recipient lifetime and independent full-information oracle.
    root=torch.cat([norm["receiver"],norm["full"]],0)
    for _ in range(tick):root=f.advance(root,target)
    b,oracle=root.split(N)
    # Identical fixed sender states are used for every recipient age.
    def matched(direction):
        return EPS*target*direction/f.rms(direction).clamp_min(1e-12)
    deltas={
        "correct":matched(norm["donor"]-b),
        "wrong":matched(norm["wrong"]-b),
        "neutral":matched(norm["neutral"]-b),
        "random_17":matched(torch.randn(b.shape,generator=torch.Generator().manual_seed(17))),
        "random_53":matched(torch.randn(b.shape,generator=torch.Generator().manual_seed(53)))}
    for k,d in deltas.items():
        assert torch.allclose(f.rms(d),torch.full_like(f.rms(d),float(EPS*target)),rtol=1e-5,atol=1e-7),(k,"unequal pulse norm")
    names=["isolated","correct","wrong","neutral","random_17","random_53","oracle"]
    state=torch.cat([b]+[b+deltas[k] for k in names[1:-1]]+[oracle],0)
    # All branches develop without any further communication.
    # Read each branch via the same original frozen downstream layers.
    report=dict(model=NAME,revision=f.revision,layer=LAYER,template=c,missing=missing,fork_tick=tick,
        pulse_rms_fraction=EPS,target_rms=float(target),heldout_oracle_gate=heldout_valid,
        heldout_native=raw,heldout_normalized=normed,injection_max_probability_error=injection_error,
        evaluation_pairs=TEST,records=[],limitations=[
        "two identical Qwen regions; fixed native sender; not a heterogeneous six-model lifetime",
        "equal RMS pulse, not equal content; interpolation direction normalized to 2% of initial recipient RMS",
        "random directions isotropic, neutral donor controls shared prompt structure",
        "only one arithmetic task family and 16 examples; selected prompt calibrated on separate examples",
        "time-matched oracle must remain valid to support a negative functional interpretation",
        "recipient and oracle states repeatedly pass through one frozen layer with per-example RMS normalization",
        "causal effects do not by themselves establish computation acquisition or productive succession"])
    for k in range(max(HORIZONS)+1):
        if k:state=f.advance(state,target)
        if k not in HORIZONS:continue
        chunks=dict(zip(names,state.split(N)))
        rows={a:f.scores(f.read(v["receiver"],s),TEST) for a,s in chunks.items()}
        summary={a:f.summarize(r) for a,r in rows.items()}
        oracle_valid=heldout_valid and f.gate(summary["oracle"])
        gain={a:float((f.rms(s-chunks["isolated"])/(EPS*target)).mean()) for a,s in chunks.items() if a in deltas}
        contrasts={}
        for a in ("isolated","wrong","neutral","random_17","random_53"):
            diffs=[r["margin"]-q["margin"] for r,q in zip(rows["correct"],rows[a])]
            prob=[r["prob"]-q["prob"] for r,q in zip(rows["correct"],rows[a])]
            contrasts[a]=dict(mean_margin_advantage=sum(diffs)/N,mean_probability_gain=sum(prob)/N,
                cases_margin_positive=sum(x>0 for x in diffs),cases_probability_positive=sum(x>0 for x in prob),
                original_half_margin=sum(diffs[:8])/8,additional_half_margin=sum(diffs[8:])/8)
        compact=dict(fork_tick=tick,horizon=k,absolute_tick=tick+k,oracle_gate=oracle_valid,
                     arms=summary,amplification=gain,correct_vs=contrasts)
        report["records"].append(dict(**compact,rows=rows))
        write("fork.json",report)
        log("RECEPTIVITY",compact)
    report["seconds"]=time.perf_counter()-start
    write("fork.json",report)
    log("FORK_COMPLETE",dict(fork_tick=tick,seconds=report["seconds"],checkpoints=len(report["records"]),
        valid_oracle_checkpoints=sum(x["oracle_gate"] for x in report["records"])))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--calibrate",action="store_true")
    p.add_argument("--fork",type=int,choices=MOMENTS)
    p.add_argument("--candidate",choices=CANDIDATES)
    p.add_argument("--missing",choices=("?","0"))
    p.add_argument("--revision")
    args=p.parse_args()
    f=Frozen(args.revision)
    if args.calibrate:calibrate(f)
    else:
        assert args.fork is not None and args.candidate and args.missing and args.revision
        fork(f,args.candidate,args.missing,args.fork)
