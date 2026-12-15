"""Noise-trained same-checkpoint tick communication, with a frozen 4B backbone."""
import os,json,time,random,math
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer,AutoModelForCausalLM

MODE=os.environ.get("TRANSFER_MODE","anchor_delta")
assert MODE in ("anchor_delta","tick_delta")
OUT=Path("relative_innovation_results");OUT.mkdir(exist_ok=True)
torch.set_num_threads(2)
torch.manual_seed(123)
def rms(x): return x.float().square().mean().clamp_min(1e-24).sqrt()
def unit(x): return x.float()/rms(x)
def unpack(o): return o[0] if isinstance(o,(tuple,list)) else o
def noise(x,fraction,g):
    return x+fraction*rms(x)*unit(torch.randn(x.shape,generator=g))
def examples():
    rows=[]
    # Same families, disjoint numerical instances; no answer in donor prompt.
    for i in range(6):
        n=60+12*i; a=2+i
        rows.append((f"A tank has {n} liters. Half is removed, then one third of what remains is removed. How many liters remain?",str(n//3),str(n//2),"tank",i))
        rows.append((f"What is the remainder of {a} to the power {7+i} modulo 11?",str(pow(a,7+i,11)),str((pow(a,7+i,11)+3)%11),"mod",i))
        rows.append((f"A rectangle has length {a+7} and perimeter {2*(a+7+2*a)}. What is its area?",str((a+7)*2*a),str((a+7)*(2*a+1)),"area",i))
    return rows

class Port(torch.nn.Module):
    def __init__(self,d):
        super().__init__()
        # Train only an existing-width residual communication transform.
        self.down=torch.nn.Linear(d,8,bias=False)
        self.up=torch.nn.Linear(8,d,bias=False)
        torch.nn.init.normal_(self.down.weight,std=d**-.5)
        torch.nn.init.zeros_(self.up.weight)
    def forward(self,x):
        # Input is already a dimensionless relative difference. Never unit-normalize.
        y=x+.5*self.up(torch.tanh(self.down(x)))
        return y*(.25/rms(y)).clamp_max(1.)

def main():
    start=time.perf_counter()
    model_id=os.environ.get("MODEL_ID","Qwen/Qwen3-4B")
    tok=AutoTokenizer.from_pretrained(model_id)
    model=AutoModelForCausalLM.from_pretrained(model_id,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,attn_implementation="eager").eval().requires_grad_(False)
    layers=model.model.layers
    idx=3*len(layers)//4; layer=layers[idx]
    ids=[tok.encode(" "+c,add_special_tokens=False) for c in "AB"]
    assert all(len(x)==1 for x in ids) and ids[0]!=ids[1],ids
    ids=[x[0] for x in ids]
    report=dict(transfer_mode=MODE,normalization="divide by donor anchor RMS; multiply by receiver anchor RMS; cap only",model=model_id,revision=getattr(model.config,"_commit_hash",None),layer=idx,periods=[3,5],transfer_tick=10,followup_tick=15,objective="CE plus matched-vs-wrong same-family margin at tick15",train_indices=[0,1,2,3],test_indices=[4,5],noise_levels=[0.,.25],train_rows=[],test_rows=[],limitations=["One shared frozen checkpoint; train only rank-8 residual port.","Donor uses generated open-ended reasoning, not answer labels; scratch can contain the numerical answer.","Fixed-prompt A/B conditional probability, both label orders. Small synthetic within-family holdout, not generalization to new task families.","Centered local recurrence, not full inherited lifetime router. Noise is relative RMS per donor update. Anchor-delta mode transfers the accumulated anchor-relative residual; tick-delta mode transfers the last update increment including noise. Initial seed and learned port use upper RMS caps only; no forced magnitude."])
    def save():
        report["seconds"]=time.perf_counter()-start
        (OUT/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
        print("NOISY_PROGRESS",len(report["train_rows"]),len(report["test_rows"]),flush=True)
    def tokens(s):return tok(s,return_tensors="pt",add_special_tokens=False)
    @torch.no_grad()
    def anchor(text):
        a={}
        def pre(mod,args,kw):
            a["args"]=args;a["kw"]=dict(kw)
            a["h"]=(args[0] if args else kw["hidden_states"]).detach()
        def post(mod,args,out):a["y"]=unpack(out).detach()
        p=layer.register_forward_pre_hook(pre,with_kwargs=True);q=layer.register_forward_hook(post)
        try: z=model(**tokens(text),use_cache=False,logits_to_keep=1).logits[0,-1,ids].float()
        finally:p.remove();q.remove()
        a["scale"]=rms(a["h"][:,-1:]);a["d0"]=a["y"][:,-1:].float()-a["h"][:,-1:].float()
        a["base"]=z
        return a
    def changed(a,s):
        h=a["h"]
        return torch.cat((h[:,:-1],(h[:,-1:].float()+s).to(h.dtype)),dim=1)
    def call(k,a,h):
        args=a["args"];kw=dict(a["kw"])
        if args:args=(h,)+args[1:]
        else:kw["hidden_states"]=h
        return unpack(layers[k](*args,**kw))
    def local(a,s):
        h=changed(a,s);y=call(idx,a,h)[:,-1:].float()
        nxt=.99*s+.2*(y-h[:,-1:].float()-a["d0"])
        return nxt*(.25*a["scale"]/rms(nxt)).clamp_max(1.)
    def read(a,s):
        h=changed(a,s)
        for k in range(idx,len(layers)):h=call(k,a,h)
        h=model.model.norm(h[:,-1:])[0,0]
        w=model.lm_head.weight[ids]
        bias=getattr(model.lm_head,"bias",None)
        return F.linear(h,w,None if bias is None else bias[ids]).float()
    def evaluate(a,s,target):
        z=read(a,s);p=z.softmax(-1)
        return dict(prob=float(p[target]),log_odds=float(z[target]-z[1-target]),correct=bool(z.argmax()==target))
    @torch.no_grad()
    def donor(q):
        stem="Problem: "+q+"\nWork out the intermediate calculations.\nReasoning:"
        x=tokens(stem)
        out=model.generate(**x,max_new_tokens=16,do_sample=False,pad_token_id=tok.eos_token_id,use_cache=True)
        scratch=tok.decode(out[0,x["input_ids"].shape[1]:],skip_special_tokens=True)
        a=anchor(stem+"\nAnswer:")
        b=anchor(stem+scratch+"\nAnswer:")
        seed=b["h"][:,-1:].float()-a["h"][:,-1:].float()
        seed=seed*(.25*a["scale"]/rms(seed)).clamp_max(1.)
        return a,seed,scratch
    @torch.no_grad()
    def evolve(d,n,seed):
        a,s,_=d;g=torch.Generator().manual_seed(seed)
        for t in (3,6,9):
            previous=s
            s=local(a,noise(s,n,g))
        delta=s if MODE=="anchor_delta" else s-previous
        return delta/a["scale"]
    def receiver(row,order):
        q,correct,wrong,_,_=row
        a,b=(correct,wrong) if order==0 else (wrong,correct)
        return anchor(f"Solve the problem. Choose A or B only.\n{q}\nA. {a}\nB. {b}\nAnswer:")
    def propagate(a,v):
        zero=torch.zeros_like(a["h"][:,-1:],dtype=torch.float32)
        s5=local(a,zero);s10=local(a,s5+v);s15=local(a,s10)
        return s10,s15
    rows=examples();ds=[];recs=[]
    with torch.no_grad():
        for i,row in enumerate(rows):
            ds.append(donor(row[0]))
            recs.append([receiver(row,j) for j in (0,1)])
            print("ANCHOR",i,row[3],row[4],flush=True)
        a=recs[0][0];zero=torch.zeros_like(a["h"][:,-1:],dtype=torch.float32)
        error=float((read(a,zero)-a["base"]).abs().max())
        report["suffix_equivalence_max_logit_error"]=error
        assert error<=.25,("suffix mismatch",error)
    d=ds[0][1].shape[-1]
    report["trainable_parameters_per_port"]=16*d
    with torch.no_grad():
        for regime in ("clean","noisy"):
            assert torch.count_nonzero(Port(d)(torch.zeros_like(ds[0][1])))==0
        # Exact zero-difference channel; no bias or absolute state transmission.
        report["zero_message_check"]=True
    train=[i for i,r in enumerate(rows) if r[4]<4];test=[i for i,r in enumerate(rows) if r[4]>=4]
    ports={}
    for regime,n in [("clean",0.),("noisy",.25)]:
        torch.manual_seed(92)
        port=Port(d);opt=torch.optim.AdamW(port.parameters(),lr=.001,weight_decay=.01)
        ports[regime]=port
        for epoch in range(2):
            order=train[:];random.Random(800+epoch).shuffle(order)
            for i in order:
                v=evolve(ds[i],n,10000+epoch*100+i)
                opt.zero_grad();loss=0.
                # A matched sender must outperform a same-family, different-instance
                # sender at equal RMS. Alternate answer order across epochs.
                target=(epoch+i)%2
                candidates=[j for j in train if j!=i and rows[j][3]==rows[i][3]]
                wrong=candidates[(epoch+i)%len(candidates)]
                w=evolve(ds[wrong],n,10000+epoch*100+i)
                a=recs[i][target]
                m=a["scale"]
                # Match the wrong-donor control norm only; never normalize the real message.
                w=w*(rms(v)/rms(w))
                _,s15=propagate(a,m*port(v))
                _,w15=propagate(a,m*port(w))
                z=read(a,s15);zw=read(a,w15)
                margin=z[target]-z[1-target]
                wrong_margin=zw[target]-zw[1-target]
                y=torch.tensor([target])
                l=F.cross_entropy(z[None],y)+F.softplus(.25-(margin-wrong_margin))
                l=l+.02*(port(v)-v).square().mean()
                l.backward();loss=float(l.detach())
                report.setdefault("training_specificity",[]).append(dict(regime=regime,epoch=epoch,task=i,wrong=wrong,order=target,matched_margin=float(margin.detach()),wrong_margin=float(wrong_margin.detach())))
                grad=float(torch.nn.utils.clip_grad_norm_(port.parameters(),1.))
                opt.step()
                report["train_rows"].append(dict(regime=regime,epoch=epoch,task=i,loss=loss,grad_norm=grad))
                print("TRAIN",regime,epoch,i,loss,grad,flush=True)
                save()
        torch.save(port.state_dict(),OUT/(regime+"_port.pt"))
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    with torch.no_grad():
        for i in test:
            # Different numeric instance of same family, also held out.
            wrong=next(j for j in test if rows[j][3]==rows[i][3] and j!=i)
            for n in (0.,.25):
                seed=20000+i
                v=evolve(ds[i],n,seed);w=evolve(ds[wrong],n,seed)
                random_v=unit(torch.randn(v.shape,generator=torch.Generator().manual_seed(seed)))*rms(v)
                w_natural=w
                w=w*(rms(v)/rms(w))
                for target in (0,1):
                    a=recs[i][target];m=a["scale"]
                    arms={"sham":torch.zeros_like(v),"untrained":m*v,"untrained_wrong":m*w,"untrained_wrong_natural":m*w_natural,
                          "clean_trained":m*ports["clean"](v),"noisy_trained":m*ports["noisy"](v),
                          "noisy_trained_wrong":m*ports["noisy"](w),"noisy_trained_wrong_natural":m*ports["noisy"](w_natural),
                          "noisy_trained_random":m*ports["noisy"](random_v)}
                    row=dict(task=i,family=rows[i][3],noise=n,order=target,relative_donor_rms=float(rms(v)),relative_wrong_natural_rms=float(rms(w_natural)),arms={})
                    for name,msg in arms.items():
                        s10,s15=propagate(a,msg)
                        row["arms"][name]={"tick10":evaluate(a,s10,target),"tick15":evaluate(a,s15,target),"relative_injected_rms":float(msg.square().mean().sqrt()/a["scale"])}
                    report["test_rows"].append(row);save()
        report["summary"]={}
        for n in (0.,.25):
            rr=[r for r in report["test_rows"] if r["noise"]==n]
            report["summary"][str(n)]={}
            for name in rr[0]["arms"]:
                report["summary"][str(n)][name]={}
                for tick in ("tick10","tick15"):
                    vals=[r["arms"][name][tick] for r in rr]
                    report["summary"][str(n)][name][tick]=dict(
                        mean_probability=sum(x["prob"] for x in vals)/len(vals),
                        mean_delta_log_odds=sum(x["log_odds"]-r["arms"]["sham"][tick]["log_odds"] for x,r in zip(vals,rr))/len(vals),
                        correct=sum(x["correct"] for x in vals),n=len(vals))
    save()
    print("NOISY_RESULT",json.dumps(report["summary"]),flush=True)
if __name__=="__main__":main()
