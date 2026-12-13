"""Non-interventional collapse audit and constituent controls.
Instrumentation does not change selected tokens or state transitions.
Same accelerated generation settings as run 49174305238.
"""
import argparse,hashlib,json,time,math
from pathlib import Path
import torch
import rhythm_accelerated_math as am
from rhythm_long_math_lifetime import Session
from rhythm_whole_system import add_evidence,pick
from standard_math import SUFFIX,grade,check

def read_problem(shard,manifest):
    root=Path(manifest)
    m=json.loads((root/"manifest.json").read_text())
    name,index=[("math500",431),("gsm8k",1101)][shard]
    path=root/(name+".jsonl")
    assert hashlib.sha256(path.read_bytes()).hexdigest()==m[name]["sha256"]
    return name,index,[json.loads(l) for l in path.read_text().splitlines()][index]

def instrument():
    old_reset,old_pool=am.reset,am.pool
    out=Path("accelerated_math_results");out.mkdir(exist_ok=True)
    stream=(out/"region_audit.jsonl").open("w",buffering=1)
    def reset(sess,mode):
        old_reset(sess,mode)
        sess.audit=[dict(events=0,active_updates=0,public_updates=0,incoming_rms_sum=0.,delta_rms_sum=0.) for _ in sess.rings]
        for k,r in enumerate(sess.rings):
            original=r.update
            def wrapped(source,active,isolated,g,msg,original=original,r=r,k=k):
                before=r.s[:,-1].clone()
                original(source,active,isolated,g,msg)
                a=sess.audit[k];a["events"]+=1
                a["active_updates"]+=int(active.sum())
                a["public_updates"]+=int((active&~isolated).sum())
                a["incoming_rms_sum"]+=float(msg.float().square().mean().sqrt())
                a["delta_rms_sum"]+=float((r.s[:,-1]-before).square().mean().sqrt())
            r.update=wrapped
    def pool(sess,mode):
        zs,decision=old_pool(sess,mode)
        details=[];anchor=sess.rings[3].tok
        for k,(r,z) in enumerate(zip(sess.rings,zs)):
            p=z.float().softmax(-1);mean=p.mean(0)
            vals,ids=mean.topk(5)
            own={}
            add_evidence(own,r,z,1.,anchor,{})
            choice,score,margin,_=pick(own)
            a=sess.audit[k];n=max(a["events"],1)
            details.append(dict(model=r.name,choice=choice,choice_score=score,
               choice_margin=margin,collective_winner_support=own.get(decision["choice"],0.),
               raw_top=[(r.tok.decode([int(i)],clean_up_tokenization_spaces=False),float(v)) for v,i in zip(vals,ids)],
               regional_top=[r.tok.decode([int(i)],clean_up_tokenization_spaces=False) for i in p.argmax(-1)],
               mean_entropy=float(-(p*p.clamp_min(1e-30).log()).sum(-1).mean()),
               terminal_state_rms=float(r.s[:,-1].square().mean().sqrt()),
               events=a["events"],active_updates=a["active_updates"],public_updates=a["public_updates"],
               mean_incoming_rms=a["incoming_rms_sum"]/n,mean_state_delta_rms=a["delta_rms_sum"]/n))
            for key in a:a[key]=0 if key in ("events","active_updates","public_updates") else 0.
        record=dict(step=sess.emissions,ticks=sess.ticks,choice=decision["choice"],margin=decision["margin"],models=details)
        stream.write(json.dumps(record,allow_nan=False)+"\n")
        if sess.emissions%64==0:
            print("COLLAPSE_AUDIT",json.dumps(record,allow_nan=False),flush=True)
        return zs,decision
    am.reset=reset;am.pool=pool
    return stream

@torch.no_grad()
def individuals(shard,manifest,budget):
    torch.set_num_threads(2);check()
    name,index,row=read_problem(shard,manifest)
    out=Path("accelerated_math_results");out.mkdir(exist_ok=True)
    sess=Session(row["problem"]+SUFFIX,"routed",105)
    results=[]
    for r in sess.rings:
        r.model.to(torch.bfloat16)
        ids=r.tok(r.prefix,add_special_tokens=False,return_tensors="pt").input_ids
        started=time.perf_counter()
        try:
            z=r.model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),
               do_sample=False,max_new_tokens=budget,use_cache=True,max_time=1200,
               pad_token_id=r.tok.pad_token_id if r.tok.pad_token_id is not None else r.tok.eos_token_id)
            new=z[0,ids.shape[1]:];answer=r.tok.decode(new,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            eos=int(new[-1]) in r.eos if new.numel() else False
            result=dict(dataset=name,index=index,model=r.name,precision="bf16",
              output=answer,tokens=int(new.numel()),terminated=eos,
              finish_reason="eos" if eos else ("length" if new.numel()>=budget else "wall_time"),
              seconds=time.perf_counter()-started,**grade(answer,row["gold"]))
        except Exception as e:
            result=dict(dataset=name,index=index,model=r.name,error=repr(e))
        results.append(result)
        print("CONSTITUENT_CASE",json.dumps(result,allow_nan=False),flush=True)
        (out/"constituents.json").write_text(json.dumps(results,indent=2,allow_nan=False))
    assert any("error" not in r for r in results)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--shard",type=int,required=True)
    p.add_argument("--kind",choices=["audit","constituents"],required=True)
    p.add_argument("--manifest",required=True);p.add_argument("--budget",type=int,default=2048)
    a=p.parse_args()
    if a.kind=="audit":
        stream=instrument()
        try:am.main(a.shard,"static" if a.shard==0 else "routed","bf16",a.manifest,a.budget,525,105,12600)
        finally:stream.close()
    else:individuals(a.shard,a.manifest,a.budget)
