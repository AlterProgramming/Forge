"""Actual autoregressive generation from the collective 36-region system.
Gold-blind fixed readout; four matched arms. No code execution by model outputs.
"""
import argparse,json,hashlib,time,resource
from pathlib import Path
import torch
from qwen_463m_36region import Ring,load_small,model,tok,layer,runtime,weights,trace,P,cp,adapter_sha
from rhythm_readout_calibration import PROBES,MODELS
SYS="Follow the user's instructions precisely. Return only the requested answer, without explanation."
CASES=[
("arithmetic","Calculate 17+26. Return only the integer.","43",5),
("modulo","Return the smallest positive integer congruent to 3 modulo 4 and 2 modulo 5.","7",5),
("logic","All zogs are blue. No blue thing is round. Can a zog be round? Reply yes or no.","no",5),
("ordering","Rae arrived before Ana. Ana arrived before Bo. Who arrived last? Return the name.","Bo",6),
("counting","How many letter t characters occur in the word 'statistical'? Return only the integer.","3",5),
("reasoning","A 63-page document is split into sections of 8 pages each. How many sections are required? Return only the integer.","8",5),
("code","What is the result of Python len(set([2,3,2,5,3]))? Return only the integer.","3",5),
("retrieval","Records: A7 ready, B4 held, C2 ready. Return the exact ID of the held record.","B4",6),
("constraint","Return the words kiwi, fig, date in alphabetical order separated by commas with no spaces.","date,fig,kiwi",14),
("code","What does Python print with print('-'.join(['red','blue']))? Return only the output.","red-blue",10),
("structured","Return only a JSON object with fields ok (true) and n (7).",{"ok":True,"n":7},18),
("structured","Extract JSON with fields city and count from 'Lima has 12 entries'.",{"city":"Lima","count":12},18),
]
TOPO=[[k//3*3+(k%3-1)%3,k//3*3+(k%3+1)%3,(k+3)%6] for k in range(6)]
EOS="<END_OF_GENERATION>"
assert hashlib.sha256(cp.read_bytes()).hexdigest()=="9b7eccb86f0aaefdda8abae53329e4808371c508b2dcc3cde3e7a583c17c65fd"
def setup(r,prompt):
    r.prefix=r.tok.apply_chat_template([{"role":"system","content":SYS},{"role":"user","content":prompt}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    ids=r.model.generation_config.eos_token_id
    r.eos=set(ids if isinstance(ids,list) else [ids])
    if r.tok.eos_token_id is not None:r.eos.add(r.tok.eos_token_id)
    r.special=set(r.tok.all_special_ids)
    r.decode_cache={}
def initialize(r,continuation):
    r.ids=r.tok(r.prefix+continuation,add_special_tokens=False,return_tensors="pt").input_ids.repeat(6,1)
    saved={}
    def capture(mod,args,kwargs):saved.update(args=args,kwargs=kwargs.copy())
    hook=r.layer.register_forward_pre_hook(capture,with_kwargs=True)
    try:r.z=r.logits()
    finally:hook.remove()
    r.args,r.kw=saved["args"],saved["kwargs"]
    r.h0=(r.args[0] if r.args else r.kw["hidden_states"]).detach().clone()
    r.scale=r.h0.square().mean().sqrt().clamp_min(1e-5)
    r.s=torch.zeros_like(r.h0)
    assert torch.isfinite(r.z).all()
def canonical(r,i,anchor,anchor_cache):
    if i in r.decode_cache:return r.decode_cache[i]
    if i in r.eos:k=EOS
    elif i in r.special:k=None
    else:
        k=r.tok.decode([i],skip_special_tokens=False,clean_up_tokenization_spaces=False)
        if not k or "\ufffd" in k:k=None
        if k is not None:
            if k not in anchor_cache:
                ids=anchor.encode(k,add_special_tokens=False)
                anchor_cache[k]=len(ids)==1 and ids[0] not in anchor.all_special_ids and anchor.decode(ids,clean_up_tokenization_spaces=False)==k
            if not anchor_cache[k]:k=None
    r.decode_cache[i]=k
    return k
def add_evidence(pool,r,z,weight,anchor,anchor_cache):
    if weight<=0:return
    # Average regional distributions within a backbone before counting evidence.
    p=z.float().softmax(-1).mean(0)
    vals,ids=p.topk(64)
    for v,i in zip(vals.tolist(),ids.tolist()):
        k=canonical(r,i,anchor,anchor_cache)
        if k is not None:pool[k]=pool.get(k,0.)+float(v)*weight
def pick(pool):
    if not pool:return EOS,0.,0.,[]
    a=sorted(pool.items(),key=lambda q:(-q[1],q[0]))
    return a[0][0],a[0][1],a[0][1]-(a[1][1] if len(a)>1 else 0.),a[:5]
@torch.no_grad()
def generate(rings,mode,prompt,budget,cal):
    for r in rings:setup(r,prompt)
    anchor=rings[3].tok;anchor_cache={};out="";records=[];sync=0.
    for step in range(budget):
        started=time.perf_counter()
        use=[3] if mode=="single" else list(range(6))
        for k in use:initialize(rings[k],out)
        pool={}
        if mode=="single":
            add_evidence(pool,rings[3],rings[3].z,1.,anchor,anchor_cache)
        elif mode=="static":
            for k,r in enumerate(rings):add_evidence(pool,r,r.z,cal["static"][k],anchor,anchor_cache)
        else:
            for k,r in enumerate(rings):add_evidence(pool,r,r.z,cal["recurrent"][0][k],anchor,anchor_cache)
            r=rings[0];x=torch.tanh((r.h0[0,-1]@P)/r.scale)
            states,active,isolated,_=trace(x,False)
            for t in range(105):
                public=active[t]&~isolated[t]
                messages=[r.message(public) for r in rings]
                g=weights["gates"][(int(runtime["clock"])+t)%105].reshape(6).float()
                incoming=[sum(messages[n] for n in TOPO[k])/len(TOPO[k]) for k in range(6)]
                if mode=="disconnected":incoming=[torch.zeros_like(m) for m in incoming]
                # Reverse-order replay of a nontrivial tick, with exactly the same
                # prior messages. This verifies scheduler order invariance.
                check=step==0 and t==1
                if check:prev=[r.s.clone() for r in rings]
                for k,r in enumerate(rings):r.update(states[t],active[t],isolated[t],g,incoming[k])
                if check:
                    expected=[r.s.clone() for r in rings]
                    for k,r in enumerate(rings):r.s=prev[k]
                    for k in reversed(range(6)):rings[k].update(states[t],active[t],isolated[t],g,incoming[k])
                    sync=max(float((r.s-expected[k]).abs().max()) for k,r in enumerate(rings))
                    assert sync<1e-6,sync
                if t+1 in PROBES:
                    b=PROBES.index(t+1)
                    for k,r in enumerate(rings):add_evidence(pool,r,r.read(r.h0+.05*r.s),cal["recurrent"][b][k],anchor,anchor_cache)
        token,score,margin,top=pick(pool)
        records.append(dict(step=step,token=token,score=score,margin=margin,candidates=top,seconds=time.perf_counter()-started))
        print("EMIT",json.dumps(dict(mode=mode,step=step,token=token,seconds=records[-1]["seconds"])),flush=True)
        if token==EOS:break
        out+=token
    return dict(output=out,emitted_tokens=sum(r["token"]!=EOS for r in records),terminated=bool(records and records[-1]["token"]==EOS),trace=records,synchronization_max_error=sync)
def correct(output,gold):
    if isinstance(gold,dict):
        try:return json.loads(output)==gold
        except (ValueError,TypeError):return False
    return output.strip()==gold
@torch.no_grad()
def main(shard,calibration):
    start=time.perf_counter();out=Path("whole_system_results");out.mkdir(exist_ok=True)
    cal=json.loads(Path(calibration).read_text())
    assert cal["models"]==MODELS and cal["probes"]==PROBES and cal["calibration_examples"]==25
    rings=[Ring(model,tok,layer,MODELS[0],1001)]+[load_small(n,1001+k) for k,n in enumerate(MODELS[1:],1)]
    category,prompt,gold,budget=CASES[shard]
    result=dict(shard=shard,category=category,prompt=prompt,gold=gold,checkpoint_ticks=int(runtime["clock"]),checkpoint_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),adapter_sha256=adapter_sha,calibration_sha256=hashlib.sha256(Path(calibration).read_bytes()).hexdigest(),arms={},limitations=["new benchmark is small; no production qualification","calibration learned on digit-only prior tasks","top64 pooled probabilities approximate heterogeneous token alignment","fresh inherited recurrence for each emitted token; only generated prefix persists across tokens","no answer-specific filtering or external verifier"])
    for mode in ("single","static","disconnected","connected"):
        a=generate(rings,mode,prompt,budget,cal)
        a["correct"]=correct(a["output"],gold)
        result["arms"][mode]=a;result["seconds"]=time.perf_counter()-start
        result["peak_rss_mib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
        (out/"case.json").write_text(json.dumps(result,indent=2,allow_nan=False))
        print("WHOLE_CASE",json.dumps(dict(shard=shard,category=category,mode=mode,gold=gold,output=a["output"],correct=a["correct"],emitted_tokens=a["emitted_tokens"],terminated=a["terminated"],sync=a["synchronization_max_error"],seconds=sum(t["seconds"] for t in a["trace"]))),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--shard",type=int,required=True);p.add_argument("--calibration",required=True);a=p.parse_args();main(a.shard,a.calibration)
