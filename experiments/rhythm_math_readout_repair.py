"""Actual autoregressive generation from the collective 36-region system.
Gold-blind fixed readout; four matched arms. No code execution by model outputs.
"""
import argparse,json,hashlib,time,resource
from pathlib import Path
import torch
from qwen_463m_36region import Ring,load_small,model,tok,layer,runtime,weights,trace,P,cp,adapter_sha
from rhythm_readout_calibration import MODELS
PROBES=[0,1,3,5,7]
SYS="Solve the mathematical problem carefully. Explain your reasoning and put your final answer within \\boxed{}."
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
    generation_started=time.perf_counter()
    for step in range(budget):
        if time.perf_counter()-generation_started>7200:break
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
            for t in range(7):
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
    return dict(output=out,emitted_tokens=sum(r["token"]!=EOS for r in records),terminated=bool(records and records[-1]["token"]==EOS),finish_reason="eos" if records and records[-1]["token"]==EOS else ("length" if len(records)>=budget else "wall_time"),trace=records,synchronization_max_error=sync)
@torch.no_grad()
def native(r,prompt,budget):
    setup(r,prompt)
    ids=r.tok(r.prefix,add_special_tokens=False,return_tensors="pt").input_ids
    start=time.perf_counter()
    out=r.model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),max_new_tokens=budget,max_time=7200,do_sample=False,use_cache=True,pad_token_id=r.tok.pad_token_id if r.tok.pad_token_id is not None else r.tok.eos_token_id)
    generated=out[0,ids.shape[1]:]
    terminated=bool(len(generated) and int(generated[-1]) in r.eos)
    return dict(output=r.tok.decode(generated,skip_special_tokens=True),emitted_tokens=len(generated),terminated=terminated,finish_reason="eos" if terminated else ("length" if len(generated)>=budget else "wall_time"),trace=[],synchronization_max_error=None,native_cached_generation=True,seconds=time.perf_counter()-start)
def readout(mode,old):
    if mode=="legacy_connected":
        a=[old["recurrent"][old["probes"].index(t)] for t in PROBES]
        norm=sum(sum(row) for row in a)
        return dict(static=old["static"],recurrent=[[x/norm for x in row] for row in a])
    return dict(static=[1/6]*6,recurrent=[[1/(len(PROBES)*6)]*6 for _ in PROBES])
def main(shard,manifest,calibration,budget,mode):
    from standard_math import grade
    root=Path(manifest);m=json.loads((root/"manifest.json").read_text())
    # Reuse the exact failed precalculus problem and the first existing GSM8K item.
    name,index=[("math500",431),("gsm8k",m["gsm8k"]["smoke_indices"][0])][shard]
    path=root/(name+".jsonl")
    assert hashlib.sha256(path.read_bytes()).hexdigest()==m[name]["sha256"]
    row=[json.loads(l) for l in path.read_text().splitlines()][index]
    prompt=row["problem"]+"\nPlease reason step by step, and put your final answer within \\boxed{}."
    old=json.loads(Path(calibration).read_text())
    assert old["models"]==MODELS
    cal=readout(mode,old)
    if mode=="native":
        r=load_small(MODELS[3],1004)
        started=time.perf_counter();a=native(r,prompt,budget)
    else:
        rings=[Ring(model,tok,layer,MODELS[0],1001)]+[load_small(n,1001+k) for k,n in enumerate(MODELS[1:],1)]
        started=time.perf_counter();a=generate(rings,"connected" if mode=="legacy_connected" else mode,prompt,budget,cal)
    a.update(grade(a["output"],row["gold"]))
    a["seconds"]=time.perf_counter()-started
    out=Path("math_repair_results");out.mkdir(exist_ok=True)
    result=dict(dataset=name,index=index,id=row["id"],mode=mode,gold=row["gold"],protocol="greedy-nonthinking-explicit-reasoning-prompt-2048-cap",ticks_per_token=7 if mode in ("connected","disconnected","legacy_connected") else 0,max_tokens=budget,wall_cap_seconds=7200,readout=cal,checkpoint_ticks=int(runtime["clock"]),calibration_sha256=hashlib.sha256(Path(calibration).read_bytes()).hexdigest(),**a)
    (out/"case.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("REPAIR_CASE",json.dumps({k:v for k,v in result.items() if k not in ("trace","readout")}),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--shard",type=int,required=True);p.add_argument("--manifest",required=True);p.add_argument("--calibration",required=True);p.add_argument("--budget",type=int,default=2048);p.add_argument("--mode",choices=["native","static","disconnected","connected","legacy_connected"],required=True);a=p.parse_args();main(a.shard,a.manifest,a.calibration,a.budget,a.mode)
