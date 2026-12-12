"""Held-out non-addition tasks; matched communication on/off, identical readout.
Each label is a single digit. Cases are declared before execution.
"""
import argparse,hashlib,json,time,resource
from pathlib import Path
import torch
from qwen_463m_36region import Ring,load_small,model,tok,layer,runtime,weights,trace,P,cp,adapter_sha
from rhythm_commitment import evaluate,aggregate
CASES=[
("modulo","What is the remainder when 29 is divided by 7? Reply with one digit.",1),
("modulo","What is the remainder when 37 is divided by 6? Reply with one digit.",1),
("multiplication","What is 3 times 2 minus 1? Reply with one digit.",5),
("multiplication","What is 2 times 4 minus 5? Reply with one digit.",3),
("order","Mia is older than Eli. Eli is older than Zoe. Who is youngest? 0=Mia, 1=Eli, 2=Zoe. Reply with the digit.",2),
("order","Box 5 is heavier than box 2. Box 2 is heavier than box 8. Which box is heaviest? Reply with its digit.",5),
("binding","A maps to 7, B maps to 3, C maps to 9. What digit does B map to? Reply with one digit.",3),
("binding","The code for red is 4, blue is 8, green is 6. What is the code for green? Reply with one digit.",6),
("counting","How many letter a characters are in banana? Reply with one digit.",3),
("counting","How many letter s characters are in Mississippi? Reply with one digit.",4),
("logic","Every square has four sides. A triangle is not a square. Does it follow that every triangle has four sides? 0=no, 1=yes. Reply with one digit.",0),
("logic","All the keys are metal. This object is a key. Is it metal? 0=no, 1=yes. Reply with one digit.",1),
]
assert len(CASES)==12
assert hashlib.sha256(cp.read_bytes()).hexdigest()=="9b7eccb86f0aaefdda8abae53329e4808371c508b2dcc3cde3e7a583c17c65fd"
@torch.no_grad()
def main(shard):
    start=time.perf_counter()
    out=Path("commitment_results");out.mkdir(exist_ok=True)
    rings=[Ring(model,tok,layer,"Qwen/Qwen3-0.6B",1001),load_small("HuggingFaceTB/SmolLM2-135M-Instruct",1002),load_small("HuggingFaceTB/SmolLM2-360M-Instruct",1003),load_small("Qwen/Qwen2.5-0.5B-Instruct",1004),load_small("HuggingFaceTB/SmolLM-135M-Instruct",1005),load_small("HuggingFaceTB/SmolLM-360M-Instruct",1006)]
    topology=[[k//3*3+(k%3-1)%3,k//3*3+(k%3+1)%3,(k+3)%6] for k in range(6)]
    category,prompt,target=CASES[shard]
    for r in rings:r.initialize(prompt)
    r=rings[0];x=torch.tanh((r.h0[0,-1]@P)/r.scale)
    states,active,isolated,counts=trace(x,False)
    baseline=[r.score(r.z,target) for r in rings]
    result=dict(shard=shard,category=category,prompt=prompt,target=target,checkpoint_ticks=int(runtime["clock"]),checkpoint_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),adapter_sha256=adapter_sha,models=[r.name for r in rings],baseline=baseline,arms={})
    for mode in ("connected","disconnected"):
        for r in rings:r.s=torch.zeros_like(r.h0)
        rows=[]
        for t in range(105):
            public=active[t]&~isolated[t]
            messages=[r.message(public) for r in rings]
            g=weights["gates"][(int(runtime["clock"])+t)%105].reshape(6).float()
            for k,r in enumerate(rings):
                incoming=sum(messages[n] for n in topology[k])/len(topology[k])
                if mode=="disconnected":incoming=torch.zeros_like(incoming)
                r.update(states[t],active[t],isolated[t],g,incoming)
            rows.append([r.score(r.read(r.h0+.05*r.s),target) for r in rings])
            if (t+1)%21==0:print("PROGRESS",shard,mode,t+1,flush=True)
        decision=evaluate(baseline,rows,target)
        result["arms"][mode]=dict(ticks=rows,decision=decision)
        result["seconds"]=time.perf_counter()-start
        result["peak_rss_mib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
        result["limitations"]=["fixed single-digit benchmark; no general language capability claim","readout-only commit, no recurrent stabilization feedback","both arms share same six-state inherited source trace","disconnected means cross-backbone edges disabled; within-ring edges retained","both arms run all ticks for diagnostic accounting; causal commit uses no future ticks"]
        (out/"case.json").write_text(json.dumps(result,allow_nan=False))
        print("COMMIT_CASE",json.dumps(dict(shard=shard,category=category,target=target,mode=mode,decision={k:v for k,v in decision.items() if k!="history"})),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--shard",type=int,required=True);a=p.parse_args()
    assert 0<=a.shard<len(CASES)
    main(a.shard)
