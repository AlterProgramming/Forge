"""Extend the actual 36-region recurrent trajectory, not just a readout window.
Native source state is advanced in 105-tick blocks with all carries preserved.
All weights frozen. Eight matched windows, all predictions causally selected.
"""
import argparse,copy,hashlib,json,math,resource,time
from pathlib import Path
import numpy as np
import torch
from qwen_463m_36region import Ring,load_small,model,tok,layer,runtime,weights,trace,P,cp,adapter_sha
from qwen_six_rhythm_inherited import original_forward,arr,w
from rhythm_whole_system import add_evidence,pick,TOPO,EOS
from rhythm_readout_calibration import PROBES,MODELS
CASES=[
("modulo","What is the remainder when 58 is divided by 9? Reply with one digit.",4),
("composition","Multiply 3 by 3, then subtract 2. Reply with one digit.",7),
("composition","Subtract 4 from 8, then double the result. Reply with one digit.",8),
("ordering","Box 1 is lighter than box 9. Box 9 is lighter than box 6. Which box is heaviest? Reply with its digit.",6),
("modulo","What is the remainder when 73 is divided by 8? Reply with one digit.",1),
("composition","Subtract 3 from 15, then divide by 4. Reply with one digit.",3),
("counting","How many letter i characters occur in the word indistinguishable? Reply with one digit.",4),
("ordering","A is heavier than B. C is lighter than B. D is heavier than A. Which is heaviest? 0=A, 1=B, 2=C, 3=D. Reply with one digit.",3),
]
# "indistinguishable" contains four i characters.
assert CASES[6][1].split("word ")[1].split("?")[0].count("i")==CASES[6][2]
CARRY={0:"s",1:"h",2:"hist",3:"age",4:"avg",5:"last",6:"net",8:"routes",9:"stats",10:"cooldown",11:"special_memory",12:"special_mailbox",15:"blackout",16:"mem_reads",17:"requests",18:"failures",19:"grants",20:"policy_A",21:"policy_b"}
def source_advance(x,st):
    last=st["last"];draw=np.ones((105,6),np.float32)
    a=original_forward(arr(x),arr(st["s"]),arr(st["h"]).reshape(48),arr(st["hist"]),arr(st["age"]),arr(st["avg"]),int(st["clock"]),
       np.zeros((6,12),np.float32) if last is None else arr(last).reshape(6,12),last is not None,arr(st["net"]),
       *[w(k) for k in ("W","b","V","c","R","rb","gates")],
       w("generator.core.0.weight").T.copy(),w("generator.core.0.bias"),w("generator.core.2.weight").T.copy(),w("generator.core.2.bias"),
       w("generator.x.weight").T.copy(),w("generator.x.bias"),w("A"),w("ab"),True,np.zeros(4,np.float32),draw,draw,arr(st["cooldown"]),0.,True,arr(st["special_memory"]),arr(st["special_mailbox"]))
    nxt=copy.deepcopy(st)
    for i,k in CARRY.items():nxt[k]=torch.from_numpy(np.asarray(a[i]).copy())
    nxt["clock"]=int(st["clock"])+105
    tape=a[13]
    return (torch.from_numpy(tape[8][33:].copy()),torch.from_numpy(tape[10].copy()),torch.from_numpy(tape[11].copy())),nxt
def source_lifetime(x,cycles):
    st=copy.deepcopy(runtime);chunks=[]
    for _ in range(cycles):
        chunk,st=source_advance(x,st);chunks.append(chunk)
    old=trace(x,False)
    assert all(torch.equal(a,b) for a,b in zip(chunks[0],old[:3]))
    assert st["clock"]==int(runtime["clock"])+cycles*105
    return chunks,st
def rank_probe(rings,z,target):
    rows=[r.score(a,target) for r,a in zip(rings,z)]
    rank=np.asarray([g["rank"] for g in rows])
    dp=np.asarray([g["digit_rank"] for g in rows])
    p=np.asarray([g["p"] for g in rows])
    return dict(correct_regions=int((rank==1).sum()),correct_digit_regions=int((dp==1).sum()),max_p=float(p.max()),mean_p=float(p.mean()),per_model_p=p.mean(1).tolist(),best_rank=int(rank.min()))
@torch.no_grad()
def main(shard,calibration,cycles):
    start=time.perf_counter();out=Path("cooperation_lifetime_results");out.mkdir(exist_ok=True)
    cal=json.loads(Path(calibration).read_text())
    assert cal["models"]==MODELS and cal["probes"]==PROBES and cal["calibration_examples"]==25
    assert hashlib.sha256(cp.read_bytes()).hexdigest()=="9b7eccb86f0aaefdda8abae53329e4808371c508b2dcc3cde3e7a583c17c65fd"
    rings=[Ring(model,tok,layer,MODELS[0],1001)]+[load_small(n,1001+k) for k,n in enumerate(MODELS[1:],1)]
    category,prompt,target=CASES[shard]
    for r in rings:
        r.initialize(prompt)
        ids=r.model.generation_config.eos_token_id
        r.eos=set(ids if isinstance(ids,list) else [ids]);r.eos.add(r.tok.eos_token_id)
        r.special=set(r.tok.all_special_ids);r.decode_cache={}
    anchor=rings[3].tok;anchor_cache={}
    x=torch.tanh((rings[0].h0[0,-1]@P)/rings[0].scale)
    chunks,source_final=source_lifetime(x,cycles)
    torch.save(source_final,out/"native_final_state.pt")
    base=[r.z for r in rings];base_stats=rank_probe(rings,base,target)
    static={}
    for k,r in enumerate(rings):add_evidence(static,r,base[k],cal["static"][k],anchor,anchor_cache)
    base_choice=pick(static)[0]
    single_choice=rings[3].tok.decode([int(base[3][0].argmax())],clean_up_tokenization_spaces=False)
    result=dict(shard=shard,category=category,prompt=prompt,target=target,checkpoint_ticks=int(runtime["clock"]),native_final_clock=int(source_final["clock"]),local_ticks=cycles*105,checkpoint_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),adapter_sha256=adapter_sha,model_revisions=[getattr(r.model.config,"_commit_hash",None) for r in rings],calibration_sha256=hashlib.sha256(Path(calibration).read_bytes()).hexdigest(),baseline=dict(stats=base_stats,static=base_choice,single=single_choice),arms={},limitations=["fixed prompt lifetime, not learning across tasks","frozen weights, no new adapter training","only next-token probe, not complete MATH-500 solution","same native source trajectory supplied to all arms","measurements at prespecified probe ticks, not every tick"])
    for mode in ("connected","disconnected","reset_connected"):
        for r in rings:r.s=torch.zeros_like(r.h0)
        probes=[];windows=[];prior=base
        for c,(states,active,isolated) in enumerate(chunks):
            if mode=="reset_connected" and c>0:
                for r in rings:r.s=torch.zeros_like(r.h0)
                prior=base
            pool={};samples=[]
            for k,r in enumerate(rings):add_evidence(pool,r,prior[k],cal["recurrent"][0][k],anchor,anchor_cache)
            activity=[];cross_norm=[]
            for t in range(105):
                tick=c*105+t+1
                public=active[t]&~isolated[t]
                msgs=[r.message(public) for r in rings]
                g=weights["gates"][(int(runtime["clock"])+tick-1)%105].reshape(6).float()
                incoming=[sum(msgs[n] for n in TOPO[k])/len(TOPO[k]) for k in range(6)]
                if mode=="disconnected":incoming=[torch.zeros_like(v) for v in incoming]
                cross_norm.append(sum(float(v.square().mean().sqrt()) for v in incoming)/6)
                prev=[r.s for r in rings]
                for k,r in enumerate(rings):r.update(states[t],active[t],isolated[t],g,incoming[k])
                activity.append(sum(float((r.s-prev[k]).square().mean().sqrt()/r.scale) for k,r in enumerate(rings))/6)
                if t+1 in PROBES:
                    z=[r.read(r.h0+.05*r.s) for r in rings];prior=z
                    b=PROBES.index(t+1)
                    instantaneous={}
                    for k,r in enumerate(rings):
                        add_evidence(pool,r,z[k],cal["recurrent"][b][k],anchor,anchor_cache)
                        add_evidence(instantaneous,r,z[k],cal["static"][k],anchor,anchor_cache)
                    token,score,margin,_=pick(instantaneous)
                    stat=rank_probe(rings,z,target);stat.update(tick=tick,choice=token,score=score,margin=margin,correct=token.strip()==str(target))
                    samples.append(stat);probes.append(stat)
            choice,score,margin,top=pick(pool)
            win=dict(start=c*105+1,end=(c+1)*105,choice=choice,correct=choice.strip()==str(target),score=score,margin=margin,top=top,correct_probe_choices=sum(p["correct"] for p in samples),correct_region_observations=sum(p["correct_regions"] for p in samples),any_accessible=any(p["correct_regions"]>0 for p in samples),max_target_p=max(p["max_p"] for p in samples),mean_target_p=sum(p["mean_p"] for p in samples)/len(samples),mean_state_update=sum(activity)/105,mean_cross_message=sum(cross_norm)/105)
            windows.append(win)
            print("LIFETIME_WINDOW",json.dumps(dict(shard=shard,mode=mode,target=target,**win)),flush=True)
            result["arms"][mode]=dict(probes=probes,windows=windows)
            result["seconds"]=time.perf_counter()-start
            (out/"case.json").write_text(json.dumps(result,indent=2,allow_nan=False))
            torch.save(dict(tick=(c+1)*105,states=[r.s.cpu() for r in rings],prompt=prompt,source_checkpoint_ticks=int(runtime["clock"]),calibration_sha256=result["calibration_sha256"],mode=mode,model_revisions=result["model_revisions"]),out/f"{mode}_latest.pt")
        first=next((p["tick"] for p in probes if p["correct"]),None)
        tail=0
        for p in reversed(probes):
            if not p["correct"]:break
            tail+=1
        summary=dict(shard=shard,mode=mode,target=target,baseline=base_choice,single=single_choice,first_correct_probe=first,terminal_correct_probe_streak=tail,window_correct=[w["correct"] for w in windows],window_choices=[w["choice"] for w in windows],last_window_correct=windows[-1]["correct"],total_correct_probes=sum(p["correct"] for p in probes),total_probes=len(probes),any_region_accessible=any(w["any_accessible"] for w in windows),first_window_correct=windows[0]["correct"])
        result["arms"][mode]["summary"]=summary
        (out/"case.json").write_text(json.dumps(result,indent=2,allow_nan=False))
        print("LIFETIME_CASE",json.dumps(summary),flush=True)
    print("LIFETIME_COMPLETE",json.dumps(dict(shard=shard,seconds=time.perf_counter()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--shard",type=int,required=True);p.add_argument("--calibration",required=True);p.add_argument("--cycles",type=int,default=8);a=p.parse_args();main(a.shard,a.calibration,a.cycles)
