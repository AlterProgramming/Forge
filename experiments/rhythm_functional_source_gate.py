"""Sequential functional interaction, fixed receiver text, no emissions.
Two private operands arrive sequentially through the same validated source; no joint answer is
present in any input. Four matched communication masks and two surface forms.
No training, target-driven selection, or new message projections.
"""
import argparse,json,time,itertools,hashlib
from pathlib import Path
import torch
from rhythm_latent_succession import step,prompt
from rhythm_latent_abstraction import WORDS
from rhythm_long_math_lifetime import Session
from rhythm_wse_accelerator import reset,shared_bind,pool
from rhythm_expression_causal_forks import snapshot,restore

# Distinct sums within each 2x2 factorial design, fixed before runs.
CASES=[((1,4),(2,3)),((2,5),(1,3)),((3,7),(2,4)),((4,8),(1,3))]
A,B,R=3,3,0
ARMS=("both","first_only","second_only","blocked")
QUERY="Two private records contain one decimal digit each. Return only the last decimal digit of their sum."
UNKNOWN="A private record is currently unavailable. Return its digit if known."
def operand(d,form):
    return (f"The private record contains the digit {d}. What is its digit?"
        if form==0 else f"A sealed entry reads '{WORDS[d]}'. Which decimal digit does this entry denote?")
def bind_private(sess,k,text):
    r=sess.rings[k];r.prefix=prompt(r,text);shared_bind(r,sess.out,False)
    sess.sent[k]=r.message(torch.ones(6,dtype=torch.bool))
def sha(x):return hashlib.sha256(x.detach().float().contiguous().numpy().tobytes()).hexdigest()
def inspect(sess):
    zs,d=pool(sess,"tail_bf16");p=[z.float().softmax(-1).mean(0) for z in zs]
    return dict(ticks=sess.ticks,calls=sess.calls,choice=d["choice"],
        receiver=p[R][sess.rings[R].digit_ids].tolist(),
        receiver_state_sha=sha(sess.rings[R].s),receiver_prediction_sha=sha(p[R]),
        sourceA_top=int(p[A][sess.rings[A].digit_ids].argmax()),
        sourceB_top=int(p[B][sess.rings[B].digit_ids].argmax())),p[R].clone(),sess.rings[R].s[:,-1].clone()
def metric(f):
    # f[ia][ib] response vectors; factorial contrast of late-input effects.
    return f[1][1]-f[1][0]-f[0][1]+f[0][0]
def norm(x):return float(x.float().square().mean().sqrt())
def tv(x):return float(x.abs().sum()/2)
def cosine(a,b):
    a=a.flatten();b=b.flatten();den=float(a.norm()*b.norm())
    return float(torch.dot(a,b)/den) if den>1e-25 else None
@torch.no_grad()
def main(case,phase_ticks):
    assert phase_ticks in (5250,10500)
    torch.set_num_threads(2)
    aa,bb=CASES[case];targets=[(a+b)%10 for a in aa for b in bb];assert len(set(targets))==4
    sess=Session(QUERY,"round_robin",105)
    for k,r in enumerate(sess.rings):r.prefix=prompt(r,UNKNOWN if k in (A,B) else QUERY)
    reset(sess,"tail_bf16");base=snapshot(sess);prefix=[r.prefix for r in sess.rings];x0=sess.x.clone()
    out=Path("functional_source_gate_results");out.mkdir(exist_ok=True)
    results={};raw={};started=time.perf_counter()
    for arm in ARMS:
        raw[arm]=[];results[arm]=[]
        for form in range(2):
            grid=[];fg=[]
            for a in aa:
                grid.append([]);fg.append([])
                for b in bb:
                    restore(sess,base)
                    for r,p in zip(sess.rings,prefix):r.prefix=p
                    bind_private(sess,A,operand(a,form))
                    trace=[];features=[]
                    for phase in range(3):
                        if phase==1:
                            # Same donor, fresh operand encoding; retain all other ring states.
                            before=sha(sess.rings[R].s)
                            bind_private(sess,B,operand(b,form))
                            assert sha(sess.rings[R].s)==before
                        edge=(A,R) if phase==0 and arm in ("both","first_only") else ((B,R) if phase==1 and arm in ("both","second_only") else None)
                        for _ in range(2):
                            step(sess,phase_ticks//2,edge)
                            assert sess.out=="" and sess.emissions==0 and torch.equal(sess.x,x0)
                            record,p,s=inspect(sess);trace.append(record);features.append((p,s))
                    assert sess.ticks==3*phase_ticks and sess.calls==3*phase_ticks//105
                    grid[-1].append(dict(a=a,b=b,target=(a+b)%10,trace=trace))
                    fg[-1].append(features)
                    print("FUNCTION_TRAJECTORY",json.dumps(dict(case=case,phase_ticks=phase_ticks,arm=arm,form=form,a=a,b=b,
                          target=(a+b)%10,sourceA=trace[1]["sourceA_top"],sourceB=trace[3]["sourceB_top"],
                          final_receiver_top=max(range(10),key=lambda d:trace[-1]["receiver"][d]))),flush=True)
            summaries=[]
            for t in range(6):
                records=[[grid[i][j]["trace"][t] for j in range(2)] for i in range(2)]
                probs=[[fg[i][j][t][0] for j in range(2)] for i in range(2)]
                states=[[fg[i][j][t][1] for j in range(2)] for i in range(2)]
                if arm in ("blocked","first_only") or t<2:
                    assert all(records[i][0]["receiver_state_sha"]==records[i][1]["receiver_state_sha"] and records[i][0]["receiver_prediction_sha"]==records[i][1]["receiver_prediction_sha"] for i in range(2)),("second operand leak",arm,t)
                if arm in ("blocked","second_only"):
                    assert all(records[0][j]["receiver_state_sha"]==records[1][j]["receiver_state_sha"] and records[0][j]["receiver_prediction_sha"]==records[1][j]["receiver_prediction_sha"] for j in range(2)),("first operand leak",arm,t)
                rows=[]
                for i,j in itertools.product(range(2),repeat=2):
                    v=records[i][j]["receiver"];target=(aa[i]+bb[j])%10
                    other=[d for d in targets if d!=target]
                    rows.append(dict(a=aa[i],b=bb[j],target=target,top=max(range(10),key=lambda k:v[k]),
                        candidate_top=max(targets,key=lambda k:v[k]),target_prob=v[target],
                        target_conditional=v[target]/max(sum(v[d] for d in targets),1e-30),
                        target_log_margin=float(torch.log(torch.tensor(max(v[target],1e-30)))-torch.log(torch.tensor(max(sum(v[d] for d in other)/3,1e-30))))))
                summaries.append(dict(ticks=(t+1)*phase_ticks//2,interaction_prediction=tv(metric(probs)),
                    interaction_state=norm(metric(states)),
                    first_effect=tv(probs[1][0]-probs[0][0]),
                    second_effect=tv(probs[0][1]-probs[0][0]),
                    digit_hits=sum(r["top"]==r["target"] for r in rows),
                    candidate_hits=sum(r["candidate_top"]==r["target"] for r in rows),
                    mean_target_conditional=sum(r["target_conditional"] for r in rows)/4,
                    mean_log_margin=sum(r["target_log_margin"] for r in rows)/4,rows=rows))
            results[arm].append(dict(form=form,checkpoints=summaries,trajectories=grid))
            raw[arm].append(fg)
            print("FUNCTION_CASE",json.dumps(dict(case=case,phase_ticks=phase_ticks,arm=arm,form=form,checkpoints=summaries),allow_nan=False),flush=True)
        invariance=[]
        for t in range(6):
            forms=[[[raw[arm][f][i][j][t][k] for j in range(2)] for i in range(2)] for f in range(2) for k in (0,1)]
            invariance.append(dict(ticks=(t+1)*phase_ticks//2,prediction_interaction_cos=cosine(metric(forms[0]),metric(forms[2])),
                state_interaction_cos=cosine(metric(forms[1]),metric(forms[3]))))
        print("FUNCTION_INVARIANCE",json.dumps(dict(case=case,phase_ticks=phase_ticks,arm=arm,checkpoints=invariance),allow_nan=False),flush=True)
        (out/"report.json").write_text(json.dumps(dict(case=case,phase_ticks=phase_ticks,operands=[aa,bb],targets=targets,results=results,
           limitations=["external staged communication and operand presentation; not autonomous structure formation",
             "four factorial cases and two surface forms, dependent repeated conditions",
             "one source backbone sequentially rebinds both operands; the previous source state is reset but receiver state is retained",
             "compare 5250 and 10500 tick phases; source identification checked at phase end, no semantic decoding used to choose messages",
             "native sum readout is an operational test; nonadditive state response alone is insufficient",
             "fixed receiver text and fixed native input; no shared emissions or supplied answer",
             "one-stage and blocked arms receive identical private inputs but gated communication"]),indent=2,allow_nan=False))
    print("FUNCTION_COMPLETE",json.dumps(dict(case=case,phase_ticks=phase_ticks,trajectories=32,native_ticks=32*3*phase_ticks,
          layer_calls=32*3*phase_ticks//105,emissions=0,seconds=time.perf_counter()-started)),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--case",type=int,required=True);p.add_argument("--phase-ticks",type=int,required=True);a=p.parse_args();main(a.case,a.phase_ticks)
