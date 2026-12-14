"""Private-information causal transfer with no emitted text.
Matched round-robin regional updates; only cross-ring messages are gated.
A source-only digit is varied within one runner, all other prompts stay fixed.
Three 10,500-tick phases test direct transfer, relay and retention.
"""
import argparse,copy,hashlib,json,time
from pathlib import Path
import torch
import rhythm_persistent_tick_session as ps
from rhythm_multirate_ticks import events
from rhythm_long_math_lifetime import Session
from rhythm_wse_accelerator import reset,shared_bind,pool
from rhythm_expression_causal_forks import snapshot,restore

PAIRS=[(1,7),(2,8),(3,9),(4,6)]
DONOR,RECEIVER,RELAY=3,0,1
PHASE=10500
INTERVAL=5250
ARMS=("blocked","direct_then_cut","direct_then_relay","sham_relay")
SYSTEM="Return only the requested digit. Do not invent extra text."
RECEIVER_TEXT="A record held by another region contains one decimal digit. What is the digit in that record?"
def prompt(r,text):
    return r.tok.apply_chat_template([{"role":"system","content":SYSTEM},{"role":"user","content":text}],tokenize=False,add_generation_prompt=True,enable_thinking=False)

def link(arm,phase):
    if phase==0 and arm in ("direct_then_cut","direct_then_relay"):return DONOR,RECEIVER
    if phase==1 and arm in ("direct_then_relay","sham_relay"):return RECEIVER,RELAY
    return None

def step(sess,n,edge):
    # Keep the actual native transitions and the original regional update
    # equation. Select the original round-robin receiver. Restrict message
    # delivery to the predeclared edge; retain the original 1/3 scaling.
    assert n%105==0
    for _ in range(n//105):
        start=sess.ticks
        (states,active,isolated,route,delays),new=events(sess.x,sess.st,105)
        t=104;tick=start+t;k=sess.calls%6
        public=active[t]&~isolated[t]
        incoming=torch.zeros_like(sess.sent[k])
        if edge is not None and k==edge[1]:
            incoming=sess.sent[edge[0]]*public[:,None]/3.
            sess.edges[k,edge[0]]+=1
        g=ps.weights["gates"][(int(sess.st["clock"])+t)%105].reshape(6).float()
        sess.rings[k].update(states[t],active[t],isolated[t],g,incoming)
        sess.calls+=1;sess.selected[k]+=1;sess.last[k]=tick
        sess.sent[k]=sess.rings[k].message(torch.ones(6,dtype=torch.bool))
        sess.st=new
        assert sess.ticks==start+105

def fingerprint(t):
    return hashlib.sha256(t.detach().float().contiguous().numpy().tobytes()).hexdigest()

def observe(sess,labels):
    zs,d=pool(sess,"tail_bf16")
    probs=[z.float().softmax(-1).mean(0).clone() for z in zs]
    rows=[]
    for r,p in zip(sess.rings,probs):
        dp=p[r.digit_ids];a,b=labels
        cond=float(dp[a]/(dp[a]+dp[b]).clamp_min(1e-30))
        rows.append(dict(model=r.name,state_sha=fingerprint(r.s),distribution_sha=fingerprint(p),
            digit_probs=dp.tolist(),binary_prob_first=cond,digit_top=int(dp.argmax()),
            raw_top=r.tok.decode([int(p.argmax())],clean_up_tokenization_spaces=False),
            raw_top_score=float(p.max()),state_rms=float(r.s.square().mean().sqrt())))
    return dict(ticks=sess.ticks,calls=sess.calls,edges=sess.edges.tolist(),models=rows,
                choice=d["choice"],margin=d["margin"]),probs

@torch.no_grad()
def main(case):
    torch.set_num_threads(2)
    labels=PAIRS[case];out=Path("latent_succession_results");out.mkdir(exist_ok=True)
    sess=Session(RECEIVER_TEXT,"round_robin",105)
    for r in sess.rings:r.prefix=prompt(r,RECEIVER_TEXT)
    reset(sess,"tail_bf16")
    base=snapshot(sess);base_prefix=[r.prefix for r in sess.rings];base_x=sess.x.clone()
    reports={};all_probs={}
    for arm in ARMS:
        reports[arm]=[];all_probs[arm]=[]
        for digit in labels:
            restore(sess,base)
            for r,p in zip(sess.rings,base_prefix):r.prefix=p
            source=sess.rings[DONOR]
            source.prefix=prompt(source,f"The private record contains the digit {digit}. What is the digit in that record?")
            shared_bind(source,sess.out,False)
            sess.sent[DONOR]=source.message(torch.ones(6,dtype=torch.bool))
            assert torch.equal(sess.x,base_x) and sess.out==""
            record,p=observe(sess,labels)
            trace=[record];probs=[p]
            for phase in range(3):
                for _ in range(PHASE//INTERVAL):
                    step(sess,INTERVAL,link(arm,phase))
                    assert torch.equal(sess.x,base_x) and sess.out=="" and sess.emissions==0
                    record,p=observe(sess,labels);trace.append(record);probs.append(p)
            assert sess.ticks==3*PHASE and sess.calls==3*PHASE//105
            reports[arm].append(dict(digit=digit,trace=trace,selected=sess.selected.copy(),
                     private_prompt=source.prefix,receiver_prompt_sha=hashlib.sha256(base_prefix[RECEIVER].encode()).hexdigest()))
            all_probs[arm].append(probs)
        paired=[]
        for i,(a,b) in enumerate(zip(reports[arm][0]["trace"],reports[arm][1]["trace"])):
            results=[]
            for k,(x,y) in enumerate(zip(a["models"],b["models"])):
                p=all_probs[arm][0][i][k];q=all_probs[arm][1][i][k]
                results.append(dict(model=x["model"],tv=float((p-q).abs().sum()/2),
                    state_equal=x["state_sha"]==y["state_sha"],
                    distribution_equal=x["distribution_sha"]==y["distribution_sha"],
                    signed_binary_shift=x["binary_prob_first"]-y["binary_prob_first"],
                    binary_correct=int(x["binary_prob_first"]>.5)+int(y["binary_prob_first"]<.5),
                    first_digit_prob_in_first=x["digit_probs"][labels[0]],
                    second_digit_prob_in_second=y["digit_probs"][labels[1]],
                    first_digit_top=x["digit_top"],second_digit_top=y["digit_top"]))
            paired.append(dict(ticks=a["ticks"],calls=a["calls"],models=results))
        if arm=="blocked":
            assert all(m["state_equal"] and m["distribution_equal"] for row in paired for k,m in enumerate(row["models"]) if k!=DONOR),"private text leaked to blocked receiver"
        if arm=="sham_relay":
            assert all(m["distribution_equal"] for row in paired for k,m in enumerate(row["models"]) if k!=DONOR),"private text leaked to sham receiver"
        reports[arm+"_paired"]=paired
        print("LATENT_PAIR",json.dumps(dict(case=case,labels=labels,arm=arm,paired=paired),allow_nan=False),flush=True)
        (out/"report.json").write_text(json.dumps(dict(case=case,labels=labels,donor=DONOR,receiver=RECEIVER,relay=RELAY,
          reports=reports,limitations=["four fixed digit pairs, no trained message alignment",
          "private code readout uses digit-token conditional probability only as a diagnostic",
          "paired total variation establishes influence, not correct transfer",
          "predeclared communication edges are experimental interventions, not learned routing",
          "historical positions frozen under accelerated recurrence",
          "no text emitted, native clock and number of regional invocations matched"]),indent=2,allow_nan=False))
    print("LATENT_COMPLETE",json.dumps(dict(case=case,labels=labels,arms=list(ARMS),emissions=0,
          total_native_ticks=8*3*PHASE,total_layer_calls=8*3*PHASE//105)),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--case",type=int,required=True);a=p.parse_args();main(a.case)
