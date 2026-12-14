"""Localize loss of useful structure: source state -> message -> receiver state -> readout.
Fixed pretrained weights, original native scheduler, gain sweep, matched shuffled messages.
Frozen-message replay is an intervention, not a learned communication mechanism.
"""
import argparse,json,hashlib,time
from pathlib import Path
import torch
import rhythm_persistent_tick_session as ps
from rhythm_multirate_ticks import events
from rhythm_latent_succession import step,prompt
from rhythm_latent_abstraction import WORDS
from rhythm_long_math_lifetime import Session
from rhythm_wse_accelerator import reset,shared_bind,pool
from rhythm_expression_causal_forks import snapshot,restore

D,R=3,0
PHASE=5250
ARMS=("live","frozen","shuffled","blocked")
DIGITS=tuple(range(10))
QUERY="A private record held elsewhere contains one decimal digit. What digit does it contain? Return only the digit."
UNKNOWN="A private record is unavailable. Return its digit if known."
def text_for(d,f):
    return f"The private record contains the digit {d}. What is its digit?" if f==0 else f"A sealed entry reads '{WORDS[d]}'. Which decimal digit does this entry denote?"
def bind(sess,k,text):
    r=sess.rings[k];r.prefix=prompt(r,text);shared_bind(r,sess.out,False)
    sess.sent[k]=r.message(torch.ones(6,dtype=torch.bool))
def sha(x):return hashlib.sha256(x.detach().float().contiguous().numpy().tobytes()).hexdigest()
def rms(x):return float(x.float().square().mean().sqrt())
def step_gain(sess,n,arm,gain,held,connected=True):
    assert n%105==0
    for _ in range(n//105):
        start=sess.ticks
        (states,active,isolated,route,delays),new=events(sess.x,sess.st,105)
        t=104;k=sess.calls%6;public=active[t]&~isolated[t]
        incoming=torch.zeros_like(sess.sent[k])
        if connected and k==R and arm!="blocked":
            msg=sess.sent[D] if arm=="live" else held
            incoming=msg*public[:,None]*(gain/3.)
            sess.edges[k,D]+=1
        g=ps.weights["gates"][(int(sess.st["clock"])+t)%105].reshape(6).float()
        sess.rings[k].update(states[t],active[t],isolated[t],g,incoming)
        sess.calls+=1;sess.selected[k]+=1;sess.last[k]=start+t
        sess.sent[k]=sess.rings[k].message(torch.ones(6,dtype=torch.bool))
        sess.st=new
        assert sess.ticks==start+105
def read(sess,k):
    zs,d=pool(sess,"tail_bf16")
    p=zs[k].float().softmax(-1).mean(0)
    r=sess.rings[k];dp=p[r.digit_ids].clone()
    return dict(digit_top=int(dp.argmax()),digit_probs=dp.tolist(),raw_top=r.tok.decode([int(p.argmax())],clean_up_tokenization_spaces=False),
        state_sha=sha(r.s),prediction_sha=sha(p)),dict(state=r.s[:,-1].float().flatten().clone(),
        message=sess.sent[k].float().flatten().clone(),prediction=p.clone())
def classify(feat,kind):
    # Each form is fitted only on the opposite form: ten prototypes, no tuning.
    hits=0; margins=[];cos=[]
    for f in (0,1):
        train=torch.stack(feat[1-f]);test=torch.stack(feat[f])
        if kind=="prediction":dist=(test[:,None]-train[None,:]).abs().sum(-1)/2
        else:dist=(test[:,None]-train[None,:]).square().mean(-1).sqrt()
        for d in DIGITS:
            v=dist[d];best=float(v.min());ties=(v==v.min())
            hits+=float(ties[d])/int(ties.sum())
            margins.append(float(torch.cat((v[:d],v[d+1:])).min()-v[d]))
    return dict(hits=hits,total=20,mean_margin=sum(margins)/20)
def score(rows):
    hits=sum(r["digit_top"]==d for f in range(2) for d,r in enumerate(rows[f]))
    probs=[r["digit_probs"][d] for f in range(2) for d,r in enumerate(rows[f])]
    cond=[r["digit_probs"][d]/max(sum(r["digit_probs"]),1e-30) for f in range(2) for d,r in enumerate(rows[f])]
    return dict(hits=hits,total=20,mean_target_prob=sum(probs)/20,mean_target_conditional=sum(cond)/20)
@torch.no_grad()
def main(gain):
    torch.set_num_threads(2);started=time.perf_counter()
    sess=Session(QUERY,"round_robin",105)
    for k,r in enumerate(sess.rings):r.prefix=prompt(r,UNKNOWN if k==D else QUERY)
    reset(sess,"tail_bf16")
    root=snapshot(sess);prefix=[r.prefix for r in sess.rings];x0=sess.x.clone()
    def prepare(d,f):
        restore(sess,root)
        for r,p in zip(sess.rings,prefix):r.prefix=p
        bind(sess,D,text_for(d,f));step(sess,PHASE,None)
        assert sess.ticks==PHASE and torch.equal(sess.x,x0) and sess.out==""
    source=[[],[]];sf=[[],[]];messages=[[],[]];oracle=[[],[]]
    receiver_hash=None
    for f in (0,1):
        for d in DIGITS:
            prepare(d,f)
            row,feat=read(sess,D);source[f].append(row);sf[f].append(feat)
            messages[f].append(sess.sent[D].clone())
            h=sha(sess.rings[R].s)
            if receiver_hash is None:receiver_hash=h
            assert h==receiver_hash
            # Direct-text positive control tests receiver readout independently of channel.
            restore(sess,root)
            for r,p in zip(sess.rings,prefix):r.prefix=p
            bind(sess,R,text_for(d,f));o,_=read(sess,R);oracle[f].append(o)
    source_summary=dict(native=score(source),oracle=score(oracle),
        features={k:classify([[v[k] for v in row] for row in sf],k) for k in ("state","message","prediction")})
    print("TRANSMISSION_SOURCE",json.dumps(dict(gain=gain,**source_summary),allow_nan=False),flush=True)
    records={a:[[None]*10 for _ in range(2)] for a in ARMS}
    features={a:[[None]*10 for _ in range(2)] for a in ARMS}
    for f in (0,1):
        for d in DIGITS:
            prepare(d,f);pre=snapshot(sess)
            assert torch.equal(sess.sent[D],messages[f][d])
            for arm in ARMS:
                restore(sess,pre)
                held=messages[f][d]
                if arm=="shuffled":
                    held=messages[f][(d+5)%10].clone()
                    held*=messages[f][d].norm()/held.norm().clamp_min(1e-12)
                rows=[];feats=[]
                for i in range(5):
                    if i:step_gain(sess,PHASE//2,arm,gain,held,connected=i<=2)
                    assert sess.ticks==PHASE+i*PHASE//2 and sess.emissions==0 and torch.equal(sess.x,x0) and sess.out==""
                    row,feat=read(sess,R);rows.append(row);feats.append(feat)
                records[arm][f][d]=rows;features[arm][f][d]=feats
            print("TRANSMISSION_TRAJECTORY",json.dumps(dict(gain=gain,form=f,digit=d,
                source_top=source[f][d]["digit_top"],final={a:records[a][f][d][-1]["digit_top"] for a in ARMS})),flush=True)
    reports={}
    for arm in ARMS:
        checkpoints=[]
        for t in range(5):
            rows=[[records[arm][f][d][t] for d in DIGITS] for f in (0,1)]
            if arm=="blocked" or t==0:
                assert len({v["state_sha"] for row in rows for v in row})==1
                assert len({v["prediction_sha"] for row in rows for v in row})==1
            metrics={k:classify([[features[arm][f][d][t][k] for d in DIGITS] for f in (0,1)],k) for k in ("state","message","prediction")}
            paired=[]
            for f in (0,1):
                for d in DIGITS:
                    p=features[arm][f][d][t]["prediction"];q=features["blocked"][f][d][t]["prediction"]
                    paired.append(float((p-q).abs().sum()/2))
            checkpoints.append(dict(ticks_after_prefill=t*PHASE//2,native=score(rows),features=metrics,
                mean_tv_from_blocked=sum(paired)/20,shuffled_label_hits=sum(rows[f][d]["digit_top"]==(d+5)%10 for f in (0,1) for d in DIGITS)))
        reports[arm]=checkpoints
        print("TRANSMISSION_CASE",json.dumps(dict(gain=gain,arm=arm,checkpoints=checkpoints),allow_nan=False),flush=True)
    out=Path("transmission_gate_results");out.mkdir(exist_ok=True)
    (out/"report.json").write_text(json.dumps(dict(gain=gain,source=source_summary,checkpoints=reports,records=records,
        limitations=["two fixed surface forms, opposite-form prototypes are external diagnostics not native acquired readouts",
            "frozen replay and gain are experimental interventions, not learned changes",
            "shuffled messages are matched to true message norm, so magnitude may still encode identity",
            "direct-text oracle changes input context, not a compute-matched baseline",
            "BF16 terminal mutable recurrence; fixed native input, no emitted text",
            "gain comparisons across different runners; no independent seed replication"]),indent=2,allow_nan=False))
    print("TRANSMISSION_COMPLETE",json.dumps(dict(gain=gain,trajectories=80,branch_ticks=80*10500,
        shared_prefill_ticks=40*PHASE,layer_calls=(80*10500+40*PHASE)//105,emissions=0,seconds=time.perf_counter()-started)),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--gain",type=float,required=True);a=p.parse_args();main(a.gain)
