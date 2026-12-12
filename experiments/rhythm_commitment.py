"""Gold-blind causal readout for recorded or live six-backbone trajectories.
Only exact single-digit global top-1 predictions count as unrestricted evidence.
No target, future tick, arithmetic solver or model-specific identity enters commit().
"""
import json,sys
from pathlib import Path
DIGITS="0123456789"
def evidence(frame):
    # Regions share weights: never count 36 regions as 36 independent models.
    groups=[]
    for g in frame:
        p=[0.]*10;n=[0]*10
        for token,top in zip(g["top1"],g["top20_p"]):
            if token in DIGITS and len(token)==1:
                d=int(token);p[d]+=float(top[0])/len(g["top1"]);n[d]+=1
        groups.append((p,n))
    return groups
def signal(frame):
    groups=evidence(frame)
    # strongest group plus bounded corroboration by the other groups
    scores=[max(p[d] for p,n in groups)+.25*sum(p[d] for p,n in groups)/len(groups) for d in range(10)]
    d=max(range(10),key=lambda i:scores[i])
    second=max(scores[i] for i in range(10) if i!=d)
    support=sum(n[d]>=3 and p[d]>=.15 for p,n in groups)
    strong=any(n[d]>=3 and p[d]>=.45 for p,n in groups)
    return d,scores[d],scores[d]-second,support,strong
class Commit:
    def __init__(self,baseline):
        self.fallback=signal(baseline)
        self.best=(self.fallback[1],0,self.fallback[0],self.fallback[2])
        self.streak=0;self.last=None;self.accepted=None;self.agreement=None
        self.agree_streak=0;self.agree_last=None;self.history=[]
    def observe(self,tick,frame):
        d,s,margin,support,strong=signal(frame)
        self.history.append(dict(tick=tick,digit=d,score=s,margin=margin,support=support,strong=strong))
        # Strict cross-backbone consensus separately measured.
        eligible=support>=2 and margin>=.10
        self.agree_streak=(self.agree_streak+1 if self.agree_last==d else 1) if eligible else 0
        self.agree_last=d if eligible else None
        if self.agreement is None and self.agree_streak>=3:
            self.agreement=dict(digit=d,tick=tick,score=s,margin=margin,support=support)
        eligible=(strong or support>=2) and margin>=.15 and s>=.45
        self.streak=(self.streak+1 if self.last==d else 1) if eligible else 0
        self.last=d if eligible else None
        if self.accepted is None and self.streak>=3:
            self.accepted=dict(digit=d,tick=tick,score=s,margin=margin,support=support)
        if s>self.best[0] and margin>=.05:self.best=(s,tick,d,margin)
        return self.accepted
    def finish(self):
        return dict(commit=self.accepted,strict_agreement=self.agreement,
                    forced=self.accepted or dict(digit=self.best[2],tick=self.best[1],score=self.best[0],margin=self.best[3],fallback=True),
                    baseline_choice=self.fallback[0],history=self.history)
def baseline_choices(frame):
    # Strongest single full-vocabulary digit top-1, equal group conditional mean,
    # and fixed Qwen2.5 (chosen before new benchmark, not from its labels).
    valid=[(float(g["top20_p"][0][0]),int(g["top1"][0])) for g in frame if len(g["top1"][0])==1 and g["top1"][0] in DIGITS]
    eq=[sum(g["digit_conditional_p"][0][d] for g in frame)/len(frame) for d in range(10)]
    q=frame[3]["top1"][0]
    return dict(strongest=max(valid)[1] if valid else None,mean_digits=max(range(10),key=lambda d:eq[d]),qwen25=int(q) if len(q)==1 and q in DIGITS else None)
def evaluate(baseline,ticks,target):
    c=Commit(baseline)
    for t,frame in enumerate(ticks,1):c.observe(t,frame)
    result=c.finish();result["baselines"]=baseline_choices(baseline)
    result["oracle_anytick"]=any(g["rank"][r]==1 for frame in ticks for g in frame for r in range(len(g["rank"])))
    result["initial_oracle"]=any(g["rank"][0]==1 for g in baseline)
    # Labels first enter here, after the decision has been made.
    result["correct"]={k:(v==target) for k,v in result["baselines"].items()}
    for k in ("commit","strict_agreement","forced"):
        v=result[k];result["correct"][k]=(v["digit"]==target) if v else None
    return result
def aggregate(rows):
    out={}
    for key in ("strongest","mean_digits","qwen25","commit","strict_agreement","forced"):
        vals=[r["correct"][key] for r in rows]
        out[key]=dict(correct=sum(x is True for x in vals),wrong=sum(x is False for x in vals),abstain=sum(x is None for x in vals),total=len(vals))
    out["initial_oracle"]=sum(r["initial_oracle"] for r in rows)
    out["anytick_oracle"]=sum(r["oracle_anytick"] for r in rows)
    out["new_oracle"]=sum(r["oracle_anytick"] and not r["initial_oracle"] for r in rows)
    return out
if __name__=="__main__":
    root=Path(sys.argv[1]);out=Path("replay_commitment");out.mkdir(exist_ok=True)
    rows=[]
    for p in sorted(root.rglob("case-*.json")):
        q=json.loads(p.read_text());assert len(q["ticks"])==105 and len(q["baseline"])==6
        r=evaluate(q["baseline"],q["ticks"],q["target"])
        r.update(task=p.stem,target=q["target"]);rows.append(r)
        print("REPLAY",json.dumps({k:v for k,v in r.items() if k!="history"}),flush=True)
    assert len(rows)==13 and len(set(r["task"] for r in rows))==13
    result=dict(rows=rows,aggregate=aggregate(rows),checkpoint_ticks=463365000,rule="fixed gold-blind 3-tick margin and support; strongest-group score plus corroboration; label-free fallback")
    (out/"results.json").write_text(json.dumps(result,indent=2))
    print("REPLAY_AGGREGATE",json.dumps(result["aggregate"]),flush=True)
