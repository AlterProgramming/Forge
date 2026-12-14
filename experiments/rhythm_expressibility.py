"""Fixed-state expressibility audit, then matched continuation counterfactual.
Replay recorded tokens; check reconstruction against original logged decisions.
Full decoded-token mass and character prefix marginal are different quantities.
No ground truth is used to select outputs.
"""
import argparse,json,time,hashlib,collections
from pathlib import Path
import torch
from rhythm_long_math_lifetime import Session
from rhythm_wse_accelerator import reset,pool
from rhythm_whole_system import EOS,canonical
from rhythm_collapse_audit import read_problem
from standard_math import SUFFIX

def surface_map(r):
    strings=r.tok.batch_decode([[i] for i in range(len(r.tok))],skip_special_tokens=False,clean_up_tokenization_spaces=False)
    return [EOS if i in r.eos else (None if i in r.special or not s or "\ufffd" in s else s) for i,s in enumerate(strings)]

def distribution(z):
    return z.float().softmax(-1).mean(0)

def audit(sess,zs,maps,decision,logged):
    anchor=sess.rings[3].tok
    anchor_cache={};full=collections.defaultdict(float);limited=collections.defaultdict(float);rows=[]
    for r,z,ss in zip(sess.rings,zs,maps):
        p=distribution(z);v,idx=p.topk(64);accepted=0.;rejected=[]
        for w,i in zip(v.tolist(),idx.tolist()):
            k=canonical(r,i,anchor,anchor_cache)
            if k is None:rejected.append([ss[i] if i<len(ss) else None,w])
            else:accepted+=w
        invalid=0.;valid=0.
        for s,w in zip(ss,p.tolist()):
            if s is None:invalid+=w
            else:full[s]+=w/6;valid+=w
        for i,w in zip(idx.tolist(),v.tolist()):
            if i<len(ss) and ss[i] is not None:limited[ss[i]]+=w/6
        rows.append(dict(model=r.name,top64_mass=float(v.sum()),accepted_mass=accepted,
           rejected_top64=rejected[:12],decoded_mass=valid,invalid_mass=invalid,
           unmapped_vocab_mass=max(0.,1.-float(p[:len(ss)].sum())),
           raw_top=[(ss[i] if i<len(ss) else None,w) for w,i in zip(v.tolist()[:8],idx.tolist()[:8])]))
    def top(d):return sorted(d.items(),key=lambda kv:(-kv[1],kv[0]))[:12]
    # First nonempty codepoint prefixes, including leading spaces. This is an
    # event over ONE next token, not a probability of a whole word/sequence.
    candidates=set([s for s,_ in decision["top"]]+[s for s,_ in logged["top"]]+[s for s,_ in top(full)])
    stats=[]
    for c in sorted(candidates):
        if c==EOS:continue
        extensions=sum(v for s,v in full.items() if s!=EOS and s.startswith(c))
        shorter=sum(v for s,v in full.items() if s!=EOS and s!=c and c.startswith(s))
        stats.append(dict(text=c,exact_mass=full.get(c,0.),starts_with_mass=extensions,
                          shorter_prefix_mass=shorter,top64_exact_mass=limited.get(c,0.)))
    char=collections.defaultdict(float)
    for s,w in full.items():
        if s!=EOS:char[s[0]]+=w
    return dict(original=decision,logged=logged,models=rows,full_exact_top=top(full),
                unrestricted_top64=top(limited),first_character_top=top(char),prefix_candidates=stats)

def char_choice(zs,maps):
    """Gold-blind next-string prefix consensus over top256 of each model.
    Walk a weighted prefix trie, stop when exact mass beats any child.
    This is a new emission policy, not equivalent to full sequence probability.
    Each emission can be a partial word; actual tokenization is done by Session.
    """
    mass=collections.defaultdict(float)
    for z,ss in zip(zs,maps):
        v,ix=distribution(z).topk(256)
        for w,i in zip(v.tolist(),ix.tolist()):
            if i<len(ss) and ss[i] is not None:mass[ss[i]]+=w/6
    eos=mass.pop(EOS,0.)
    prefix="";eligible=list(mass.items())
    while True:
        exact=mass.get(prefix,0.) if prefix else eos
        children=collections.defaultdict(float)
        for s,w in eligible:
            if len(s)>len(prefix):children[s[len(prefix)]]+=w
        if not children:return prefix or EOS
        c,w=min(children.items(),key=lambda kv:(-kv[1],kv[0]))
        if exact>=w:return prefix or EOS
        prefix+=c;eligible=[(s,v) for s,v in eligible if s.startswith(prefix)]

def advance(sess,arm):
    if arm=="static":
        from rhythm_accelerated_math import static_advance
        static_advance(sess,525)
    else:sess.advance(525)

@torch.no_grad()
def main(case,policy,manifest,extra):
    torch.set_num_threads(2)
    f=json.loads(Path("experiments/expressibility_fixtures.json").read_text())[case]
    shard,arm,pivot=f["shard"],f["arm"],f["pivot"]
    name,index,row=read_problem(shard,manifest)
    sess=Session(row["problem"]+SUFFIX,"round_robin" if arm=="round_robin" else "routed",105)
    reset(sess,"tail_bf16")
    maps=[surface_map(r) for r in sess.rings]
    out=Path("expressibility_results");out.mkdir(exist_ok=True)
    match=0;max_score_diff=0.;probe=[];generated=[];start=time.perf_counter()
    for i in range(pivot+extra):
        advance(sess,arm);zs,d=pool(sess,"tail_bf16")
        if i<=pivot:
            logged=f["records"][i]
            match+=int(d["choice"]==logged["token"])
            max_score_diff=max(max_score_diff,abs(d["top"][0][1]-logged["top"][0][1]))
            if i in {0,max(0,pivot-2),pivot-1,pivot}:
                a=audit(sess,zs,maps,d,logged)
                a.update(step=i,ticks=sess.ticks,replay_matches=match,replay_count=i+1)
                probe.append(a);print("EXPRESSION_PROBE",json.dumps(a,allow_nan=False),flush=True)
        if i<pivot:token=f["records"][i]["token"]
        else:
            token=d["choice"] if policy=="original" else char_choice(zs,maps)
            generated.append(dict(step=i,token=token,old_choice=d["choice"],top=d["top"],ticks=sess.ticks))
            print("EXPRESSION_EMIT",json.dumps(generated[-1]),flush=True)
        if token==EOS:break
        sess.emit(dict(choice=token))
    result=dict(case=case,policy=policy,source_job=f["job"],dataset=name,arm=arm,pivot=pivot,
       replay_matches=match,replay_count=pivot+1,max_winner_score_difference=max_score_diff,
       prefix="".join(r["token"] for r in f["records"][:pivot]),
       continuation="".join(g["token"] for g in generated if g["token"]!=EOS),
       generated=generated,probes=probe,native_ticks=sess.ticks,actual_layer_calls=sess.calls,
       seconds=time.perf_counter()-start,limitations=["reconstruction uses recorded forced prefixes; cross-run numerical identity not assumed","token strings decoded in isolation, context-sensitive tokenization may differ","character-prefix mass only over one-step candidates, not semantic or multi-token probability","new prefix-trie policy changes output units and is not a matched token-count correctness benchmark","64-emission local counterfactual, not a full solution"])
    (out/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("EXPRESSION_CASE",json.dumps({k:v for k,v in result.items() if k not in ("probes","generated","prefix")},allow_nan=False),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--case",type=int,required=True);p.add_argument("--policy",choices=["original","prefix"],required=True);p.add_argument("--manifest",required=True);p.add_argument("--extra",type=int,default=64);a=p.parse_args();main(a.case,a.policy,a.manifest,a.extra)
