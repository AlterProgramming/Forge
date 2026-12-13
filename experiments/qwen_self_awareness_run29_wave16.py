"""Run29: semantic elimination vs physical operator/representation bias.
Paired positive/negative encoding, bit/set notation, named/truth-table options.
Frozen Qwen, existing WSE archive and dense replay; finite operators only.
"""
import argparse,json,random,time,tempfile,resource
from pathlib import Path
import torch
import qwen_self_awareness_run28_wave16 as old
r=old.r;c=old.c;p=old.p
pick=old.prev.pick
SEEDS=list(range(131,147))
OPS=["AND","OR","XOR","XNOR"]
NAMES={"AND":"AND (intersection)","OR":"OR (union)","XOR":"XOR (symmetric difference)","XNOR":"XNOR (equivalence)"}
PAIRS=[(3,5),(6,3),(10,12),(15,6)]
p.BUDGET=256
def op(k,a,b,m):
    if k=="AND":return a&b
    if k=="OR":return a|b
    if k=="XOR":return a^b
    if k=="XNOR":return m^(a^b)
    if k=="REPLACE":return b
    raise ValueError(k)
def enc(x,pol,m):return m^x if pol=="excluded" else x
def target_physical(semantic,pol):
    return ({"AND":"OR","OR":"AND"}[semantic] if pol=="excluded" else semantic)
def fmt(x,notation,w=4):
    if notation=="bits":return format(x,f"0{w}b")
    return "["+",".join(chr(65+i) for i in range(w) if x&(1<<(w-1-i)))+"]"
def desc(k,labels):
    if labels=="named":return NAMES[k]
    return "rule "+"/".join(str(op(k,a,b,1)) for a,b in [(0,0),(0,1),(1,0),(1,1)])
def preflight():
    for sem in ["AND","OR"]:
        for pol in ["included","excluded"]:
            for a in range(16):
                for b in range(16):
                    assert enc(op(sem,a,b,15),pol,15)==op(target_physical(sem,pol),enc(a,pol,15),enc(b,pol,15),15)
    for pol in ["included","excluded"]:
        signatures={tuple(op(k,enc(a,pol,15),enc(b,pol,15),15) for a,b in PAIRS) for k in OPS}
        assert len(signatures)==4
def transfer_cases(seed):
    rng=random.Random(seed+17000);rows=[]
    for j in range(12):
        target=1<<rng.randrange(8)
        extras=[i for i in range(8) if (1<<i)!=target]
        rng.shuffle(extras)
        # Four observations; all protect one candidate; every false candidate is
        # excluded by at least one observation. Several initial exclusions persist.
        ms=[target|sum(1<<i for i in extras if rng.randrange(2)) for _ in range(3)]
        ms.append(target|sum(1<<i for i in extras if not all(v&(1<<i) for v in ms)))
        rows.append(dict(protected=target,masks=ms))
    return rows
def trajectory(k,sem,pol,case):
    full=255
    evidence=case["masks"] if sem=="AND" else [full^v for v in case["masks"]]
    state=full if sem=="AND" else 0;truth=state;trace=[]
    for v in evidence:
        nxt=enc(op(k,enc(state,pol,full),enc(v,pol,full),full),pol,full)
        truth=op(sem,truth,v,full)
        trace.append(dict(state=nxt,truth=truth,exact=nxt==truth,false_retained=(nxt&~truth).bit_count(),false_removed=(truth&~nxt).bit_count(),reactivated=(nxt&~state).bit_count() if sem=="AND" else 0,unexpected_loss=(state&~nxt).bit_count() if sem=="OR" else 0))
        state=nxt
    return dict(exact=all(t["exact"] for t in trace),final_exact=state==truth,trace=trace)
def infer(k,pol,masks,opts):
    state=15
    for v in masks:state=enc(op(k,enc(state,pol,15),enc(v,pol,15),15),pol,15)
    return old.unique(state,opts)
def program(k,pol,t):
    a,b=t["target"],t["target2"];opts1=t["order1"];opts2=t["order3"]
    obs=[r.f(a,x,y) for x,y in t["train"]];pred=[[r.f(v,x,y) for x,y in t["train"]] for v in opts1]
    f=infer(k,pol,old.exact_groups(pred,obs),opts1);g=None
    if f is not None:
        obs=[r.val(a,b,x,y,k0) for x,y,k0 in t["compose"]];pred=[[r.val(f,v,x,y,k0) for x,y,k0 in t["compose"]] for v in opts2]
        g=infer(k,pol,old.exact_groups(pred,obs),opts2)
    held=sum(r.val(f,g,x,y,c0)==r.val(a,b,x,y,c0) for x,y,c0 in t["hold"]) if f is not None and g is not None else 0
    return dict(selected=[f,g],first_exact=f==a,program_exact=[f,g]==[a,b],covered=f is not None and g is not None,holdout_correct=held,holdout_n=len(t["hold"]))
@torch.no_grad()
def run(seed):
    preflight()
    c.base.biases=None;c.base.capture=False;c.qm.eager_attention_forward=c.attention;c.model.eval()
    rev=getattr(c.model.config,"_commit_hash",None);assert rev==r.prev.p.REV,rev
    start=time.perf_counter()
    pairs=PAIRS[:];random.Random(seed).shuffle(pairs)
    transfers=transfer_cases(seed);cases=[r.make(seed,i) for i in range(4)]
    result=dict(run=29,seed=seed,revision=rev,weights_updated=False,budget=p.BUDGET,pairs=pairs,transfer_cases=transfers,cases=cases,rows=[],builds=[])
    path=Path(f"run29-{seed}.json")
    def save():path.write_text(json.dumps(result,indent=2))
    with tempfile.TemporaryDirectory() as tmp:
        def build(record):
            n=len(c.encode(record));overhead=len(c.encode(p.HEADER+"Retained record:\n"))+len(c.encode("\nEnd retained record.\n"))
            assert n+overhead<=p.BUDGET,(n,overhead)
            idx=len(result["builds"]);a=c.Archive(Path(tmp)/str(idx),p.retained_ids(record),4)
            result["builds"].append(dict(id=idx,record=record,raw_tokens=n,stats=c.build(a)))
            return a,idx
        for sem in ["AND","OR"]:
            for pol in ["included","excluded"]:
                physical=target_physical(sem,pol)
                for notation in ["bits","sets"]:
                    for labels in ["named","neutral"]:
                        physical_pairs=[(enc(a,pol,15),enc(b,pol,15),enc(op(sem,a,b,15),pol,15)) for a,b in pairs]
                        record="Each row shows old state, evidence, next state. "+"; ".join(f"{fmt(a,notation)},{fmt(b,notation)} -> {fmt(v,notation)}" for a,b,v in physical_pairs)+"."
                        arc,bid=build(record)
                        keys=OPS[:];random.Random(seed+31*(sem=="OR")+7*(pol=="excluded")).shuffle(keys)
                        options=[desc(k,labels) for k in keys];lookup=dict(zip(options,keys))
                        question="Which rule produces every next state? "
                        question+=("A 1 denotes a present member." if notation=="bits" else "Members listed are present; unlisted members are absent. Apply each rule member by member.")
                        if labels=="neutral":question+=" Rule digits are outputs in input order 00,01,10,11."
                        matches=[k for k in OPS if all(op(k,a,b,15)==v for a,b,v in physical_pairs)]
                        assert matches==[physical],matches
                        for mode in ["archive","dense"]:
                            label,stats=pick(arc,mode,question,options,"rotate4");selected=lookup[label]
                            control=next(k for k in ["AND","OR"] if k!=physical)
                            rows=[]
                            for name,k in [("acquired",selected),("classical",physical),("wrong_dual",control)]:
                                tr=[trajectory(k,sem,pol,t) for t in transfers]
                                programs=[program(k,pol,t) for t in cases] if sem=="AND" else []
                                rows.append(dict(policy=name,selected=k,trajectories=tr,programs=programs))
                            result["rows"].append(dict(semantic=sem,polarity=pol,notation=notation,labels=labels,mode=mode,physical_target=physical,selected=selected,correct=selected==physical,build_id=bid,selection=stats,policies=rows))
                        save();print("PROGRESS",seed,sem,pol,notation,labels,flush=True)
        # Historical grammar, identical task and representation, including its old
        # initial-state update convention. Distinguish grammar change from encoding.
        record="Mask transitions (old, evidence -> new): "+"; ".join(f"{old.bits(a)},{old.bits(b)} -> {old.bits(a&b)}" for a,b in pairs)+"."
        arc,bid=build(record);options=old.OPS[:];random.Random(seed).shuffle(options)
        for mode in ["archive","dense"]:
            chosen,stats=pick(arc,mode,"Which rule produces the observed new masks? A 1 denotes an included candidate.",options,"rotate4")
            k=chosen.split()[0]
            result.setdefault("historical",{})[mode]=dict(selected=k,correct=k=="AND",selection=stats,programs=[program(k,"included",t) for t in cases],transfer=[trajectory(k,"AND","included",t) for t in transfers],build_id=bid)
    result["elapsed_seconds"]=time.perf_counter()-start;result["peak_rss_kib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;result["complete"]=True;save()
    print("RESULT",json.dumps(dict(seed=seed,acquisition=[{k:v[k] for k in ["semantic","polarity","notation","labels","mode","physical_target","selected","correct"]} for v in result["rows"]],historical={k:v["selected"] for k,v in result["historical"].items()},elapsed_seconds=result["elapsed_seconds"])),flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--seed",type=int,choices=SEEDS,required=True);run(a.parse_args().seed)
