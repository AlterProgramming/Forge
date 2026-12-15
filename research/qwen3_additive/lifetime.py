"""Exact token-boundary persistence for the existing additive Qwen engine.
The verification uses fixed external inputs; free generation is a separate arm.
Do not load a checkpoint from an untrusted source.
"""
import argparse, hashlib, json, os, random
from collections import deque
from pathlib import Path
import numpy as np
import torch
import transformers
import peft
from engine import Qwen, Session, clock, wse, REVISION
from addition import ADAPTER

FIELDS=("s","h0","ids","scale","_prefix_ids","_prefix_h","_prefix_cache",
        "_common","rec_bank","reference_bank","suffix_bank","_idx")
SCHEMA=1
PROMPT="Explain the steps of adding 38 and 47, using an equation."
FIXED=" First, split the numbers into tens and ones."

def digest(x):
    h=hashlib.sha256()
    def put(v):
        if torch.is_tensor(v):
            t=v.detach().cpu().contiguous()
            put((str(t.dtype),tuple(t.shape)))
            h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(v,np.ndarray):
            put((str(v.dtype),v.shape));h.update(v.tobytes())
        elif isinstance(v,dict):
            for k in sorted(v):put(k);put(v[k])
        elif isinstance(v,(list,tuple,deque)):
            put(len(v))
            for item in v:put(item)
        elif isinstance(v,transformers.DynamicCache):
            put([(type(l).__name__,l.get_seq_length(),getattr(l,"keys",None),
                  getattr(l,"values",None)) for l in v.layers])
        else:
            h.update(repr(v).encode());h.update(b"\\0")
    put(x)
    return h.hexdigest()

def config(net,kind,adapter):
    files=sorted(ADAPTER.glob("*.safetensors"))
    assert files
    return dict(schema=SCHEMA,kind=kind,adapter=adapter,base=REVISION,
                communication=net.sha,answer=[(p.name,hashlib.sha256(p.read_bytes()).hexdigest()) for p in files],
                controller=clock.digest,torch=str(torch.__version__),
                transformers=transformers.__version__,peft=peft.__version__,
                mode="full",prompt=PROMPT,source=os.getenv("GITHUB_SHA"))

def atomic(path,value):
    tmp=path.with_suffix(".tmp")
    torch.save(value,tmp)
    tmp.replace(path)

def save(path,session,ids,tokens,trace,meta,ended):
    data=dict(meta=meta,state=session.state,history=list(session.history),
              history_maxlen=session.history.maxlen,
              ring={k:getattr(session.r,k) for k in FIELDS if hasattr(session.r,k)},
              next_ids=ids,tokens=tokens,trace=trace,ended=ended,
              torch_rng=torch.get_rng_state(),python_rng=random.getstate(),
              numpy_rng=np.random.get_state())
    atomic(path,data)
    return data

def restore(path,net,meta):
    data=torch.load(path,map_location="cpu",weights_only=False)
    assert data["meta"]==meta,"checkpoint identity mismatch"
    assert not data["ended"],"EOS is terminal; do not continue this generation"
    s=Session(net.net,"full")
    s.state=data["state"]
    s.history=deque(data["history"],maxlen=data["history_maxlen"])
    for k,v in data["ring"].items():setattr(s.r,k,v)
    core,head=wse.decoder(s.r)
    s.r._core=core;s.r.head=head;s.r.norm=core.norm
    torch.set_rng_state(data["torch_rng"])
    random.setstate(data["python_rng"]);np.random.set_state(data["numpy_rng"])
    return s,data["next_ids"],data["tokens"],data["trace"]

@torch.inference_mode()
def run(args):
    torch.set_num_threads(2);torch.manual_seed(512);random.seed(512);np.random.seed(512)
    net=Qwen(ADAPTER if args.adapter=="on" else None)
    meta=config(net,args.kind,args.adapter)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    fixed=net.tok.encode(FIXED,add_special_tokens=False)
    assert len(fixed)>=3
    if args.resume:
        session,ids,tokens,trace=restore(Path(args.resume),net,meta)
    else:
        session=Session(net.net,"full")
        ids=net.encode("Follow the user's instructions precisely.",PROMPT)
        tokens=[];trace=[]
    assert len(tokens)<args.blocks
    initial_clock=int(session.state["clock"])
    native=clock.advance;read=wse.cached_read;layers=wse.cached_layers
    evidence={}
    def capture_native(x,st):
        tape,nxt=native(x,st)
        if args.kind=="gate":
            evidence["native_ticks"]=[digest([v[i] for v in tape]) for i in range(105)]
        return tape,nxt
    def capture_read(r,h):
        z=read(r,h)
        if args.kind=="gate":evidence.setdefault("readouts",[]).append(digest(z))
        return z
    def capture_layers(r,h,bank,bs):
        z=layers(r,h,bank,bs)
        if args.kind=="gate":evidence.setdefault("layers",[]).append([bank,digest(z)])
        return z
    clock.advance=capture_native;wse.cached_read=capture_read;wse.cached_layers=capture_layers
    ended=False
    try:
        with net.answer_weights():
            for index in range(len(tokens),args.blocks):
                evidence.clear()
                predicted,row=session.step(ids)
                chosen=fixed[index%len(fixed)] if args.kind=="gate" else predicted
                tokens.append(chosen)
                ids=torch.cat((ids,torch.tensor([[chosen]],dtype=ids.dtype)),dim=1)
                ended=args.kind=="free" and chosen in net.ends
                trace.append(dict(index=index,predicted=predicted,chosen=chosen,row=row,
                                  **evidence,causal=digest([session.state,list(session.history),
                                      {k:getattr(session.r,k) for k in FIELDS if hasattr(session.r,k)}])))
                checkpoint=save(out/"state.pt",session,ids,tokens,trace,meta,ended)
                print("LIFETIME_BLOCK",index+1,row["clock"],predicted,flush=True)
                if ended:break
    finally:
        clock.advance=native;wse.cached_read=read;wse.cached_layers=layers
    result=dict(meta=meta,blocks=len(tokens),native_ticks=len(tokens)*105,
                new_ticks=int(session.state["clock"])-initial_clock,
                controller_clock=int(session.state["clock"]),ended=ended,
                regional_update_windows_observed=sum(len(r["row"]["events"]) for r in trace),
                text=net.tok.decode(tokens,skip_special_tokens=True),
                state_digest=digest(checkpoint),trace=trace)
    (out/"report.json").write_text(json.dumps(result,allow_nan=False))
    print("LIFETIME_REPORT",json.dumps({k:v for k,v in result.items() if k!="trace"}),flush=True)

def compare(a,b):
    ref=json.loads((Path(a)/"report.json").read_text())
    resumed=json.loads((Path(b)/"report.json").read_text())
    assert ref["blocks"]==resumed["blocks"]==3
    assert resumed["new_ticks"]==210 and ref["new_ticks"]==315
    assert ref["trace"]==resumed["trace"],"first mismatch in native tape, regional computation or readout"
    assert ref["state_digest"]==resumed["state_digest"],"checkpoint state mismatch"
    print("EXACT_RESTART_PASS",json.dumps(dict(adapter=ref["meta"]["adapter"],
          split_tick=105,verified_following_native_ticks=210,
          verified_language_update_windows=28,reference_state_digest=ref["state_digest"])),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--kind",choices=["gate","free"],default="gate")
    p.add_argument("--adapter",choices=["on","off"],default="on")
    p.add_argument("--blocks",type=int,default=3)
    p.add_argument("--output")
    p.add_argument("--resume")
    p.add_argument("--compare",nargs=2)
    a=p.parse_args()
    if a.compare:compare(*a.compare)
    else:run(a)
