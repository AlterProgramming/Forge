"""Qwen R1 only. Same frozen adapter, case order, prompts, precision and scorer."""
from ring_replay import ps,bind_one,rebind_one,acc,add_evidence,pick,EOS,SUFFIX,grade
from transformers import AutoTokenizer
from pathlib import Path
import torch, time, random, json, hashlib, sys
torch.set_num_threads(2)
ds,sh=sys.argv[1:]
root=Path("math_manifest")
m=json.loads((root/"manifest.json").read_text())[ds]
p=root/(ds+".jsonl")
assert hashlib.sha256(p.read_bytes()).hexdigest()==m["sha256"]
rows=p.read_text().splitlines()
assert len(rows)==m["count"]
order=list(range(len(rows)));random.Random(20261215).shuffle(order)
case=json.loads(rows[order[int(sh)]])
anchor=AutoTokenizer.from_pretrained(ps.MODELS[3])
out=Path("solo");out.mkdir(exist_ok=True)
@torch.inference_mode()
def test():
    r=ps.Ring(ps.model,ps.tok,ps.layer,ps.MODELS[0],1001)
    r.index=0
    bind_one(r,case['problem']+SUFFIX)
    def record(mode,answer,trace,eos):
        result=dict(mode=mode,dataset=ds,shard=int(sh),case_id=case['id'],prompt=r.prefix,adapter=ps.adapter_sha,
            revision=getattr(r.model.config,'_commit_hash',None),gold=case['gold'],seconds=time.perf_counter()-start,
            output=answer,steps=len(trace),eos=eos,**grade(answer,case['gold']))
        (out/(mode+'.json')).write_text(json.dumps(dict(result,trace=trace),indent=2))
        print('SOLO_RESULT',json.dumps(result),flush=True)
    start=time.perf_counter()
    ids=r.ids
    y=r.model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,num_beams=1,max_new_tokens=512,use_cache=True,pad_token_id=r.tok.eos_token_id)
    trace=y[0,ids.shape[1]:].tolist()
    record('native',r.tok.decode(trace,skip_special_tokens=True),trace,trace[-1] in r.eos)
    start=time.perf_counter()
    trace=[];answer=''
    for i in range(512):
        z=acc.cached_read(r,r.h0)
        assert torch.isfinite(z).all()
        pool={};add_evidence(pool,r,z,1.,anchor,{})
        token=pick(pool)[0];trace.append(token)
        if token==EOS:break
        answer+=token
        if i<511:rebind_one(r,answer)
    record('matched',answer,trace,token==EOS)
test()
