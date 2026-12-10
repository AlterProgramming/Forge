import argparse, json, time, math
import torch
import numpy as np
from transformers import DynamicCache
import qwen_kv_compaction_20261209 as base
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

model,tok=base.model,base.tok
core=model.model
problems={
"arithmetic":"A warehouse starts with 37 crates of 24 bottles each. Sell three eighths at $7 each, discard 42 broken bottles, and sell the rest at $4 each. Initial cost is $1300 and shipping is $184. Apply 12% tax to positive profit. Then compute the outcome if the initial number of crates doubles but all fixed costs stay unchanged, explain the assumptions, and independently verify both outcomes.",
"logic":"Six people A,B,C,D,E,F sit in six seats. A is not at an end. C is immediately left of D. E is right of B. F is exactly two seats from A. B is not adjacent to C. Enumerate all arrangements with a systematic case analysis, verify the enumeration independently, and explain how it changes if B and C must instead be adjacent.",
"algorithm":"Trace Dijkstra's algorithm from A on an undirected graph with weighted edges AB=7, AC=9, AF=14, BC=10, BD=15, CD=11, CF=2, DE=6, EF=9. Show the priority queue and distances after each step, prove the shortest paths, then recompute if CF changes from 2 to 20 and explain the differences."
}
def bytes_of(t): return t.numel()*t.element_size()
def cache_pair(c,i): return c.key_cache[i],c.value_cache[i]
def hidden(out): return out[0] if isinstance(out,(tuple,list)) else out
def positions(x,start):
    p=torch.arange(start,start+x.shape[1],device=x.device)
    return p,core.rotary_emb(x,p[None])
def run_layer(layer,x,cache,start,mask):
    p,rope=positions(x,start)
    y=layer(x,attention_mask=mask,position_ids=p[None],past_key_value=cache,
        use_cache=True,cache_position=p,position_embeddings=rope)
    return hidden(y)
def causal_mask(x):
    n=x.shape[1]
    mask=torch.full((n,n),torch.finfo(x.dtype).min,dtype=x.dtype,device=x.device).triu(1)
    return mask[None,None]
def chunks(n,prompt_len,strict):
    if not strict: return [(0,n)]
    return [(0,prompt_len)]+[(i,i+1) for i in range(prompt_len,n)]
def project(layer,x,start):
    p,(cos,sin)=positions(x,start)
    a=layer.self_attn
    h=layer.input_layernorm(x)
    shape=(*h.shape[:-1],-1,a.head_dim)
    k=a.k_norm(a.k_proj(h).view(shape)).transpose(1,2)
    v=a.v_proj(h).view(shape).transpose(1,2)
    k,_=apply_rotary_pos_emb(k,k,cos,sin)
    return k,v

class Replay:
    # The only persistent sequence-dependent state is the token tape and selected residual checkpoints.
    # Dense KVs are materialized one layer at a time and discarded after use.
    def __init__(self,tape,stored,prompt_len,strict):
        self.tape=torch.tensor(tape,dtype=torch.int64)
        self.stored={i:h.clone() for i,h in stored.items()}
        self.prompt_len=prompt_len
        self.strict=strict
    def storage(self):
        return bytes_of(self.tape)+sum(bytes_of(h) for h in self.stored.values())
    def step(self,token,verify=None):
        start=time.perf_counter()
        n=len(self.tape)
        current=core.embed_tokens(torch.tensor([[token]]))
        past=core.embed_tokens(self.tape[None])
        new_stored={}
        peak_named=0; replayed=0; projected=0
        key_equal=0; value_equal=0; key_max=0.; value_max=0.
        for i,layer in enumerate(core.layers):
            if i in self.stored:
                past=self.stored[i]
                new_stored[i]=torch.cat([past,current],dim=1)
            # No need to evaluate the historical MLP/attention if the next layer has a checkpoint.
            need_next=(i+1<len(core.layers) and i+1 not in self.stored)
            c=DynamicCache()
            blocks=chunks(n,self.prompt_len,self.strict)
            hist_out=[]
            if need_next:
                for a,b in blocks:
                    x=past[:,a:b]
                    mask=causal_mask(x) if a==0 and b-a>1 else None
                    hist_out.append(run_layer(layer,x,c,a,mask))
                past_next=torch.cat(hist_out,dim=1) if len(hist_out)>1 else hist_out[0]
                replayed+=1
            else:
                ks=[]; vs=[]
                for a,b in blocks:
                    k,v=project(layer,past[:,a:b],a)
                    ks.append(k); vs.append(v)
                k=torch.cat(ks,dim=2) if len(ks)>1 else ks[0]
                v=torch.cat(vs,dim=2) if len(vs)>1 else vs[0]
                c.update(k,v,i)
                del ks,vs,k,v
                past_next=None
                projected+=1
            k,v=cache_pair(c,i)
            if verify is not None:
                rk,rv=verify[i]
                key_equal+=int(torch.equal(k,rk)); value_equal+=int(torch.equal(v,rv))
                key_max=max(key_max,float((k-rk).abs().max()))
                value_max=max(value_max,float((v-rv).abs().max()))
            # Named live state accounting: persistent old/new checkpoints, historical input/output,
            # one-layer KV, live hidden and mask estimate. Excludes opaque torch temporary buffers.
            work=bytes_of(past)+bytes_of(k)+bytes_of(v)+bytes_of(current)
            if past_next is not None: work+=bytes_of(past_next)
            if need_next and not self.strict: work+=n*n*past.element_size()
            if need_next and self.strict: work+=self.prompt_len*self.prompt_len*past.element_size()
            if hist_out and len(hist_out)>1: work+=sum(bytes_of(h) for h in hist_out)
            peak_named=max(peak_named,self.storage()+sum(bytes_of(h) for h in new_stored.values())+work)
            current=run_layer(layer,current,c,n,None)
            del c,k,v,hist_out
            past=past_next
        self.stored=new_stored
        self.tape=torch.cat([self.tape,torch.tensor([token],dtype=torch.int64)])
        z=model.lm_head(core.norm(current))[0,-1].float()
        return z,dict(seconds=time.perf_counter()-start,peak_named_bytes=peak_named,replayed_layers=replayed,projection_only_layers=projected,key_equal_layers=key_equal if verify is not None else None,value_equal_layers=value_equal if verify is not None else None,key_max_abs=key_max if verify is not None else None,value_max_abs=value_max if verify is not None else None)

@torch.no_grad()
def run(label):
    base.biases=None; base.capture=False
    ids=tok.apply_chat_template([{"role":"user","content":problems[label]+" Provide detailed reasoning, step-by-step calculations and verification."}],tokenize=True,add_generation_prompt=True,return_tensors="pt",enable_thinking=True)
    prompt_len=ids.shape[-1]
    obs={i:[] for i in range(len(core.layers))}
    def hook(i):
        def capture(module,args,kwargs):
            x=args[0] if args else kwargs["hidden_states"]
            obs[i].append(x.detach().clone())
        return capture
    handles=[layer.register_forward_pre_hook(hook(i),with_kwargs=True) for i,layer in enumerate(core.layers)]
    t0=time.perf_counter()
    r=model(input_ids=ids,use_cache=True); c=r.past_key_values; z=r.logits[0,-1].float()
    generated=[]
    for i in range(384):
        t=int(z.argmax()); generated.append(t)
        if t==tok.eos_token_id: raise RuntimeError("Early EOS before pivot")
        if i==383: break
        r=base.step(c,t,prompt_len+i); c=r.past_key_values; z=r.logits[0,-1].float()
    for h in handles:h.remove()
    tape=ids[0].tolist()+generated[:-1]; n0=len(tape); pivot=generated[-1]
    states={i:torch.cat(xs,dim=1) for i,xs in obs.items()}
    del obs
    pairs=base.pairs_of(c)
    raw=sum(bytes_of(x) for p in pairs for x in p)
    assert all(h.shape[1]==n0 for h in states.values())
    print("PREFIX "+json.dumps(dict(context=label,positions=n0,prompt_len=prompt_len,raw_bytes=raw,baseline_capture_seconds=time.perf_counter()-t0)),flush=True)
    # Generate an independent full-cache reference. These results are not used to reconstruct a candidate.
    reference=[]; logits=[]; times=[]; t=pivot
    c=base.make_cache(pairs)
    for i in range(256):
        ts=time.perf_counter()
        r=base.step(c,t,n0+i); c=r.past_key_values; z=r.logits[0,-1].float()
        t=int(z.argmax()); reference.append(t); logits.append(z.clone()); times.append(time.perf_counter()-ts)
        if t==tok.eos_token_id: break
    baseline=dict(context=label,method="dense",positions=n0,initial_persistent_bytes=raw,initial_ratio=1.,exact_prefix=len(reference),tested=len(reference),bitwise_logits=True,median_step_seconds=float(np.median(times)),final_persistent_bytes=sum(bytes_of(x) for p in c for x in p))
    results=[baseline]
    print("RESULT "+json.dumps(baseline),flush=True)
    del c,r
    # At 28 layers: five residual checkpoints cost ~1/11 of dense FP32 KV storage.
    # Layer zero is reconstructed directly from the token tape.
    all_checkpoints=list(range(1,len(core.layers)))
    sparse=[5,10,15,20,25]
    tests=[
       ("tape_batch",[],False,64),
       ("sparse_batch",sparse,False,64),
       ("all_layer_batch",all_checkpoints,False,256),
       ("sparse_strict",sparse,True,16),
       ("all_layer_strict",all_checkpoints,True,64),
       ("tape_strict",[],True,4)
    ]
    for name,levels,strict,horizon in tests:
        t0=time.perf_counter()
        replay=Replay(tape,{i:states[i] for i in levels},prompt_len,strict)
        initial=replay.storage()
        exact=0; equal=True; errors=[]; steps=[]; t=pivot; peak=0; first=None
        for i,y in enumerate(reference[:horizon]):
            z,s=replay.step(t,verify=pairs if i==0 else None)
            if first is None:first=s
            steps.append(s["seconds"]); peak=max(peak,s["peak_named_bytes"])
            errors.append(float((z-logits[i]).abs().max()))
            equal &= torch.equal(z,logits[i])
            t=int(z.argmax())
            if t!=y: break
            exact+=1
            if i==0 or (i+1)%8==0:
                print("PROGRESS "+json.dumps(dict(context=label,method=name,exact_prefix=exact,elapsed=time.perf_counter()-t0)),flush=True)
        tested=min(horizon,len(reference))
        final_dense=raw*(n0+len(steps))/n0
        item=dict(context=label,method=name,positions=n0,checkpoint_layers=levels,strict_original_chunk_schedule=strict,initial_persistent_bytes=initial,initial_ratio=raw/initial,final_persistent_bytes=replay.storage(),final_ratio=final_dense/replay.storage(),peak_named_bytes=peak,peak_named_ratio=raw/peak,exact_prefix=exact,tested=tested,exact_match=exact==tested,bitwise_logits=bool(equal),max_logit_error=max(errors),median_step_seconds=float(np.median(steps)),slowdown=float(np.median(steps)/np.median(times)),initial_reconstructed_kv=first,elapsed_seconds=time.perf_counter()-t0,uses_future_queries=False)
        results.append(item); print("RESULT "+json.dumps(item),flush=True)
        with open("kv-recompute-"+label+".json","w") as f: json.dump(results,f,indent=2)
        del replay
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--problem",choices=problems,required=True);run(parser.parse_args().problem)
