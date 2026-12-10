import argparse, json, math, time, zlib
import numpy as np
import torch
import qwen_kv_compaction_20261209 as base
import transformers.models.qwen3.modeling_qwen3 as qm

model,tok=base.model,base.tok
problems={
"arithmetic":"A warehouse starts with 37 crates of 24 bottles each. Sell three eighths at $7 each, discard 42 broken bottles, and sell the rest at $4 each. Initial cost is $1300 and shipping is $184. Apply 12% tax to positive profit. Then compute the outcome if the initial number of crates doubles but all fixed costs stay unchanged, explain the assumptions, and independently verify both outcomes.",
"logic":"Six people A,B,C,D,E,F sit in six seats. A is not at an end. C is immediately left of D. E is right of B. F is exactly two seats from A. B is not adjacent to C. Enumerate all arrangements with a systematic case analysis, verify the enumeration independently, and explain how it changes if B and C must instead be adjacent.",
"algorithm":"Trace Dijkstra's algorithm from A on an undirected graph with weighted edges AB=7, AC=9, AF=14, BC=10, BD=15, CD=11, CF=2, DE=6, EF=9. Show the priority queue and distances after each step, prove the shortest paths, then recompute if CF changes from 2 to 20 and explain the differences."
}
factors=None

def attention(module,query,key,value,attention_mask,scaling,dropout=0.,**kwargs):
    if factors is None:
        return base.original(module,query,key,value,attention_mask,scaling,dropout=dropout,**kwargs)
    # Dense cache contains only new tokens. The prefix is held as rank-r factors.
    assert query.shape[-2]==1
    ak,bk,av,bv=factors[module.layer_idx]
    repeat=lambda x: qm.repeat_kv(x,module.num_key_value_groups)
    ak,bk,av,bv=map(repeat,(ak,bk,av,bv))
    k,v=repeat(key),repeat(value)
    pre=((query@bk.transpose(-1,-2))@ak.transpose(-1,-2))*scaling
    post=(query@k.transpose(-1,-2))*scaling
    if attention_mask is not None:
        post=post+attention_mask[...,:k.shape[-2]]
    weights=torch.cat([pre,post],dim=-1).softmax(-1,dtype=torch.float32).to(query.dtype)
    p0,p1=weights.split([pre.shape[-1],post.shape[-1]],dim=-1)
    result=(p0@av)@bv+p1@v
    return result.transpose(1,2).contiguous(),weights
qm.eager_attention_forward=attention

def size(x): return x.numel()*x.element_size()

def codec(pairs):
    raw_bytes=0; plain_bytes=0; shuffled_bytes=0; exact=True
    t0=time.time()
    for pair in pairs:
        for x in pair:
            a=x.contiguous().numpy()
            raw=a.tobytes(); raw_bytes+=len(raw)
            c=zlib.compress(raw,1); plain_bytes+=len(c)
            exact &= zlib.decompress(c)==raw
            # Byte-plane shuffle groups floating-point exponent/sign and mantissa bytes.
            b=a.view(np.uint8).reshape(-1,a.itemsize).T.copy()
            c=zlib.compress(b.tobytes(),1); shuffled_bytes+=len(c)
            restored=np.frombuffer(zlib.decompress(c),dtype=np.uint8).reshape(a.itemsize,-1).T.copy().tobytes()
            exact &= restored==raw
    return dict(raw_bytes=raw_bytes,zlib_bytes=plain_bytes,shuffle_zlib_bytes=shuffled_bytes,bitwise_roundtrip=bool(exact),seconds=time.time()-t0,includes_codec_header_per_tensor=True)

def spectra(pairs):
    spec=[]; details=[]; unique=[]
    for l,(k,v) in enumerate(pairs):
        layer=[]
        # Distinct post-RoPE key bit patterns per KV head; exact duplicate merging only.
        for h in range(k.shape[1]):
            a=k[0,h].contiguous().numpy()
            unique.append(len(np.unique(a,axis=0)))
        for name,x in (("key",k),("value",v)):
            u,s,vh=torch.linalg.svd(x,full_matrices=False)
            layer.append((u,s,vh))
            rel=s/s[...,0:1].clamp_min(1e-30)
            energy=s.square().cumsum(-1)/s.square().sum(-1,keepdim=True).clamp_min(1e-30)
            ranks={str(t):(rel>t).sum(-1).flatten().tolist() for t in (1e-3,1e-5,1e-7)}
            energy_ranks={str(t):((energy<t).sum(-1)+1).clamp_max(s.shape[-1]).flatten().tolist() for t in (.99,.999,.9999)}
            details.append(dict(layer=l,tensor=name,ranks=ranks,energy_ranks=energy_ranks,smallest_relative_sv=rel[...,-1].flatten().tolist()))
        spec.append(layer)
    return spec,details,unique

def make_factors(spec,r):
    f=[]; errk=[]; errv=[]; exact_elements=0; total=0
    for layer in spec:
        row=[]
        for i,(u,s,vh) in enumerate(layer):
            a=(u[...,:r]*s[...,None,:r]).contiguous()
            b=vh[...,:r,:].contiguous()
            residual=(s[...,r:].square().sum(-1)/s.square().sum(-1).clamp_min(1e-30)).sqrt()
            (errk if i==0 else errv).extend(residual.flatten().tolist())
            row.extend([a,b])
        f.append(tuple(row))
    return f,float(np.mean(errk)),float(np.mean(errv))

@torch.no_grad()
def run(label):
    global factors
    starttime=time.time(); factors=None; base.biases=None; base.capture=False
    ids=tok.apply_chat_template([{"role":"user","content":problems[label]+" Provide detailed reasoning, step-by-step calculations and verification."}],tokenize=True,add_generation_prompt=True,return_tensors="pt",enable_thinking=True)
    n=ids.shape[-1]; r=model(input_ids=ids,use_cache=True); c=r.past_key_values; z=r.logits[0,-1].float()
    generated=[]
    for i in range(384):
        t=int(z.argmax()); generated.append(t)
        if t==tok.eos_token_id: raise RuntimeError("Early EOS before pivot")
        if i==383: break
        r=base.step(c,t,n+i); c=r.past_key_values; z=r.logits[0,-1].float()
    pairs=base.pairs_of(c); n0=n+383; pivot=generated[-1]
    d=pairs[0][0].shape[-1]
    raw=sum(size(x) for p in pairs for x in p)
    stats=codec(pairs); stats.update(context=label,kind="lossless_codec",positions=n0)
    print("CODEC "+json.dumps(stats),flush=True)
    spec,details,unique=spectra(pairs)
    ranks={}
    for name in ("key","value"):
        rows=[x for x in details if x["tensor"]==name]
        ranks[name]={}
        for field in ("ranks","energy_ranks"):
            ranks[name][field]={}
            for t in rows[0][field]:
                values=[v for x in rows for v in x[field][t]]
                ranks[name][field][t]=dict(min=min(values),median=float(np.median(values)),max=max(values),full_rank_heads=sum(v==d for v in values),heads=len(values))
    structural=dict(context=label,positions=n0,head_dim=d,heads=len(unique),duplicate_key_entries=sum(n0-x for x in unique),min_distinct_keys=min(unique),ranks=ranks,per_head=details)
    print("STRUCTURE "+json.dumps({k:v for k,v in structural.items() if k!="per_head"}),flush=True)
    with open("kv-structure-"+label+".json","w") as f: json.dump({"structure":structural,"codec":stats},f,indent=2)
    # Reference is generated only after the factorization spectra and codec are fixed.
    c=base.make_cache(pairs); t=pivot; teacher=[]; logits=[]
    for i in range(256):
        r=base.step(c,t,n0+i); c=r.past_key_values; z=r.logits[0,-1].float()
        t=int(z.argmax()); teacher.append(t); logits.append(z.clone())
        if t==tok.eos_token_id: break
    results=[]
    target10=max(1,int(n0*d/(10*(n0+d))))
    target2=max(1,int(n0*d/(2*(n0+d))))
    for rank in [None,d,d//2,target2,d//4,target10]:
        if rank is None:
            factors=None; c=base.make_cache(pairs); stored=raw; ek=ev=0.
        else:
            factors,ek,ev=make_factors(spec,rank)
            stored=sum(size(x) for p in factors for x in p)
            # Cache only stores newly generated suffix; no full prefix reconstruction.
            from transformers import DynamicCache
            c=DynamicCache()
        t=pivot; exact=0; kls=[]; maxerrs=[]; all_equal=True
        for i,y in enumerate(teacher):
            r=base.step(c,t,n0+i); c=r.past_key_values; z=r.logits[0,-1].float()
            p=logits[i].log_softmax(-1); q=z.log_softmax(-1)
            kls.append(float((p.exp()*(p-q)).sum()))
            maxerrs.append(float((logits[i]-z).abs().max()))
            all_equal &= torch.equal(logits[i],z)
            t=int(z.argmax())
            if t!=y: break
            exact+=1
        item=dict(context=label,method="identity" if rank is None else "direct_factor_attention",rank=rank,original_positions=n0,represented_positions=n0,original_bytes=raw,stored_factor_bytes=stored,byte_ratio=raw/stored,relative_key_tail_error=ek,relative_value_tail_error=ev,exact_prefix=exact,reference_length=len(teacher),exact_match=exact==len(teacher),bitwise_logits=bool(all_equal),mean_kl_until_divergence=float(np.mean(kls)),max_logit_error_until_divergence=max(maxerrs),uses_future_queries=False)
        results.append(item); print("RESULT "+json.dumps(item),flush=True)
        with open("kv-factor-results-"+label+".json","w") as f: json.dump(results,f,indent=2)
        factors=None
    print("TOTAL_SECONDS",time.time()-starttime,flush=True)
if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--problem",choices=problems,required=True); run(parser.parse_args().problem)
