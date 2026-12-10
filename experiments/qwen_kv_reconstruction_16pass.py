import argparse,json,math,time,zlib,resource
import numpy as np
import torch
from transformers import DynamicCache
import qwen_kv_recompute_exact_20261209 as prev
base=prev.base
model,tok,core=prev.model,prev.tok,prev.core
B=prev.bytes_of
L=len(core.layers)

# Every pass is a standalone Qwen execution. These configurations are fixed before any results.
CONFIG={
 1:dict(name="strict_token_tape",strict=True,horizon=8,count=0),
 2:dict(name="batched_token_tape",horizon=128,count=0),
 3:dict(name="uniform_checkpoints",horizon=128,count=5),
 4:dict(name="cost_selected_checkpoints",horizon=128,planner=True),
 5:dict(name="byteplane_checkpoints",horizon=128,planner=True,codec="shuffle"),
 6:dict(name="temporal_xor_checkpoints",horizon=128,planner=True,codec="xor"),
 7:dict(name="per_block_adaptive_codec",horizon=128,planner=True,codec="auto"),
 8:dict(name="rolling_recent_residuals",horizon=128,count=3,recent=32),
 9:dict(name="rolling_compressed_residuals",horizon=128,planner=True,recent=32,codec="auto"),
 10:dict(name="resident_tail_layers",horizon=128,count=1,resident=[26,27]),
 11:dict(name="ngram_shared_reconstruction",horizon=128,planner=True,codec="auto",proposal="ngram",width=8),
 12:dict(name="compact_self_draft",horizon=128,planner=True,codec="auto",draft=24,proposal="draft",width=8),
 13:dict(name="confidence_gated_draft",horizon=128,planner=True,codec="auto",draft=24,proposal="confidence",width=8),
 14:dict(name="adaptive_block_width",horizon=128,planner=True,codec="auto",draft=24,proposal="adaptive",width=16),
 15:dict(name="strict_hybrid_reconstruction",horizon=16,planner=True,codec="auto",draft=24,recent=16,proposal="hybrid",width=8,strict=True),
 16:dict(name="integrated_long_context",horizon=256,planner=True,codec="auto",draft=48,recent=64,proposal="hybrid",width=16,long=True)
}
DEFAULT=dict(strict=False,horizon=128,count=0,planner=False,codec="raw",recent=0,resident=[],draft=0,proposal="none",width=1,long=False)

def pb(p):return sum(B(x) for x in p)
def select(p,s):
    n=p[0].shape[2];a=min(4,s,n);tail=min(s-a,n-a)
    idx=torch.tensor(list(range(a))+list(range(n-tail,n)),dtype=torch.long)
    return tuple(x.index_select(2,idx).contiguous() for x in p)
def append_pair(p,q):return tuple(torch.cat([a,b],dim=2) for a,b in zip(p,q))
def encode(x,codec):
    x=x.detach().contiguous()
    if codec=="raw":return ("raw",x.clone(),x.shape[1],B(x)+16)
    a=x.numpy().view(np.uint32).reshape(x.shape[1],x.shape[2])
    candidates=[("raw",a.tobytes())]
    if codec in ("shuffle","auto"):
        candidates.append(("shuffle",zlib.compress(a.view(np.uint8).reshape(-1,4).T.copy().tobytes(),1)))
    if codec in ("xor","auto"):
        d=a.copy()
        if len(d)>1:d[1:]=a[1:]^a[:-1]
        candidates.append(("xor",zlib.compress(d.view(np.uint8).reshape(-1,4).T.copy().tobytes(),1)))
    mode,data=min(candidates,key=lambda p:len(p[1]))
    return mode,data,x.shape[1],len(data)+16
def decode(block):
    mode,data,n,_=block
    if torch.is_tensor(data):return data
    if mode=="raw":a=np.frombuffer(data,dtype=np.uint32).copy()
    else:
        a=np.frombuffer(zlib.decompress(data),dtype=np.uint8).reshape(4,-1).T.copy().reshape(-1).view(np.uint32)
        if mode=="xor":a=np.bitwise_xor.accumulate(a.reshape(n,-1),axis=0)
    return torch.from_numpy(a.reshape(1,n,-1).view(np.float32))
class Store:
    def __init__(self,x,codec):
        self.codec=codec;self.blocks=[encode(x[:,i:i+64],codec) for i in range(0,x.shape[1],64)]
    def size(self):return sum(b[3] for b in self.blocks)
    def get(self):
        ts=[decode(b) for b in self.blocks]
        return torch.cat(ts,dim=1) if len(ts)>1 else ts[0]
    def extend(self,x):
        # Coalesce only the trailing block; old blocks are immutable.
        if self.blocks and self.blocks[-1][2]<64:
            t=torch.cat([decode(self.blocks.pop()),x],dim=1)
        else:t=x
        self.blocks.extend(encode(t[:,i:i+64],self.codec) for i in range(0,t.shape[1],64))
    def trim_append(self,x,w):
        t=torch.cat([self.get(),x],dim=1)[:,-w:].contiguous()
        self.blocks=[encode(t[:,i:i+64],self.codec) for i in range(0,t.shape[1],64)]

def profile(states,n,prompt):
    costs={}
    for i in range(1,L):
        layer=core.layers[i-1];x=states[i-1]
        t=time.perf_counter()
        prev.run_layer(layer,x,DynamicCache(),0,prev.causal_mask(x))
        full=time.perf_counter()-t
        t=time.perf_counter();prev.project(layer,x,0);proj=time.perf_counter()-t
        costs[i]=max(full-proj,1e-7)
    return costs

def plan(states,pairs,n,prompt,cfg,raw):
    t0=time.perf_counter();w=min(cfg["recent"],max(0,n-prompt))
    codec=cfg["codec"];resident=cfg["resident"]
    fixed=B(torch.empty(n,dtype=torch.long))+sum(pb(pairs[i]) for i in resident)
    if cfg["draft"]:fixed+=sum(pb(select(p,cfg["draft"])) for p in pairs)
    recent_cost={i:Store(states[i][:,-w:],codec).size() if w else 0 for i in range(1,L) if i not in resident}
    fixed+=sum(recent_cost.values())
    cost={i:Store(states[i],codec).size()-recent_cost.get(i,0) for i in range(1,L) if i not in resident}
    required={i+1 for i in resident if i+1<L and i+1 not in resident}
    levels=set(required)
    budget=int(raw*.095)
    if cfg["planner"]:
        savings=profile(states,n,prompt)
        # Knapsack on discretized bytes; verify exact byte budget before accepting.
        unit=4096;cap=max(0,(budget-fixed-sum(cost[i] for i in levels))//unit)
        dp={0:(0.,[])}
        for i,c in cost.items():
            if i in levels:continue
            k=max(1,math.ceil(c/unit))
            for used,(v,ls) in list(dp.items()):
                if used+k>cap:continue
                val=v+savings[i]
                if used+k not in dp or val>dp[used+k][0]:dp[used+k]=(val,ls+[i])
        levels.update(max(dp.values(),key=lambda p:p[0])[1])
    elif cfg["count"]:
        for i in np.linspace(1,L-1,cfg["count"]+2,dtype=int)[1:-1]:
            if i not in resident:levels.add(int(i))
    return sorted(levels),time.perf_counter()-t0

class Engine:
    def __init__(self,tape,states,pairs,prompt,levels,cfg):
        self.cfg=cfg;self.prompt=prompt;self.tape=torch.tensor(tape,dtype=torch.long)
        self.w=min(cfg["recent"],max(0,len(tape)-prompt));self.width=cfg["width"]
        self.check={i:Store(states[i],cfg["codec"]) for i in levels}
        self.res={i:tuple(x.clone() for x in pairs[i]) for i in cfg["resident"]}
        self.recent={i:Store(states[i][:,-self.w:],cfg["codec"]) for i in range(1,L) if i not in self.check and i not in self.res} if self.w else {}
        self.draft=[select(p,cfg["draft"]) for p in pairs] if cfg["draft"] else []
        self.roundtrip=all(torch.equal(s.get(),states[i]) for i,s in self.check.items()) and all(torch.equal(s.get(),states[i][:,-self.w:]) for i,s in self.recent.items())
    def size(self):
        return B(self.tape)+sum(s.size() for s in self.check.values())+sum(s.size() for s in self.recent.values())+sum(pb(p) for p in self.res.values())+sum(pb(p) for p in self.draft)
    def pattern(self,pivot,width):
        seq=self.tape.tolist()+[pivot];out=[pivot]
        for _ in range(width-1):
            hit=None
            for k in range(min(8,len(seq)-1),1,-1):
                tail=seq[-k:]
                for i in range(len(seq)-k-1,-1,-1):
                    if seq[i:i+k]==tail:hit=seq[i+k];break
                if hit is not None:break
            if hit is None:break
            out.append(hit);seq.append(hit)
            if hit==tok.eos_token_id:break
        return out
    def propose(self,pivot,limit):
        t0=time.perf_counter();method=self.cfg["proposal"];width=min(self.width,limit)
        out=[pivot];peak=self.size()
        if method in ("ngram","hybrid"):out=self.pattern(pivot,width)
        if self.draft and method in ("draft","confidence","adaptive","hybrid") and (method!="hybrid" or len(out)<3):
            out=[pivot];c=base.make_cache(self.draft)
            for j in range(width-1):
                r=base.step(c,out[-1],len(self.tape)+j);c=r.past_key_values
                peak=max(peak,self.size()+sum(pb(p) for p in c))
                z=r.logits[0,-1].float();top=z.topk(2)
                if method in ("confidence","adaptive","hybrid") and float(top.values[0]-top.values[1])<.35:break
                out.append(int(top.indices[0]))
                if out[-1]==tok.eos_token_id:break
        return out,time.perf_counter()-t0,peak
    def project_blocks(self,layer,x,start,strict):
        if not strict:return prev.project(layer,x,start)
        blocks=prev.chunks(x.shape[1],self.prompt,True) if start==0 else [(j,j+1) for j in range(x.shape[1])]
        pairs=[prev.project(layer,x[:,a:b],start+a) for a,b in blocks]
        return tuple(torch.cat([p[j] for p in pairs],dim=2) for j in range(2))
    def verify(self,inputs,ref=None):
        n=len(self.tape);old_n=n-self.w;strict=self.cfg["strict"];w=len(inputs);t0=time.perf_counter()
        cur=core.embed_tokens(torch.tensor([inputs]));past=core.embed_tokens(self.tape[:old_n][None])
        current_check={};current_recent={};new_res={};delta=[]
        peak=self.size();full=projected=resident_hits=keq=veq=0
        for i,layer in enumerate(core.layers):
            h=None
            if i in self.check:
                h=self.check[i].get();past=h[:,:old_n];current_check[i]=cur.clone()
            if i in self.recent:current_recent[i]=cur.clone()
            need_next=i+1<L and i+1 not in self.check and i+1 not in self.res
            c=DynamicCache();hist=[];recent_h=None
            if i in self.res:
                k,v=self.res[i];c.update(k,v,i);past_next=None;resident_hits+=1
                assert not need_next
            else:
                assert past is not None
                if need_next:
                    for a,b in prev.chunks(old_n,self.prompt,strict):
                        x=past[:,a:b]
                        mask=prev.causal_mask(x) if a==0 and b-a>1 else None
                        hist.append(prev.run_layer(layer,x,c,a,mask))
                    past_next=torch.cat(hist,dim=1) if len(hist)>1 else hist[0];full+=1
                else:
                    k,v=self.project_blocks(layer,past,0,strict);c.update(k,v,i);past_next=None;projected+=1
                if self.w:
                    if i==0:recent_h=core.embed_tokens(self.tape[old_n:][None])
                    elif h is not None:recent_h=h[:,old_n:]
                    else:recent_h=self.recent[i].get()
                    k,v=self.project_blocks(layer,recent_h,old_n,strict);c.update(k,v,i)
            k,v=prev.cache_pair(c,i)
            if ref is not None:
                keq+=int(torch.equal(k,ref[i][0]));veq+=int(torch.equal(v,ref[i][1]))
            outs=[prev.run_layer(layer,cur[:,j:j+1],c,n+j,None) for j in range(w)]
            next_cur=torch.cat(outs,dim=1)
            k,v=prev.cache_pair(c,i)
            if i in self.res:new_res[i]=(k,v)
            if self.draft:delta.append((k[:,:,n:].clone(),v[:,:,n:].clone()))
            work=pb((k,v))+B(cur)+B(next_cur)
            for x in (past,past_next,h,recent_h):
                if x is not None:work+=B(x)
            if len(hist)>1:work+=sum(B(x) for x in hist)
            if need_next:work+=(self.prompt if strict else old_n)**2*cur.element_size()
            peak=max(peak,self.size()+work+sum(B(x) for x in current_check.values())+sum(B(x) for x in current_recent.values())+sum(pb(p) for p in new_res.values())+sum(pb(p) for p in delta))
            cur=next_cur;past=past_next
            del c,k,v,h,hist,recent_h,outs
        logits=torch.stack([model.lm_head(core.norm(cur[:,j:j+1]))[0,-1].float() for j in range(w)])
        emitted=[]
        for j in range(w):
            t=int(logits[j].argmax());emitted.append(t)
            if t==tok.eos_token_id or j+1==w or t!=inputs[j+1]:break
        count=len(emitted)
        for i,x in current_check.items():self.check[i].extend(x[:,:count])
        for i,x in current_recent.items():self.recent[i].trim_append(x[:,:count],self.w)
        for i,p in new_res.items():self.res[i]=tuple(x[:,:,:n+count].contiguous().clone() for x in p)
        if self.draft:self.draft=[select(append_pair(p,tuple(x[:,:,:count] for x in d)),self.cfg["draft"]) for p,d in zip(self.draft,delta)]
        self.tape=torch.cat([self.tape,torch.tensor(inputs[:count],dtype=torch.long)])
        if self.cfg["proposal"] in ("adaptive","hybrid"):
            if count==w and w==self.width:self.width=min(self.cfg["width"],self.width+2)
            elif count<=max(1,w//3):self.width=max(2,self.width//2)
            elif count==w:self.width=min(self.cfg["width"],self.width+1)
        return emitted,logits[:count],dict(seconds=time.perf_counter()-t0,peak=max(peak,self.size()),replayed=full,projected=projected,resident_hits=resident_hits,initial_keys_equal=keq if ref is not None else None,initial_values_equal=veq if ref is not None else None,accepted_guesses=max(0,count-1),proposed_guesses=w-1)

@torch.no_grad()
def run(pass_id):
    cfg=DEFAULT|CONFIG[pass_id];base.biases=None;base.capture=False
    problem=prev.problems["algorithm"]+" Provide detailed reasoning, step-by-step calculations and verification."
    if cfg["long"]:
        problem="Consider this background sequence of independent weighted graph examples.\n"+"\n".join(f"Example {i}: edge AB has weight {i%19+1}; BC has weight {i%11+2}; AC has weight {i%29+8}. The triangle inequality must be checked." for i in range(64))+"\nNow solve the following separate problem: "+problem
    ids=tok.apply_chat_template([{"role":"user","content":problem}],tokenize=True,add_generation_prompt=True,return_tensors="pt",enable_thinking=True)
    prompt=ids.shape[-1];obs={i:[] for i in range(L)}
    def hook(i):
        def f(module,args,kwargs):obs[i].append((args[0] if args else kwargs["hidden_states"]).detach().clone())
        return f
    hooks=[l.register_forward_pre_hook(hook(i),with_kwargs=True) for i,l in enumerate(core.layers)]
    r=model(input_ids=ids,use_cache=True);c=r.past_key_values;z=r.logits[0,-1].float();gen=[]
    for j in range(384):
        t=int(z.argmax());gen.append(t)
        if j==383 or t==tok.eos_token_id:break
        r=base.step(c,t,prompt+j);c=r.past_key_values;z=r.logits[0,-1].float()
    for h in hooks:h.remove()
    if gen[-1]==tok.eos_token_id:raise RuntimeError("reference stopped before compression pivot")
    states={i:torch.cat(xs,dim=1) for i,xs in obs.items()};del obs
    tape=ids[0].tolist()+gen[:-1];n0=len(tape);pivot=gen[-1]
    pairs=base.pairs_of(c);raw=sum(pb(p) for p in pairs)
    levels,planner_seconds=plan(states,pairs,n0,prompt,cfg,raw)
    engine=Engine(tape,states,pairs,prompt,levels,cfg)
    initial=engine.size();assert engine.roundtrip
    print("PLAN "+json.dumps(dict(pass_id=pass_id,config=cfg,positions=n0,raw_bytes=raw,initial_bytes=initial,ratio=raw/initial,checkpoints=levels,codec_roundtrip=engine.roundtrip,planner_seconds=planner_seconds)),flush=True)
    # Candidate state fixed before generating the independent held-out reference.
    ref=[];ref_logits=[];times=[];t=pivot
    for j in range(cfg["horizon"]):
        ts=time.perf_counter();r=base.step(c,t,n0+j);c=r.past_key_values;z=r.logits[0,-1].float();t=int(z.argmax())
        times.append(time.perf_counter()-ts);ref.append(t);ref_logits.append(z.clone())
        if t==tok.eos_token_id:break
    del c,r,states
    t=pivot;exact=0;bitwise=True;maxerr=0.;peak=initial;maxfraction=initial/raw;dt=vt=0.;blocks=proposed=accepted=emitted_count=0;first=None;failure=False;trace=[]
    while exact<len(ref):
        inp,psec,ppeak=engine.propose(t,len(ref)-exact);emitted,z,s=engine.verify(inp,pairs if blocks==0 else None)
        if first is None:first=s;del pairs
        blocks+=1;dt+=psec;vt+=s["seconds"];peak=max(peak,ppeak,s["peak"]);proposed+=s["proposed_guesses"];accepted+=s["accepted_guesses"];emitted_count+=len(emitted)
        maxfraction=max(maxfraction,engine.size()/(raw*len(engine.tape)/n0))
        trace.append(dict(block=blocks,proposed=len(inp),emitted=len(emitted),bytes=engine.size(),width_next=engine.width,seconds=psec+s["seconds"]))
        for j,y in enumerate(emitted):
            bitwise &= torch.equal(z[j],ref_logits[exact]);maxerr=max(maxerr,float((z[j]-ref_logits[exact]).abs().max()))
            if y!=ref[exact]:failure=True;break
            exact+=1
        t=emitted[-1]
        if failure:break
        if blocks==1 or blocks%8==0:print("PROGRESS "+json.dumps(dict(pass_id=pass_id,exact_prefix=exact,blocks=blocks,storage_fraction=maxfraction)),flush=True)
    result=dict(pass_id=pass_id,name=cfg["name"],config=cfg,positions=n0,prompt_tokens=prompt,checkpoint_layers=levels,original_bytes=raw,initial_persistent_bytes=initial,initial_ratio=raw/initial,final_persistent_bytes=engine.size(),max_persistent_fraction=maxfraction,budget_pass=maxfraction<=.1,peak_named_bytes=peak,process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,exact_prefix=exact,tested=len(ref),exact_match=exact==len(ref),bitwise_logits=bool(bitwise),max_logit_error=maxerr,initial_keys_equal=first["initial_keys_equal"],initial_values_equal=first["initial_values_equal"],codec_roundtrip=engine.roundtrip,planner_seconds=planner_seconds,blocks=blocks,proposed_guesses=proposed,accepted_guesses=accepted,tokens_per_block=emitted_count/blocks,proposal_seconds=dt,verification_seconds=vt,seconds_per_emitted_token=(dt+vt)/emitted_count,dense_seconds_per_token=float(np.mean(times)),slowdown=(dt+vt)/emitted_count/np.mean(times),uses_future_queries=False,trace=trace)
    with open("kv-pass-%02d.json"%pass_id,"w") as f:json.dump(result,f,indent=2)
    print("RESULT "+json.dumps({k:v for k,v in result.items() if k!="trace"}),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--pass-id",type=int,choices=range(1,17),required=True);run(p.parse_args().pass_id)
