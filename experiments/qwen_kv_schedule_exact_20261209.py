import argparse,json,time,math
import numpy as np
import torch
from transformers import DynamicCache
import qwen_kv_recompute_exact_20261209 as prev
base=prev.base
model,tok,core=prev.model,prev.tok,prev.core
B=prev.bytes_of
def pairbytes(p): return sum(B(x) for x in p)
def select(p,s):
    n=p[0].shape[2]; a=min(4,s,n); tail=min(s-a,n-a)
    ids=torch.tensor(list(range(a))+list(range(n-tail,n)),dtype=torch.long)
    return tuple(x.index_select(2,ids).contiguous() for x in p)
def append(p,add):return tuple(torch.cat([x,y],dim=2) for x,y in zip(p,add))
class Schedule:
    def __init__(self,tape,states,pairs,prompt,levels,resident,draft,strict):
        self.tape=torch.tensor(tape,dtype=torch.long);self.prompt=prompt
        self.stored={i:states[i].clone() for i in levels}
        self.res={i:tuple(x.clone() for x in pairs[i]) for i in resident}
        self.draft=[select(p,draft) for p in pairs] if draft else []
        self.slots=draft;self.strict=strict
        assert all(i==len(core.layers)-1 or i+1 in levels for i in resident)
    def size(self):
        return B(self.tape)+sum(B(h) for h in self.stored.values())+sum(pairbytes(p) for p in self.res.values())+sum(pairbytes(p) for p in self.draft)
    def propose(self,pivot,width,method):
        n=len(self.tape); inputs=[pivot]; t0=time.perf_counter(); peak=self.size()
        if method=="draft":
            c=base.make_cache(self.draft)
            for j in range(width-1):
                r=base.step(c,inputs[-1],n+j);c=r.past_key_values
                peak=max(peak,self.size()+sum(pairbytes(p) for p in c))
                t=int(r.logits[0,-1].argmax())
                inputs.append(t)
                if t==tok.eos_token_id:break
        elif method=="ngram":
            seq=self.tape.tolist()+inputs
            for j in range(width-1):
                match=None
                for k in range(min(8,len(seq)-1),0,-1):
                    tail=seq[-k:]
                    for i in range(len(seq)-k-1,-1,-1):
                        if seq[i:i+k]==tail:
                            match=seq[i+k];break
                    if match is not None:break
                if match is None:break
                inputs.append(match);seq.append(match)
                if match==tok.eos_token_id:break
        return inputs,time.perf_counter()-t0,peak
    def verify(self,inputs,ref_pairs=None):
        n=len(self.tape); width=len(inputs)
        cur=core.embed_tokens(torch.tensor([inputs]));past=core.embed_tokens(self.tape[None])
        new_stored={};new_res={};delta=[]
        peak=self.size();replays=0;proj=0;hits=0;keq=veq=0
        t0=time.perf_counter()
        for i,layer in enumerate(core.layers):
            if i in self.stored:
                past=self.stored[i];new_stored[i]=cur.clone()
            need_next=i+1<len(core.layers) and i+1 not in self.stored and i+1 not in self.res
            c=DynamicCache();hist=[]
            if i in self.res:
                k,v=self.res[i];c.update(k,v,i);past_next=None;hits+=1
                assert not need_next
            elif need_next:
                assert past is not None
                for a,b in prev.chunks(n,self.prompt,self.strict):
                    x=past[:,a:b]
                    mask=prev.causal_mask(x) if a==0 and b-a>1 else None
                    hist.append(prev.run_layer(layer,x,c,a,mask))
                past_next=torch.cat(hist,dim=1) if len(hist)>1 else hist[0];replays+=1
            else:
                assert past is not None
                ks=[];vs=[]
                for a,b in prev.chunks(n,self.prompt,self.strict):
                    k,v=prev.project(layer,past[:,a:b],a);ks.append(k);vs.append(v)
                c.update(torch.cat(ks,dim=2) if len(ks)>1 else ks[0],torch.cat(vs,dim=2) if len(vs)>1 else vs[0],i)
                del ks,vs,k,v
                past_next=None;proj+=1
            k,v=prev.cache_pair(c,i)
            if ref_pairs is not None:
                keq+=int(torch.equal(k,ref_pairs[i][0]));veq+=int(torch.equal(v,ref_pairs[i][1]))
            # Current proposal tokens always processed individually, preserving decode operation order.
            out=[]
            for j in range(width):
                out.append(prev.run_layer(layer,cur[:,j:j+1],c,n+j,None))
            next_cur=torch.cat(out,dim=1)
            k,v=prev.cache_pair(c,i)
            if i in self.res:new_res[i]=(k,v)
            if self.draft:delta.append((k[:,:,n:].clone(),v[:,:,n:].clone()))
            work=pairbytes((k,v))+B(cur)+B(next_cur)
            if past is not None:work+=B(past)
            if past_next is not None:work+=B(past_next)
            if len(hist)>1:work+=sum(B(h) for h in hist)
            if need_next:work+=(self.prompt if self.strict else n)**2*cur.element_size()
            peak=max(peak,self.size()+work+sum(B(h) for h in new_stored.values())+sum(pairbytes(p) for p in new_res.values())+sum(pairbytes(p) for p in delta))
            del c,k,v,hist,out
            cur=next_cur;past=past_next
        logits=torch.stack([model.lm_head(core.norm(cur[:,j:j+1]))[0,-1].float() for j in range(width)])
        emitted=[]; accepted_guesses=0
        for j in range(width):
            t=int(logits[j].argmax());emitted.append(t)
            if t==tok.eos_token_id:break
            if j+1==width:break
            if t!=inputs[j+1]:break
            accepted_guesses+=1
        count=len(emitted)
        for i,h in new_stored.items():self.stored[i]=torch.cat([self.stored[i],h[:,:count]],dim=1)
        for i,p in new_res.items():self.res[i]=tuple(x[:,:,:n+count].contiguous().clone() for x in p)
        if self.draft:self.draft=[select(append(p,tuple(x[:,:,:count] for x in d)),self.slots) for p,d in zip(self.draft,delta)]
        self.tape=torch.cat([self.tape,torch.tensor(inputs[:count],dtype=torch.long)])
        peak=max(peak,self.size()+sum(B(h) for h in new_stored.values())+sum(pairbytes(p) for p in new_res.values())+sum(pairbytes(p) for p in delta))
        return emitted,logits[:count],dict(seconds=time.perf_counter()-t0,peak=peak,replay_layers=replays,projection_layers=proj,resident_hits=hits,accepted_guesses=accepted_guesses,proposed_guesses=width-1,initial_key_equal=keq if ref_pairs is not None else None,initial_value_equal=veq if ref_pairs is not None else None)
@torch.no_grad()
def run(label):
    base.biases=None;base.capture=False
    ids=tok.apply_chat_template([{"role":"user","content":prev.problems[label]+" Provide detailed reasoning, step-by-step calculations and verification."}],tokenize=True,add_generation_prompt=True,return_tensors="pt",enable_thinking=True)
    prompt=ids.shape[-1];obs={i:[] for i in range(len(core.layers))}
    def hook(i):
        def f(module,args,kwargs):obs[i].append((args[0] if args else kwargs["hidden_states"]).detach().clone())
        return f
    hooks=[l.register_forward_pre_hook(hook(i),with_kwargs=True) for i,l in enumerate(core.layers)]
    r=model(input_ids=ids,use_cache=True);c=r.past_key_values;z=r.logits[0,-1].float();gen=[]
    for j in range(384):
        t=int(z.argmax());gen.append(t)
        if t==tok.eos_token_id:raise RuntimeError("Early EOS")
        if j==383:break
        r=base.step(c,t,prompt+j);c=r.past_key_values;z=r.logits[0,-1].float()
    for h in hooks:h.remove()
    states={i:torch.cat(xs,dim=1) for i,xs in obs.items()};del obs
    tape=ids[0].tolist()+gen[:-1];n0=len(tape);pivot=gen[-1]
    pairs=base.pairs_of(c);raw=sum(pairbytes(p) for p in pairs)
    reference=[];ref_logits=[];times=[];t=pivot
    for j in range(128):
        ts=time.perf_counter();r=base.step(c,t,n0+j);c=r.past_key_values;z=r.logits[0,-1].float();t=int(z.argmax())
        times.append(time.perf_counter()-ts);reference.append(t);ref_logits.append(z.clone())
        if t==tok.eos_token_id:break
    del c,r
    dense_time=float(np.mean(times))
    results=[]
    # Compare under a 10%-of-dense persistent state budget, including the draft cache.
    tests=[
       ("sparse_single",[5,10,15,20,25],[],0,False,1,"none",64),
       ("resident_single",[5,15,25],[27],0,False,1,"none",64),
       ("sparse_ngram8",[5,10,15,20,25],[],0,False,8,"ngram",128),
       ("draft_single",[10,20],[],24,False,1,"none",64),
       ("draft4",[10,20],[],24,False,4,"draft",128),
       ("draft8",[10,20],[],24,False,8,"draft",128),
       ("draft8_strict",[10,20],[],24,True,8,"draft",16)
    ]
    for name,levels,res,slots,strict,width,method,horizon in tests:
        sched=Schedule(tape,states,pairs,prompt,levels,res,slots,strict)
        initial=sched.size();assert initial<=raw*.1
        t=pivot;exact=0;bitwise=True;maxerr=0.;peak=initial;draft_time=verify_time=0.;blocks=0;proposed=accepted=0;emitted_count=0;first=None;budget_peak=initial/raw;failure=False
        limit=min(horizon,len(reference))
        while exact<limit:
            inp,dt,dp=sched.propose(t,min(width,limit-exact),method)
            emitted,z,s=sched.verify(inp,ref_pairs=pairs if blocks==0 else None)
            if first is None:first=s
            blocks+=1;draft_time+=dt;verify_time+=s["seconds"];peak=max(peak,dp,s["peak"]);proposed+=s["proposed_guesses"];accepted+=s["accepted_guesses"];emitted_count+=len(emitted)
            budget_peak=max(budget_peak,sched.size()/(raw*len(sched.tape)/n0))
            for j,y in enumerate(emitted):
                bitwise &= torch.equal(z[j],ref_logits[exact])
                maxerr=max(maxerr,float((z[j]-ref_logits[exact]).abs().max()))
                if y!=reference[exact]:failure=True;break
                exact+=1
            t=emitted[-1]
            if failure:break
            if blocks%8==0:print("PROGRESS "+json.dumps(dict(context=label,method=name,exact=exact,blocks=blocks)),flush=True)
        item=dict(context=label,method=name,positions=n0,checkpoint_layers=levels,resident_layers=res,draft_slots=slots,strict=strict,width=width,exact_prefix=exact,tested=limit,exact_match=exact==limit,bitwise_logits=bool(bitwise),max_logit_error=maxerr,initial_persistent_bytes=initial,initial_ratio=raw/initial,maximum_persistent_fraction=budget_peak,peak_named_bytes=peak,blocks=blocks,proposed_guesses=proposed,accepted_guesses=accepted,tokens_emitted=emitted_count,tokens_per_block=emitted_count/blocks,draft_seconds=draft_time,verification_seconds=verify_time,seconds_per_token=(draft_time+verify_time)/emitted_count,dense_seconds_per_token=dense_time,slowdown=(draft_time+verify_time)/emitted_count/dense_time,initial_kv_equal=dict(keys=first["initial_key_equal"],values=first["initial_value_equal"]),uses_future_queries=False)
        results.append(item);print("RESULT "+json.dumps(item),flush=True)
        with open("kv-schedule-"+label+".json","w") as f:json.dump(results,f,indent=2)
        del sched
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--problem",choices=prev.problems,required=True);run(p.parse_args().problem)
