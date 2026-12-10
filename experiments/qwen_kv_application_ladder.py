import argparse,copy,hashlib,inspect,json,math,os,re,struct,tempfile,time
import numpy as np
import torch
from transformers import DynamicCache
import qwen_kv_wave2_peak as peak
w2,w1,prev,base=peak.w2,peak.w1,peak.prev,peak.base
model,tok,core=peak.model,peak.tok,peak.core
B,L=peak.B,peak.L
CFG=w2.DEFAULT|dict(bits=6,norm=True,batch=True,sdpa=True,fuse=False)
CHUNK=384
EOS=tok.eos_token_id
KV_PER_TOKEN=2*L*model.config.num_key_value_heads*model.config.head_dim*4
SYSTEM="You are a precise assistant using the supplied records. Follow the requested answer format. Do not invent facts. Give the requested answer only, without an explanation."

def enc(s):return tok.encode(s,add_special_tokens=False)
def prefix(body):return enc("<|im_start|>system\n"+SYSTEM+"<|im_end|>\n<|im_start|>user\n"+body)
def question(q,new_turn=False,ended=False):
    pre=("" if ended else "<|im_end|>")+"\n<|im_start|>user\n" if new_turn else "\n"
    return enc(pre+q+"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
def text_of(ids):return tok.decode(ids,skip_special_tokens=True).strip()
def score(answer,expected,kind):
    if kind=="json":
        try:return json.loads(answer)==expected
        except Exception:return False
    if kind=="number":
        return re.fullmatch(r"[+-]?\d+",answer.strip()) is not None and int(answer.strip())==int(expected)
    return answer.strip()==str(expected).strip()
def records(n,seed=0):
    # Synthetic records with known answers, no private or external data.
    return "\n".join(f"Item R{i:04d}: quantity={((i*13+seed*7)%87)+10}; location=Z{(i*5+seed)%19:02d}; batch=B{(i*37+seed*11)%997:03d}." for i in range(n))
def quantity(i,s=0):return ((i*13+s*7)%87)+10
def loc(i,s=0):return f"Z{(i*5+s)%19:02d}"
def batch(i,s=0):return f"B{(i*37+s*11)%997:03d}"
def record_question(i,field="quantity"):
    return f"What is the {field} of item R{i:04d}? Return only the {'integer' if field=='quantity' else 'identifier'}."
def task(pid):
    roots={};ops=[];bits=6
    def root(name,body):roots[name]=body
    def turn(name,parent,q,expected,kind="text",limit=24,snapshot=False,mid=0,tool=None):
        ops.append(dict(name=name,parent=parent,q=q,expected=expected,kind=kind,limit=limit,snapshot=snapshot,mid=mid,tool=tool))
    if pid==1:
        name="single-record memory";root("doc",records(8));turn("a","doc",record_question(3),quantity(3),"number",12)
    elif pid==2:
        name="structured extraction";root("doc",records(24));turn("a","doc","Return the location and batch of R0011 as JSON with exactly the keys location and batch.",{"location":loc(11),"batch":batch(11)},"json",48)
    elif pid==3:
        name="computed answer";root("doc",records(18));turn("a","doc","Add the quantities of R0004 and R0007. Return the sum as an integer only.",quantity(4)+quantity(7),"number",12)
    elif pid==4:
        name="one document, three questions";root("doc",records(30))
        for j,i in enumerate([3,17,27]):turn(f"a{j}","doc",record_question(i,"batch"),batch(i),"text",12)
    elif pid==5:
        name="conversation follow-up";root("doc",records(20))
        turn("chat","doc",record_question(8),quantity(8),"number",12)
        turn("chat",None,"Add 5 to the quantity you just reported. Return only the resulting integer.",quantity(8)+5,"number",12)
    elif pid==6:
        name="pause and resume mid-answer";root("doc",records(28))
        turn("chat","doc","Return JSON containing quantity, location and batch for R0013, with exactly those three keys.",{"quantity":quantity(13),"location":loc(13),"batch":batch(13)},"json",64,mid=4)
    elif pid==7:
        name="cold restart before a new question";root("doc",records(40))
        turn("chat","doc",record_question(19,"location"),loc(19),"text",12,snapshot=True)
        turn("chat",None,record_question(31,"batch"),batch(31),"text",12,snapshot=True)
    elif pid==8:
        name="alternative calculations from a shared state";root("doc",records(32))
        for j,d in enumerate([2,5,10]):turn(f"branch{j}","doc",f"Add {d} to the quantity of R0014. Return only the integer.",quantity(14)+d,"number",12,snapshot=True)
    elif pid==9:
        name="software documentation lookup";root("doc","Release notes:\n"+ "\n".join(f"Module M{i:02d}: API version v{i%4+1}; return value on empty input={i*3+2}; retry limit={i%5+1}." for i in range(40)))
        turn("dev","doc","What does module M17 return on empty input? Return only the integer.",53,"number",12)
        turn("dev",None,"What is the retry limit of module M17? Return only the integer.",3,"number",12)
    elif pid==10:
        name="tool request and response";root("doc",records(20)+"\nAvailable local lookup tool: lookup(item). To call it, return exactly the item identifier.")
        turn("agent","doc","Request the lookup tool for item R0012. Return only the item identifier.","R0012","text",12)
        turn("agent",None,"",quantity(12),"number",12,tool={"valid":"R0012","reply":f"Local tool result: quantity of R0012 is {quantity(12)}. Return only that quantity as an integer."})
    elif pid==11:
        name="correcting earlier information";root("doc",records(36))
        turn("chat","doc",record_question(7),quantity(7),"number",12)
        turn("chat",None,"Correction: item R0007 now has quantity 123. What is its current quantity? Return only the integer.",123,"number",12,snapshot=True)
    elif pid==12:
        name="larger catalog search";root("doc",records(100));bits=4
        turn("a","doc",record_question(4,"batch"),batch(4),"text",12,snapshot=True)
        turn("b","doc",record_question(88),quantity(88),"number",12)
    elif pid==13:
        name="long manual, separate readers";root("doc",records(150));bits=4
        for j,i in enumerate([5,77,143]):turn(f"reader{j}","doc",record_question(i,"location"),loc(i),"text",12)
    elif pid==14:
        name="six clients sharing a catalog";root("doc",records(54));bits=4
        for j,i in enumerate([1,10,21,33,44,51]):turn(f"client{j}","doc",record_question(i,"batch"),batch(i),"text",12,snapshot=(j%2==0))
    elif pid==15:
        name="four independent saved sessions";bits=4
        for j in range(4):root(f"doc{j}",records(45,j+1))
        for j in range(4):turn(f"client{j}",f"doc{j}",record_question(16),quantity(16,j+1),"number",12,snapshot=True)
        for j in [3,1,0,2]:turn(f"client{j}",None,record_question(32,"batch"),batch(32,j+1),"text",12,snapshot=True)
    elif pid==16:
        name="large shared catalog with correction and tool result";root("doc",records(220));bits=6
        turn("agent","doc","For the local lookup tool, return the item identifier R0199 exactly.","R0199","text",12,snapshot=True)
        turn("reader","doc",record_question(11,"location"),loc(11),"text",12)
        turn("agent",None,"",quantity(199),"number",12,tool={"valid":"R0199","reply":f"Local tool result: R0199 quantity={quantity(199)}. Return only the quantity as an integer."})
        turn("reader",None,"Correction: R0011 location is NEW. Return the new location identifier only.","NEW","text",12,snapshot=True)
        turn("audit","doc",record_question(199,"batch"),batch(199),"text",12,snapshot=True)
    else:raise ValueError(pid)
    return name,roots,ops,bits

def mask(x,start):
    w=x.shape[1];p=torch.arange(start,start+w);k=torch.arange(start+w)
    m=torch.zeros((w,start+w),dtype=x.dtype)
    m.masked_fill_(k[None,:]>p[:,None],torch.finfo(x.dtype).min)
    return m[None,None]

def forward(c,ids,start):
    x=torch.tensor([ids],dtype=torch.long);p=torch.arange(start,start+len(ids))
    extra={'logits_to_keep':1} if 'logits_to_keep' in inspect.signature(model.forward).parameters else {}
    return model(input_ids=x,past_key_values=c,position_ids=p[None],cache_position=p,use_cache=True,**extra)

def shallow(c):
    out=DynamicCache()
    for i,(k,v) in enumerate(c):out.update(k,v,i)
    return out
def dense_size(c):return sum(w1.pb(p) for p in c)
class Dense:
    def __init__(self,c,tape):
        self.c=c;self.tape=list(tape);self.ended=False;self.last=""
    def fork(self):
        r=Dense(shallow(self.c),self.tape);r.ended=self.ended;r.last=self.last;return r
    def ingest(self,ids):
        z=None
        for a in range(0,len(ids),CHUNK):
            block=ids[a:a+CHUNK];r=forward(self.c,block,len(self.tape))
            self.c=r.past_key_values;self.tape.extend(block);z=r.logits[0,-1].float()
        return z
    def generate(self,qids,limit):
        ts=time.perf_counter();z=self.ingest(qids);prefill=time.perf_counter()-ts
        ts=time.perf_counter();out=[]
        for _ in range(limit):
            t=int(z.argmax());out.append(t);z=self.ingest([t])
            if t==EOS:break
        self.ended=out[-1]==EOS;self.last=text_of(out)
        return out,dict(query_seconds=prefill,decode_seconds=time.perf_counter()-ts)

class Packed:
    def __init__(self,tape,compact,cfg):
        self.tape=torch.tensor(tape,dtype=torch.long) if not torch.is_tensor(tape) else tape
        self.compact=compact;self.cfg=cfg;self.ended=False;self.last=""
        self.peak=0;self.verified_blocks=0;self.proposed=0;self.accepted=0;self.draft_time=0.;self.verify_time=0.
    def size(self):return B(self.tape)+(self.compact.size() if self.compact is not None else 0)
    def fork(self):
        cp=None
        if self.compact is not None:
            cp=copy.copy(self.compact);cp.blocks={i:list(bs) for i,bs in self.compact.blocks.items()}
        s=Packed(self.tape,cp,self.cfg);s.ended=self.ended;s.last=self.last;return s
    def rebuild(self,ids,greedy=False):
        # Rebuild one historical layer at a time. Do not use lossy stored inputs for verification.
        start=time.perf_counter();n=len(self.tape);cur=core.embed_tokens(torch.tensor([ids]));past=core.embed_tokens(self.tape[None]);states={};pm=self.size()
        for i,layer in enumerate(core.layers):
            states[i]=cur.detach().clone()
            c=DynamicCache()
            if i+1<L:
                chunks=[]
                for a in range(0,n,CHUNK):
                    h=past[:,a:a+CHUNK];chunks.append(prev.run_layer(layer,h,c,a,mask(h,a)))
                next_past=torch.cat(chunks,dim=1)
                extra=sum(B(h) for h in chunks)+B(next_past)+min(CHUNK,n)*n*4
            else:
                k,v=w2.project(layer,past,0);c.update(k,v,i);del k,v
                next_past=None;extra=0;chunks=[]
            # Process known user input or proposed continuation as a causal block.
            cur=prev.run_layer(layer,cur,c,n,mask(cur,n))
            pm=max(pm,self.size()+B(past)+B(cur)+extra+w1.pb(prev.cache_pair(c,i))+sum(B(x) for x in states.values()))
            past=next_past;del c,chunks
        # Avoid allocating vocabulary logits for all user input tokens.
        logits=model.lm_head(core.norm(cur if greedy else cur[:,-1:]))[0].float()
        k=len(ids)
        if greedy:
            for j in range(1,len(ids)):
                if ids[j]!=int(logits[j-1].argmax()) or ids[j-1]==EOS:k=j;break
        accepted=ids[:k]
        if self.compact is not None:self.compact.append({i:h[:,:k] for i,h in states.items()})
        self.tape=torch.cat([self.tape,torch.tensor(accepted,dtype=torch.long)])
        self.peak=max(self.peak,pm,self.size());self.verify_time+=time.perf_counter()-start
        return accepted,logits[k-1] if greedy else logits[-1]
    def generate(self,qids,limit,mid=0,folder=None):
        self.peak=self.size();self.verified_blocks=self.proposed=self.accepted=0;self.draft_time=self.verify_time=0.
        ts=time.perf_counter();_,z=self.rebuild(qids);query=time.perf_counter()-ts
        ts=time.perf_counter();out=[];p=int(z.argmax());restores=[];did_mid=False
        while len(out)<limit:
            width=min(12,limit-len(out))
            if mid and not did_mid:width=min(width,max(1,mid-len(out)))
            inp=[p];t0=time.perf_counter()
            if self.compact is not None and width>1 and p!=EOS:
                # 8-bit temporary proposal cache; read one layer at a time.
                draft=peak.Draft(self.compact,self.tape,8)
                for j in range(width-1):
                    zz=draft.step(inp[-1]);top=zz.topk(2)
                    if float(top.values[0]-top.values[1])<.15:break
                    inp.append(int(top.indices[0]))
                    if inp[-1]==EOS:break
                self.peak=max(self.peak,self.size()+draft.peak);del draft
            self.draft_time+=time.perf_counter()-t0
            accept,z=self.rebuild(inp,greedy=True);out.extend(accept)
            self.verified_blocks+=1;self.proposed+=len(inp)-1;self.accepted+=len(accept)-1
            p=int(z.argmax())
            if mid and not did_mid and len(out)>=mid and out[-1]!=EOS and len(out)<limit:
                # Actually discard and reload the persisted sequence state; retain only the next token scalar.
                snap,restored=roundtrip(self,folder,"mid",pending=p)
                p=restored
                restores.append(snap);did_mid=True
            if out[-1]==EOS:break
        self.ended=out[-1]==EOS;self.last=text_of(out)
        return out,dict(query_seconds=query,decode_seconds=time.perf_counter()-ts,verified_blocks=self.verified_blocks,proposed=self.proposed,accepted=self.accepted,peak_named_bytes=self.peak,draft_seconds=self.draft_time,verify_seconds=self.verify_time,mid_restores=restores,mid_requested=bool(mid),mid_done=did_mid)

def save(s,path,pending=None):
    # Plain data file: length-prefixed JSON, raw int64 tokens, packed activation blocks.
    blocks=[]
    if s.compact is not None:
        for i,bs in s.compact.blocks.items():
            for b in bs:
                assert b.bits<32 and b.idx is None
                blocks.append((i,b))
    header=dict(cfg=s.cfg,n=len(s.tape),ended=s.ended,last=s.last,pending=pending,has_compact=s.compact is not None,blocks=[dict(layer=i,shape=list(b.shape),bits=b.bits,group=b.group,scale_len=len(b.scales),data_len=len(b.data),nbytes=b.nbytes) for i,b in blocks])
    raw=json.dumps(header,separators=(",",":")).encode()
    with open(path,"wb") as f:
        f.write(struct.pack("<Q",len(raw)));f.write(raw);f.write(s.tape.numpy().tobytes())
        for _,b in blocks:f.write(b.scales);f.write(b.data)
def load(path):
    with open(path,"rb") as f:
        h=json.loads(f.read(struct.unpack("<Q",f.read(8))[0]));t=torch.from_numpy(np.frombuffer(f.read(h["n"]*8),dtype=np.int64).copy());cp=None
        if h["has_compact"]:
            cp=w2.CompactInputs.__new__(w2.CompactInputs);cp.cfg=h["cfg"];cp.n=h["n"];cp.blocks={i:[] for i in range(1,L)}
            for x in h["blocks"]:
                b=w2.Block.__new__(w2.Block);b.cfg=h["cfg"];b.shape=tuple(x["shape"]);b.bits=x["bits"];b.group=x["group"];b.nbytes=x["nbytes"];b.idx=b.corr=None
                b.scales=f.read(x["scale_len"]);b.data=f.read(x["data_len"]);cp.blocks[x["layer"]].append(b)
        assert f.read(1)==b""
    s=Packed(t,cp,h["cfg"]);s.ended=h["ended"];s.last=h["last"]
    return s,h["pending"]
def digest(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()
def roundtrip(s,folder,label,pending=None):
    path=os.path.join(folder,label+".bin");check=path+".check";ts=time.perf_counter();save(s,path,pending);write=time.perf_counter()-ts
    size=os.path.getsize(path);sha=digest(path);n=len(s.tape)
    # Release this session's references before reading saved data.
    s.tape=None;s.compact=None
    ts=time.perf_counter();loaded,p=load(path);read=time.perf_counter()-ts
    save(loaded,check,p);same=digest(check)==sha;os.remove(check)
    assert same and len(loaded.tape)==n and p==pending
    s.tape=loaded.tape;s.compact=loaded.compact;s.ended=loaded.ended;s.last=loaded.last
    return dict(label=label,bytes=size,write_seconds=write,read_seconds=read,byte_identical=same),p

def init_root(body,cfg):
    ids=prefix(body)
    compact=w2.CompactInputs.__new__(w2.CompactInputs);compact.cfg=cfg;compact.n=len(ids);compact.blocks={i:[] for i in range(1,L)}
    encoding=[0.]
    def hook(i):
        def f(module,args,kwargs):
            if i==0:return
            ts=time.perf_counter()
            x=args[0] if args else kwargs["hidden_states"]
            h=module.input_layernorm(x.float())
            compact.blocks[i].append(w2.Block(h,cfg))
            encoding[0]+=time.perf_counter()-ts
        return f
    hooks=[l.register_forward_pre_hook(hook(i),with_kwargs=True) for i,l in enumerate(core.layers)]
    c=DynamicCache();ts=time.perf_counter()
    for a in range(0,len(ids),CHUNK):
        r=forward(c,ids[a:a+CHUNK],a);c=r.past_key_values
    seconds=time.perf_counter()-ts
    for h in hooks:h.remove()
    del r
    assert all(sum(b.shape[1] for b in bs)==len(ids) for bs in compact.blocks.values())
    return Dense(c,ids),Packed(ids,compact,cfg),dict(tokens=len(ids),dense_bytes=dense_size(c),packed_bytes=B(torch.tensor(ids,dtype=torch.long))+compact.size(),prefill_seconds=seconds-encoding[0],encode_seconds=encoding[0],total_build_seconds=seconds)

def q_for(op,session):
    if op["tool"]:
        t=op["tool"];return t["reply"] if session.last==t["valid"] else "Local tool rejected the previous request. Return ERROR only."
    return op["q"]
def run_turn(s,op,folder,packed,seq):
    q=q_for(op,s);qids=question(q,new_turn=op["parent"] is None,ended=s.ended)
    snapshot=None
    if packed and op["snapshot"]:snapshot,_=roundtrip(s,folder,"before-"+str(seq))
    if packed:out,stats=s.generate(qids,op["limit"],mid=op["mid"],folder=folder)
    else:out,stats=s.generate(qids,op["limit"])
    ans=text_of(out)
    return dict(name=op["name"],question=q,expected=op["expected"],answer=ans,correct=score(ans,op["expected"],op["kind"]),tokens=out,output_tokens=len(out),context_positions=len(s.tape),snapshot=snapshot,**stats)
def unique_packed(sessions):
    seen=set();total=0
    for s in sessions.values():
        key=id(s.tape)
        if key not in seen:seen.add(key);total+=B(s.tape)
        if s.compact is not None:
            for bs in s.compact.blocks.values():
                for b in bs:
                    key=id(b)
                    if key not in seen:seen.add(key);total+=b.nbytes
    return total
def unique_dense(sessions):
    seen=set();total=0
    for s in sessions.values():
        for k,v in s.c:
            for x in (k,v):
                key=x.untyped_storage().data_ptr()
                if key not in seen:seen.add(key);total+=x.untyped_storage().nbytes()
    return total
def ideal_dense(sessions,roots,parents):
    # Ideal shared read-only prefix pages. Count each root once, each fork's private suffix once.
    return KV_PER_TOKEN*(sum(len(sessions[r].tape) for r in roots)+sum(len(s.tape)-len(sessions[parents[k]].tape) for k,s in sessions.items() if k not in roots))
def prefix_agreement(a,b):
    n=0
    for x,y in zip(a,b):
        if x!=y:break
        n+=1
    return n

@torch.no_grad()
def run(pid):
    name,roots,ops,bits=task(pid);cfg=CFG|dict(bits=bits)
    w2.cfg_global=cfg;prev.project=w2.project;w2.qm.eager_attention_forward=w2.attention
    base.biases=None;base.capture=False
    dense={};packed={};root_stats={};parents={}
    for key,body in roots.items():
        dense[key],packed[key],root_stats[key]=init_root(body,cfg)
    print("PLAN "+json.dumps(dict(pass_id=pid,name=name,bits=bits,roots=root_stats,turns=len(ops))),flush=True)
    results=[];ds_peak=unique_dense(dense);ps_peak=unique_packed(packed);ideal_peak=ds_peak
    # Independent dense application reference; no future answers used by compressed state.
    dense_turns=[]
    with tempfile.TemporaryDirectory() as folder:
        for j,op in enumerate(ops):
            k=op["name"]
            if op["parent"] is not None:
                dense[k]=dense[op["parent"]].fork();parents[k]=op["parent"]
            r=run_turn(dense[k],op,folder,False,j);dense_turns.append(r)
            ds_peak=max(ds_peak,unique_dense(dense));ideal_peak=max(ideal_peak,ideal_dense(dense,roots,parents))
        del dense
        # A text-only control has the same verifier but never builds draft storage.
        # It starts from the original first root and tests only the first question.
        first=ops[0];orig=packed[first["parent"]]
        tape_control=Packed(orig.tape,None,cfg);control=run_turn(tape_control,first,folder,True,-1);del tape_control
        for j,op in enumerate(ops):
            k=op["name"]
            if op["parent"] is not None:packed[k]=packed[op["parent"]].fork()
            cand=run_turn(packed[k],op,folder,True,j);ref=dense_turns[j]
            agree=cand["tokens"]==ref["tokens"] and cand["question"]==ref["question"]
            row=dict(index=j,exact=agree,exact_prefix=prefix_agreement(cand["tokens"],ref["tokens"]),dense=ref,packed=cand)
            results.append(row);ps_peak=max(ps_peak,unique_packed(packed))
            print("TURN "+json.dumps(dict(index=j,exact=agree,dense_correct=ref["correct"],packed_correct=cand["correct"],dense_answer=ref["answer"],packed_answer=cand["answer"],dense_tokens=ref["output_tokens"],packed_tokens=cand["output_tokens"],snapshot=cand["snapshot"],mid_restores=cand["mid_restores"])),flush=True)
        actual_disk=0;disk_files=[]
        for k,s in packed.items():
            path=os.path.join(folder,"final-"+k+".bin");save(s,path);actual_disk+=os.path.getsize(path);disk_files.append(os.path.getsize(path))
        dense_time=sum(r["dense"]["query_seconds"]+r["dense"]["decode_seconds"] for r in results)
        packed_time=sum(r["packed"]["query_seconds"]+r["packed"]["decode_seconds"] for r in results)
        snap_count=sum(int(r["packed"]["snapshot"] is not None)+len(r["packed"]["mid_restores"]) for r in results)
        final_packed_bytes=unique_packed(packed)
        peak_active=max(r["packed"]["peak_named_bytes"] for r in results)
        control_seconds=control["query_seconds"]+control["decode_seconds"]
        first_seconds=results[0]["packed"]["query_seconds"]+results[0]["packed"]["decode_seconds"]
        summary=dict(pass_id=pid,name=name,bits=bits,roots=root_stats,turns=len(results),dense_correct=sum(r["dense"]["correct"] for r in results),packed_correct=sum(r["packed"]["correct"] for r in results),exact_turns=sum(r["exact"] for r in results),all_exact=all(r["exact"] for r in results),dense_tokens=sum(r["dense"]["output_tokens"] for r in results),packed_tokens=sum(r["packed"]["output_tokens"] for r in results),max_context_positions=max(r["packed"]["context_positions"] for r in results),unique_dense_peak_bytes=ds_peak,ideal_shared_dense_peak_bytes=ideal_peak,unique_packed_peak_bytes=ps_peak,unique_packed_final_bytes=final_packed_bytes,persistent_ratio_vs_ideal_dense=ideal_peak/ps_peak,actual_separate_snapshot_bytes=actual_disk,snapshot_file_sizes=disk_files,peak_active_named_bytes=peak_active,active_plus_idle_upper_estimate=peak_active+ps_peak,dense_total_seconds=dense_time,packed_total_seconds=packed_time,slowdown=packed_time/dense_time,tape_control_first_turn_seconds=control_seconds,tape_control_first_turn_exact=control["tokens"]==dense_turns[0]["tokens"],packed_first_turn_seconds=first_seconds,speedup_vs_tape_first_turn=control_seconds/first_seconds,snapshot_roundtrips=snap_count,mid_resume_done=any(r["packed"]["mid_done"] for r in results),proposals=sum(r["packed"]["proposed"] for r in results),accepted=sum(r["packed"]["accepted"] for r in results),model_weights_updated=False,future_reference_used=False,application_success=all(r["packed"]["correct"] for r in results),results=results)
    with open("kv-app-%02d.json"%pid,"w") as f:json.dump(summary,f,indent=2)
    print("RESULT "+json.dumps({k:v for k,v in summary.items() if k!="results"}),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--pass-id",type=int,choices=range(1,17),required=True);run(parser.parse_args().pass_id)
