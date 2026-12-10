import argparse,json,math,os,pickle,random,resource,tempfile,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import DynamicCache
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
import qwen_kv_computation_wave2 as w2
prev,base=w2.prev,w2.base
model,tok,core=w2.model,w2.tok,w2.core
qm=w2.qm
L=len(core.layers)
B=prev.bytes_of
KV_BYTES=2*L*model.config.num_key_value_heads*model.config.head_dim*4
CHUNK=512
STORE=1024
ACTIVE=None
STATS=None
CONFIG={
 1:dict(name="continuous_8k",lengths=[8192],bits=6,mode="continuous"),
 2:dict(name="continuous_16k",lengths=[16384],bits=4,mode="continuous"),
 3:dict(name="continuous_32k",lengths=[32000],bits=4,mode="continuous"),
 4:dict(name="runtime_append_16k",lengths=[8192,8192],bits=6,mode="append"),
 5:dict(name="compose_two_8k",lengths=[4096]*2,bits=6,mode="full"),
 6:dict(name="compose_four_16k",lengths=[4096]*4,bits=4,mode="full"),
 7:dict(name="compose_eight_32k",lengths=[4000]*8,bits=4,mode="full"),
 8:dict(name="all_64k_positions",lengths=[4000]*16,bits=4,mode="full"),
 9:dict(name="all_100k_positions",lengths=[4000]*25,bits=4,mode="full"),
 10:dict(name="all_100k_local_positions",lengths=[4000]*25,bits=4,mode="local"),
 11:dict(name="100k_library_one_document",lengths=[4000]*25,bits=4,mode="select"),
 12:dict(name="100k_library_two_document_join",lengths=[4000]*25,bits=4,mode="join"),
 13:dict(name="100k_library_four_document_context",lengths=[4000]*25,bits=6,mode="four"),
 14:dict(name="100k_library_switch_between_questions",lengths=[4000]*25,bits=4,mode="switch"),
 15:dict(name="100k_library_late_correction",lengths=[4000]*25,bits=4,mode="correction"),
 16:dict(name="100k_library_adaptive_expansion",lengths=[4000]*25,bits=4,mode="adaptive")
}
COLORS=["amber","cobalt","jade","silver","crimson","violet","ivory","orange","teal","indigo","bronze","coral"]
HEADER="<|im_start|>system\nUse the supplied documents. Answer the question by giving only one capital letter A, B, C or D. Do not explain.<|im_end|>\n<|im_start|>user\n"
END="<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
def encode(s):return tok.encode(s,add_special_tokens=False)
def doc_ids(index,length,seed,header=False):
    rng=random.Random(seed+index*1009)
    color=rng.choice(COLORS)
    code=f"Q{index:04d}"
    head=encode((HEADER if header else "")+f"\nDocument D{index:04d}. Inventory notes.\n")
    fact=encode(f"\nVerified fact: record {code} has label color {color}.\n")
    tail=encode(f"\nEnd of document D{index:04d}.\n")
    # Generate unrelated facts, not copies of the target or the future question.
    filler=encode("\n".join(f"Entry X{index:04d}-{j:05d}: shelf {rng.randrange(1000,9999)}; units {rng.randrange(10,900)}; zone {rng.randrange(1,50)}; status {rng.choice(['checked','pending','ready','stored'])}." for j in range(length//12+100)))
    remain=length-len(head)-len(fact)-len(tail)
    assert remain>0 and len(filler)>=remain
    at=int(remain*[.12,.49,.87][(index+seed)%3])
    ids=head+filler[:at]+fact+filler[at:remain]+tail
    assert len(ids)==length
    return ids,dict(doc=index,record=code,color=color,needle_position=len(head)+at)

def make_question(facts,seed):
    rng=random.Random(seed)
    if len(facts)==1:
        f=facts[0];correct=f["color"];opts=[correct]+rng.sample([x for x in COLORS if x!=correct],3)
        stem=f"In document D{f['doc']:04d}, what is the verified label color of record {f['record']}?"
    else:
        a,b=facts;correct=a["color"]+" / "+b["color"]
        u=rng.choice([x for x in COLORS if x!=a["color"]]);v=rng.choice([x for x in COLORS if x!=b["color"]])
        opts=[correct,u+" / "+b["color"],a["color"]+" / "+v,u+" / "+v]
        stem=f"Give the verified label colors of records {a['record']} in D{a['doc']:04d} and {b['record']} in D{b['doc']:04d}, in that order."
    rng.shuffle(opts);labels="ABCD"
    q="\nQuestion: "+stem+"\n"+"\n".join(f"{k}. {v}" for k,v in zip(labels,opts))+"\nReturn only the letter of the correct answer.\n"+END
    return encode(q),labels[opts.index(correct)],q

def mask(w,start,dtype=torch.float32):
    p=torch.arange(start,start+w); k=torch.arange(start+w)
    m=torch.zeros((w,start+w),dtype=dtype)
    m.masked_fill_(k[None,:]>p[:,None],torch.finfo(dtype).min)
    return m[None,None]

def project(layer,h,start,normed):
    a=layer.self_attn
    if not normed:h=layer.input_layernorm(h)
    _,(cos,sin)=prev.positions(h,start)
    shape=(*h.shape[:-1],-1,a.head_dim)
    k=a.k_norm(a.k_proj(h).reshape(shape)).transpose(1,2)
    v=a.v_proj(h).reshape(shape).transpose(1,2)
    k,_=apply_rotary_pos_emb(k,k,cos,sin)
    return k,v

class Archive:
    def __init__(self,path,ids,bits):
        self.path=Path(path);self.path.mkdir(parents=True,exist_ok=True)
        self.n=len(ids);self.bits=bits
        np.save(self.path/"tokens.npy",np.asarray(ids,dtype=np.int32))
    def ids(self):return torch.from_numpy(np.load(self.path/"tokens.npy").astype(np.int64))
    def size(self):return sum(p.stat().st_size for p in self.path.iterdir() if p.is_file())
    def write_layer(self,i,x):
        cfg=w2.DEFAULT|dict(bits=self.bits,norm=True,rotate=False,outliers=False)
        with open(self.path/f"layer-{i:02d}.bin","wb") as f:
            for a in range(0,self.n,STORE):
                h=core.layers[i].input_layernorm(x[:,a:a+STORE])
                b=w2.Block(h,cfg)
                pickle.dump(b,f,protocol=4)
    def blocks(self,i,stats=None):
        if i==0:
            p=self.path/"tokens.npy"
            if stats is not None:stats["disk_bytes_read"]+=p.stat().st_size
            ids=self.ids()
            for a in range(0,self.n,STORE):yield a,core.embed_tokens(ids[a:a+STORE][None]),False
        else:
            p=self.path/f"layer-{i:02d}.bin"
            if stats is not None:stats["disk_bytes_read"]+=p.stat().st_size
            with open(p,"rb") as f:
                a=0
                while a<self.n:
                    b=pickle.load(f)
                    h=b.decode()
                    yield a,h,True
                    a+=h.shape[1]
            assert a==self.n
    def kv(self,i,offset,stats=None):
        for a,h,normed in self.blocks(i,stats):
            k,v=project(core.layers[i],h,offset+a,normed)
            yield k,v,B(h)

def attention(module,query,key,value,attention_mask,scaling,dropout=0.,**kwargs):
    global ACTIVE,STATS
    if ACTIVE is None:
        k=qm.repeat_kv(key,module.num_key_value_groups)
        v=qm.repeat_kv(value,module.num_key_value_groups)
        m=attention_mask[...,:k.shape[-2]] if attention_mask is not None else None
        z=F.scaled_dot_product_attention(query,k,v,attn_mask=m,dropout_p=0.,is_causal=False,scale=scaling)
        return z.transpose(1,2).contiguous(),None
    # Streaming softmax: accumulate over archive blocks, never concatenate full historical K/V.
    shape=query.shape[:-1]+(1,)
    maximum=torch.full(shape,-float("inf"),dtype=query.dtype)
    mass=torch.zeros(shape,dtype=query.dtype)
    acc=torch.zeros_like(query)
    def consume(k0,v0,mask0=None,extra=0):
        nonlocal maximum,mass,acc
        k=qm.repeat_kv(k0,module.num_key_value_groups)
        v=qm.repeat_kv(v0,module.num_key_value_groups)
        scores=(query@k.transpose(-2,-1))*scaling
        if mask0 is not None:scores=scores+mask0[...,:k.shape[-2]]
        newmax=torch.maximum(maximum,scores.amax(-1,keepdim=True))
        scale=torch.exp(maximum-newmax)
        weights=torch.exp(scores-newmax)
        acc=acc*scale+weights@v
        mass=mass*scale+weights.sum(-1,keepdim=True)
        maximum=newmax
        STATS["peak_named_work_bytes"]=max(STATS["peak_named_work_bytes"],sum(B(x) for x in (query,key,value,k0,v0,k,v,scores,weights,maximum,mass,acc))+extra)
    for arc,offset in ACTIVE:
        for k,v,hbytes in arc.kv(module.layer_idx,offset,STATS):
            consume(k,v,extra=hbytes);STATS["historical_blocks"]+=1
    consume(key,value,attention_mask)
    return (acc/mass.clamp_min(1e-30)).transpose(1,2).contiguous(),None

def build(arc,prior=None):
    global ACTIVE
    ACTIVE=None
    start=time.perf_counter()
    x=core.embed_tokens(arc.ids()[None]);n=arc.n;offset=prior.n if prior else 0
    peak=0;read=dict(disk_bytes_read=0)
    for i,layer in enumerate(core.layers):
        if i:arc.write_layer(i,x)
        if i==L-1:break
        c=DynamicCache()
        if prior:
            ps=list(prior.kv(i,0,read))
            k=torch.cat([p[0] for p in ps],dim=2);v=torch.cat([p[1] for p in ps],dim=2)
            c.update(k,v,i)
            peak=max(peak,B(x)+B(k)+B(v)+sum(B(p[0])+B(p[1]) for p in ps))
            del ps,k,v
        out=[]
        for a in range(0,n,CHUNK):
            h=x[:,a:a+CHUNK];m=mask(h.shape[1],offset+a,h.dtype)
            y=prev.run_layer(layer,h,c,offset+a,m);out.append(y)
            k,v=prev.cache_pair(c,i)
            peak=max(peak,B(x)+sum(B(t) for t in out)+B(k)+B(v)+B(m))
        x=torch.cat(out,dim=1)
        del c,out,k,v,h,m,y
    return dict(seconds=time.perf_counter()-start,bytes=arc.size(),tokens=n,peak_named_bytes=peak,prior_bytes_read=read["disk_bytes_read"])

def offsets(arcs,local=False):
    out=[];pos=0
    for arc in arcs:
        out.append((arc,0 if local else pos));pos+=arc.n
    return out,(max(a.n for a in arcs) if local else pos)

def archive_query(arcs,qids,local=False):
    global ACTIVE,STATS
    ACTIVE,pos=offsets(arcs,local);STATS=dict(disk_bytes_read=0,peak_named_work_bytes=0,historical_blocks=0)
    t=time.perf_counter()
    cur=core.embed_tokens(torch.tensor([qids],dtype=torch.long))
    for i,layer in enumerate(core.layers):
        c=DynamicCache()
        cur=prev.run_layer(layer,cur,c,pos,prev.causal_mask(cur))
        del c
    z=model.lm_head(core.norm(cur[:,-1:]))[0,-1].float().clone()
    stats=STATS|dict(seconds=time.perf_counter()-t,attended_positions=sum(a.n for a in arcs),query_position=pos,query_tokens=len(qids),documents=len(arcs),position_mode="overlapping_local" if local else "consecutive")
    ACTIVE=None;STATS=None
    return z,stats

def reference(arcs,qids):
    global ACTIVE
    ACTIVE=None;ts=time.perf_counter()
    ids=torch.cat([a.ids() for a in arcs]);n=len(ids)
    x=core.embed_tokens(ids[None]);cur=core.embed_tokens(torch.tensor([qids],dtype=torch.long));peak=0
    for i,layer in enumerate(core.layers):
        c=DynamicCache();out=[]
        if i<L-1:
            for a in range(0,n,CHUNK):
                h=x[:,a:a+CHUNK];m=mask(h.shape[1],a,h.dtype)
                out.append(prev.run_layer(layer,h,c,a,m))
                k,v=prev.cache_pair(c,i)
                peak=max(peak,B(x)+sum(B(t) for t in out)+B(k)+B(v)+B(m))
            next_x=torch.cat(out,dim=1)
        else:
            for a in range(0,n,STORE):
                k,v=project(layer,x[:,a:a+STORE],a,False);c.update(k,v,i)
            next_x=None
        cur=prev.run_layer(layer,cur,c,n,mask(cur.shape[1],n,cur.dtype))
        k,v=prev.cache_pair(c,i);peak=max(peak,B(x)+B(cur)+B(k)+B(v)+(B(next_x) if next_x is not None else 0))
        x=next_x;del c,out,k,v
    z=model.lm_head(core.norm(cur[:,-1:]))[0,-1].float().clone()
    return z,dict(seconds=time.perf_counter()-ts,positions=n,peak_named_bytes=peak)

LABELS="ABCD"
LABEL_IDS=[encode(x) for x in LABELS]
assert all(len(x)==1 for x in LABEL_IDS)
LABEL_IDS=[x[0] for x in LABEL_IDS]
def readout(z,expected):
    scores=z[LABEL_IDS];top=scores.topk(2);selected=LABELS[int(top.indices[0])]
    token=int(z.argmax());greedy=tok.decode([token]).strip()
    return dict(greedy_token=token,greedy_text=greedy,greedy_correct=greedy==expected,forced_choice=selected,forced_correct=selected==expected,choice_margin=float(top.values[0]-top.values[1]),choice_logits={k:float(v) for k,v in zip(LABELS,scores)})
def compare(z,ref,same):
    return dict(reference_scope_matches=same,first_token_equal=int(z.argmax())==int(ref.argmax()),choice_equal=int(z[LABEL_IDS].argmax())==int(ref[LABEL_IDS].argmax()),max_logit_error=float((z-ref).abs().max()),bitwise_equal=torch.equal(z,ref))

@torch.no_grad()
def run(pid):
    cfg=CONFIG[pid];mode=cfg["mode"];bits=cfg["bits"]
    base.biases=None;base.capture=False;qm.eager_attention_forward=attention
    model.eval()
    prep=[];results=[];facts=[];arcs=[]
    with tempfile.TemporaryDirectory(prefix="qwen-archive-") as tmp:
        # Standalone documents are processed without future questions or neighboring documents.
        header=None
        if mode not in ("continuous","append"):
            header=Archive(Path(tmp)/"header",encode(HEADER),bits);prep.append(build(header))
        for i,n in enumerate(cfg["lengths"]):
            ids,f=doc_ids(i,n,731+pid,header=(i==0 and mode in ("continuous","append")))
            arc=Archive(Path(tmp)/f"doc-{i:04d}",ids,bits)
            prep.append(build(arc,prior=arcs[0] if mode=="append" and i==1 else None))
            arcs.append(arc);facts.append(f)
            print("ARCHIVE "+json.dumps(dict(pass_id=pid,document=i,tokens=n,bytes=prep[-1]["bytes"],seconds=prep[-1]["seconds"])),flush=True)
        if mode=="correction":
            target=facts[3];newcolor=next(c for c in COLORS if c!=target["color"])
            text=f"\nDocument D{len(arcs):04d}. Latest correction supersedes all previous records: record {target['record']} now has verified label color {newcolor}.\n"
            arc=Archive(Path(tmp)/"correction",encode(text),bits);prep.append(build(arc));arcs.append(arc)
            facts.append(dict(doc=len(arcs)-1,record=target["record"],color=newcolor,needle_position=0))
        library=([header] if header else [])+arcs
        total=sum(a.n for a in library);disk=sum(a.size() for a in library)
        print("PLAN "+json.dumps(dict(pass_id=pid,name=cfg["name"],mode=mode,positions=total,archive_bytes=disk,fp32_kv_bytes=total*KV_BYTES,ratio=total*KV_BYTES/disk,max_position_embeddings=model.config.max_position_embeddings,rope_scaling=model.config.rope_scaling)),flush=True)
        def select(idx):return ([header] if header else [])+[arcs[i] for i in sorted(set(idx))]
        targets=[len(cfg["lengths"])//2]
        if mode=="continuous":targets=[0]
        if mode=="append":targets=[1]
        if mode in ("join","four"):targets=[2,21]
        if mode=="switch":targets=[1,12,23]
        if mode=="correction":targets=[len(arcs)-1]
        if mode=="adaptive":targets=[17]
        tasks=[[i] for i in targets] if mode=="switch" else [targets]
        for j,ts in enumerate(tasks):
            qids,expected,q=make_question([facts[i] for i in ts],908+pid*17+j)
            if mode in ("continuous","append","full","local"):chosen=library
            elif mode=="four":chosen=select(ts+[7,15])
            elif mode=="correction":chosen=select([3,len(arcs)-1])
            else:chosen=select(ts)
            z,s=archive_query(chosen,qids,local=mode=="local")
            item=dict(query_index=j,question=q,expected=expected,target_documents=ts,target_facts=[facts[i] for i in ts],archive=s,answer=readout(z,expected))
            if mode=="adaptive" and item["answer"]["choice_margin"]<1.5:
                item["initial_selected_answer"]=item["answer"];item["initial_selected_stats"]=s
                chosen=library;z,s=archive_query(chosen,qids)
                item["answer"]=readout(z,expected);item["archive"]=s;item["expanded"]=True
            elif mode=="adaptive":item["expanded"]=False
            # Full consecutive-text reference up to 32K; for larger all-document runs,
            # use a clearly labeled relevant-document reference, NOT an equivalence claim.
            same=sum(a.n for a in chosen)<=32768 and mode!="local"
            if same:ref_arcs=chosen
            elif mode=="correction":ref_arcs=select([3,len(arcs)-1])
            else:ref_arcs=select(ts)
            rz,rs=reference(ref_arcs,qids)
            item["reference"]=rs;item["reference_answer"]=readout(rz,expected)
            item["comparison"]=compare(z,rz,same)
            results.append(item)
            print("QUERY "+json.dumps(item),flush=True)
        summary=dict(pass_id=pid,name=cfg["name"],mode=mode,bits=bits,library_positions=total,archive_bytes=disk,ordinary_fp32_kv_bytes=total*KV_BYTES,storage_ratio=total*KV_BYTES/disk,archive_build_seconds=sum(x["seconds"] for x in prep),archive_build_peak_named_bytes=max(x["peak_named_bytes"] for x in prep),query_count=len(results),greedy_correct=sum(x["answer"]["greedy_correct"] for x in results),forced_correct=sum(x["answer"]["forced_correct"] for x in results),same_scope_comparisons=sum(x["comparison"]["reference_scope_matches"] for x in results),same_scope_first_token_matches=sum(x["comparison"]["reference_scope_matches"] and x["comparison"]["first_token_equal"] for x in results),max_attended_positions=max(x["archive"]["attended_positions"] for x in results),max_query_position=max(x["archive"]["query_position"] for x in results),max_peak_named_work_bytes=max(x["archive"]["peak_named_work_bytes"] for x in results),process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,model_max_position_embeddings=model.config.max_position_embeddings,rope_scaling=model.config.rope_scaling,weights_updated=False,future_question_used_in_archive=False,archive_builds=prep,results=results)
        with open(f"kv-context-{pid:02d}.json","w") as f:json.dump(summary,f,indent=2)
        print("RESULT "+json.dumps({k:v for k,v in summary.items() if k not in ("archive_builds","results")}),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--pass-id",type=int,choices=range(1,17),required=True);run(p.parse_args().pass_id)
