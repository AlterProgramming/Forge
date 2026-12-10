import argparse,json,math,random,re,tempfile,time,resource
from pathlib import Path
import torch
import qwen_kv_context_runtime_16 as c
model,tok,core=c.model,c.tok,c.core
NAMES=["Aster","Birch","Cedar","Dahlia","Elm","Fern","Ginkgo","Hazel","Iris","Juniper","Linden","Maple"]
NODES=["Quartz","Onyx","Opal","Pearl","Topaz","Jasper","Agate","Flint","Coral","Amber","Slate","Mica"]
COLORS=["red","blue","green","silver","gold","purple","white","black","orange","teal","pink","brown"]
LETTERS="ABCDEFGHIJKLMNOPQRSTUVWXYZ"
HEADER="<|im_start|>system\nRead the supplied documents and catalog. Select only one capital letter from the available options. Do not invent facts. When evidence is absent, choose not established if available.<|im_end|>\n<|im_start|>user\n"
END="<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
POLICIES=["lexical_fixed","qwen_fixed","qwen_adaptive","oracle"]
SCENARIOS=["direct","linked","revision","large_library_unknown"]
SIZES=[4000,4000,4000,4000]
LABEL_IDS={k:c.encode(k)[0] for k in LETTERS}
assert all(len(c.encode(k))==1 for k in LETTERS)

def corpus(level):
    rng=random.Random(4813+level)
    rows=[];truth={};n=[8,6,8,12][level]
    names=NAMES[:n];nodes=NODES[:n];perm=nodes[:];rng.shuffle(perm)
    def doc(key,title,fact):
        rows.append(dict(key=key,title=title,fact=fact))
    if level==0:
        for x in names:
            color=rng.choice(COLORS);truth[x]=dict(color=color,keys=[x])
            doc(x,f"Project {x} approved color register",f"Verified record: project {x} has approved label color {color}.")
    elif level in (1,3):
        for j,x in enumerate(names):
            node=perm[j];color=rng.choice(COLORS)
            if level==3 and j in (2,8):color="not established"
            truth[x]=dict(color=color,keys=[x,node],node=node)
            doc(x,f"Project {x} assignment register",f"Verified record: project {x} is assigned to component {node}. Use the component register to determine its approved label color.")
            fact=f"Verified record: component {node} has approved label color {color}." if color!="not established" else f"Verified record: component {node} has no approved label color. Its color is not established; do not infer one."
            doc(node,f"Component {node} approved color register",fact)
        if level==3:doc("policy","Inventory policy","Only approved colors are valid. An unapproved or missing color is not established.")
    else:
        for x in names:
            old,new=rng.sample(COLORS,2)
            truth[x]=dict(old=old,color=new,keys=[x+"-old",x+"-new"])
            doc(x+"-old",f"Project {x} original register January",f"January original record: project {x} approved label color was {old}.")
            doc(x+"-new",f"Project {x} revised register June",f"June revised record supersedes the January record: project {x} now has approved label color {new}.")
    # Every policy and scenario uses 25 independently archived 4K documents.
    # Fill unused catalog slots with unrelated but plausibly titled records.
    distractors=['Acacia','Bamboo','Cypress','Dogwood','Eucalyptus','Fig','Hickory','Ironwood','Kapok','Laurel','Magnolia','Nutmeg','Olive','Poplar','Redwood','Spruce','Willow']
    for x in distractors:
        if len(rows)>=25:break
        color=rng.choice(COLORS)
        doc('distractor-'+x,f'Project {x} approved color register',f'Verified record: project {x} has approved label color {color}.')
    assert len(rows)==25
    rng.shuffle(rows)
    for i,d in enumerate(rows):d["index"]=i;d["letter"]=LETTERS[i]
    return rows,truth

def document_tokens(d,length,level):
    rng=random.Random(8831+level*31+d["index"])
    head=c.encode("\nDocument "+d["title"]+".\n")
    fact=c.encode("\n"+d["fact"]+"\n")
    tail=c.encode("\nEnd of document.\n")
    filler=c.encode("\n".join(f"Unrelated inventory entry U{j:05d}: shelf {rng.randrange(1000,9999)}; units {rng.randrange(1,900)}; status {rng.choice(['checked','ready','stored','pending'])}." for j in range(length//9+100)))
    remain=length-len(head)-len(fact)-len(tail)
    assert remain>0 and len(filler)>=remain
    at=int(remain*[.15,.50,.85][d["index"]%3])
    ids=head+filler[:at]+fact+filler[at:remain]+tail
    assert len(ids)==length
    return ids,len(head)+at

def tasks(level,truth):
    rng=random.Random(5591+level)
    names=list(truth)
    chosen=[names[i] for i in ([0,2,5,7] if level in (0,2) else [0,1,3,5] if level==1 else [1,2,7,8])]
    out=[]
    for j,x in enumerate(chosen):
        t=truth[x];correct=t["color"]
        if level==0:q=f"What is the approved label color of project {x}?"
        elif level in (1,3):q=f"What is the approved label color of the component assigned to project {x}? If no approved color is established, report not established."
        elif j%2==0:q=f"What is the current approved label color of project {x}, after the June revision?"
        else:
            q=f"What were the original January color and the revised June color of project {x}, in that order?"
            correct=t["old"]+" / "+t["color"]
        if level==2 and j%2:
            a,b=t["old"],t["color"];u=rng.choice([v for v in COLORS if v!=a]);v=rng.choice([v for v in COLORS if v!=b])
            opts=[correct,u+" / "+b,a+" / "+v,u+" / "+v]
        elif level==3:
            pool=[v for v in COLORS if v!=correct]
            opts=[correct]+rng.sample(pool,3 if correct=="not established" else 2)
            if correct!="not established":opts.append("not established")
        else:opts=[correct]+rng.sample([v for v in COLORS if v!=correct],3)
        rng.shuffle(opts)
        evidence=t["keys"] if level!=2 or j%2 else [t["keys"][-1]]
        out.append(dict(question=q,options=opts,expected="ABCD"[opts.index(correct)],expected_text=correct,evidence=evidence,unknown=correct=="not established"))
    return out

def wordset(s):return set(re.findall(r"[a-z]+",s.lower()))
def lexical(rows,q,k=2):
    words=wordset(q)
    counts={w:sum(w in wordset(d["title"]) for d in rows) for w in words}
    def score(d):
        return sum(math.log((len(rows)+1)/(counts[w]+1)) for w in words&wordset(d["title"]))
    return [d["index"] for d in sorted(rows,key=lambda d:(-score(d),d["index"]))[:k]]
def action_prompt(rows,selected,q,allow_stop):
    choices=[f"{d['letter']}. Load {d['title']}" for d in rows if d["index"] not in selected]
    loaded=[rows[i]["title"] for i in selected]
    if allow_stop:choices.append("Z. Stop loading and answer now.")
    return c.encode("\nTask: "+q+"\nAlready loaded: "+("; ".join(loaded) if loaded else "none")+"\nChoose the next document most necessary to answer the task. If enough evidence has been loaded, choose Z if offered. Do not answer the task yet.\n"+"\n".join(choices)+"\nReturn the single action letter."+END)
def answer_prompt(t):
    return c.encode("\nQuestion: "+t["question"]+"\n"+"\n".join(f"{k}. {v}" for k,v in zip("ABCD",t["options"]))+"\nReturn only the letter of the correct answer.\n"+END)
def ranked(z,letters):
    scores=z[[LABEL_IDS[x] for x in letters]]
    order=torch.argsort(scores,descending=True).tolist()
    return [letters[i] for i in order],float(scores[order[0]]-scores[order[1]]) if len(order)>1 else None
def answer(z,t):
    order,margin=ranked(z,"ABCD");first=int(z.argmax());raw=tok.decode([first]).strip()
    return dict(choice=order[0],correct=order[0]==t["expected"],greedy=raw,greedy_correct=raw==t["expected"],margin=margin,first_token=first)

@torch.no_grad()
def run(pid):
    level=(pid-1)//4;policy=POLICIES[(pid-1)%4];length=SIZES[level]
    rows,truth=corpus(level);bits=4
    c.base.biases=None;c.base.capture=False;c.qm.eager_attention_forward=c.attention
    with tempfile.TemporaryDirectory(prefix="final-context-") as folder:
        path=Path(folder);header=c.Archive(path/"header",c.encode(HEADER),bits)
        prep=[c.build(header)];arcs=[]
        for d in rows:
            ids,needle=document_tokens(d,length,level)
            a=c.Archive(path/("doc-%02d"%d["index"]),ids,bits);arcs.append(a)
            d["needle_position"]=needle
            prep.append(c.build(a))
            print("ARCHIVE "+json.dumps(dict(pass_id=pid,doc=d["index"],tokens=length,bytes=prep[-1]["bytes"],seconds=prep[-1]["seconds"])),flush=True)
        catalog=json.dumps([dict(index=d["index"],title=d["title"]) for d in rows],separators=(",",":"))
        (path/"catalog.json").write_text(catalog)
        library_positions=header.n+sum(a.n for a in arcs)
        archive_bytes=header.size()+sum(a.size() for a in arcs)+(path/"catalog.json").stat().st_size
        print("PLAN "+json.dumps(dict(pass_id=pid,scenario=SCENARIOS[level],policy=policy,library_positions=library_positions,archive_bytes=archive_bytes)),flush=True)
        tests=tasks(level,truth);results=[]
        def chosen(ids):return [header]+[arcs[i] for i in ids]
        for j,t in enumerate(tests):
            route=[];selected=[];route_seconds=0.;route_bytes=0;route_peak=0;stop="fixed"
            if policy=="lexical_fixed":selected=lexical(rows,t["question"])
            elif policy=="oracle":
                selected=[d["index"] for d in rows if d["key"] in t["evidence"]]
            elif policy=="qwen_fixed":
                q=action_prompt(rows,[],t["question"],False)
                z,s=c.archive_query([header],q)
                rank,margin=ranked(z,"".join(d["letter"] for d in rows))
                selected=[LETTERS.index(k) for k in rank[:2]]
                route.append(dict(action="fixed_top_two",choices=rank[:2],margin=margin,greedy=tok.decode([int(z.argmax())]).strip(),stats=s))
            else:
                stop="budget"
                for step in range(4):
                    allow_stop=bool(selected)
                    q=action_prompt(rows,selected,t["question"],allow_stop)
                    available="".join(d["letter"] for d in rows if d["index"] not in selected)+("Z" if allow_stop else "")
                    z,s=c.archive_query(chosen(selected),q)
                    rank,margin=ranked(z,available);a=rank[0]
                    route.append(dict(action=a,margin=margin,greedy=tok.decode([int(z.argmax())]).strip(),loaded_before=list(selected),stats=s))
                    if a=="Z":stop="model_stop";break
                    selected.append(LETTERS.index(a))
            for r in route:
                s=r["stats"];route_seconds+=s["seconds"];route_bytes+=s["disk_bytes_read"];route_peak=max(route_peak,s["peak_named_work_bytes"])
            qids=answer_prompt(t)
            z,s=c.archive_query(chosen(selected),qids)
            pred=answer(z,t)
            # Same selected documents, same order, full precision recomputed from original text.
            # This separates retrieval errors from archive/composition effects.
            rz,rs=c.reference(chosen(selected),qids);ref=answer(rz,t)
            evidence=set(t["evidence"]);loaded={rows[i]["key"] for i in selected}
            item=dict(index=j,task=t,selected=selected,selected_titles=[rows[i]["title"] for i in selected],evidence_complete=evidence<=loaded,evidence_fraction=len(evidence&loaded)/len(evidence),route=route,stop=stop,answer=pred,reference_answer=ref,first_token_equal=pred["first_token"]==ref["first_token"],choice_equal=pred["choice"]==ref["choice"],route_seconds=route_seconds,route_bytes=route_bytes,route_peak=route_peak,archive=s,reference=rs,total_query_seconds=route_seconds+s["seconds"],total_disk_bytes_read=route_bytes+s["disk_bytes_read"],peak_named_bytes=max(route_peak,s["peak_named_work_bytes"]))
            results.append(item);print("QUERY "+json.dumps(item),flush=True)
        summary=dict(pass_id=pid,scenario=SCENARIOS[level],policy=policy,bits=bits,library_positions=library_positions,archive_bytes=archive_bytes,fp32_equivalent_bytes=library_positions*c.KV_BYTES,storage_ratio=library_positions*c.KV_BYTES/archive_bytes,archive_build_seconds=sum(x["seconds"] for x in prep),archive_build_peak_named_bytes=max(x["peak_named_bytes"] for x in prep),queries=len(results),correct=sum(x["answer"]["correct"] for x in results),greedy_correct=sum(x["answer"]["greedy_correct"] for x in results),reference_correct=sum(x["reference_answer"]["correct"] for x in results),evidence_complete=sum(x["evidence_complete"] for x in results),choice_matches=sum(x["choice_equal"] for x in results),first_token_matches=sum(x["first_token_equal"] for x in results),unknown_queries=sum(x["task"]["unknown"] for x in results),unknown_correct=sum(x["task"]["unknown"] and x["answer"]["correct"] for x in results),model_stops=sum(x["stop"]=="model_stop" for x in results),mean_documents=sum(len(x["selected"]) for x in results)/len(results),max_attended_positions=max(x["archive"]["attended_positions"] for x in results),mean_query_seconds=sum(x["total_query_seconds"] for x in results)/len(results),mean_reference_seconds=sum(x["reference"]["seconds"] for x in results)/len(results),mean_final_read_seconds=sum(x["archive"]["seconds"] for x in results)/len(results),mean_disk_bytes_read=sum(x["total_disk_bytes_read"] for x in results)/len(results),peak_named_work_bytes=max(x["peak_named_bytes"] for x in results),process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,model_weights_updated=False,uses_future_questions_in_archive=False,oracle_uses_ground_truth_document_ids=policy=="oracle",forced_choice_routing=policy in ("qwen_fixed","qwen_adaptive"),catalog_entries=len(rows),catalog_bytes=(path/"catalog.json").stat().st_size,results=results)
        with open(f"kv-final-{pid:02d}.json","w") as f:json.dump(summary,f,indent=2)
        print("RESULT "+json.dumps({k:v for k,v in summary.items() if k!="results"}),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--pass-id",type=int,choices=range(1,17),required=True);run(p.parse_args().pass_id)
