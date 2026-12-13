"""Long-lifetime math generation with actual native transitions and persistent LM state.
Gold is used only for evaluation after generation. No training, architecture growth,
or claimed equivalence to dense recurrence. Independent observation arm.
"""
import argparse,copy,hashlib,json,time,resource
from pathlib import Path
import torch
import numpy as np
import rhythm_persistent_tick_session as ps
from rhythm_multirate_ticks import events
from rhythm_whole_system import EOS,TOPO
from standard_math import grade,last_box,SUFFIX
from rhythm_persistent_tick_session import (Ring,load_small,model,tok,layer,runtime,weights,P,MODELS,
    bind_context,decoder,logits_pool,clone_states)

class Session:
    def __init__(self,prompt,mode,stride):
        self.rings=[Ring(model,tok,layer,MODELS[0],1001)]+[load_small(n,1001+k) for k,n in enumerate(MODELS[1:],1)]
        self.st=copy.deepcopy(runtime);self.origin=int(self.st["clock"]);self.mode=mode;self.stride=stride
        self.out="";self.calls=0;self.selected=[0]*6;self.edges=np.zeros((6,6),np.int64)
        self.last=[-1]*6;self.history=[[] for _ in self.rings];self.emissions=0;self.readouts=0
        self.native_seconds=0.;self.layer_seconds=0.;self.readout_seconds=0.;self.bind_seconds=0.
        self.started=time.perf_counter()
        self.layer_indices=[]
        for r in self.rings:
            core,_=decoder(r);idx=3*len(core.layers)//4
            r.layer=core.layers[idx];self.layer_indices.append(idx)
            r.prefix=r.tok.apply_chat_template([{"role":"system","content":"Solve the mathematical problem carefully. Explain your reasoning and give the final answer in a boxed expression."},{"role":"user","content":prompt}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            ids=r.model.generation_config.eos_token_id
            r.eos=set(ids if isinstance(ids,list) else [ids])
            if r.tok.eos_token_id is not None:r.eos.add(r.tok.eos_token_id)
            r.special=set(r.tok.all_special_ids);r.decode_cache={}
        self.rebind(False)
        self.sent=[r.message(torch.ones(6,dtype=torch.bool)) for r in self.rings]
        for k,v in enumerate(self.sent):self.history[k].append((-1,v.clone()))
    def rebind(self,carry):
        t0=time.perf_counter()
        for r in self.rings:bind_context(r,self.out,carry)
        self.x=torch.tanh((self.rings[0].h0[0,-1]@P)/self.rings[0].scale)
        self.bind_seconds+=time.perf_counter()-t0
    @property
    def ticks(self):return int(self.st["clock"])-self.origin
    def message_at(self,j,tick):
        vals=[v for t,v in self.history[j] if t<=tick]
        return vals[-1] if vals else torch.zeros_like(self.sent[j])
    def advance(self,n):
        assert n%105==0
        for _ in range(n//105):
            start=self.ticks;t0=time.perf_counter()
            (states,active,isolated,route,delays),new=events(self.x,self.st,105)
            self.native_seconds+=time.perf_counter()-t0
            for t in range(105):
                tick=start+t
                if (tick+1)%self.stride:continue
                public=active[t]&~isolated[t]
                if self.mode=="round_robin":k=self.calls%6
                else:k=max(range(6),key=lambda k:(int(public[k]),tick-self.last[k]+self.stride*int(1<=route[t,k]<=3),-k))
                if self.mode=="round_robin":
                    incoming=sum(self.sent[j]*public[:,None] for j in TOPO[k])/len(TOPO[k])
                    for j in TOPO[k]:self.edges[k,j]+=1
                else:
                    c=int(route[t,k])
                    if 1<=c<=3:
                        j=(k+c+1)%6;incoming=self.sent[j]*public[:,None];self.edges[k,j]+=1
                    elif c==0:
                        msgs=[]
                        for d,j in enumerate(((k-1)%6,(k+1)%6)):
                            lag=max(0,min(32,t+32-int(delays[t,k,d])))
                            msgs.append(self.message_at(j,tick-lag)*public[:,None]);self.edges[k,j]+=1
                        incoming=sum(msgs)/2
                    else:incoming=torch.zeros_like(self.sent[k])
                g=weights["gates"][(int(self.st["clock"])+t)%105].reshape(6).float()
                t0=time.perf_counter()
                self.rings[k].update(states[t],active[t],isolated[t],g,incoming)
                self.layer_seconds+=time.perf_counter()-t0
                self.calls+=1;self.selected[k]+=1;self.last[k]=tick
                self.sent[k]=self.rings[k].message(torch.ones(6,dtype=torch.bool))
                self.history[k].append((tick,self.sent[k].clone()))
                # Retain last message before the delay window plus all newer events.
                for j,h in enumerate(self.history):
                    older=[p for p in h if p[0]<tick-32]
                    self.history[j]=older[-1:]+[p for p in h if p[0]>=tick-32]
            self.st=new
            assert self.ticks==start+105
    def observe(self):
        zs,m=logits_pool(self.rings,True)
        self.readouts+=1;self.readout_seconds+=m["seconds"]
        assert all(torch.isfinite(z).all() for z in zs)
        return m
    def status(self):
        elapsed=time.perf_counter()-self.started
        return dict(mode=self.mode,native_ticks=self.ticks,clock=int(self.st["clock"]),actual_layer_invocations=self.calls,regional_updates=6*self.calls,selected_per_model=self.selected.copy(),full_suffix_readouts=6*self.readouts,emitted_tokens=self.emissions,seconds=elapsed,native_ticks_per_wall_second=self.ticks/max(elapsed,1e-9),native_seconds=self.native_seconds,layer_seconds=self.layer_seconds,readout_seconds=self.readout_seconds,bind_seconds=self.bind_seconds,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    def checkpoint(self,path):
        snap=dict(native=self.st,regional_states=clone_states(self.rings),token_ids=[r.ids.clone() for r in self.rings],continuation=self.out,mode=self.mode,stride=self.stride,origin=self.origin,layer_indices=self.layer_indices,history=self.history,sent=self.sent,last=self.last,selected=self.selected,calls=self.calls,edges=self.edges.tolist(),emissions=self.emissions,readouts=self.readouts,model_names=MODELS,model_revisions=[getattr(r.model.config,"_commit_hash",None) for r in self.rings],checkpoint_sha256=hashlib.sha256(ps.cp.read_bytes()).hexdigest(),adapter_sha256=ps.adapter_sha)
        tmp=path.with_suffix(".tmp");torch.save(snap,tmp);tmp.replace(path)
    def emit(self,m):
        if m["choice"]==EOS:return False
        self.out+=m["choice"];self.emissions+=1;self.rebind(True)
        # Token binding preserves regional state, including copied terminal state.
        # Refresh messages from retained state without inventing an invocation.
        self.sent=[r.message(torch.ones(6,dtype=torch.bool)) for r in self.rings]
        for k,v in enumerate(self.sent):self.history[k].append((self.ticks-1,v.clone()))
        return True

@torch.no_grad()
def main(shard,mode,manifest,budget,ticks_per_token,stride,observe_ticks,wall_cap):
    assert ticks_per_token%105==0 and observe_ticks%105==0 and 105%stride==0
    torch.set_num_threads(2)
    root=Path(manifest);m=json.loads((root/"manifest.json").read_text())
    name,index=[("math500",431),("gsm8k",m["gsm8k"]["smoke_indices"][0])][shard]
    path=root/(name+".jsonl");assert hashlib.sha256(path.read_bytes()).hexdigest()==m[name]["sha256"]
    row=[json.loads(l) for l in path.read_text().splitlines()][index]
    out=Path("long_math_results");out.mkdir(exist_ok=True)
    sess=Session(row["problem"]+SUFFIX,mode,stride)
    print("LONG_START",json.dumps(dict(dataset=name,index=index,layer_indices=sess.layer_indices,**sess.status())),flush=True)
    finish="unknown";trace=[]
    def save(final=False):
        result=dict(dataset=name,index=index,id=row["id"],problem=row["problem"],gold=row["gold"],output=sess.out,finish_reason=finish,terminated=finish=="eos",max_tokens=budget,ticks_per_token=ticks_per_token,stride=stride,layer_indices=sess.layer_indices,communication_edges=sess.edges.tolist(),**sess.status(),trace=trace,limitations=["native tick and LM invocation are distinct","frozen weights, no autonomous learning established","fixed late layer locations selected in previous resource profiling","greedy approximate common-token readout, not published thinking-mode protocol","receiver mapping inherited from arithmetic, not trained for language","observation arm is fixed prompt, not a completed solution"])
        if final and mode!="observe":result.update(grade(sess.out,row["gold"]))
        tmp=out/"report.tmp";tmp.write_text(json.dumps(result,indent=2,allow_nan=False));tmp.replace(out/"report.json")
        (out/"output.txt").write_text(sess.out)
        if final:print("LONG_CASE",json.dumps({k:v for k,v in result.items() if k not in ("trace","limitations")}),flush=True)
    if mode=="observe":
        while sess.ticks<observe_ticks:
            if time.perf_counter()-sess.started>wall_cap:finish="wall_time";break
            sess.advance(min(10500,observe_ticks-sess.ticks));m=sess.observe()
            record=dict(**sess.status(),choice=m["choice"],margin=m["margin"],top=m["top"])
            trace.append(record);print("LONG_OBSERVE",json.dumps(record),flush=True)
            save();sess.checkpoint(out/"session.pt")
        else:finish="observation_complete"
    else:
        for _ in range(budget):
            if time.perf_counter()-sess.started>wall_cap:finish="wall_time";break
            sess.advance(ticks_per_token);m=sess.observe()
            record=dict(**sess.status(),choice=m["choice"],margin=m["margin"],top=m["top"])
            trace.append(record);print("LONG_EMIT",json.dumps(record),flush=True)
            if not sess.emit(m):finish="eos";break
            save()
            if sess.emissions%32==0:sess.checkpoint(out/"session.pt")
        else:finish="length"
    sess.checkpoint(out/"session.pt");save(True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--shard",type=int,required=True);p.add_argument("--mode",choices=["routed","round_robin","observe"],required=True);p.add_argument("--manifest",required=True);p.add_argument("--budget",type=int,default=2048);p.add_argument("--ticks-per-token",type=int,default=525);p.add_argument("--stride",type=int,default=105);p.add_argument("--observe-ticks",type=int,default=210000);p.add_argument("--wall-cap",type=int,default=12600);a=p.parse_args();main(a.shard,a.mode,a.manifest,a.budget,a.ticks_per_token,a.stride,a.observe_ticks,a.wall_cap)
