"""Frozen six-region inference, synchronized at every depth. No labels in interventions."""
from pathlib import Path
import time, json, os, resource, hashlib, math
import torch
from transformers import DynamicCache
import six_shared_qwen as six
from six_shared_qwen import ps, acc, message, summary4, contribution, linear, rms
from rhythm_whole_system import SYS

OUT=Path("depth_results")
OUT.mkdir(exist_ok=True)
torch.set_num_threads(2)
torch.manual_seed(1900)
clock0=int(ps.runtime["clock"])
tok=ps.tok
model=ps.model.to(torch.bfloat16).eval().requires_grad_(False)
core=model.get_base_model().model
head=model.get_base_model().lm_head
assert len(core.layers)==28 and model.config.hidden_size==1024 and not any(p.requires_grad for p in model.parameters())
arms=['silent','same','same10','self','feedback','residual','orthogonal','shuffled','noise']
def log(key,obj):
    print(key,json.dumps(obj,allow_nan=False),flush=True)
def ids(s):
    return tok(s,add_special_tokens=False,return_tensors="pt").input_ids
def template(prompt):
    return tok.apply_chat_template([{"role":"system","content":SYS},{"role":"user","content":prompt}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
def decode(i):return tok.decode([int(i)])
def norm(v):return v.square().mean(-1,keepdim=True).sqrt().clamp_min(1.e-7)
def unit(v):return v/norm(v)
def peers(v):return (v.sum(1,keepdim=True)-v)/5
def info(z):
    pr=z.softmax(-1)
    return dict(top=[decode(x) for x in z.argmax(-1)],pool=decode(pr.mean(0).argmax()),
                p=pr.amax(-1).tolist(),writer=decode(z[0].argmax()))
def single(x):
    return head(core(input_ids=x,use_cache=False).last_hidden_state[:,-1]).float()
def block(i,h,start,cache):
    return acc.block(ctx,core.layers[i],h,start,cache)
ctx=type("Ctx",(),{"_core":core})()

class Depth:
    # Immutable positions are shared between arms, always rebuilt on an edit.
    def __init__(self,x,s,names=arms):
        self.names=names
        self.n=n=x.size(1)-1
        assert s.shape==(6,n+1,1024)
        self.x=x;self.s=s
        self.cache=DynamicCache()
        h=core.embed_tokens(x[:,:n])
        for i in range(28):
            if i==21:h=(h.float()+.05*s[:,:n]).bfloat16()
            h=block(i,h,0,self.cache)
        for l in self.cache.layers:
            # Same 6 histories in every intervention, region-major within arm.
            for k in ('keys','values'):
                a=getattr(l,k)
                setattr(l,k,a.repeat(len(names)*6//a.size(0),1,1,1))
        self.gen=torch.Generator().manual_seed(7919+n)
    def sweep(self,state,old=None):
        m=len(self.names)
        h=core.embed_tokens(self.x[:,-1:]).expand(m*6,-1,-1)
        bank=[];stats=[]
        for i in range(28):
            if i==21:h=(h.float()+.05*state[:,-1:].repeat(m,1,1)).bfloat16()
            u=block(i,h,self.n,self.cache).float().reshape(m,6,1024)
            delta=u-h.float().reshape_as(u)
            # All peers publish before any receiver changes. Use changes since
            # the layer input for cross-depth messages, normalized per sender.
            bank.append(unit(delta))
            same=peers(u)-u
            dr=peers(delta)-delta
            feedback=torch.zeros_like(u)
            own=torch.zeros_like(u)
            if old is not None:
                # global all-depth mean plus a delayed local neighbor (wrap at 27)
                own=.5*(old.mean(0)+old[(i+1)%28])
                feedback=peers(own)
            msgs=[]
            for j,name in enumerate(self.names):
                v=u[j];d=same[j]
                if name=='silent':a=0*v
                elif name=='same':a=.025*d
                elif name=='same10':a=.1*d
                elif name=='residual':a=.025*dr[j]
                elif name=='orthogonal':a=.025*(d-(d*unit(v)).mean(-1,keepdim=True)*unit(v))
                elif name=='self':a=.01*norm(delta[j])*own[j]
                else:
                    a=.025*d+.01*norm(delta[j])*feedback[j]
                    if name=='shuffled':a=a.roll(137,-1)
                    if name=='noise':a=unit(torch.randn(a.shape,generator=self.gen))*a.square().mean(-1,keepdim=True).sqrt()
                msgs.append(a)
            msg=torch.stack(msgs)
            out=u+msg
            stats.append(torch.stack([msg.square().mean((1,2)).sqrt(),(out-out.mean(1,keepdim=True)).square().mean((1,2)).sqrt(),(out.bfloat16()!=u.bfloat16()).float().mean((1,2))],-1))
            h=out.reshape(m*6,1,-1).bfloat16()
        acc.crop(self.cache,self.n)
        z=head(core.norm(h)[:,0]).float().reshape(m,6,-1)
        assert torch.isfinite(z).all()
        return z,torch.stack(bank),torch.stack(stats)
    def run(self,states,tag,carry=None):
        zrows=[];stats=[];t=time.perf_counter()
        for st in states:
            z,carry,v=self.sweep(st,carry)
            stats.append(v)
            zrows.append(z)
        torch.save(dict(ids=self.x,states=states,bank=carry,stats=torch.stack(stats),
                        top=torch.stack(zrows).topk(12).indices,values=torch.stack(zrows).topk(12).values,
                        names=self.names),OUT/(tag+'.pt'))
        return zrows,carry,time.perf_counter()-t
def save(row):
    with (OUT/"trace.jsonl").open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
def identify(zs,target):
    out={}
    for j,name in enumerate(arms):
        items=[]
        for zz in zs:
            z=zz[j];a=info(z)
            a.update(target_p=z.softmax(-1)[:,target].tolist(),rank=int((z[0]>z[0,target]).sum())+1)
            items.append(a)
        out[name]=items
    return out

# Known failures and matched correct decisions. 1-based emission indices.
def archive():
    for folder in sorted(Path("prior").iterdir()):
        for age in ['1b','100m']:
            p=folder/age
            r=json.loads((p/"report.json").read_text())
            st=torch.load(p/"final.pt",map_location="cpu",weights_only=True)
            assert r["adapter_sha"]==ps.adapter_sha and r["identity"]["revision"] in (None,model.config._commit_hash,"c1899de289a04d12100db370d81485cdf75e47ca")
            prefix=template(r["prompt"])
            full=ids(prefix+st["expression"])
            states=torch.cat(st['states'])
            assert states.size(1)==full.size(1)
            ev=r["emissions"]
            kind='rose' if 'Dan plants' in r['prompt'] else 'fuel' if 'gallons' in r['prompt'] else 'expand' if 'Simplify' in r['prompt'] else 'graph'
            tests={'rose':[(38,'5'),(82,'8')],'graph':[(100,'1'),(114,'two')],'fuel':[],'expand':[]} if age=='1b' else {'rose':[],'graph':[],'fuel':[(7,'5'),(128,'8')],'expand':[(49,'4')]}
            choices=tests[kind].copy()
            # Also measure the first digit of each final boxed answer, including intact answers.
            text=''
            for i,e in enumerate(ev):
                if text.rstrip().endswith('\\boxed{') and e['token'].isdigit():
                    digit={'rose':'6','fuel':'6','graph':'2','expand':'1'}[kind]
                    choices.append((i+1,digit))
                    break
                text+=e['token']
            for pos,gold in choices:
                pre=''.join(e['token'] for e in ev[:pos-1])
                x=ids(prefix+pre);n=x.size(1)
                if not torch.equal(full[:,:n],x) or not torch.equal(full[:,:n+1],ids(prefix+pre+ev[pos-1]['token'])):
                    log("REALIGN_SKIP",[kind,age,pos]);continue
                tag=f"{kind}-{age}-{pos}"
                s=states[:,:n].clone()
                ref=next(a for a in r['readouts'] if a['token_index']==pos-1 and a['offset']==105)
                old=[b["top"][0][0] for b in ref["models"]]
                plain=decode(single(x)[0].argmax())
                engine=Depth(x,s)
                zz,bank,elapsed=engine.run([s]*3,tag)
                # Blind one-token revision after seeing what the writer wrote.
                # The next archived state contains another window of actual ticks.
                late=states[:,:n].clone();late[:,-1]=states[:,n]
                rev,_,revtime=engine.run([late],tag+"-review",bank)
                target=ids(gold).item()
                a=identify(zz,target);b=identify(rev,target)
                matched=a['silent'][-1]['top']==old
                row=dict(kind='archive',tag=tag,gold=gold,prefix=pre,original=ev[pos-1]['token'],old=old,matched=matched,plain=plain,arms=a,review=b,seconds=elapsed+revtime)
                save(row)
                log('REPLAY',[tag,matched,gold,row['original'],plain,old,[a[k][-1]['writer'] for k in arms],a['silent'][-1]['pool'],[b[k][-1]['writer'] for k in arms],round(elapsed,2)])
                del engine,zz,rev,bank

from types import SimpleNamespace
def live(prompt,tag):
    # Native generator, delays, causal probes, asynchronous recurrence and leak.
    rings=[ps.Ring(ps.model,ps.tok,ps.layer,ps.MODELS[0],1001+k) for k in range(6)]
    for k,r in enumerate(rings):
        r.index=k;six.bind_one(r,prompt)
    assert len({r.s.data_ptr() for r in rings})==6
    xx0=rings[0].ids.clone()
    plain=decode(single(xx0)[0].argmax())
    a=SimpleNamespace(arm="adaptive_leak",intervene_after=0,message="intact",ticks_per_token=105)
    periods=list(six.PERIODS);due=periods.copy()
    def neighbor(k,d):return (k+d)%6
    peak_g=ps.weights["gates"].reshape(105,6).max(dim=0).values
    connected=relative=True
    st=ps.runtime;clock=clock0
    age=st["age"].reshape(6,2).float().clone()
    avg=st["avg"].reshape(6).float().clone().clamp_min(1e-6)
    gh=st["h"].reshape(48).float().clone()
    x=torch.tanh((rings[0].h0[0,-1]@ps.P)/rings[0].scale);xx=x.clone()
    zero=torch.zeros(16);hist=[[zero.clone() for _ in range(33)] for r in rings]
    edges=torch.zeros(6,6,dtype=torch.long)
    actual=[0]*6;causal=[];checked=set();impact_log=[];impact=[0.0]*6;impact_count=[0]*6
    last_credit_epoch=[-1]*6;layer_seconds=0.;counterfactual_calls=0;feedback=[]
    states=[]
    for t in range(210):
        eligible=set() if a.arm=="static" else {k for k in range(6) if t+1>=due[k]}
        for k in eligible:due[k]=t+1+periods[k]
        if a.arm=="adaptive_leak":
            # Separate recovery arm: inactive terminal difference relaxes.
            for k,r in enumerate(rings):
                if k not in eligible:r.s[:,-1:]*=.995
        # All computations at this tick see the same pre-tick state/messages.
        pre=[message(r) for r in rings]
        public=torch.stack([summary4(r) for r in rings])
        if not connected:public.zero_()
        if (clock+t)%11==0:
            inp=torch.zeros(37);inp[:10]=x;inp[10:34]=public.reshape(-1)/4;inp[34]=1
            hh=torch.tanh(linear(torch.tanh(linear(inp,"generator.core.0")),"generator.core.2"))
            gh=.5*gh+.5*hh
            xx=(x+.5*torch.tanh(linear(gh,"generator.x"))).clamp(-1,1)
            feedback.append(dict(tick=t+1,rms=float(rms(xx-x))))
        nexts={};sender=torch.zeros(6,2)
        activity=torch.zeros(6)
        for k in sorted(eligible):
            r=rings[k]; left=neighbor(k,-1);right=neighbor(k,1)
            # Original ordinary router: state and three phase features,
            # optional remote route in addition to two delayed neighbors.
            feat=torch.cat((public[k]/4,torch.tensor([2*((clock+t)%p)/(p-1)-1 for p in (3,5,7)])))
            choice=int((feat@ps.weights["A"][k]+ps.weights["ab"][k])[:4].argmax())
            dl,dr=[int(round(float(v))) for v in age[k]]
            dl=max(0,min(32,dl));dr=max(0,min(32,dr))
            def delayed(j,lag):
                return pre[j] if lag==0 else hist[j][-lag]
            incoming=[delayed(left,dl),delayed(right,dr),pre[neighbor(k,choice+1)] if choice else zero]
            if connected:
                for j in [left,right]+([neighbor(k,choice+1)] if choice else []):edges[k,j]+=1
            else:incoming=[zero]*3
            # Keep native schedule, routing, update count and generator law.
            # Only receiver port content is manipulated, after a common prefix.
            if t>=a.intervene_after:
                if a.message=="zero":incoming=[torch.zeros_like(m) for m in incoming]
                elif a.message=="negate":incoming=[-m for m in incoming]
                elif a.message=="rotate":incoming=[torch.roll(m,shifts=5,dims=-1) for m in incoming]
            g=peak_g[k].float()
            t0=time.perf_counter()
            nxt=contribution(r,incoming,xx,x,g,relative)
            layer_seconds+=time.perf_counter()-t0
            assert torch.isfinite(nxt).all()
            nexts[k]=nxt
            actual[k]+=1
            activity[k]=rms(nxt-r.s[:,-1:])/r.scale
            if connected and last_credit_epoch[k]!=t//105:
                # Sample one real directed edge; causal response, not correctness.
                port=(t//105+k)%2
                src=(left,right)[port]
                removed=list(incoming);removed[port]=zero
                alt=contribution(r,removed,xx,x,g,relative)
                counterfactual_calls+=1
                effect=float(rms(nxt-alt)/r.scale)
                impact[src]=.8*impact[src]+.2*effect
                impact_count[src]+=1
                last_credit_epoch[k]=t//105
                impact_log.append(dict(tick=t+1,sender=src,receiver=k,effect=effect,period=periods[src]))
            if connected and k not in checked and any(float(rms(v))>1e-4 for v in incoming):
                no=contribution(r,[zero]*3,xx,x,g,relative)
                swap=contribution(r,[incoming[1],incoming[0],incoming[2]],xx,x,g,relative)
                counterfactual_calls+=2
                causal.append(dict(tick=t+1,receiver=k,route=choice,delays=[dl,dr],
                    incoming_rms=[float(rms(v)) for v in incoming],
                    state_difference_no_message=float(rms(nxt-no)/r.scale),
                    outgoing_difference_no_message=float(rms(message(r,nxt)-message(r,no))),
                    state_difference_swapped_neighbors=float(rms(nxt-swap)/r.scale)))
                checked.add(k)
            for d,(j,lag) in enumerate(((left,dl),(right,dr))):
                lag2=lag-1 if lag==32 else lag+1
                sender[k,d]=rms(delayed(j,lag)-delayed(j,lag2))
        # Commit together, including states held between scheduled computations.
        for k,nxt in nexts.items():rings[k].s[:,-1:]=nxt
        avg=.99*avg+.01*activity
        for k in eligible:
            norm=activity[k]/(avg[k]+1e-6)
            for d,j in enumerate((neighbor(k,-1),neighbor(k,1))):
                v=sender[k,d]/(avg[j]+1e-6)
                age[k,d]=(age[k,d]+(v-norm)/(v+norm+1e-6)).clamp(0,32)
        for k in range(6):
            hist[k].append(pre[k].clone());hist[k]=hist[k][-33:]
        done=t+1
        offset=(t%a.ticks_per_token)+1

        if done in (35,70,105):
            states.append(torch.cat([r.s for r in rings]).clone())
        if done==105:
            engine=Depth(xx0,states[0])
            zs,bank,elapsed=engine.run(states,tag)
            draft=info(zs[-1][0])["writer"]
            for r in rings:six.rebind_one(r,draft)
            x=torch.tanh((rings[0].h0[0,-1]@ps.P)/rings[0].scale)
            xx=(x+.5*torch.tanh(linear(gh,"generator.x"))).clamp(-1,1)
    late=states[-1].clone()
    late[:,-1]=torch.cat([r.s[:,-1] for r in rings])
    rev,newbank,seconds=engine.run([late],tag+"-review",bank)
    torch.save(dict(ticks=done,source_clock=clock,states=torch.cat([r.s for r in rings]),history=torch.stack([torch.stack(h) for h in hist]),generator=gh,age=age,avg=avg,periods=periods,due=due,ids=rings[0].ids,draft=draft,x=x,xx=xx,bank=newbank,actual=actual,impact=impact,edges=edges),OUT/(tag+"-session.pt"))
    return plain,zs,rev,dict(native_seconds=layer_seconds,extra_seconds=elapsed+seconds,actual=actual,ticks=done)
def fresh():
    # Complete tasks with an explicitly requested one-digit response. No answer mask.
    tasks=[("37 - 29",8),("13 - 8",5),("74 - 68",6),("72 / 9",8),("63 / 7",9),("56 / 14",4),
           ("3 * 9 - 25",2),("6 * 7 - 39",3),("93 - 11 * 8",5),("17 * 5 - 78",7),
           ("(36 + 18) / 9",6),("(67 - 19) / 8",6),("11 * 11 - 119",2),("121 - 13 * 9",4),
           ("(70 - 6) / 16",4),("44 - 7 * 6",2)]
    for k,(expr,answer) in enumerate(tasks):
        tag=f'new-{k:02d}';t=time.perf_counter()
        prompt=f"Compute {expr}. Respond with exactly one digit."
        plain,zs,rev,cost=live(prompt,tag)
        gold=str(answer);target=ids(gold).item()
        a=identify(zs,target);b=identify(rev,target)
        row=dict(kind='fresh',tag=tag,prompt=prompt,gold=gold,plain=plain,arms=a,review=b,cost=cost,seconds=time.perf_counter()-t)
        save(row)
        log('NEW',[tag,expr,gold,plain,[a[n][-1]['writer'] for n in arms],a['silent'][-1]['pool'],[b[n][-1]['writer'] for n in arms],round(row['seconds'],2)])
def summarize():
    rows=[json.loads(l) for l in (OUT/'trace.jsonl').read_text().splitlines()]
    for kind in ('archive','fresh'):
        cases=[r for r in rows if r['kind']==kind and r.get('matched',True)]
        if not cases:continue
        stats={}
        for group in ['arms','review']:
            for name in arms:
                rec=[r[group][name][-1] for r in cases]
                baseline=[r['arms']['silent'][-1]['writer'] for r in cases]
                ok=[a['writer']==r['gold'] for a,r in zip(rec,cases)]
                old=[v==r['gold'] for v,r in zip(baseline,cases)]
                stats[group+'-'+name]=[sum(ok),sum(a['pool']==r['gold'] for a,r in zip(rec,cases)),sum(x and not y for x,y in zip(ok,old)),sum(y and not x for x,y in zip(ok,old)),round(sum(a['target_p'][0] for a in rec)/len(rec),5)]
        log("SUMMARY",dict(kind=kind,n=len(cases),plain=sum(r['plain']==r['gold'] for r in cases),stats=stats))
        (OUT/(kind+".json")).write_text(json.dumps(stats,indent=2))
with torch.inference_mode():
    start=time.perf_counter()
    meta=dict(repo=os.environ.get("GITHUB_SHA"),run=os.environ.get("GITHUB_RUN_ID"),adapter=ps.adapter_sha,clock=clock0,revision=model.config._commit_hash,arms=arms)
    log("DEPTH",meta)
    (OUT/"meta.json").write_text(json.dumps(meta))
    errors=[]
    for fn in [archive,fresh]:
        try:fn()
        except Exception as ex:
            import traceback
            traceback.print_exc();errors.append(str(ex))
        if (OUT/'trace.jsonl').exists():summarize()
    log("END",dict(seconds=time.perf_counter()-start,rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,errors=errors))
    assert not errors,errors
