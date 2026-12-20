"""Closed-loop text revision. Depth memory is never rolled back during revision."""
from depth_feedback import *

class Canvas:
    def __init__(self,limit=100):
        self.cells=[];self.limit=limit;self.history=[]
    @property
    def text(self):return ''.join(self.cells)
    def change(self,action,i,value=''):
        if action=='WRITE':assert i==len(self.cells)
        if action in ('INSERT','WRITE'):
            assert 0<=i<=len(self.cells)<self.limit
            self.cells.insert(i,value)
        elif action=='DELETE':self.cells.pop(i)
        elif action=='REPLACE':self.cells[i]=value
        elif action not in ('REVISIT','WAIT','COMMIT'):raise ValueError(action)
        self.history.append([action,i,value,self.text])

def compose(prompt,tag,mode,width,limit=100):
    # Native generator, delays, causal probes, asynchronous recurrence and leak.
    rings=[ps.Ring(ps.model,ps.tok,ps.layer,ps.MODELS[0],1001+k) for k in range(6)]
    for k,r in enumerate(rings):
        r.index=k;six.bind_one(r,prompt)
    assert len({r.s.data_ptr() for r in rings})==6
    xx0=rings[0].ids.clone()
    assert 0<width<=limit<=100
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

    canvas=Canvas(limit);bank=None;decisions=[];measurements=[]
    began=time.perf_counter()
    def bind(text):
        nonlocal x,xx
        # Preserve the latest state even when the entire suffix is removed.
        for r in rings:
            tail=r.s[:,-1:].clone()
            six.rebind_one(r,text)
            r.s[:,-1:]=tail
            for name in ('rec_bank','suffix_bank'):
                if hasattr(r,name):
                    cache,n=getattr(r,name);n=min(n,r.ids.size(1)-1);acc.crop(cache,n);setattr(r,name,(cache,n))
        x=torch.tanh((rings[0].h0[0,-1]@ps.P)/rings[0].scale)
        xx=(x+.5*torch.tanh(linear(gh,"generator.x"))).clamp(-1,1)
    for t in range(105*(width+1)):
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


        if offset in (35,70,105):
            s=torch.cat([r.s for r in rings])
            if offset==35:engine=Depth(rings[0].ids,s,[mode])
            z,bank,stats=engine.sweep(s,bank)
            measurements.append(stats)
            # Inject returned layer activity into the next native tick.
            if mode!='silent':
                source=bank[:,0].mean(0)
                source=(source.sum(0,keepdim=True)-source)/5
                for k,r in enumerate(rings):
                    r.s[0,-1]+=.01*r.scale*source[k]
            if offset==105:
                p=z[0].softmax(-1)
                vote=p.mean(0)
                token=decode(p[0].argmax())
                decisions.append(dict(tick=done,writer=token,pool=decode(vote.argmax()),confidence=float(vote[p[0].argmax()]),top=info(z[0])['top']))
                if len(decisions)<=width:
                    canvas.change('WRITE',len(canvas.cells),token)
                    bind(canvas.text)
                    if len(decisions)==width:
                        draft=canvas.text
                        # Observe the entire draft before returning to the least supported position.
                        post=torch.cat([r.s for r in rings])
                        end=Depth(rings[0].ids,post,[mode])
                        _,bank,last=end.sweep(post,bank)
                        measurements.append(last)
                        pivot=min(range(width),key=lambda i:decisions[i]['confidence'])
                        canvas.change('REVISIT',pivot)
                        bind(''.join(canvas.cells[:pivot]))
                else:
                    alternative=decode(vote.argmax())
                    canvas.change('REPLACE' if alternative!=canvas.cells[pivot] else 'WAIT',pivot,alternative)
                    bind(canvas.text)
                    # Force a clean contextual evaluation of the edited suffix.
                    final=torch.cat([r.s for r in rings])
                    end=Depth(rings[0].ids,final,[mode])
                    _,bank,last=end.sweep(final,bank)
                    measurements.append(last)
                    canvas.change('COMMIT',width)
            del z
    row=dict(tag=tag,mode=mode,prompt=prompt,draft=draft,final=canvas.text,pivot=pivot,history=canvas.history,decisions=decisions,ticks=done,calls=actual,diagnostics=counterfactual_calls,elapsed=time.perf_counter()-began)
    torch.save(dict(row=row,states=final,bank=bank,measurements=torch.stack(measurements),x=x,xx=xx,ids=rings[0].ids,history=torch.stack([torch.stack(h) for h in hist]),age=age,avg=avg,gh=gh,source_clock=clock,periods=periods,due=due,impact=impact),OUT/(tag+'.pt'))
    return row
def conventional(prompt,width):
    x=ids(template(prompt));out=''
    for _ in range(width):
        new=single(x).argmax(-1).view(1,1)
        out+=decode(new.item());x=torch.cat([x,new],1)
    return out
def test_canvas():
    x=Canvas()
    for i in range(100):x.change('WRITE',i,'a')
    x.change('DELETE',7);x.change('INSERT',7,'b');x.change('REPLACE',20,'c')
    assert len(x.cells)==100 and x.text[7]=='b' and x.text[20]=='c'
with torch.inference_mode():
    test_canvas()
    tasks=[('Dan plants 3 rose bushes. Each rose bush has 25 roses. Each rose has 8 thorns. How many thorns are there total?', '600'),
           ('Compute 26 * 17.', '442'),('Compute 37 * 14.', '518'),('Compute 72 * 8 + 16.', '592'),
           ('Compute 91 * 7 - 32.', '605'),('Compute 32 * 23.', '736')]
    log('CANVAS_META',dict(revision=model.config._commit_hash,sha=ps.adapter_sha,source=clock0,github=os.environ.get('GITHUB_SHA')))
    for i,(question,gold) in enumerate(tasks):
        prompt=question+' Reply with exactly three digits and no other text.'
        plain=conventional(prompt,3)
        for mode in ('silent','feedback'):
            row=compose(prompt,f'canvas-{i}-{mode}',mode,3)
            row.update(gold=gold,plain=plain)
            save(row)
            log('CANVAS',[i,mode,gold,plain,row['draft'],row['final'],row['pivot'],row['ticks'],round(row['elapsed'],2)])
