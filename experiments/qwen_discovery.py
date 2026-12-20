"""Discovery under intermittent contacts. All inference is target-blind.
The original independent histories remain live in arm 0 across every pulse.
"""
import os, time, json, resource, hashlib, math
from pathlib import Path
import torch
from torch.nn.functional import linear
import qwen_six_rhythm_inherited as donor
from rhythm_whole_system import SYS

O=Path('results');O.mkdir(exist_ok=True)
T=time.perf_counter
ARMS=['isolated','pulse','scramble']
POINTS=[35,70,105,106,140,210,420,421,840,1680,1681,3360,6720,6721,13440]
CONTACT=[106,421,1681,6721]
original=[("37 - 29",8),("13 - 8",5),("74 - 68",6),("72 / 9",8),("63 / 7",9),("56 / 14",4),
           ("3 * 9 - 25",2),("6 * 7 - 39",3),("93 - 11 * 8",5),("17 * 5 - 78",7),
           ("(36 + 18) / 9",6),("(67 - 19) / 8",6),("11 * 11 - 119",2),("121 - 13 * 9",4),
           ("(70 - 6) / 16",4),("44 - 7 * 6",2)]
extra=[('27 * 14',378),('63 * 12',756),('51 * 17',867),('32 * 18',576),
       ('360 + 172',532),('462 + 281',743),('689 - 273',416),('916 - 372',544),
       ('43 * 9 + 16',403),('8 * 74 - 51',541),('32 * 8 + 71',327),('13 * 19 - 40',207),
       ('(56 + 29) * 7',595),('(91 - 17) * 6',444),('(46 + 65) * 8',888),('(85 - 27) * 9',522)]
tasks=original+extra
N=len(tasks);D=1024;K=6;A=len(ARMS)
tok=donor.tok
# Match the adapter-off baseline. Reuse the learned clock, generator, gains and
# input projections but remove the LoRA layers without merging any parameters.
m=donor.model.unload().float().eval().requires_grad_(False)
assert not any('lora_' in p for p,_ in m.named_parameters())
core=m.model;head=m.lm_head
assert len(core.layers)==28 and m.config.hidden_size==D
w=donor.weights
clock=int(donor.runtime['clock'])
torch.set_num_threads(2)
torch.manual_seed(20261219)
def emit(key,record):print(key,json.dumps(record,allow_nan=False),flush=True)
def write(name,record):
    p=O/name;q=p.with_suffix('.tmp');q.write_text(json.dumps(record,allow_nan=False));q.replace(p)
def rms(x):return x.square().mean(-1,keepdim=True).sqrt().clamp_min(1e-7)
def lin(x,name):return linear(x,w[name+'.weight'],w[name+'.bias'])
def encode(q):
    return tok.apply_chat_template([dict(role='system',content=SYS),dict(role='user',content=q)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
def decode(t):return tok.decode(t,skip_special_tokens=False,clean_up_tokenization_spaces=False)
# Frozen prior keys/values, plus only the prompt-final and generated positions
# for the current read. Earlier keys are never overwritten by another arm.
class View:
    def __init__(self,rows):
        self.idx=rows;self.new={}
    def update(self,k,v,i,*args,**kwargs):
        if i in self.new:
            a,b=self.new[i]
        else:
            a,b=memory[i];a=a.index_select(0,self.idx);b=b.index_select(0,self.idx)
        kv=(torch.cat((a,k),-2),torch.cat((b,v),-2));self.new[i]=kv
        return kv
def args_for(row,j):
    pos=length[row,None]-1+j
    valid=mask[row]
    if j:valid=torch.cat((valid,torch.ones(len(row),j,dtype=valid.dtype)),1)
    am=torch.zeros(len(row),1,1,valid.size(1)).masked_fill_(~valid[:,None,None,:].bool(),torch.finfo(torch.float32).min)
    return dict(attention_mask=am,position_ids=pos,cache_position=torch.tensor([width-1+j]),position_embeddings=core.rotary_emb(anchor[:1,None],pos),use_cache=True)
def block(i,h,v,kw):
    z=core.layers[i](h,past_key_values=v,**kw)
    return z[0] if isinstance(z,(list,tuple)) else z
def rec(rows,h):
    # Only the selected recurrent block is called between observations.
    return block(21,h[:,None],View(rows),args_for(rows,0))[:,0]
def infer(rows,h,steps,gen=None,base=False):
    # Complete the requested response greedily, or sample full-vocabulary
    # tokens independently in ordinary Qwen, using the identical frozen prefix.
    v=View(rows)
    ids=[];ps=[]
    if not base:h=h[:,None]
    for j in range(steps):
        kw=args_for(rows,j)
        if j or base:h=core.embed_tokens((last[rows] if j==0 else ids[-1])[:,None])
        for i in range(0 if j or base else 21,28):h=block(i,h,v,kw)
        z=head(core.norm(h)[:,0])
        assert torch.isfinite(z).all()
        p=z.softmax(-1)
        t=z.argmax(-1) if gen is None else torch.multinomial(p,1,generator=gen).flatten()
        ids.append(t);ps.append(p.gather(1,t[:,None]).flatten())
    token=torch.stack(ids,1)
    return token,torch.stack(ps,1)
def outputs(rows,h,steps,gen=None,base=False):
    tt=[];pp=[]
    for lo in range(0,len(rows),48):
        tr,pr=infer(rows[lo:lo+48],None if base else h[lo:lo+48],steps,gen,base)
        tt.extend(tr.tolist());pp.extend(pr.tolist())
    return tt,pp
def result(seq):return [decode(x) for x in seq]
def score(seq,targets):
    return sum(any(y==g for y in x) for g,x in zip(targets,seq))
def run():
    global anchor,mask,memory,length,width,last
    started=T()
    prompts=[f"Compute {q}. Respond with exactly one digit." if i<16 else f"Compute {q}. Respond with exactly three digits." for i,(q,_) in enumerate(tasks)]
    tok.padding_side='left'
    ids=tok([encode(q) for q in prompts],padding=True,return_tensors='pt',add_special_tokens=False)
    mask=ids.attention_mask;length=mask.sum(1);width=mask.size(1);last=ids.input_ids[:,-1]
    pos=(mask.cumsum(1)-1).clamp_min(0)
    out=core(input_ids=ids.input_ids,attention_mask=mask,position_ids=pos,use_cache=True,output_hidden_states=True)
    anchor=out.hidden_states[21][:,-1].clone()
    # h0 scale includes only real prompt tokens
    scale=((out.hidden_states[21].square().mean(-1)*mask).sum(1)/length).sqrt()[:,None]
    memory=[(l.keys[:,:,:-1].contiguous(),l.values[:,:,:-1].contiguous()) for l in out.past_key_values.layers]
    ref=out.hidden_states[22][:,-1]-anchor
    target_logits=head(out.last_hidden_state[:,-1])
    rows=torch.arange(N)
    exact=rec(rows,anchor)-anchor
    err=float((ref-exact).abs().max());assert err<.002,err
    reference=exact/rms(exact)*scale
    top=target_logits.argmax(-1)
    test,_=infer(rows,anchor,1)
    base0,_=infer(rows,None,1,base=True)
    assert torch.equal(test[:,0],top) and torch.equal(base0[:,0],top)
    del out,target_logits
    # End-to-end check against normal autoregressive generation on both formats.
    greedy=[]
    for start,nstep in [(0,1),(16,3)]:
        seq,_=outputs(rows[start:start+16],None,nstep,base=True)
        generated=m.generate(input_ids=ids.input_ids[start:start+16],attention_mask=mask[start:start+16],
            do_sample=False,max_new_tokens=nstep,min_new_tokens=0,pad_token_id=tok.pad_token_id,
            eos_token_id=None,forced_eos_token_id=None,use_cache=True)
        # Compare up to a possible EOS, as all following positions are unscored for correctness.
        for x,y in zip(seq,generated[:,width:].tolist()):
            l=x.index(tok.eos_token_id)+1 if tok.eos_token_id in x else nstep
            assert x[:l]==y[:l],(x,y)
        greedy+=result(seq)
    B=sum(p.numel() for p in core.layers[21].parameters() if p.ndim==2)
    H=head.weight.numel()
    meta=dict(commit=os.environ['GITHUB_SHA'],run=os.environ['GITHUB_RUN_ID'],revision=m.config._commit_hash,
        torch=torch.__version__,adapter_loaded_then_unloaded=donor.adapter_sha,source_clock=clock,donor=os.environ['DONOR_SHA'],
        max_block_error=err,ordinary_checked=len(greedy),prompts=prompts,greedy=greedy,arms=ARMS,contacts=CONTACT,
        block_macs=B,head_macs=H,setup_s=T()-started,cache_width=width)
    write('meta.json',meta);emit('CHECK',[err,greedy,meta['setup_s'],B,H])
    # All six get the same task. Separate generator histories only see their
    # own region's summary. Different fixed projections and phases break symmetry.
    ports=[]
    for k in range(K):
        q=torch.linalg.qr(torch.randn(D,58,generator=torch.Generator().manual_seed(1900+k))).Q
        ports.append(donor.P.T if k==0 else q[:,48:].T)
    ports=torch.stack(ports)
    gains=w['gates'].reshape(105,6).max(0).values.view(1,1,6,1)
    x=torch.tanh((anchor@donor.P)/scale)[:,None,None,:].expand(N,A,K,10)
    gh=donor.runtime['h'].float().reshape(1,1,1,48).expand(N,A,K,48).clone()
    delta=torch.zeros(N,A,K,D)
    s=torch.zeros(N,A,K,D)
    periods=torch.tensor([3,5,7,3,5,7])
    index=torch.arange(N)[:,None,None].expand(N,A,K)
    # Model execution is independent of all grading labels.
    native=0;read=0;last_t=0;native_sec=0.;read_sec=0.;std_sec=0.
    control=[[] for _ in tasks];rng=[torch.Generator().manual_seed(1927+j) for j in range(2)]
    for stop in POINTS:
        t0=T()
        for tick in range(last_t+1,stop+1):
            if (clock+tick-1)%11==0:
                private=torch.zeros(N,A,K,37);private[...,:10]=x;private[...,34]=1
                summary=(s@donor.B.T)/scale[:,None,None,:]
                summary=summary/rms(summary).clamp_min(1.)
                for k in range(K):private[:,:,k,10+4*k:14+4*k]=summary[:,:,k]
                gh=.5*gh+.5*torch.tanh(lin(torch.tanh(lin(private,'generator.core.0')),'generator.core.2'))
                xx=(x+.5*torch.tanh(lin(gh,'generator.x'))).clamp(-1,1)
                delta=torch.einsum('naki,kij->nakj',xx-x,ports)*math.sqrt(D/10)
            active=(tick%periods==0).nonzero().flatten()
            if len(active):
                prev=s[:,:,active]
                h=anchor[:,None,None]+prev+.05*scale[:,None,None]*delta[:,:,active]
                o=rec(index[:,:,active].reshape(-1),h.reshape(-1,D)).reshape_as(h)
                d=o-h
                nxt=.99*prev+gains[:,:,active]*(d/rms(d)*scale[:,None,None]-reference[:,None,None])
                s.mul_(.995);s[:,:,active]=nxt
                native+=len(active)
            else:s.mul_(.995)
            if tick in CONTACT:
                # Single instantaneous simultaneous exchange. Preserve the full
                # pre-contact and counterfactual histories before every pulse.
                before=s.clone()
                if tick==CONTACT[0]:assert torch.equal(s[:,0],s[:,1]) and torch.equal(s[:,1],s[:,2])
                msg=.10*((s.sum(2,keepdim=True)-s)/5-s)
                s[:,1]+=msg[:,1]
                s[:,2]+=msg[:,2].roll(137,-1)
                assert torch.equal(before[:,0],s[:,0])
                torch.save(dict(before=before,after=s.clone(),tick=tick,gh=gh,delta=delta),O/f'pulse-{tick}.pt')
        native_sec+=T()-t0
        assert torch.isfinite(s).all()
        t0=T();read+=1
        bytask=[];disp=rms(s-s.mean(2,keepdim=True)).mean(2).squeeze(-1)/scale
        for start,nstep in [(0,1),(16,3)]:
            subset=s[start:start+16];h=anchor[start:start+16,None,None]+.05*subset
            seq,probs=outputs(index[start:start+16].reshape(-1),h.reshape(-1,D),nstep)
            for j in range(16):
                a=j*A*K
                bytask.append(dict(tokens=seq[a:a+A*K],probs=probs[a:a+A*K],answers=result(seq[a:a+A*K]),spread=disp[start+j].tolist()))
        read_sec+=T()-t0
        # Conventional samples use a full 28-block cached-prefix forward on
        # each generated token. Match cumulative dense layer and LM head MACs
        # per problem per arm, rounded down to whole independent responses.
        t0=T();counts=[];budgets=[]
        for g,(start,nstep) in enumerate([(0,1),(16,3)]):
            work=native*B+K*read*((7+28*(nstep-1))*B+nstep*H)
            count=int(work//(nstep*(28*B+H)))
            same=K*read
            until=max(count,same)
            todo=until-len(control[start])
            if todo:
                seq,_=outputs(rows[start:start+16].repeat(todo),None,nstep,rng[g],True)
                for j,ans in enumerate(result(seq)):control[start+j%16].append(ans)
            counts.append(count);budgets.append([work,count*nstep*(28*B+H)])
        std_sec+=T()-t0
        item=dict(tick=stop,read=read,per_arm_updates=native,task=bytask,mac_draws=counts,equal_draws=read*K,macs=budgets,control=control,
                  native_s=native_sec,read_s=read_sec,control_s=std_sec,elapsed_s=T()-started,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
        write(f'trace-{stop}.json',item)
        torch.save(dict(tick=stop,s=s,gh=gh,delta=delta,anchor=anchor,scale=scale,ids=ids.input_ids,mask=mask,native=native,read=read,rng=[r.get_state() for r in rng]),O/f'state-{stop}.pt')
        last_t=stop
        emit('OBS',[stop,counts,native,round(item['elapsed_s'],1),round(item['rss'])])
        if (stop>=3360 and T()-started>300) or (stop>=840 and T()-started>650):break
    write('labels.json',[str(t[1]) for t in tasks])
    summarize()

def summarize():
    targets=json.loads((O/'labels.json').read_text())
    files=sorted(O.glob('trace-*.json'),key=lambda f:int(f.stem.split('-')[1]))
    curves=[]
    seen=[[set() for i in tasks] for k in ARMS]
    for f in files:
        a=json.loads(f.read_text())
        row={'tick':a['tick']}
        for start in [0,16]:
            group=slice(start,start+16);labels=targets[group]
            detail={}
            for j,arm in enumerate(ARMS):
                now=[v['answers'][j*K:(j+1)*K] for v in a['task'][group]]
                for prior,x in zip(seen[j][group],now):prior.update(x)
                hits=[i+start for i,(y,g) in enumerate(zip(seen[j][group],labels)) if g in y]
                detail[arm]=[len(hits),score(now,labels),hits]
            detail['sample'] =score([q[:a['equal_draws']] for q in a['control'][group]],labels)
            detail['budget'] =score([q[:a['mac_draws'][start//16]] for q in a['control'][group]],labels)
            row[str(start)]=detail
        curves.append(row);emit('DISCOVERY',row)
    write('curve.json',curves)
if __name__=='__main__':
    with torch.inference_mode():run()
