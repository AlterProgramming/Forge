"""Persistent native and language-region state across emissions.
Validate the span kernel against the immutable 105-tick implementation, and
the direct suffix readout against the full original hooked forward.
This is an engineering/causal gate, not a mathematical capability benchmark.
"""
import argparse,copy,hashlib,json,time,resource,re
from pathlib import Path
import numpy as np
import torch
from qwen_463m_36region import Ring,load_small,model,tok,layer,runtime,weights,trace,P,cp,adapter_sha
from qwen_six_rhythm_inherited import arr,w
from rhythm_cooperation_lifetime import source_advance
from rhythm_readout_calibration import MODELS
from rhythm_whole_system import setup,add_evidence,pick,TOPO,EOS
import oracle_kernel as kernel

# Reuse the native schedule exactly; make its unrolled span variable length.
# Keep the generator's current xx as an explicit carry between spans.
def make_span():
    src=Path(kernel.__file__).read_text()
    a=src.index("@njit(cache=True)\ndef forward(")
    b=src.index("@njit(cache=True)\ndef backward(",a)
    body=src[a:b]
    def rep(old,new):
        nonlocal body
        assert body.count(old)==1,(old,body.count(old))
        body=body.replace(old,new)
    rep("@njit(cache=True)\ndef forward(","@njit(cache=False)\ndef forward_span(")
    rep("initial_memory,initial_mailbox):","initial_memory,initial_mailbox,steps,xx0):")
    body=body.replace("(138,","(steps+33,").replace("(105,","(steps,")
    rep("xx=x.copy()","xx=xx0.copy()")
    rep("for t in range(105):","for t in range(steps):")
    rep("if t==0 or event:","if (clock+t)%105==0 or event:")
    rep("S[137]","S[steps+32]")
    rep("S[105:]","S[steps:]")
    rep("integ/f(105)","integ/f(steps)")
    rep("grant_count,policy_A,policy_b\n","grant_count,policy_A,policy_b,xx\n")
    assert "gates[(clock+t)%105" in body
    ns=dict(vars(kernel));exec(compile(body,"<pinned-native-span>","exec"),ns)
    return ns["forward_span"]
span=make_span()
CARRY={0:"s",1:"h",2:"hist",3:"age",4:"avg",5:"last",6:"net",10:"cooldown",11:"special_memory",12:"special_mailbox"}
def native_step(x,st,n):
    last=st["last"];draw=np.ones((n,6),np.float32)
    xx=st.get("span_xx",x)
    a=span(arr(x),arr(st["s"]),arr(st["h"]).reshape(48),arr(st["hist"]),arr(st["age"]),arr(st["avg"]),int(st["clock"]),
      np.zeros((6,12),np.float32) if last is None else arr(last).reshape(6,12),last is not None,arr(st["net"]),
      *[w(k) for k in ("W","b","V","c","R","rb","gates")],
      w("generator.core.0.weight").T.copy(),w("generator.core.0.bias"),w("generator.core.2.weight").T.copy(),w("generator.core.2.bias"),
      w("generator.x.weight").T.copy(),w("generator.x.bias"),w("A"),w("ab"),True,np.zeros(4,np.float32),draw,draw,arr(st["cooldown"]),0.,True,arr(st["special_memory"]),arr(st["special_mailbox"]),n,arr(xx))
    nxt=dict(st)
    for i,k in CARRY.items():nxt[k]=torch.from_numpy(np.asarray(a[i]).copy())
    nxt["span_xx"]=torch.from_numpy(a[22].copy());nxt["clock"]=int(st["clock"])+n
    # Per-span diagnostics are not transition inputs. Preserve them separately.
    nxt["span_diagnostics"]={k:torch.from_numpy(np.asarray(a[i]).copy()) for i,k in {8:"routes",9:"stats",15:"blackout",16:"mem_reads",17:"requests",18:"failures",19:"grants",20:"policy_A",21:"policy_b"}.items()}
    tape=a[13];return (torch.from_numpy(tape[8][33:].copy()),torch.from_numpy(tape[10].copy()),torch.from_numpy(tape[11].copy())),nxt
def native_gate(x):
    # First compare the new 105-tick path, then arbitrary splits, to the original.
    old,oldst=source_advance(x,copy.deepcopy(runtime))
    full,fullst=native_step(x,copy.deepcopy(runtime),105)
    partial=copy.deepcopy(runtime);pieces=[]
    for n in (7,13,1,19,32,33):
        tape,partial=native_step(x,partial,n);pieces.append(tape)
    for i in range(3):
        assert torch.equal(old[i],full[i]),("full tape",i)
        assert torch.equal(full[i],torch.cat([p[i] for p in pieces])),("split tape",i)
    for k in CARRY.values():
        assert torch.equal(oldst[k],fullst[k]),("full carry",k)
        assert torch.equal(fullst[k],partial[k]),("split carry",k)
    assert torch.equal(fullst["span_xx"],partial["span_xx"])
    assert oldst["clock"]==fullst["clock"]==partial["clock"]
    return dict(exact_original_tape=True,exact_split_tape=True,exact_causal_state=True,splits=[7,13,1,19,32,33],end_clock=int(partial["clock"]))
def decoder(r):
    m=r.model.get_base_model() if hasattr(r.model,"get_base_model") else r.model
    return m.model,m.lm_head
def bind_context(r,prefix,carry):
    old_ids=getattr(r,"ids",None);old_s=getattr(r,"s",None)
    r.ids=r.tok(r.prefix+prefix,add_special_tokens=False,return_tensors="pt").input_ids.repeat(6,1)
    core,head=decoder(r);index=next(i for i,b in enumerate(core.layers) if b is r.layer)
    r.suffix=[];captured={};hooks=[]
    for i,b in enumerate(core.layers[index:],index):
        def capture(mod,args,kw,i=i):
            if i==index:
                captured["h"]= (args[0] if args else kw["hidden_states"]).detach().clone()
            # Save actual non-hidden arguments used by the unmodified model.
            if args: captured[i]=(args[1:],kw.copy(),True)
            else: captured[i]=((),{k:v for k,v in kw.items() if k!="hidden_states"},False)
        hooks.append(b.register_forward_pre_hook(capture,with_kwargs=True))
    try:r.z=r.logits()
    finally:
        for h in hooks:h.remove()
    r.h0=captured["h"];r.scale=r.h0.square().mean().sqrt().clamp_min(1e-5)
    r.suffix=[(b,*captured[i]) for i,b in enumerate(core.layers[index:],index)]
    args,kw,pos=captured[index];r.args=(r.h0,*args) if pos else ();r.kw=kw if pos else {**kw,"hidden_states":r.h0}
    r.norm=core.norm;r.head=head
    new=torch.zeros_like(r.h0);common=0;tail_transfer=0.
    if carry and old_ids is not None and old_s is not None:
        a,b=old_ids[0].tolist(),r.ids[0].tolist()
        for aa,bb in zip(a,b):
            if aa!=bb:break
            common+=1
        if common:new[:,:common]=old_s[:,:common]
        # Newly appended or retokenized suffix receives the preceding terminal
        # regional state. No prior position in the common prefix is overwritten.
        if common<len(b):
            new[:,common:]=old_s[:,-1:].expand(-1,len(b)-common,-1)
            tail_transfer=float(old_s[:,-1].square().mean().sqrt())
            assert torch.equal(new[:,-1],old_s[:,-1])
        assert torch.equal(new[:,:common],old_s[:,:common])
    r.s=new
    return dict(common_prefix_positions=common,new_positions=r.ids.shape[1]-common,terminal_state_rms_transferred=tail_transfer)
def suffix_read(r,h):
    for b,args,kw,pos in r.suffix:
        v=b(h,*args,**kw) if pos else b(**{**kw,"hidden_states":h})
        h=v[0] if isinstance(v,(tuple,list)) else v
    return r.head(r.norm(h)[:,-1:,:])[:,-1,:].float()
def compare_logits(a,b):
    assert a.shape==b.shape and torch.isfinite(a).all() and torch.isfinite(b).all()
    error=float((a-b).abs().max());exact=torch.equal(a,b)
    top=bool(torch.equal(a.argmax(-1),b.argmax(-1)))
    assert torch.allclose(a,b,atol=2e-5,rtol=2e-5) and top,(error,top)
    return dict(bitwise=exact,max_abs_error=error,top1_equal=top)
def tick_group(rings,x,st,n,connected=True):
    start=time.perf_counter();tape,st2=native_step(x,st,n);native_seconds=time.perf_counter()-start
    states,active,isolated=tape;start=time.perf_counter()
    for t in range(n):
        public=active[t]&~isolated[t]
        msgs=[r.message(public) for r in rings]
        g=weights["gates"][(int(st["clock"])+t)%105].reshape(6).float()
        incoming=[sum(msgs[j] for j in TOPO[k])/len(TOPO[k]) for k in range(6)]
        if not connected:incoming=[torch.zeros_like(v) for v in incoming]
        for k,r in enumerate(rings):r.update(states[t],active[t],isolated[t],g,incoming[k])
    return st2,native_seconds,time.perf_counter()-start
def clone_states(rings):return [r.s.clone() for r in rings]
def restore_states(rings,states):
    for r,s in zip(rings,states):
        assert r.h0.shape==s.shape;r.s=s.clone()
def compare_states(a,b):
    assert all(torch.equal(x,y) for x,y in zip(a,b))
def logits_pool(rings,fast):
    anchor=rings[3].tok;cache={};pool={};zs=[];start=time.perf_counter()
    for r in rings:
        h=r.h0+.05*r.s
        z=suffix_read(r,h) if fast else r.read(h)
        zs.append(z);add_evidence(pool,r,z,1/6,anchor,cache)
    choice,score,margin,top=pick(pool)
    return zs,dict(choice=choice,score=score,margin=margin,top=top,seconds=time.perf_counter()-start)
@torch.no_grad()
def main(shard,ticks):
    out=Path("persistent_tick_results");out.mkdir(exist_ok=True)
    prompts=["Calculate 17+26. Return only the integer.","Explain why the sum of two even integers is even."][shard]
    start=time.perf_counter();rings=[Ring(model,tok,layer,MODELS[0],1001)]+[load_small(n,1001+k) for k,n in enumerate(MODELS[1:],1)]
    for r in rings:setup(r,prompts);bind_context(r,"",False)
    x=torch.tanh((rings[0].h0[0,-1]@P)/rings[0].scale)
    native=native_gate(x)
    print("NATIVE_GATE",json.dumps(native),flush=True)
    # Warm both paths and verify identity at the original, unperturbed input.
    baseline=[compare_logits(r.read(r.h0),suffix_read(r,r.h0)) for r in rings]
    st=copy.deepcopy(runtime);zero=clone_states(rings)
    # Same fixed input: compare uninterrupted and segmented execution.
    st_full,_,_=tick_group(rings,x,st,2*ticks);full=clone_states(rings)
    restore_states(rings,zero)
    st_mid,_,_=tick_group(rings,x,st,ticks)
    mid=clone_states(rings)
    st_split,_,_=tick_group(rings,x,st_mid,ticks)
    compare_states(full,clone_states(rings))
    for k in list(CARRY.values())+["span_xx"]:assert torch.equal(st_full[k],st_split[k]),k
    assert st_full["clock"]==st_split["clock"]
    # Emission happens at the real clock, not after a freshly replayed trace.
    restore_states(rings,mid);st=st_mid
    ref,zref=logits_pool(rings,False);fast,zfast=logits_pool(rings,True)
    perturbed=[compare_logits(a,b) for a,b in zip(ref,fast)]
    assert zref["choice"]==zfast["choice"]
    emitted=zfast["choice"]
    print("FIRST_EMISSION",json.dumps(dict(clock=int(st["clock"]),**zfast)),flush=True)
    assert emitted!=EOS,"first emission was EOS; no token-boundary test possible"
    previous=clone_states(rings)
    carry_info=[bind_context(r,emitted,True) for r in rings]
    carried=clone_states(rings)
    assert any(float(s.abs().max())>0 for s in carried)
    snapshot=dict(clock=int(st["clock"]),native=st,continuation=emitted,regional_states=carried,token_ids=[r.ids.clone() for r in rings],model_names=MODELS,model_revisions=[getattr(r.model.config,"_commit_hash",None) for r in rings],checkpoint_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),adapter_sha256=adapter_sha)
    torch.save(snapshot,out/"emission_checkpoint.pt")
    x2=torch.tanh((rings[0].h0[0,-1]@P)/rings[0].scale)
    # Paired, same emitted prefix and same native state. Compare retention to reset,
    # with no gold labels and without treating a changed prediction as correctness.
    measurements={}
    for mode in ("carry","reset"):
        restore_states(rings,carried if mode=="carry" else [torch.zeros_like(s) for s in carried])
        st_end,ns,ts=tick_group(rings,x2,st,ticks)
        old,oldm=logits_pool(rings,False);new,newm=logits_pool(rings,True)
        checks=[compare_logits(a,b) for a,b in zip(old,new)]
        assert oldm["choice"]==newm["choice"]
        measurements[mode]=dict(native_seconds=ns,update_seconds=ts,reference_readout=oldm,accelerated_readout=newm,checks=checks,clock=int(st_end["clock"]),state_rms=[float(r.s.square().mean().sqrt()) for r in rings])
        if mode=="carry":carry_final=clone_states(rings);carry_logits=new;native_final=st_end
        else:reset_logits=new
    # Reload the serialized session and reconstruct static model context.
    saved=torch.load(out/"emission_checkpoint.pt",weights_only=True,map_location="cpu")
    assert saved["model_names"]==MODELS and saved["checkpoint_sha256"]==snapshot["checkpoint_sha256"]
    for k,r in enumerate(rings):
        bind_context(r,saved["continuation"],False)
        assert torch.equal(r.ids,saved["token_ids"][k])
    restore_states(rings,saved["regional_states"])
    replay,_,_=tick_group(rings,x2,saved["native"],ticks)
    compare_states(carry_final,clone_states(rings))
    for k in list(CARRY.values())+["span_xx"]:assert torch.equal(native_final[k],replay[k]),k
    assert native_final["clock"]==replay["clock"]
    resumed,_=logits_pool(rings,True)
    assert all(torch.equal(a,b) for a,b in zip(resumed,carry_logits))
    diffs=[float((a.softmax(-1)-b.softmax(-1)).abs().sum(-1).mean()/2) for a,b in zip(carry_logits,reset_logits)]
    result=dict(shard=shard,prompt=prompts,native_gate=native,split_execution_exact=True,restart_exact=True,initial_clock=int(runtime["clock"]),emission_clock=int(st["clock"]),final_clock=int(replay["clock"]),ticks_per_emission=ticks,emitted=emitted,carry_info=carry_info,baseline_suffix=baseline,perturbed_suffix=perturbed,first_reference=zref,first_accelerated=zfast,measurements=measurements,carry_reset_total_variation=diffs,carry_reset_top1_changed=[int((a.argmax(-1)!=b.argmax(-1)).sum()) for a,b in zip(carry_logits,reset_logits)],seconds=time.perf_counter()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,limitations=["engineering gate, not math score","explicit terminal-state copy for appended/retokenized positions is a new carry policy","native input refresh follows original generator cadence and 105-tick boundary","only suffix readout optimized; full regional tick block unchanged","fixed equal backbone weights, no claim of cooperative improvement"])
    (out/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("PERSISTENT_GATE",json.dumps(result),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--shard",type=int,required=True);p.add_argument("--ticks",type=int,default=21);a=p.parse_args();main(a.shard,a.ticks)
