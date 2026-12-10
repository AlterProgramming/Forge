"""Frozen repeated-input tests. No optimizer or answer-guided update."""
import argparse, hashlib, json, pathlib
import numpy as np
import torch
from extension import restore
from oracle_train import setup, packet, randoms, encode, pred, GROUPS, verify, START, TARGET, init_special
P=pathlib.Path(__file__).resolve().parent
@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();torch.set_num_threads(1)
    out=P/a.out;cp=out/'checkpoint.pt';before=hashlib.sha256(cp.read_bytes()).hexdigest();src=torch.load(P/'inherited_core.pt',weights_only=True);parent=P/'run/checkpoint.pt';q0=torch.load(parent,weights_only=True);q=torch.load(cp,weights_only=True)
    with np.load(P/'dataset.npz') as f:d={k:f[k] for k in f.files}
    verify(q,src,d,q['rate'],hashlib.sha256(parent.read_bytes()).hexdigest());assert q['step']==TARGET
    m,mom,_=setup(src,q0);restore(m,mom,q['model']['V'].shape[1]);m.load_state_dict(q['model']);m.eval();m.requires_grad_(False)
    allrows={};summary={}
    # The third mode closes the oracle and wipes its mailbox and memory immediately after a grant.
    for mode in ('off','archive_only','on','after_grant_erase'):
        rows=[]
        for group in GROUPS:
            for index,(n,div) in enumerate(d[group][:16]):
                st=init_special(m.init_runtime());st['special_memory']=q['runtime']['special_memory'].clone();ans=int(n)%int(div);outputs=[];grants=[];memory_reads=[];prior=False
                for t in range(16):
                    draw,ex=randoms(33000+index,st['clock'],False);rate=.03 if mode in ('on','after_grant_erase') and not(mode=='after_grant_erase' and prior) else -1.
                    z,st,_=m.step(encode(n,div),st,packet(ans),draw,ex,rate,mode!='off' and not(mode=='after_grant_erase' and prior),carry=True);g=int(st['stats'][3]);grants.append(g);prior|=g>0;outputs.append(pred(z));memory_reads.append(int(st['stats'][11]))
                rows.append(dict(group=group,n=int(n),div=int(div),correct=ans,outputs=outputs,grants=grants,nonempty_memory_reads=memory_reads,first_correct=next((i+1 for i,v in enumerate(outputs) if v==ans),None)))
        allrows[mode]=rows;summary[mode]=dict(problems=len(rows),first=sum(r['first_correct']==1 for r in rows),ever=sum(r['first_correct'] is not None for r in rows),any_grant=sum(sum(r['grants'])>0 for r in rows),post_grant_correct=sum(any(v==r['correct'] and not r['grants'][j] and sum(r['grants'][:j])>0 for j,v in enumerate(r['outputs'])) for r in rows),distinct_mean=float(np.mean([len(set(r['outputs'])) for r in rows])))
    assert hashlib.sha256(cp.read_bytes()).hexdigest()==before
    (out/'retry.json').write_text(json.dumps(dict(summary=summary,rows=allrows),indent=2));print(json.dumps(dict(frozen_retry=summary,checkpoint_unchanged=True)),flush=True)
if __name__=='__main__':main()
