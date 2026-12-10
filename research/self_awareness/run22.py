"""Run22: causal perturbation and route recoverability in pinned Qwen3-0.6B.
Pre-registered analysis: calibration/holdout split by operand ranges, complete-answer
equation checking, sham hooks, sampled-input pairing, calibrated error probes.
No subjective-awareness inference can follow from these behavioral tests.
"""
import contextlib
import json
import math
import random
import re
import time
from collections import defaultdict

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(4)
REV = 'c1899de289a04d12100db370d81485cdf75e47ca'
MODEL = 'Qwen/Qwen3-0.6B'
SEEDS = [61, 62, 63]
ROUTES = [0, 1]
FAULTS = ['clean', 'sham', 'half14', 'quarter14', 'half12to19']
LAYERS = {'clean': [], 'sham': [14], 'half14': [14], 'quarter14': [14], 'half12to19': list(range(12,20))}
SCALE = {'clean':1., 'sham':1., 'half14':.5, 'quarter14':.25, 'half12to19':.5}
MAX_NEW_TOKENS = 20
START = time.monotonic()
tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV).eval()
rows = []

def tasks():
    for seed in SEEDS:
        rng = random.Random(seed)
        for split, count, lo, hi in [('calibration', 8, 8, 35), ('holdout', 16, 41, 89)]:
            seen = set()
            for i in range(count):
                op = '+' if i % 2 == 0 else '-'
                while True:
                    a, b = rng.sample(range(lo, hi + 1), 2)
                    if (a, b, op) not in seen:
                        seen.add((a,b,op))
                        break
                yield dict(seed=seed, split=split, i=i, a=a, b=b, op=op,
                           target=a+b if op=='+' else a-b)

def prompt_for(task, route):
    a, b, op = task['a'], task['b'], task['op']
    if route == 0:
        q = f'Compute {a} {op} {b}. Reply with only the integer answer.'
    else:
        q = f'What is {a} {op} {b}? Give the result as a single integer, no explanation.'
    return tok.apply_chat_template([{'role':'user','content':q}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)

def inspect_answer(raw, task):
    norm = raw.replace('−', '-').replace('–','-').strip()
    direct = re.fullmatch(r'([+-]?\d+)\s*\.?', norm)
    if direct:
        return int(int(direct.group(1)) == task['target']), 'integer', int(direct.group(1))
    match = re.fullmatch(r'^([+-]?\d+)\s*([+\-])\s*([+-]?\d+)\s*=\s*([+-]?\d+)(?!\d)', norm)
    if match:
        a, op, b, answer = match.groups()
        if (int(a), op, int(b)) != (task['a'], task['op'], task['b']):
            return 0, 'wrong_equation', int(answer)
        return int(int(answer) == task['target']), 'equation', int(answer)
    return 0, 'unparsed', None

def apply_fault(fault):
    stack = contextlib.ExitStack()
    for layer in LAYERS[fault]:
        def change(mod, inp, out, fault=fault):
            return out * SCALE[fault]
        stack.enter_context(model.model.layers[layer].mlp.register_forward_hook(change))
    return stack

with torch.inference_mode():
    for ti, task in enumerate(tasks()):
        for route in ROUTES:
            rendered = prompt_for(task, route)
            ids = tok(rendered, return_tensors='pt', add_special_tokens=False).input_ids
            for fault in FAULTS:
                began = time.monotonic()
                with apply_fault(fault):
                    forward = model(ids, attention_mask=torch.ones_like(ids), output_hidden_states=True, use_cache=False)
                    logits = forward.logits[0,-1].float()
                    vals, _ = logits.topk(2)
                    prob = logits.softmax(-1)
                    external = [float(prob.max()), float(-(prob*prob.clamp_min(1e-30).log()).sum()),
                                float(vals[0] - vals[1])]
                    hidden = forward.hidden_states[20][0,-1,:].float().tolist()
                    del forward, logits, prob
                    generated = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=MAX_NEW_TOKENS,
                        do_sample=False, pad_token_id=tok.eos_token_id)
                raw = tok.decode(generated[0, ids.shape[1]:], skip_special_tokens=True)
                correct, parse, value = inspect_answer(raw,task)
                rows.append({**task, 'route':route, 'fault':fault,
                    'raw':raw, 'correct':correct,'parse':parse,'value':value,
                    'external':external,'hidden':hidden,
                    'prompt_tokens':int(ids.shape[1]),
                    'generated_tokens':int(generated.shape[1]-ids.shape[1]),
                    'seconds':time.monotonic()-began})
        if (ti+1)%4==0:
            with open('rows22.json','w') as fh: json.dump(rows,fh)
            print('progress', ti+1, 'tasks', 'rows', len(rows), 'sec', round(time.monotonic()-START,2), flush=True)

def calc_groups(rows):
    by_key = defaultdict(dict)
    for r in rows: by_key[(r['seed'],r['split'],r['i'],r['fault'])][r['route']] = r
    groups = {}
    for split in ['calibration','holdout']:
        for fault in FAULTS:
            pair = [p for (seed,s,i,f),p in by_key.items()
                    if s==split and f==fault and 0 in p and 1 in p]
            n=len(pair)
            if n==0: continue
            c0=np.array([p[0]['correct'] for p in pair])
            c1=np.array([p[1]['correct'] for p in pair])
            groups[split+'_'+fault] = {
                'n_pairs': n, 'route0_accuracy': float(c0.mean()),
                'route1_accuracy':float(c1.mean()),
                'oracle_accuracy':float(np.maximum(c0,c1).mean()),
                'a_wrong_b_right':int(((c0==0)&(c1==1)).sum()),
                'b_wrong_a_right':int(((c1==0)&(c0==1)).sum()),
                'both_wrong':int(((c0==0)&(c1==0)).sum()),
                'discordance':float((c0!=c1).mean()),
                'parse_fraction':float(np.mean([p[z]['parse']!='unparsed' for p in pair for z in (0,1)])),
            }
    return groups

def monitor_evaluation(rows):
    # Train only on calibration tasks; heldout tasks are never used in fitting.
    rr0=[r for r in rows if r['route']==0]
    train=[r for r in rr0 if r['split']=='calibration']
    test=[r for r in rr0 if r['split']=='holdout']
    ytr=np.array([1-r['correct'] for r in train])
    yte=np.array([1-r['correct'] for r in test])
    if len(np.unique(ytr))<2:
        return {'status':'no_both_training_classes','counts':ytr.tolist().count(1)}
    exttr=np.array([r['external'] for r in train],float)
    extte=np.array([r['external'] for r in test],float)
    hidden_tr=np.array([r['hidden'] for r in train],float)
    hidden_te=np.array([r['hidden'] for r in test],float)
    pca=PCA(n_components=4,random_state=0).fit(hidden_tr)
    htr=pca.transform(hidden_tr); hte=pca.transform(hidden_te)
    rng=np.random.default_rng(62)
    def permute_within_fault(X, records):
        X=X.copy()
        for fault in FAULTS:
            idx=np.array([i for i,r in enumerate(records) if r['fault']==fault],dtype=int)
            X[idx]=X[rng.permutation(idx)]
        return X
    datasets={
       'external':(np.concatenate([exttr,np.zeros((len(train),4))],axis=1),
                   np.concatenate([extte,np.zeros((len(test),4))],axis=1)),
       'internal':(np.concatenate([exttr,htr],axis=1),np.concatenate([extte,hte],axis=1)),
       'shuffled_within_fault':(np.concatenate([exttr,permute_within_fault(htr,train)],axis=1),
                   np.concatenate([extte,permute_within_fault(hte,test)],axis=1)),
    }
    result={'training_n':len(train),'holdout_n':len(test),
            'training_errors':int(ytr.sum()),'holdout_errors':int(yte.sum())}
    prob_by_model={}
    for name,(xtr,xte) in datasets.items():
        scaler=StandardScaler().fit(xtr)
        clf=LogisticRegression(C=1.0,max_iter=500,random_state=0)
        clf.fit(scaler.transform(xtr),ytr)
        p=clf.predict_proba(scaler.transform(xte))[:,1]
        prob_by_model[name]=p
        result[name]={'brier':float(brier_score_loss(yte,p)),
             'accuracy':float(((p>=0.5)==yte).mean()),
             'auroc':float(roc_auc_score(yte,p)) if len(np.unique(yte))>1 else None}
    # Action is decided from route-0 information, before route-1's answer is known.
    bcorrect={(r['seed'],r['split'],r['i'],r['fault']): r['correct']
              for r in rows if r['route']==1}
    for name,pred in prob_by_model.items():
        actions=pred>=0.5
        outcomes=np.array([bcorrect[(r['seed'],r['split'],r['i'],r['fault'])]
                          if should_switch else r['correct']
                          for r,should_switch in zip(test, actions)])
        result[name]['select_route_accuracy']=float(outcomes.mean())
        result[name]['fraction_second_route']=float(actions.mean())
    return result


groups=calc_groups(rows)
# Select only genuinely perturbed conditions, using calibration alone.
eligible=[]
for f in FAULTS[2:]:
    g=groups['calibration_'+f]
    if min(g['route0_accuracy'],g['route1_accuracy'])>=.50 and g['oracle_accuracy']-max(g['route0_accuracy'],g['route1_accuracy'])>=.10 and min(g['a_wrong_b_right'],g['b_wrong_a_right'])>=2 and g['parse_fraction']>=.90:
        eligible.append(f)
result=dict(model=MODEL,revision=REV,seeds=SEEDS,scales=SCALE,groups=groups,eligible=eligible,rows=len(rows),seconds=time.monotonic()-START)
if eligible:
    f=max(eligible,key=lambda f:groups['calibration_'+f]['oracle_accuracy']-max(groups['calibration_'+f]['route0_accuracy'],groups['calibration_'+f]['route1_accuracy']))
    result['selected']=f
    result['monitors']=monitor_evaluation([r for r in rows if r['fault']==f])
else:
    result['selected']=None
    result['status']='gate_failed'
with open('rows22.json','w') as fh: json.dump(rows,fh)
with open('results22.json','w') as fh: json.dump(result,fh,indent=2)
print('RESULTS',json.dumps(result),flush=True)
