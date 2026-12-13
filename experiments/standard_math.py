"""MATH-500 / GSM8K, with immutable manifests and strict boxed-answer grading.
Official test sets are evaluation-only. Do not use to calibrate weights/readout.
"""
import argparse,hashlib,json,random
from pathlib import Path
SUFFIX="\nPlease reason step by step, and put your final answer within \\boxed{}."
SETS={"math500":("HuggingFaceH4/MATH-500",None,500),"gsm8k":("openai/gsm8k","main",1319)}
def prepare(out):
    from datasets import load_dataset
    from huggingface_hub import HfApi
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    provenance={}
    for name,(repo,config,count) in SETS.items():
        rev=HfApi().dataset_info(repo).sha
        ds=load_dataset(repo,config,split="test",revision=rev)
        assert len(ds)==count,(name,len(ds))
        rows=[]
        for i,r in enumerate(ds):
            gold=r["answer"] if name=="math500" else r["answer"].rsplit("####",1)[-1].strip().replace(",","")
            rows.append(dict(id=r.get("unique_id",f"{name}-{i:04d}"),problem=r["problem"] if name=="math500" else r["question"],gold=gold,subject=r.get("subject"),level=r.get("level")))
        path=out/(name+".jsonl")
        path.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))
        ids=list(range(count));random.Random(0).shuffle(ids)
        provenance[name]=dict(repo=repo,revision=rev,count=count,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),smoke_indices=ids[:4],reference_samples=4 if name=="math500" else 2)
    (out/"manifest.json").write_text(json.dumps(provenance,indent=2))
    print("DATASET_MANIFEST",json.dumps(provenance),flush=True)
def last_box(text):
    # Require a complete balanced box. Never score a partial/truncated box.
    start=text.rfind("\\boxed{")
    if start<0:return None
    n=0;begin=start+len("\\boxed{")
    for i in range(begin,len(text)):
        c=text[i]
        if c=="{":n+=1
        elif c=="}":
            if n==0:return text[begin:i]
            n-=1
    return None
def grade(output,gold):
    from math_verify import parse,verify,LatexExtractionConfig
    pred=last_box(output)
    if pred is None:return dict(correct=False,extracted=None,grade_error=None)
    try:
        cfg=[LatexExtractionConfig(boxed_match_priority=0)]
        g=parse("\\boxed{"+gold+"}",extraction_config=cfg)
        p=parse("\\boxed{"+pred+"}",extraction_config=cfg)
        if not g:return dict(correct=False,extracted=pred,grade_error="gold parsing failed")
        return dict(correct=bool(p and verify(g,p)),extracted=pred,grade_error=None)
    except Exception as e:return dict(correct=False,extracted=pred,grade_error=str(e))
def check():
    assert last_box(r"a \boxed{\frac{2}{3}}")==r"\frac{2}{3}"
    assert last_box(r"\boxed{2} then \boxed{3}")=="3"
    assert last_box(r"\boxed{\frac{2}{3}")==None
    assert grade(r"\boxed{\frac{1}{2}}","0.5")["correct"]
    assert not grade(r"\boxed{7}","8")["correct"]
    assert not grade("7","7")["correct"]
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--prepare");p.add_argument("--check",action="store_true");a=p.parse_args()
    if a.check:check()
    if a.prepare:prepare(a.prepare)
