"""Inspect exported provenance artifacts without loading Qwen."""
import argparse,gzip,json
from pathlib import Path
def rows(root,name):
    for p in sorted(root.rglob(name)):
        with gzip.open(p,"rt") as f:
            for line in f:yield json.loads(line)
def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--id")
    p.add_argument("--case",type=int)
    p.add_argument("--tick",type=int)
    p.add_argument("--kind",choices=("registry","traces","edges"),default="registry")
    p.add_argument("--suppressed",action="store_true",help="negative recipient log-margin effect; traces only")
    a=p.parse_args()
    if a.suppressed and a.kind!="traces":p.error("--suppressed requires --kind traces")
    seen=set()
    for r in rows(a.root,a.kind+".jsonl.gz"):
        if a.id and a.id not in (r.get("id"),r.get("bundle"),r.get("ancestor"),r.get("descendant")):continue
        if a.case is not None and r.get("case")!=a.case:continue
        if a.tick is not None and r.get("tick")!=a.tick:continue
        if a.suppressed and not (r.get("log_margin_effect",[0,0])[1]<0):continue
        line=json.dumps(r,sort_keys=True)
        if line not in seen:
            seen.add(line);print(line)
if __name__=="__main__":main()
