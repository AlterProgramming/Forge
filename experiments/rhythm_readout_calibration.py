"""Fit a fixed readout on earlier single-digit traces; no evaluation labels used."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
PROBES=[0,1,3,5,7,11,21,35,56,70,90,105]
MODELS=["Qwen/Qwen3-0.6B","HuggingFaceTB/SmolLM2-135M-Instruct","HuggingFaceTB/SmolLM2-360M-Instruct","Qwen/Qwen2.5-0.5B-Instruct","HuggingFaceTB/SmolLM-135M-Instruct","HuggingFaceTB/SmolLM-360M-Instruct"]
def features(baseline,ticks):
    return np.asarray([[np.mean(g["p"]) for g in (baseline if t==0 else ticks[t-1])] for t in PROBES],dtype=np.float64)
def fit(X):
    # Maximum-likelihood convex mixture, with a uniform Dirichlet-style penalty.
    # Gold probabilities are allowed ONLY in this calibration process.
    X=np.asarray(X,dtype=np.float64)
    X=np.clip(X,1e-15,1)
    n=X.shape[1]
    w=np.ones(n)/n
    for _ in range(500):
        responsibilities=X*w[None,:]/(X@w)[:,None]
        nxt=(responsibilities.sum(0)+4/n)/(len(X)+4)
        if np.max(abs(nxt-w))<1e-10:break
        w=nxt
    return w.tolist()
def main(root,out):
    root=Path(root);examples=[];manifest=[]
    for p in sorted(root.rglob("case*.json")):
        q=json.loads(p.read_text())
        if "baseline" not in q:continue
        if "arms" in q:
            ticks=q["arms"]["connected"]["ticks"]
        else:ticks=q["ticks"]
        assert len(q["baseline"])==6 and len(ticks)==105
        examples.append(features(q["baseline"],ticks))
        manifest.append(dict(path=str(p.relative_to(root)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    X=np.stack(examples)
    assert X.shape==(25,len(PROBES),6),X.shape
    out=dict(probes=PROBES,models=MODELS,static=fit(X[:,0,:]),recurrent=np.array(fit(X.reshape(len(X),-1))).reshape(len(PROBES),6).tolist(),calibration_examples=len(X),manifest=manifest,method="regularized likelihood mixture; fixed on historical traces only")
    Path(sys.argv[2]).write_text(json.dumps(out,indent=2))
    print("CALIBRATION",json.dumps({k:v for k,v in out.items() if k!="manifest"}),flush=True)
if __name__=="__main__":main(sys.argv[1],sys.argv[2])
