"""463M local-silence controller. One original unrolled window per advance."""
import copy
import hashlib
from pathlib import Path

import numpy as np
import torch
from native import forward as original_forward

cp = Path(__file__).with_name("clock.pt")
digest = hashlib.sha256(cp.read_bytes()).hexdigest()
if digest != "9b7eccb86f0aaefdda8abae53329e4808371c508b2dcc3cde3e7a583c17c65fd":
    raise ValueError("Unexpected clock checkpoint")

q=torch.load(cp,weights_only=True,map_location="cpu")
assert q["runtime"]["clock"]==463365000==q["step"]*105 and q["rate"]==0
weights=q["model"]; runtime=q["runtime"]
assert runtime["s"].numel()==24 and weights["gates"].shape[0]==105
for group in (weights,runtime):
    assert all(torch.isfinite(v).all() for v in group.values() if torch.is_tensor(v) and v.is_floating_point())
def arr(t):return t.detach().contiguous().numpy().copy()
def w(k):return arr(weights[k])

gen=torch.Generator().manual_seed(817)
# Fixed random, shared, approximately orthogonal projections; no language targets in bridge.
P=torch.linalg.qr(torch.randn(1024,10,generator=gen)).Q
B=torch.linalg.qr(torch.randn(1024,4,generator=gen)).Q.T

CARRY={0:"s",1:"h",2:"hist",3:"age",4:"avg",5:"last",6:"net",10:"cooldown",11:"special_memory",12:"special_mailbox"}

def advance(x,st):
    last=st["last"];draw=np.ones((105,6),np.float32)
    a=original_forward(arr(x),arr(st["s"]),arr(st["h"]).reshape(48),arr(st["hist"]),arr(st["age"]),arr(st["avg"]),int(st["clock"]),
       np.zeros((6,12),np.float32) if last is None else arr(last).reshape(6,12),last is not None,arr(st["net"]),
       *[w(k) for k in ("W","b","V","c","R","rb","gates")],
       w("generator.core.0.weight").T.copy(),w("generator.core.0.bias"),w("generator.core.2.weight").T.copy(),w("generator.core.2.bias"),
       w("generator.x.weight").T.copy(),w("generator.x.bias"),w("A"),w("ab"),True,np.zeros(4,np.float32),draw,draw,arr(st["cooldown"]),0.,True,arr(st["special_memory"]),arr(st["special_mailbox"]))
    nxt=copy.deepcopy(st)
    for i,k in CARRY.items():nxt[k]=torch.from_numpy(np.asarray(a[i]).copy())
    nxt["clock"]=int(st["clock"])+105
    tape=a[13]
    return (torch.from_numpy(tape[8][33:].copy()), torch.from_numpy(tape[10].copy()),
            torch.from_numpy(tape[11].copy()), tape[6].copy(), tape[4].copy()), nxt
