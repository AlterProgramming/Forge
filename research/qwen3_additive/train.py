"""Fit a separate final-block answer LoRA. Never update the learned message adapter."""
import hashlib
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig
from safetensors.torch import save_file
from engine import MODEL, SYSTEM, Qwen, recovery

OUT = Path("answer")
RANK = 16


def add(x, y):
    return f"Evaluate this expression exactly: {x} + {y} = ?\nOutput the number only."


def rows():
    rng = random.Random(126)
    train, val, test = [], [], []
    for x in range(12):
        for y in range(12):
            if x < 8 and y < 8 and (x+y) % 4 == 0:
                continue
            dest = train if x < 8 and y < 8 else (test if (x*13+y)%7 == 0 else
                    val if (x*13+y)%7 == 1 else train)
            dest.append(("sum", recovery.SYSTEM, add(x,y), str(x+y)))
    for k in range(80):
        a, b = rng.randrange(13, 98), rng.randrange(12, 92)
        prompt = f"Calculate {a} + {b}. Reply with the integer only."
        if (a,b) != (38,47):
            (train if k < 64 else val if k < 72 else test).append(("large", SYSTEM, prompt, str(a+b)))
    for k in range(96):
        a, b = rng.randrange(15, 140), rng.randrange(3, 12)
        if (a,b) in [(73,8),(94,7),(125,9),(57,11)]:
            continue
        q = (f"What is the remainder when {a} is divided by {b}? Output the integer only."
             if k%2 else f"What is {a} modulo {b}? Return only the integer.")
        (train if k < 72 else val if k < 84 else test).append(("modulo", SYSTEM, q, str(a%b)))
    for k, noun in enumerate("pugs cats books dogs birds rocks bats fish pears cups tulips cars roses cranes apples vans socks coins hats dolls trees shirts coats chairs bikes cups plates grapes balls boxes ducks horses".split()):
        dest = train if k < 24 else val if k < 28 else test
        for neg in (True, False):
            mid = "No blue things" if neg else "All blue things"
            q = f"All {noun} are blue. {mid} are round. Can {noun} be round? Answer yes or no."
            dest.append(("logic", SYSTEM, q, "no" if neg else "yes"))
    seen = set()
    out = []
    for group in (train, val, test):
        unique = []
        for row in group:
            if row[2] not in seen:
                seen.add(row[2])
                unique.append(row)
        out.append(unique)
    return out


@torch.no_grad()
def extract(net, examples):
    # down_proj is the last residual update. Its LoRA changes no feature
    # used as input by this layer or by any earlier attention block.
    core = net.net.get_base_model().model
    captured = {}
    def hook(key):
        def save(module, args):
            captured[key] = args[0]
        return save
    hooks = [core.layers[-1].mlp.down_proj.register_forward_pre_hook(hook("x")),
             core.norm.register_forward_pre_hook(hook("h"))]
    examples = sorted(examples, key=lambda row:len(row[2]))
    buf = []
    try:
        with net.net.disable_adapter():
            for index in range(0, len(examples), 8):
                batch = examples[index:index+8]
                seqs, targets = [], []
                for _, sys, user, answer in batch:
                    ids = net.encode(sys, user)[0].tolist()
                    answer_ids = net.tok.encode(answer, add_special_tokens=False)
                    seqs.append(ids+answer_ids)
                    targets.append(answer_ids+[net.tok.eos_token_id])
                size = max(map(len, seqs))
                # Right padding cannot affect earlier positions under causal masking.
                ids = torch.tensor([s+[0]*(size-len(s)) for s in seqs])
                core(input_ids=ids, use_cache=False)
                for i,(seq, labels) in enumerate(zip(seqs, targets)):
                    sl = slice(len(seq)-len(labels), len(seq))
                    buf.append((captured["x"][i,sl].clone(), captured["h"][i,sl].clone(),
                                torch.tensor(labels)))
                if index%64 == 0:
                    print("FEATURES", index, len(examples), flush=True)
    finally:
        for h in hooks:
            h.remove()
    return tuple(torch.cat(group) for group in zip(*buf))


def main():
    torch.manual_seed(126)
    torch.set_num_threads(2)
    start = time.perf_counter()
    net = Qwen()
    train, val, test = rows()
    Path("splits.json").write_text(json.dumps(dict(train=train,validation=val,test=test)))
    x,h,y = extract(net, train)
    xv,hv,yv = extract(net, val)
    base = net.net.get_base_model()
    norm = base.model.norm
    head = base.lm_head.weight.detach()
    # Fixed hard negatives from frozen train positions only. Validation and final
    # inference always score the entire vocabulary.
    ids = torch.cat([F.linear(norm(z),head).topk(12).indices.flatten()
                     for z in h.split(64)]+[y,torch.randint(len(head),(512,))]).unique()
    small = head[ids]
    labels = torch.searchsorted(ids,y)
    scale = float(x.square().mean().sqrt())
    A = torch.nn.Parameter(torch.randn(RANK,x.size(1))*.001)
    B = torch.nn.Parameter(torch.zeros(h.size(1),RANK))
    opt = torch.optim.AdamW([A,B], lr=.003, weight_decay=.01)
    def logits(xx,hh,w):
        return F.linear(norm(hh+F.linear(F.linear(xx/scale,A),B)),w)
    log = []
    best = float("inf")
    OUT.mkdir(exist_ok=True)
    for epoch in range(25):
        if epoch:
            for ix in torch.randperm(len(x)).split(96):
                loss = F.cross_entropy(logits(x[ix],h[ix],small), labels[ix])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([A,B],1.)
                opt.step()
        if epoch in [0,1,2,4,8,12,16,20,24]:
            with torch.no_grad():
                z = logits(xv,hv,head)
                v = float(F.cross_entropy(z,yv))
                stat = dict(epoch=epoch, validation_nll=v,
                            validation_tokens=int(yv.numel()), correct=int(z.argmax(-1).eq(yv).sum()),
                            train_candidate_nll=float(F.cross_entropy(logits(x,h,small),labels)))
                print("VALIDATE", stat, flush=True)
                log.append(stat)
                if v < best:
                    best = v
                    chosen = epoch
                    prefix = "base_model.model.model.layers.27.mlp.down_proj.lora_"
                    save_file({prefix+"A.weight":(A/scale).contiguous(),
                               prefix+"B.weight":B.detach().clone()}, str(OUT/"adapter_model.safetensors"),
                              metadata={"format":"pt"})
    cfg = LoraConfig(task_type="CAUSAL_LM", r=RANK, lora_alpha=RANK,
                     target_modules=["down_proj"], layers_to_transform=[27],
                     layers_pattern="layers", inference_mode=True)
    cfg.base_model_name_or_path = MODEL
    cfg.save_pretrained(OUT)
    record = dict(selected=chosen, metrics=log, rank=RANK, seed=126,
                  feature_scale=scale, train=len(train), validation=len(val), test=len(test),
                  parameters=A.numel()+B.numel(), candidates=len(ids), model=MODEL,
                  base_revision=net.net.config._commit_hash, communication_sha=net.sha,
                  seconds=time.perf_counter()-start,
                  sha256=hashlib.sha256((OUT/"adapter_model.safetensors").read_bytes()).hexdigest())
    Path("fit.json").write_text(json.dumps(record,indent=2))
    print("TRAINED", record, flush=True)
    assert chosen > 0


if __name__ == "__main__":
    main()
