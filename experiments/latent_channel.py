"""A trained message channel into a frozen anchor model, and a test of whether a second model's state adds to it.

Two questions, on exact-answer arithmetic:

1. Premise. Before the anchor writes its answer, how much about the right answer can be read from the anchor's
   state, from a partner model's state, and from both together? If both together read more than either alone,
   the two models hold different parts of the answer.
2. Channel. The anchor stays frozen. A small writer turns a source state into a message of k numbers and a small
   reader adds the message to the anchor's hidden state at one layer. The reader starts at zero, so before
   training the anchor's output is unchanged. Sources compared with the same training budget:
     self            the anchor's own state (a trained adapter, no second model);
     partner         the partner model's state;
     self+partner    both.
   The partner arm is also scored with messages taken from a different problem (does the content matter?).

Nothing here uses the tick kernel. It measures what a channel is worth before the kernel schedules it.
"""
import argparse
import importlib.util
import json
import random
import re
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

SYSTEM = "Reply with only the final number."


from outrec import Rec


def problems(kind, n, rng):
    out = []
    while len(out) < n:
        if kind == "mod":
            a, b = rng.randint(100, 999), rng.randint(7, 97)
            q, pre, ans = f"What is {a} mod {b}?", f"{a} mod {b} =", a % b
        elif kind == "mod4":
            a, b = rng.randint(1000, 9999), rng.randint(7, 97)
            q, pre, ans = f"What is {a} mod {b}?", f"{a} mod {b} =", a % b
        elif kind == "div":
            a, b = rng.randint(1000, 9999), rng.randint(7, 97)
            q, pre, ans = f"What is the whole part of {a} divided by {b}?", f"{a} // {b} =", a // b
        else:
            a, b, c = rng.randint(1000, 4999), rng.randint(1000, 4999), rng.randint(100, 999)
            q, pre, ans = f"What is {a} + {b} - {c}?", f"{a} + {b} - {c} =", a + b - c
        if 0 <= ans < 10000:
            out.append(dict(kind=kind, q=q, pre=pre, ans=ans))
    return out


def chat_ids(tok, q, pre):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]
    try:
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except Exception:
        try:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            text = SYSTEM + "\n" + q + "\n"
    return tok(text + pre, add_special_tokens=False).input_ids


class Anchor:
    def __init__(self, a):
        spec = importlib.util.spec_from_file_location("served_model_loader", str(Path(a.loader)))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        from transformers import AutoTokenizer
        self.dev = torch.device(a.device)
        self.m = mod.load_model(self.dev, a.layers).eval()
        if self.dev.type == "cpu":
            self.m = self.m.float()
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.base = str(mod.BASE)
        self.tok = AutoTokenizer.from_pretrained(self.base)
        self.layers = self.m.model.layers
        self.L = a.read_layer if a.read_layer >= 0 else 3 * len(self.layers) // 4
        self.d = self.m.config.hidden_size
        self.dtype = next(self.m.parameters()).dtype
        self.eos = self.tok.convert_tokens_to_ids("<|im_end|>")
        digits = [self.tok(str(i), add_special_tokens=False).input_ids for i in range(10)]
        assert all(len(d) == 1 for d in digits)
        self.digits = torch.tensor([d[0] for d in digits], device=self.dev)
        self.message = None      # (vector of size d, first position it is added at) or None
        self.seen = None         # the tick layer's input on the last call, kept when self.keep is set
        self.keep = False

        def pre(module, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            if self.keep:
                self.seen = h.detach()
            if self.message is None:
                return None
            vec, p0 = self.message
            add = torch.zeros(h.shape[1], 1, device=h.device, dtype=vec.dtype)
            add[p0:] = 1.
            h = h + (add * vec[None, :]).to(h.dtype)[None]
            if args:
                return (h,) + tuple(args[1:]), kwargs
            return args, {**kwargs, "hidden_states": h}
        self.layers[self.L].register_forward_pre_hook(pre, with_kwargs=True)

    def answer_ids(self, n):
        return self.tok(" " + str(n), add_special_tokens=False).input_ids

    def logits(self, ids):
        hid = self.m.model(input_ids=torch.tensor([ids], device=self.dev)).last_hidden_state
        return self.m.lm_head(hid)[0].float()

    @torch.no_grad()
    def source(self, ids):
        """The anchor's own state entering the read layer: at the last prompt token, and averaged over the prompt."""
        self.message, self.keep = None, True
        self.m.model(input_ids=torch.tensor([ids], device=self.dev))
        self.keep = False
        h = self.seen[0].float()
        return torch.cat([h[-1], h.mean(0)]).cpu(), float(h.square().mean().sqrt())

    @torch.no_grad()
    def greedy(self, ids, message, max_new=8, room=False):
        """room=False: stop when the first number has ended and read it. room=True: let the reply run to its own
        end (or max_new) and read its last number, so a model that writes its working is not cut off."""
        got = []
        for _ in range(max_new):
            self.message = None if message is None else (message, len(ids) - 1)
            z = self.logits(ids + got)[-1]
            Rec.step(z)
            tok = int(z.argmax())
            got.append(tok)
            if tok == self.eos or (not room and re.search(r"\d\D", self.tok.decode(got))):
                break
        self.message = None
        self.last_text = self.tok.decode([t for t in got if t != self.eos])
        Rec.add(self.tok, got, self.eos)
        if room:
            nums = re.findall(r"\d+", self.last_text.replace(",", ""))
            return int(nums[-1]) if nums else None
        found = re.search(r"\d+", self.last_text)
        return int(found.group()) if found else None


def load_any(path, dev, dtype):
    """A model folder as it is stored for serving. Block-FP8 weights are dequantized by hand (w = fp8 * scale per
    block), the same way as the anchor's loader does, because the serving environment has no FP8 loader."""
    from contextlib import nullcontext

    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM
    path = Path(path)
    cfg = AutoConfig.from_pretrained(str(path), trust_remote_code=False)
    qc = getattr(cfg, "quantization_config", None)
    if not qc:
        return AutoModelForCausalLM.from_pretrained(str(path), dtype=dtype, trust_remote_code=False).to(dev).eval()
    bs = (qc.get("weight_block_size") if isinstance(qc, dict) else getattr(qc, "weight_block_size", None)) or [128, 128]
    delattr(cfg, "quantization_config")
    try:
        from transformers.modeling_utils import no_init_weights
    except ImportError:
        no_init_weights = nullcontext
    with no_init_weights():
        model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16, trust_remote_code=False)
    index = path / "model.safetensors.index.json"
    where = json.loads(index.read_text())["weight_map"] if index.exists() else None
    files, n_fp8, loaded = {}, 0, 0

    def shard(name):
        fn = where[name] if where else "model.safetensors"
        if fn not in files:
            files[fn] = safe_open(str(path / fn), "pt")
        return files[fn]
    names = set(where) if where else set(shard("").keys())
    for name, p in model.named_parameters():
        if name not in names:
            assert name == "lm_head.weight" and cfg.tie_word_embeddings, f"not in the checkpoint: {name}"
            continue
        t = shard(name).get_tensor(name)
        if t.dtype == torch.float8_e4m3fn:
            sc = shard(name + "_scale_inv").get_tensor(name + "_scale_inv").float()
            o, i = t.shape
            t = t.float() * sc.repeat_interleave(bs[0], 0)[:o].repeat_interleave(bs[1], 1)[:, :i]
            n_fp8 += 1
        with torch.no_grad():
            p.copy_(t.to(torch.bfloat16))
        loaded += 1
    left = [k for k in names if not k.endswith("_scale_inv") and k not in dict(model.named_parameters())
            and not (k == "lm_head.weight" and cfg.tie_word_embeddings)]
    assert not left, f"checkpoint tensors not loaded: {left[:5]}"
    assert n_fp8 >= 2 * cfg.num_hidden_layers, f"only {n_fp8} FP8 tensors dequantized"
    if cfg.tie_word_embeddings:
        model.tie_weights()
    for p in model.parameters():
        p.requires_grad_(False)
    return model.to(dev, dtype).eval()


class Partner:
    def __init__(self, path, dev, layer):
        from transformers import AutoTokenizer
        self.dev = dev
        self.tok = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
        dtype = torch.float32 if dev.type == "cpu" else torch.bfloat16
        self.m = load_any(path, dev, dtype)
        n = self.m.config.num_hidden_layers
        self.layer = layer if layer >= 0 else 3 * n // 4
        self.name, self.d = str(path), self.m.config.hidden_size

    @torch.no_grad()
    def source(self, q, pre):
        ids = chat_ids(self.tok, q, pre)
        out = self.m(input_ids=torch.tensor([ids], device=self.dev), output_hidden_states=True)
        h = out.hidden_states[self.layer][0].float()
        return torch.cat([h[-1], h.mean(0)]).cpu()

    @torch.no_grad()
    def answer(self, q, pre, max_new=8):
        ids = chat_ids(self.tok, q, pre)
        got = []
        for _ in range(max_new):
            tok = int(self.m(input_ids=torch.tensor([ids + got], device=self.dev)).logits[0, -1].argmax())
            got.append(tok)
            if tok == self.tok.eos_token_id or re.search(r"\d\D", self.tok.decode(got)):
                break
        found = re.search(r"\d+", self.tok.decode(got, skip_special_tokens=True))
        return int(found.group()) if found else None


def standardise(train, test):
    mu, sd = train.mean(0, keepdim=True), train.std(0, keepdim=True).clamp_min(1e-6)
    return (train - mu) / sd, (test - mu) / sd


def probe(xtr, ytr, xte, yte, classes, seed, epochs=300):
    """A small head that reads one property of the right answer from a state. Returns held-out accuracy."""
    torch.manual_seed(seed)
    xtr, xte = standardise(xtr, xte)
    head = nn.Sequential(nn.Linear(xtr.shape[1], 256), nn.ReLU(), nn.Dropout(.2), nn.Linear(256, classes))
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=.05)
    for _ in range(epochs):
        head.train()
        opt.zero_grad()
        F.cross_entropy(head(xtr), ytr).backward()
        opt.step()
    head.eval()
    with torch.no_grad():
        return float((head(xte).argmax(-1) == yte).float().mean())


def premise(S, train, test, seed):
    """What can be read about the right answer, before it is written, from each state and from both."""
    targets = dict(last_digit=(lambda p: p["ans"] % 10, 10), first_digit=(lambda p: int(str(p["ans"])[0]), 10),
                   digits=(lambda p: len(str(p["ans"])) - 1, 4))
    rows = {}
    for name, (fn, classes) in targets.items():
        ytr = torch.tensor([fn(p) for p in train])
        yte = torch.tensor([fn(p) for p in test])
        row = dict(most_common_class=float((yte == ytr.mode().values).float().mean()))
        for src, (xtr, xte) in S.items():
            row[src] = round(probe(xtr, ytr, xte, yte, classes, seed), 4)
        rows[name] = row
    print("PREMISE", json.dumps(rows), flush=True)
    return rows


class Channel(nn.Module):
    """Writer: source state -> k numbers. Reader: k numbers -> the anchor's hidden space, starting at zero."""

    def __init__(self, fin, k, d, scale, bound=0.):
        super().__init__()
        self.write = nn.Linear(fin, k)
        self.read = nn.Linear(k, d, bias=False)
        nn.init.zeros_(self.read.weight)
        self.scale, self.bound = scale, bound

    def forward(self, src):
        """bound > 0: the message's size (root mean square) is held to at most bound x the hidden state's."""
        v = self.read(torch.tanh(self.write(src))) * self.scale
        if self.bound > 0:
            rms = (v.square().mean() + 1e-12).sqrt()     # the small term keeps the gradient finite at a zero message
            v = v * torch.clamp(self.bound * self.scale / rms, max=1.)
        return v


def item_loss(A, C, p, src, keep=0.):
    """Loss of the right answer with the message on. keep > 0 adds: at every answer position where the plain
    anchor already puts the right token first, stay close to the plain anchor's distribution (KL)."""
    ans = A.answer_ids(p["ans"])
    ids = p["ids"] + ans
    tgt = torch.tensor(ans, device=A.dev)
    p0 = len(p["ids"]) - 1
    A.message = (C(src.to(A.dev)), p0)
    z = A.logits(ids)
    A.message = None
    lp = z[p0:].log_softmax(-1)
    right = -lp[torch.arange(len(ans)), tgt].sum()
    stop = -torch.log1p(-lp[len(ans)][A.digits].exp().sum().clamp(max=1 - 1e-6))
    loss = (right + stop) / (len(ans) + 1)
    if keep > 0:
        with torch.no_grad():
            lq = A.logits(ids)[p0:].log_softmax(-1)
            ok = torch.zeros(len(ans) + 1, dtype=torch.bool, device=A.dev)
            ok[:len(ans)] = lq[:len(ans)].argmax(-1) == tgt
            ok[len(ans)] = lq[len(ans)][A.digits].exp().sum() < .5
        if ok.any():
            kl = (lq[ok].exp() * (lq[ok] - lp[ok])).sum(-1)
            loss = loss + keep * kl.sum() / (len(ans) + 1)
    return loss


def train_channel(A, name, xtr, train, a, scale):
    torch.manual_seed(a.seed + 3)
    C = Channel(xtr.shape[1], a.k, A.d, scale).to(A.dev)
    opt = torch.optim.Adam(C.parameters(), lr=a.lr)
    order, rng = [], random.Random(a.seed + 5)
    t0, step, hist = time.perf_counter(), 0, []
    while (time.perf_counter() - t0) / 60 < a.minutes and step < a.steps:
        opt.zero_grad()
        tot = 0.
        for _ in range(a.batch):
            if not order:
                order = list(range(len(train)))
                rng.shuffle(order)
            i = order.pop()
            loss = item_loss(A, C, train[i], xtr[i]) / a.batch
            loss.backward()
            tot += float(loss)
        nn.utils.clip_grad_norm_(C.parameters(), 1.)
        opt.step()
        step += 1
        hist.append(tot)
        if step % a.log_every == 0:
            print("TRAIN", json.dumps(dict(source=name, step=step, loss=round(sum(hist[-a.log_every:]) / a.log_every, 4),
                                           minutes=round((time.perf_counter() - t0) / 60, 2))), flush=True)
    info = dict(source=name, steps=step, items=step * a.batch, seconds=round(time.perf_counter() - t0, 1),
                first_loss=round(sum(hist[:5]) / max(len(hist[:5]), 1), 4),
                last_loss=round(sum(hist[-5:]) / max(len(hist[-5:]), 1), 4),
                trained_weights=sum(p.numel() for p in C.parameters()))
    print("TRAINED", json.dumps(info), flush=True)
    return C, info


@torch.no_grad()
def score(A, C, xte, test, tag, perm=None):
    t0, right, by = time.perf_counter(), 0, {}
    for i, p in enumerate(test):
        msg = None if C is None else C(xte[i if perm is None else perm[i]].to(A.dev))
        ok = A.greedy(p["ids"], msg) == p["ans"]
        right += int(ok)
        b = by.setdefault(p["kind"], [0, 0])
        b[0] += int(ok)
        b[1] += 1
    row = dict(arm=tag, n=len(test), correct=right, accuracy=round(right / len(test), 4),
               by_kind={k: f"{v[0]}/{v[1]}" for k, v in by.items()}, seconds=round(time.perf_counter() - t0, 1))
    print("EVAL", json.dumps(row), flush=True)
    return row


def featurize(A, B, p):
    p["ids"] = chat_ids(A.tok, p["q"], p["pre"])
    p["self"], r = A.source(p["ids"])
    if B is not None:
        p["partner"] = B.source(p["q"], p["pre"])
    return r


def vec(p, keys, stats):
    return torch.cat([(p[k] - stats[k][0]) / stats[k][1] for k in keys])


def fresh_run(A, B, a, train, test, scale, out, report):
    """Channels trained on problems that never repeat (so nothing can be memorised), with a held-out loss checked
    during training; the channel scored is the one with the best held-out loss, and the untrained channel
    (the plain anchor) is the starting candidate."""
    import copy
    have = ["self", "partner"] if B is not None else ["self"]
    stats = {k: (torch.stack([p[k] for p in train]).mean(0), torch.stack([p[k] for p in train]).std(0).clamp_min(1e-6))
             for k in have}
    dev = train[:a.n_dev]
    seen = {p["q"] for p in train + test}
    rng = random.Random(a.seed + 21)
    kinds = a.kinds.split(",")

    def stream():
        while True:
            p = problems(rng.choice(kinds), 1, rng)[0]
            if p["q"] not in seen:
                featurize(A, B, p)
                yield p
    gen = stream()
    rows = [dict(kind=p["kind"], ans=p["ans"]) for p in test]
    evals, trained = [], []

    @torch.no_grad()
    def test_eval(tag, C, keys, perm=None, room=0):
        tag0, tag = tag, tag + (f"_room{room}" if room else "")
        t0, right, by, size = time.perf_counter(), 0, {}, []
        for i, p in enumerate(test):
            msg = None if C is None else C(vec(test[perm[i]] if perm else p, keys, stats).to(A.dev))
            Rec.ctx = dict(arm=tag, item=i, kind=p["kind"], q=p.get("q"), gold=p["ans"])
            if msg is not None:
                size.append(float(msg.square().mean().sqrt()) / scale)
            ok = (A.greedy(p["ids"], msg, max_new=room, room=True) if room else A.greedy(p["ids"], msg)) == p["ans"]
            rows[i][tag] = bool(ok)
            rows[i][tag + "_reply"] = A.last_text
            right += int(ok)
            b = by.setdefault(p["kind"], [0, 0])
            b[0] += int(ok)
            b[1] += 1
        row = dict(arm=tag, n=len(test), correct=right, by_kind={k: f"{v[0]}/{v[1]}" for k, v in by.items()},
                   message_size_over_hidden_size=round(sum(size) / len(size), 4) if size else None,
                   seconds=round(time.perf_counter() - t0, 1))
        print("EVAL", json.dumps(row), flush=True)
        (out / "items.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        evals.append(row)
        if a.room and not room and perm is None:
            (out / "items.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
            test_eval(tag0, C, keys, None, a.room)

    @torch.no_grad()
    def dev_loss(C, keys):
        """Held-out loss, and held-out answers right when the anchor writes freely with the message on."""
        loss = sum(float(item_loss(A, C, p, vec(p, keys, stats))) for p in dev) / len(dev)
        Rec.ctx = dict(arm="held_out_during_training", keys="+".join(keys))
        exact = sum(int(A.greedy(p["ids"], C(vec(p, keys, stats).to(A.dev))) == p["ans"]) for p in dev)
        return loss, exact

    def better(new, old):
        if a.select == "loss":
            return new[0] < old[0]
        return new[1] > old[1] or (new[1] == old[1] and new[0] < old[0])
    test_eval("plain", None, None)
    if B is not None:
        for r, p in zip(rows, test):
            r["partner_alone"] = bool(p["partner_ok"])
    arms = []
    for spec in a.arms.split(","):          # source[:bound[:keep]]
        part = spec.split(":")
        keys = part[0].split("+")
        if all(k in have for k in keys):
            arms.append((keys, float(part[1]) if len(part) > 1 else a.bound, float(part[2]) if len(part) > 2 else a.keep))
    for keys, bound, keep in arms:
        name = "+".join(keys) + f"_bound{bound:g}_keep{keep:g}"
        torch.manual_seed(a.seed + 3)
        C = Channel(sum(stats[k][0].numel() for k in keys), a.k, A.d, scale, bound).to(A.dev)
        opt = torch.optim.Adam(C.parameters(), lr=a.lr)
        d0 = dev_loss(C, keys)
        best = (d0, copy.deepcopy(C.state_dict()), 0)
        t0, step, hist = time.perf_counter(), 0, []
        ck = Path(a.load_channels) / f"channel_{name.replace('+', '_')}.pt" if a.load_channels else None
        if ck is not None and ck.exists():      # score a channel trained earlier; no training here
            C.load_state_dict(torch.load(ck, map_location=A.dev))
            best = (dev_loss(C, keys), copy.deepcopy(C.state_dict()), -1)
        while ck is None and (time.perf_counter() - t0) / 60 < a.minutes:
            opt.zero_grad()
            tot = 0.
            for _ in range(a.batch):
                p = next(gen)
                loss = item_loss(A, C, p, vec(p, keys, stats), keep) / a.batch
                loss.backward()
                tot += float(loss.detach())
            nn.utils.clip_grad_norm_(C.parameters(), 1.)
            opt.step()
            step += 1
            hist.append(tot)
            if step % a.dev_every == 0:
                d = dev_loss(C, keys)
                if better(d, best[0]):
                    best = (d, copy.deepcopy(C.state_dict()), step)
                print("TRAIN", json.dumps(dict(source=name, step=step, items=step * a.batch,
                                               loss=round(sum(hist[-a.dev_every:]) / a.dev_every, 4),
                                               held_out_loss=round(d[0], 4), held_out_right=d[1], of=len(dev),
                                               minutes=round((time.perf_counter() - t0) / 60, 2))), flush=True)
        d = dev_loss(C, keys)
        if better(d, best[0]):
            best = (d, copy.deepcopy(C.state_dict()), step)
        C.load_state_dict(best[1])
        info = dict(source=name, bound=bound, keep=keep, steps=step, fresh_problems=step * a.batch, held_out_of=len(dev),
                    held_out_before=dict(loss=round(d0[0], 4), right=d0[1]), held_out_last=dict(loss=round(d[0], 4), right=d[1]),
                    held_out_best=dict(loss=round(best[0][0], 4), right=best[0][1]), best_at_step=best[2],
                    selected_by=a.select, trained_weights=sum(q.numel() for q in C.parameters()))
        print("TRAINED", json.dumps(info), flush=True)
        trained.append(info)
        torch.save(C.state_dict(), out / f"channel_{name.replace('+', '_')}.pt")
        test_eval("channel_from_" + name, C, keys)
        if a.shuffled or "partner" in keys:
            perm = list(range(len(test)))
            random.Random(a.seed + 9).shuffle(perm)
            test_eval("channel_from_" + name + "_messages_from_another_problem", C, keys, perm)
        report.update(channels=trained, evals=evals)
        (out / "report.json").write_text(json.dumps(report, indent=1))
    print("DONE", json.dumps(dict(evals=[(e["arm"], e["correct"], e["n"]) for e in evals])), flush=True)


def main(a):
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    Rec.open(out, script="latent_channel", settings={k: v for k, v in vars(a).items()
                                                     if isinstance(v, (int, float, str, bool))})
    A = Anchor(a)
    rng = random.Random(a.seed)
    kinds = a.kinds.split(",")
    pool, seen = [], set()
    for kind in kinds:
        for p in problems(kind, (a.n_train + a.n_test) // len(kinds) + 8, rng):
            if p["q"] not in seen:
                seen.add(p["q"])
                pool.append(p)
    rng.shuffle(pool)
    train, test = pool[:a.n_train], pool[a.n_train:a.n_train + a.n_test]
    report = dict(anchor=A.base, anchor_layers=len(A.layers), read_layer=A.L, k=a.k, args=vars(a),
                  sizes=dict(train=len(train), test=len(test)))
    print("START", json.dumps(report), flush=True)
    rms = []
    for p in train + test:
        p["ids"] = chat_ids(A.tok, p["q"], p["pre"])
        p["self"], r = A.source(p["ids"])
        rms.append(r)
    scale = sum(rms) / len(rms)
    S = dict(anchor=(torch.stack([p["self"] for p in train]), torch.stack([p["self"] for p in test])))
    if a.partner:
        B = Partner(a.partner, A.dev, a.write_layer)
        for p in train + test:
            p["partner"] = B.source(p["q"], p["pre"])
        S["partner"] = (torch.stack([p["partner"] for p in train]), torch.stack([p["partner"] for p in test]))
        S["anchor+partner"] = tuple(torch.cat([S["anchor"][i], S["partner"][i]], 1) for i in (0, 1))
        got = [B.answer(p["q"], p["pre"]) == p["ans"] for p in test]
        report["partner"] = dict(model=B.name, layers=B.m.config.num_hidden_layers, write_layer=B.layer,
                                 alone_correct=sum(got), n=len(test))
        print("PARTNER", json.dumps(report["partner"]), flush=True)
        for p, g in zip(test, got):
            p["partner_ok"] = g
        if a.fresh:
            fresh_run(A, B, a, train, test, scale, out, report)
            return
        del B.m
        if A.dev.type == "cuda":
            torch.cuda.empty_cache()
    elif a.fresh:
        fresh_run(A, None, a, train, test, scale, out, report)
        return
    if a.items_from:
        # Per-problem outcomes for channels trained earlier with the same seed and sizes (the split is the same).
        names = {"anchor": "self", "partner": "partner", "anchor+partner": "self_partner"}
        rows = [dict(kind=p["kind"], ans=p["ans"], plain=A.greedy(p["ids"], None) == p["ans"]) for p in test]
        if a.partner:
            for r, g in zip(rows, got):
                r["partner_alone"] = bool(g)
        with torch.no_grad():
            for src, (xtr, xte) in S.items():
                f = Path(a.items_from) / f"channel_{names[src]}.pt"
                if not f.exists():
                    continue
                xtr, xte = standardise(xtr, xte)
                C = Channel(xtr.shape[1], a.k, A.d, scale).to(A.dev)
                C.load_state_dict(torch.load(f, map_location=A.dev))
                for i, p in enumerate(test):
                    rows[i]["channel_" + names[src]] = A.greedy(p["ids"], C(xte[i].to(A.dev))) == p["ans"]
                (out / "items.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        keys = [k for k in rows[0] if k not in ("kind", "ans")]
        print("ITEMS", json.dumps({k: sum(bool(r.get(k)) for r in rows) for k in keys}), flush=True)
        return
    report["premise"] = premise(S, train, test, a.seed)
    evals = [score(A, None, None, test, "plain")]
    if a.partner:
        base = [e for e in [A.greedy(p["ids"], None) == p["ans"] for p in test]]
        report["overlap"] = dict(anchor_only=sum(x and not y for x, y in zip(base, got)),
                                 partner_only=sum(y and not x for x, y in zip(base, got)),
                                 both=sum(x and y for x, y in zip(base, got)),
                                 neither=sum(not x and not y for x, y in zip(base, got)))
        print("OVERLAP", json.dumps(report["overlap"]), flush=True)
    names = dict(anchor="self", partner="partner")
    names["anchor+partner"] = "self+partner"
    trained = []
    for src, (xtr, xte) in S.items():
        xtr, xte = standardise(xtr, xte)
        C, info = train_channel(A, names[src], xtr, train, a, scale)
        trained.append(info)
        evals.append(score(A, C, xte, test, "channel_from_" + names[src]))
        if src == "partner":
            perm = list(range(len(test)))
            random.Random(a.seed + 9).shuffle(perm)
            evals.append(score(A, C, xte, test, "channel_from_partner_messages_from_another_problem", perm))
        torch.save(C.state_dict(), out / f"channel_{names[src].replace('+', '_')}.pt")
    report.update(channels=trained, evals=evals)
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print("DONE", json.dumps(dict(evals=[(e["arm"], e["correct"], e["n"]) for e in evals])), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--loader", required=True, help="file that defines load_model(device, layers) and BASE")
    p.add_argument("--partner", default="", help="path of a second model; without it only the self arm runs")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--layers", type=int, default=0, help="truncate the anchor (mechanics check on CPU only)")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=20261215)
    p.add_argument("--kinds", default="mod,mod4,div,addsub")
    p.add_argument("--n-train", type=int, default=1200)
    p.add_argument("--n-test", type=int, default=240)
    p.add_argument("--k", type=int, default=64, help="numbers in one message")
    p.add_argument("--read-layer", type=int, default=-1, help="anchor layer the message is added at (-1: 3/4 depth)")
    p.add_argument("--write-layer", type=int, default=-1, help="partner layer the message is written from")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--steps", type=int, default=100000)
    p.add_argument("--minutes", type=float, default=8., help="training time for each source")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--fresh", action="store_true", help="train on problems that never repeat, with a held-out check")
    p.add_argument("--arms", default="self+partner,self,partner",
                   help="comma list of source[:bound[:keep]], e.g. self:0.1:1,self:0.1:0,self:0:1")
    p.add_argument("--bound", type=float, default=0., help="largest message size as a share of the hidden state's (0: none)")
    p.add_argument("--keep", type=float, default=0., help="weight of staying with the plain anchor where it is right")
    p.add_argument("--select", default="exact", choices=["exact", "loss"], help="what picks the channel that is scored")
    p.add_argument("--shuffled", action="store_true", help="also score every arm with messages from another problem")
    p.add_argument("--room", type=int, default=0, help="also score plain and each channel with this many tokens of room, on the last number of the reply")
    p.add_argument("--load-channels", default="", help="folder of channels saved by an earlier run: score them, do not train")
    p.add_argument("--n-dev", type=int, default=60)
    p.add_argument("--dev-every", type=int, default=50)
    p.add_argument("--items-from", default="", help="folder of trained channels: write per-problem outcomes and stop")
    main(p.parse_args())
