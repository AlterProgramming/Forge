"""Train the tick system's generator against a discriminator, with a frozen language model as anchor.

The tick design is unchanged: 6 regions, 105-tick gates, router, delays, 525 ticks per token (5 spans of 105).
Only the generator's weights are trained (generator.core.*, generator.x.*). The anchor's weights are only read.

Gradient path to the generator
    loss -> anchor's upper layers -> tick state of the 6 regional copies -> bridge(kernel region state at the end
    of each 105-tick span) -> the kernel's own compiled backward pass, in a pinned copy that also returns the
    gradient reaching the generator's output (the original computes dz[:10] and drops it) -> generator.

Discriminator and generator
    The discriminator is a small head on the frozen anchor's own hidden states. It reads a question with a
    candidate answer and says whether the answer is right. It is trained by backpropagation on exact-answer
    arithmetic. The generator is then trained so that the tick-driven anchor moves probability toward the
    candidates the discriminator accepts. In later rounds the tick-driven model's own wrong answers are added as
    negatives, the discriminator is retrained, and the generator again.

Anchor-only ring (six regional copies of one model). Other backbones are not attached in this script.
"""
import argparse, copy, hashlib, importlib.util, json, math, random, re, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

LAM = .99
T = dict(kernel=0., layer=0., read=0., open=0., back=0.)


from outrec import Rec


class Stop(Exception):
    pass


def arr(t):
    return t.detach().contiguous().numpy().copy()


def fresh_cache(kv):
    """A cache that starts from stored keys and values without copying them (an update replaces a layer's tensors)."""
    c = copy.copy(kv)
    c.layers = [copy.copy(layer) for layer in kv.layers]
    return c


def is_cache(v):
    return hasattr(v, "layers") and hasattr(v, "update")


# ---------------------------------------------------------------- kernel
class Kernel:
    def __init__(self, kdir, ckpt):
        sys.path.insert(0, str(kdir))
        for k in [k for k in sys.modules if k == "train" or k.startswith("train.")]:
            del sys.modules[k]
        import oracle_kernel as kernel
        self.sha = hashlib.sha256(Path(ckpt).read_bytes()).hexdigest()
        q = torch.load(ckpt, weights_only=True, map_location="cpu")
        assert q["runtime"]["clock"] == 463365000 == q["step"] * 105 and q["rate"] == 0
        self.q, self.weights, self.runtime = q, q["model"], q["runtime"]
        self.w = {k: arr(v) for k, v in self.weights.items() if torch.is_tensor(v)}
        src = Path(kernel.__file__).read_text()
        a = src.index("@njit(cache=True)\ndef forward(")
        b = src.index("@njit(cache=True)\ndef backward(", a)
        c = src.index("\ndef arr(t)", b)
        ns = dict(vars(kernel))
        # The span: the same pinned edit the persistent tick session uses.
        body = src[a:b]

        def rep(old, new):
            nonlocal body
            assert body.count(old) == 1, (old, body.count(old))
            body = body.replace(old, new)
        rep("@njit(cache=True)\ndef forward(", "@njit(cache=False)\ndef forward_span(")
        rep("initial_memory,initial_mailbox):", "initial_memory,initial_mailbox,steps,xx0):")
        body = body.replace("(138,", "(steps+33,").replace("(105,", "(steps,")
        rep("xx=x.copy()", "xx=xx0.copy()")
        rep("for t in range(105):", "for t in range(steps):")
        rep("if t==0 or event:", "if (clock+t)%105==0 or event:")
        rep("S[137]", "S[steps+32]")
        rep("S[105:]", "S[steps:]")
        rep("integ/f(105)", "integ/f(steps)")
        rep("grant_count,policy_A,policy_b\n", "grant_count,policy_A,policy_b,xx\n")
        exec(compile(body, "<pinned-native-span>", "exec"), ns)
        self.span = ns["forward_span"]
        # The backward pass, keeping the gradient that reaches the shared input xx.
        body = src[b:c]
        rep("@njit(cache=True)\ndef backward(", "@njit(cache=False)\ndef backward_dx(")
        rep("dA=np.zeros_like(A);dab=np.zeros((6,6),np.float32)",
            "dA=np.zeros_like(A);dab=np.zeros((6,6),np.float32);DX=np.zeros((105,10),np.float32)")
        rep("            if t>0:adj[t+32,r]+=dz[10:14]",
            "            if not isolated[t,r]:\n                for i in range(10):DX[t,i]+=dz[i]\n"
            "            if t>0:adj[t+32,r]+=dz[10:14]")
        rep("return dw,db,dv,dc,dR,drb,dA,dab", "return dw,db,dv,dc,dR,drb,dA,dab,DX")
        exec(compile(body, "<pinned-backward-dx>", "exec"), ns)
        self.backward_dx = ns["backward_dx"]
        self.gates = self.weights["gates"]

    def fresh(self):
        return copy.deepcopy(self.runtime)

    def step(self, x, st, g):
        """One 105-tick span. x: float32 (10,). Returns (record, next state)."""
        assert int(st["clock"]) % 105 == 0
        t0 = time.perf_counter()
        last = st["last"]
        draw = np.ones((105, 6), np.float32)
        xx = st["span_xx"] if "span_xx" in st else torch.from_numpy(x)
        w = self.w
        a = self.span(x, arr(st["s"]), arr(st["h"]).reshape(48), arr(st["hist"]), arr(st["age"]), arr(st["avg"]),
                      int(st["clock"]), np.zeros((6, 12), np.float32) if last is None else arr(last).reshape(6, 12),
                      last is not None, arr(st["net"]), *[w[k] for k in ("W", "b", "V", "c", "R", "rb", "gates")],
                      g["g0"], g["g0b"], g["g2"], g["g2b"], g["gx"], g["gxb"], w["A"], w["ab"], True,
                      np.zeros(4, np.float32), draw, draw, arr(st["cooldown"]), 0., True, arr(st["special_memory"]),
                      arr(st["special_mailbox"]), 105, arr(xx))
        nxt = dict(st)
        for i, k in {0: "s", 1: "h", 2: "hist", 3: "age", 4: "avg", 5: "last", 6: "net", 10: "cooldown",
                     11: "special_memory", 12: "special_mailbox"}.items():
            nxt[k] = torch.from_numpy(np.asarray(a[i]).copy())
        nxt["span_xx"] = torch.from_numpy(a[22].copy())
        nxt["clock"] = int(st["clock"]) + 105
        rec = dict(clock=int(st["clock"]), tape=a[13], h=st["h"].reshape(48).clone(), x=torch.from_numpy(x.copy()))
        T["kernel"] += time.perf_counter() - t0
        return rec, nxt

    def dx(self, rec, ds):
        """Gradient of the loss with respect to the shared input xx at each of the span's 105 ticks."""
        w = self.w
        out = self.backward_dx(np.ascontiguousarray(ds, np.float32), rec["clock"], w["W"], w["V"], w["R"], w["gates"],
                               w["A"], *rec["tape"])
        return out[8]


class Gen(nn.Module):
    """The tick system's generator, same shape as in the checkpoint."""

    def __init__(self, weights=None):
        super().__init__()
        self.core = nn.Sequential(nn.Linear(37, 64), nn.Tanh(), nn.Linear(64, 48), nn.Tanh())
        self.x = nn.Linear(48, 10)
        if weights is not None:
            self.load_state_dict({k[len("generator."):]: v.clone().float() for k, v in weights.items()
                                  if k.startswith("generator.core.") or k.startswith("generator.x.")})

    def np(self):
        f = lambda t: np.ascontiguousarray(t.detach().cpu().numpy().astype(np.float32))
        return dict(g0=f(self.core[0].weight.T), g0b=f(self.core[0].bias), g2=f(self.core[2].weight.T),
                    g2b=f(self.core[2].bias), gx=f(self.x.weight.T), gxb=f(self.x.bias))


def gen_replay(G, rec):
    """The generator's output xx at each tick of a recorded span, as a differentiable function of its weights."""
    Z = torch.from_numpy(rec["tape"][0])
    active = torch.from_numpy(rec["tape"][10])
    isolated = torch.from_numpy(rec["tape"][11])
    x, h, clock = rec["x"], rec["h"], rec["clock"]
    one = torch.tensor([1., 0., 0.])
    out, xx = [], None
    for t in range(105):
        event = (clock + t) % 11 == 0
        if event:
            pub = torch.where((active[t] & ~isolated[t])[:, None], Z[t, :, 10:14], torch.zeros(6, 4))
            h = .5 * h + .5 * G.core(torch.cat([x, pub.reshape(24) / 4, one]))
        if t == 0 or event:
            xx = (x + .5 * torch.tanh(G.x(h))).clamp(-1, 1)
        out.append(xx)
    return torch.stack(out)


def replay_error(G, rec):
    Z, active, isolated = rec["tape"][0], rec["tape"][10], rec["tape"][11]
    with torch.no_grad():
        xx = gen_replay(G, rec).numpy()
    err = 0.
    for t in range(105):
        for r in range(6):
            if active[t, r] and not isolated[t, r]:
                err = max(err, float(np.abs(Z[t, r, :10] - xx[t]).max()))
    return err


# ---------------------------------------------------------------- anchor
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
        self.base = str(mod.BASE)
        self.tok = AutoTokenizer.from_pretrained(self.base)
        core = self.m.model
        self.L = 3 * len(core.layers) // 4
        self.layer = core.layers[self.L]
        self.d = self.m.config.hidden_size
        self.dtype = next(self.m.parameters()).dtype
        gen = torch.Generator().manual_seed(817)
        self.P = torch.linalg.qr(torch.randn(self.d, 10, generator=gen)).Q.to(self.dev)
        self.B = nn.Parameter(torch.linalg.qr(torch.randn(self.d, 4, generator=gen)).Q.T.contiguous().to(self.dev))
        self.eos = self.tok.convert_tokens_to_ids("<|im_end|>")
        assert isinstance(self.eos, int) and self.eos >= 0
        digits = [self.tok(str(i), add_special_tokens=False).input_ids for i in range(10)]
        assert all(len(d) == 1 for d in digits)
        self.digits = torch.tensor([d[0] for d in digits], device=self.dev)

    def prompt(self, q, pre=""):
        """The chat prompt, with the assistant's reply already begun by `pre` so that the number comes next."""
        text = self.tok.apply_chat_template(
            [{"role": "system", "content": "Reply with only the final number."}, {"role": "user", "content": q}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return self.tok(text + pre, add_special_tokens=False).input_ids

    def answer_ids(self, n):
        return self.tok(" " + str(n), add_special_tokens=False).input_ids

    def done(self, got):
        """A reply is over at the end-of-turn token or at the first non-digit after a digit."""
        return got[-1] == self.eos or re.search(r"\d\D", self.tok.decode(got)) is not None

    @torch.no_grad()
    def hidden(self, ids):
        return self.m.model(input_ids=torch.tensor([ids], device=self.dev)).last_hidden_state[0].float()

    @torch.no_grad()
    def greedy(self, ids, max_new):
        out = self.m.model(input_ids=torch.tensor([ids], device=self.dev), use_cache=True)
        cache, got = out.past_key_values, []
        for _ in range(max_new):
            z = self.m.lm_head(out.last_hidden_state[:, -1]).float()[0]
            Rec.step(z)
            tok = int(z.argmax())
            got.append(tok)
            if self.done(got):
                break
            out = self.m.model(input_ids=torch.tensor([[tok]], device=self.dev), past_key_values=cache, use_cache=True)
            cache = out.past_key_values
        return got


def log_mean(z):
    return z.log_softmax(-1).logsumexp(0) - math.log(z.shape[0])


def tilt(lp0, lp1, eps, iters=30):
    """q ∝ p0^(1-b) p1^b with the largest b in [0,1] such that KL(q‖p0) <= eps."""
    def q(b):
        return ((1 - b) * lp0 + b * lp1).log_softmax(-1)

    def kl(lq):
        return float((lq.exp() * (lq - lp0)).sum())
    if eps is None or kl(q(1.)) <= eps:
        return q(1.), 1.
    lo, hi = 0., 1.
    for _ in range(iters):
        mid = (lo + hi) / 2
        if kl(q(mid)) <= eps:
            lo = mid
        else:
            hi = mid
    return q(lo), lo


class Run:
    """One prompt on the tick system: a stored prefix, six regional copies of the tail, the kernel's state."""

    def __init__(self, A, K, ids, rho):
        self.A, self.K, self.rho = A, K, rho
        box = {}

        def pre(mod, a, k):
            box["h"] = (a[0] if a else k["hidden_states"]).detach()
        hook = A.layer.register_forward_pre_hook(pre, with_kwargs=True)
        try:
            with torch.no_grad():
                p = torch.tensor([ids[:-1]], device=A.dev)
                self.bank = A.m.model(input_ids=p.repeat(6, 1), use_cache=True).past_key_values
                self.bank0 = A.m.model(input_ids=p, use_cache=True).past_key_values
        finally:
            hook.remove()
        self.ms = box["h"][0].float().square().mean()
        self.npos = len(ids) - 1
        self.st = K.fresh()
        self.state = torch.zeros(6, 1, A.d, device=A.dev)
        self.n = torch.zeros(6, device=A.dev)
        self.tail = ids[-1]
        self.recs = []

    def snap(self):
        return dict(bank=self.bank, bank0=self.bank0, ms=self.ms, npos=self.npos, st=copy.deepcopy(self.st),
                    state=self.state, n=self.n, tail=self.tail)

    def restore(self, s):
        self.bank, self.bank0, self.ms, self.npos = s["bank"], s["bank0"], s["ms"], s["npos"]
        self.st, self.state, self.n, self.tail = copy.deepcopy(s["st"]), s["state"], s["n"], s["tail"]

    def tail6(self):
        return torch.full((6, 1), self.tail, device=self.A.dev, dtype=torch.long)

    def open(self):
        """One plain step of the anchor on the tail. It gives the plain logits, the tail's input to the tick layer
        with no tick state, and the call arguments of the tick layer and of every layer above it."""
        A = self.A
        t0 = time.perf_counter()
        caps, hooks = {}, []
        layers = A.m.model.layers
        for i in range(A.L, len(layers)):
            def pre(mod, a, k, i=i):
                caps[i] = (a, dict(k))
            hooks.append(layers[i].register_forward_pre_hook(pre, with_kwargs=True))
        try:
            with torch.no_grad():
                cache0 = fresh_cache(self.bank0)
                hid0 = A.m.model(input_ids=self.tail6()[:1], past_key_values=cache0, use_cache=True).last_hidden_state
                self.z0 = A.m.lm_head(hid0[:, -1]).float()[0]
        finally:
            for h in hooks:
                h.remove()
        self.caps, self.next0 = caps, cache0
        a, k = caps[A.L]
        h = a[0] if a else k["hidden_states"]
        self.h0 = h.detach().float().expand(6, -1, -1)
        self.ms = (self.ms * self.npos + self.h0[0].square().mean()) / (self.npos + 1)
        self.npos += 1
        self.scale = self.ms.sqrt().clamp_min(1e-5)
        self.x = torch.tanh(self.h0[0, -1] @ A.P.float() / self.scale).cpu().numpy().astype(np.float32)
        T["open"] += time.perf_counter() - t0

    def layer_call(self, h, i=None, cache=None):
        """One layer on the six regional copies of the tail, against the stored prefix."""
        A = self.A
        i = A.L if i is None else i
        args, kw = self.caps[i]
        c = fresh_cache(self.bank) if cache is None else cache
        sub = lambda v: c if is_cache(v) else v
        kw = {k: sub(v) for k, v in kw.items()}
        h = h.to(A.dtype)
        layer = A.m.model.layers[i]
        if args:
            o = layer(h, *[sub(v) for v in args[1:]], **kw)
        else:
            o = layer(**{**kw, "hidden_states": h})
        return (o[0] if isinstance(o, (tuple, list)) else o).float()

    def tick(self, g, B, grad):
        """One 105-tick span of the kernel, then one update of the six regional copies."""
        A, K = self.A, self.K
        rec, self.st = K.step(self.x, self.st, g)
        t0 = time.perf_counter()
        tape = rec["tape"]
        active = torch.from_numpy(tape[10][104].copy()).to(A.dev)
        isolated = torch.from_numpy(tape[11][104].copy()).to(A.dev)
        src = torch.from_numpy(tape[8][137].copy()).to(A.dev).requires_grad_(grad)
        gate = K.gates[(rec["clock"] + 104) % 105].reshape(6).float().to(A.dev)
        public = (active & ~isolated).float()
        s = self.state
        neighbor = (s.roll(1, 0) * public.roll(1)[:, None, None] + s.roll(-1, 0) * public.roll(-1)[:, None, None]) * .5
        neighbor = neighbor * public[:, None, None]
        bridge = (torch.tanh(src / 4) @ B.float()) * math.sqrt(A.d / 4) * self.scale * .05
        h = self.h0 + s + .25 * neighbor + bridge[:, None, :]
        d = self.layer_call(h) - h
        d = d / d.square().mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-6) * self.scale
        step = gate[:, None, None] * d
        self.n = self.n + active.float()
        a = (1 - LAM) / (1 - LAM ** self.n.clamp_min(1.))
        new = s + a[:, None, None] * (self.rho * step - s)
        self.state = torch.where(active[:, None, None], new, s)
        if grad:
            rec["src"] = src
            self.recs.append(rec)
        T["layer"] += time.perf_counter() - t0

    def read(self):
        """Logits of the six regional copies with the tick state (only the tick layer and the layers above it run),
        and the plain anchor's logits from open()."""
        A = self.A
        t0 = time.perf_counter()
        cache = fresh_cache(self.bank)
        h = self.h0 + self.state
        for i in range(A.L, len(A.m.model.layers)):
            h = self.layer_call(h, i, cache)
        z = A.m.lm_head(A.m.model.norm(h.to(A.dtype))[:, -1]).float()
        self.next = (cache, self.next0)
        T["read"] += time.perf_counter() - t0
        return z, self.z0

    def push(self, token):
        self.bank, self.bank0 = self.next
        self.tail = int(token)

    def token_step(self, g, B, spans, grad):
        self.open()
        with torch.set_grad_enabled(grad):
            for _ in range(spans):
                self.tick(g, B, grad)
            z, z0 = self.read()
        return log_mean(z), z0.log_softmax(-1)


# ---------------------------------------------------------------- task
def problems(kind, n, rng):
    """Exact-answer arithmetic whose answers have at most four digits."""
    out = []
    while len(out) < n:
        if kind == "mul2":
            a, b = rng.randint(12, 99), rng.randint(12, 99)
            q, pre, ans = f"What is {a} * {b}?", f"{a} * {b} =", a * b
        elif kind == "mod":
            a, b = rng.randint(100, 999), rng.randint(7, 97)
            q, pre, ans = f"What is {a} mod {b}?", f"{a} mod {b} =", a % b
        elif kind == "mod4":
            a, b = rng.randint(1000, 9999), rng.randint(7, 97)
            q, pre, ans = f"What is {a} mod {b}?", f"{a} mod {b} =", a % b
        elif kind == "mulmod":
            a, b, c = rng.randint(12, 99), rng.randint(12, 99), rng.randint(7, 97)
            q, pre, ans = f"What is ({a} * {b}) mod {c}?", f"({a} * {b}) mod {c} =", (a * b) % c
        elif kind == "div":
            a, b = rng.randint(1000, 9999), rng.randint(7, 97)
            q, pre, ans = f"What is the whole part of {a} divided by {b}?", f"{a} // {b} =", a // b
        else:
            a, b, c = rng.randint(1000, 4999), rng.randint(1000, 4999), rng.randint(100, 999)
            q, pre, ans = f"What is {a} + {b} - {c}?", f"{a} + {b} - {c} =", a + b - c
        if 0 <= ans < 10000:
            out.append(dict(kind=kind, q=q, pre=pre, ans=ans))
    return out


def parse(A, toks):
    """The first whole number in the reply (the prompt already ends with '=')."""
    Rec.add(A.tok, toks, A.eos)
    found = re.search(r"\d+", A.tok.decode([t for t in toks if t != A.eos]))
    return int(found.group()) if found else None


def wrongs(ans, rng, k):
    got = set()
    for _ in range(40):
        if len(got) >= k:
            break
        s = str(ans)
        mode = rng.randint(0, 3)
        if mode == 0:
            v = ans + rng.choice([-1, 1]) * 10 ** rng.randint(0, max(0, len(s) - 1))
        elif mode == 1 and len(s) > 1:
            i = rng.randint(0, len(s) - 2)
            v = int(s[:i] + s[i + 1] + s[i] + s[i + 2:])
        elif mode == 2:
            i = rng.randint(0, len(s) - 1)
            v = int(s[:i] + str(rng.randint(0, 9)) + s[i + 1:])
        else:
            v = ans + rng.randint(-9, 9)
        if v != ans and v >= 0:
            got.add(v)
    return sorted(got)


# ---------------------------------------------------------------- discriminator
class Disc(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 256), nn.GELU(), nn.Dropout(.1), nn.Linear(256, 1))
        self.register_buffer("mu", torch.zeros(d))
        self.register_buffer("sd", torch.ones(d))

    def forward(self, f):
        return self.net((f - self.mu) / self.sd).squeeze(-1)


def feature(A, p):
    hid = A.hidden(p["ids"] + A.answer_ids(p["cand"]))
    return torch.cat([hid[-1], hid[-2], hid[len(p["ids"]) - 1]]).cpu()


def auc(score, label):
    pos = [s for s, l in zip(score, label) if l]
    neg = [s for s, l in zip(score, label) if not l]
    if not pos or not neg:
        return None
    return sum((a > b) + .5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))


def train_disc(A, rows, held, seed, epochs=200):
    """rows / held: dicts with ids, cand, label. Trained by backpropagation (binary cross-entropy)."""
    torch.manual_seed(seed)
    X = torch.stack([r["f"] for r in rows])
    y = torch.tensor([float(r["label"]) for r in rows])
    D = Disc(X.shape[1])
    D.mu, D.sd = X.mean(0), X.std(0).clamp_min(1e-4)
    opt = torch.optim.AdamW(D.parameters(), lr=1e-3, weight_decay=1e-2)
    pw = ((1 - y).sum() / y.sum().clamp_min(1.)).clamp(.2, 5.)
    D.train()
    for _ in range(epochs):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 256):
            j = perm[i:i + 256]
            loss = F.binary_cross_entropy_with_logits(D(X[j]), y[j], pos_weight=pw)
            opt.zero_grad()
            loss.backward()
            opt.step()
    D.eval()
    with torch.no_grad():
        sc = D(torch.stack([r["f"] for r in held])).tolist()
    lab = [r["label"] for r in held]
    own = [(s, l) for s, l, r in zip(sc, lab, held) if r["src"] == "base"]
    by_kind = {}
    for k in sorted({r["kind"] for r in held}):
        sub = [(s, l) for s, l, r in zip(sc, lab, held) if r["src"] == "base" and r["kind"] == k]
        by_kind[k] = dict(n=len(sub), right=sum(l for _, l in sub), auc=auc([s for s, _ in sub], [l for _, l in sub]))
    rep = dict(train_rows=len(rows), held_rows=len(held), held_auc=auc(sc, lab),
               held_accuracy=sum((s > 0) == bool(l) for s, l in zip(sc, lab)) / len(lab),
               held_auc_on_the_models_own_answers=auc([s for s, _ in own], [l for _, l in own]),
               own_answers_by_kind=by_kind,
               final_train_loss=float(loss))
    return D, rep


@torch.no_grad()
def disc_score(A, D, p, cand):
    return float(D(feature(A, dict(ids=p["ids"], cand=cand))[None])[0])


# ---------------------------------------------------------------- generation and evaluation
@torch.no_grad()
def decode(A, K, g, B, p, a, spans, eps, max_new=8, rho=None):
    run = Run(A, K, p["ids"], a.rho if rho is None else rho)
    got, tv, flips = [], [], 0
    for _ in range(max_new):
        lp1, lp0 = run.token_step(g, B, spans, False)
        q, _ = tilt(lp0, lp1, eps)
        Rec.step(q, lp0)
        tok = int(q.argmax())
        tv.append(float((lp1.exp() - lp0.exp()).abs().sum() / 2))
        flips += int(tok != int(lp0.argmax()))
        got.append(tok)
        if A.done(got):
            break
        run.push(tok)
    return got, tv, flips


def evaluate(A, K, G, B, items, a, eps, D=None, tag=""):
    g = G.np()
    t0 = time.perf_counter()
    right = flips = ntok = retried = 0
    tvs, answers = [], []
    for p in items:
        Rec.ctx = dict(arm=tag, kind=p["kind"], q=p.get("q"), gold=p.get("ans", p.get("gold")))
        toks, tv, fl = decode(A, K, g, B, p, a, a.spans, eps)
        val = parse(A, toks)
        if D is not None and val is not None and disc_score(A, D, p, val) < 0:
            # The discriminator rejects the answer: keep ticking (three times the ticks) and answer again.
            toks2, _, _ = decode(A, K, g, B, p, a, 3 * a.spans, eps)
            val2 = parse(A, toks2)
            retried += 1
            if val2 is not None and disc_score(A, D, p, val2) > disc_score(A, D, p, val):
                val, toks = val2, toks2
        right += int(val == p["ans"])
        flips += fl
        ntok += len(toks)
        tvs += tv
        answers.append(val)
    sec = time.perf_counter() - t0
    row = dict(arm=tag, n=len(items), correct=right, accuracy=right / len(items), tokens=ntok,
               tokens_differing_from_plain=flips, mean_tv_from_plain=sum(tvs) / max(1, len(tvs)),
               epsilon=eps, retried=retried, seconds=round(sec, 1), tokens_per_second=round(ntok / sec, 2))
    print("EVAL", json.dumps(row), flush=True)
    return row, answers


@torch.no_grad()
def rerank(A, K, G, B, D, items, a, tag):
    """The tick system proposes answers (several strengths of tick state, no trust region), the plain anchor
    proposes its own, and the discriminator picks one."""
    t0 = time.perf_counter()
    g = G.np()
    right = plain = among = ncand = changed = 0
    for p in items:
        Rec.ctx = dict(arm=tag, kind=p["kind"], q=p.get("q"), gold=p.get("ans", p.get("gold")))
        cands = {}
        if p["base"] is not None:
            cands[p["base"]] = "plain"
        for mult in a.rerank_rhos:
            val = parse(A, decode(A, K, g, B, p, a, a.spans, None, rho=a.rho * mult)[0])
            if val is not None:
                cands.setdefault(val, f"ticks_x{mult:g}")
        if cands:
            scores = {c: float(disc_score(A, D, p, c)) for c in cands}
            pick = max(scores, key=scores.get)
            Rec.note(arm=tag, kind=p["kind"], q=p.get("q"), gold=p["ans"], pick=pick,
                     candidates=[dict(value=c, made_by=str(cands[c]), judge_score=round(scores[c], 4)) for c in cands])
            right += int(pick == p["ans"])
            changed += int(pick != p["base"])
        plain += int(p["base"] == p["ans"])
        among += int(p["ans"] in cands)
        ncand += len(cands)
    row = dict(arm=tag, n=len(items), correct=right, accuracy=right / len(items), plain_correct=plain,
               right_answer_among_candidates=among, mean_candidates=round(ncand / len(items), 2),
               picks_differing_from_plain=changed, seconds=round(time.perf_counter() - t0, 1))
    print("EVAL", json.dumps(row), flush=True)
    return row


@torch.no_grad()
def plain_variant(A, ids, first_rank=0, temp=0., gen=None, max_new=8):
    """A second answer from the plain anchor, with no ticks: either sampled at a temperature, or greedy after
    taking the first_rank-th next-best token at the first step that writes a digit."""
    out = A.m.model(input_ids=torch.tensor([ids], device=A.dev), use_cache=True)
    cache, got, forced = out.past_key_values, [], False
    for _ in range(max_new):
        z = A.m.lm_head(out.last_hidden_state[:, -1]).float()[0]
        Rec.step(z)
        tok = int(z.argmax())
        if temp > 0:
            tok = int(torch.multinomial((z / temp).softmax(-1).cpu(), 1, generator=gen))
        elif first_rank and not forced and re.search(r"\d", A.tok.decode([tok])):
            tok = int(z.topk(first_rank + 1).indices[first_rank])
            forced = True
        got.append(tok)
        if A.done(got):
            break
        out = A.m.model(input_ids=torch.tensor([[tok]], device=A.dev), past_key_values=cache, use_cache=True)
        cache = out.past_key_values
    return got


def rerank_plain(A, D, items, a, tag, how):
    """The control for rerank(): the same number of extra proposals, made by the plain anchor without ticks."""
    t0 = time.perf_counter()
    gen = torch.Generator().manual_seed(a.seed + 31)
    right = plain = among = ncand = changed = 0
    for p in items:
        Rec.ctx = dict(arm=tag, kind=p["kind"], q=p.get("q"), gold=p.get("ans", p.get("gold")))
        cands = {}
        if p["base"] is not None:
            cands[p["base"]] = "plain"
        for j in range(1, len(a.rerank_rhos) + 1):
            toks = (plain_variant(A, p["ids"], temp=a.control_temp, gen=gen) if how == "sampled"
                    else plain_variant(A, p["ids"], first_rank=j))
            val = parse(A, toks)
            if val is not None:
                cands.setdefault(val, f"{how}_{j}")
        if cands:
            scores = {c: float(disc_score(A, D, p, c)) for c in cands}
            pick = max(scores, key=scores.get)
            Rec.note(arm=tag, kind=p["kind"], q=p.get("q"), gold=p["ans"], pick=pick,
                     candidates=[dict(value=c, made_by=str(cands[c]), judge_score=round(scores[c], 4)) for c in cands])
            right += int(pick == p["ans"])
            changed += int(pick != p["base"])
        plain += int(p["base"] == p["ans"])
        among += int(p["ans"] in cands)
        ncand += len(cands)
    row = dict(arm=tag, n=len(items), correct=right, accuracy=right / len(items), plain_correct=plain,
               right_answer_among_candidates=among, mean_candidates=round(ncand / len(items), 2),
               picks_differing_from_plain=changed, seconds=round(time.perf_counter() - t0, 1))
    print("EVAL", json.dumps(row), flush=True)
    return row


def plain_eval(A, items, tag="plain"):
    t0 = time.perf_counter()
    right = ntok = 0
    answers = []
    for p in items:
        Rec.ctx = dict(arm=tag, kind=p["kind"], q=p.get("q"), gold=p.get("ans", p.get("gold")))
        toks = A.greedy(p["ids"], 8)
        val = parse(A, toks)
        right += int(val == p["ans"])
        ntok += len(toks)
        answers.append(val)
    sec = time.perf_counter() - t0
    row = dict(arm=tag, n=len(items), correct=right, accuracy=right / len(items), tokens=ntok,
               seconds=round(sec, 1), tokens_per_second=round(ntok / sec, 2))
    print("EVAL", json.dumps(row), flush=True)
    return row, answers


# ---------------------------------------------------------------- long horizon
LONG_SYSTEM = "Work step by step. Finish with a line of the form 'Answer: <number>'."


def chain(n, rng):
    """A running computation of n steps. The reply must write the value after every step, so the first wrong
    step can be found, not only whether the last value is right."""
    v = rng.randint(10, 99)
    start, steps, vals = v, [], []
    for _ in range(n):
        ops = ["add", "mul"] + (["sub"] if v > 20 else []) + (["mod"] if v > 60 else [])
        op = "mod" if v > 999 else rng.choice(ops)
        if op == "add":
            k = rng.randint(11, 99); v += k; steps.append(f"add {k}")
        elif op == "sub":
            k = rng.randint(3, min(v - 1, 99)); v -= k; steps.append(f"subtract {k}")
        elif op == "mul":
            k = rng.randint(2, 9); v *= k; steps.append(f"multiply by {k}")
        else:
            k = rng.randint(7, 97); v %= k; v += 10; steps.append(f"take the remainder after dividing by {k}, then add 10")
        vals.append(v)
    q = (f"Start with {start}. Apply these {n} steps in order. After each step write one line 'k: value' with the step "
         "number and the value so far, and nothing else on that line.\n"
         + "\n".join(f"{i + 1}) {t}" for i, t in enumerate(steps)))
    return dict(kind=f"chain{n}", q=q, gold=float(v), vals=vals, max_new=100 + 30 * n)


def long_prompt(A, q):
    text = A.tok.apply_chat_template([{"role": "system", "content": LONG_SYSTEM}, {"role": "user", "content": q}],
                                     tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return A.tok(text, add_special_tokens=False).input_ids


def long_score(A, p, toks):
    Rec.add(A.tok, toks, A.eos)
    text = A.tok.decode([t for t in toks if t != A.eos])
    m = re.findall(r"Answer:\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    val = None
    if m:
        try:
            val = float(m[-1].replace(",", ""))
        except ValueError:
            val = None
    row = dict(correct=bool(val is not None and abs(val - p["gold"]) < 1e-6), answered=val is not None,
               ended=bool(toks and toks[-1] == A.eos), tokens=len(toks))
    if "vals" in p:
        got = {}
        for line in text.splitlines():
            mm = re.match(r"\s*(\d+)\s*[:.)]\s*(.*)$", line)
            if mm:
                nums = re.findall(r"-?\d+", mm.group(2).replace(",", ""))
                if nums and int(mm.group(1)) not in got:
                    got[int(mm.group(1))] = int(nums[-1])
        k = 0
        while k < len(p["vals"]) and got.get(k + 1) == p["vals"][k]:
            k += 1
        row.update(steps_right=k, steps=len(p["vals"]))
    return row, text


@torch.no_grad()
def long_plain(A, ids, max_new):
    out = A.m.model(input_ids=torch.tensor([ids], device=A.dev), use_cache=True)
    cache, got = out.past_key_values, []
    for _ in range(max_new):
        z = A.m.lm_head(out.last_hidden_state[:, -1]).float()[0]
        Rec.step(z)
        tok = int(z.argmax())
        got.append(tok)
        if tok == A.eos:
            break
        out = A.m.model(input_ids=torch.tensor([[tok]], device=A.dev), past_key_values=cache, use_cache=True)
        cache = out.past_key_values
    return got


def long_ticks(A, K, g, B, ids, a, max_new, carry, eps):
    """carry=True: the tick state and the kernel's state run on from token to token. carry=False: both start
    from nothing at every token, so each token gets the same ticks but no memory of earlier ones."""
    run = Run(A, K, ids, a.rho)
    got, tv, flips = [], 0., 0
    for _ in range(max_new):
        if not carry:
            run.st = K.fresh()
            run.state = torch.zeros_like(run.state)
            run.n = torch.zeros_like(run.n)
        lp1, lp0 = run.token_step(g, B, a.spans, False)
        q, _ = tilt(lp0, lp1, eps)
        Rec.step(q, lp0)
        tok = int(q.argmax())
        tv += float((lp1.exp() - lp0.exp()).abs().sum() / 2)
        flips += int(tok != int(lp0.argmax()))
        got.append(tok)
        if tok == A.eos:
            break
        run.push(tok)
    return got, tv / max(len(got), 1), flips


def horizon(A, K, G, B, a, out):
    """Long replies: plain anchor, ticks whose state carries across the reply (at each memory length in --lams),
    and ticks that start from nothing at every token. Carried against reset is the test of the carried state."""
    global LAM
    rng = random.Random(a.seed + 11)
    items = []
    for n in [int(x) for x in a.chains.split(",") if x]:
        items += [chain(n, rng) for _ in range(a.n_chain)]
    if a.gsm and a.n_gsm:
        rows = [json.loads(l) for l in Path(a.gsm).read_text().splitlines() if l.strip()][:a.n_gsm]
        for r in rows:
            try:
                items.append(dict(kind="gsm8k", q=r["problem"], gold=float(str(r["gold"]).replace(",", "")),
                                  max_new=a.max_new))
            except ValueError:
                pass
    for p in items:
        p["ids"] = long_prompt(A, p["q"])
    lams = [float(x) for x in a.lams.split(",")]
    eps_h = None if a.no_trust else a.eps
    arms = [("plain", None, None, None)]
    arms += [(f"ticks_carried_lam{lams[0]}", True, lams[0], eps_h)]
    arms += [(f"ticks_reset_every_token_lam{lams[0]}", False, lams[0], eps_h)]
    arms += [(f"ticks_carried_lam{l}", True, l, eps_h) for l in lams[1:]]
    if eps_h is not None and not a.lean:
        arms += [(f"ticks_carried_lam{lams[0]}_no_trust_region", True, lams[0], None)]
    g = G.np()
    lam0, summary = LAM, []
    with (out / "horizon.jsonl").open("w") as f:
        for tag, carry, lam, eps in arms:
            t0 = time.perf_counter()
            by = {}
            for i, p in enumerate(items):
                Rec.ctx = dict(arm=tag, kind=p["kind"], q=p.get("q"), gold=p.get("ans", p.get("gold")))
                Rec.ctx["item"] = i
                if carry is None:
                    toks, tv, flips = long_plain(A, p["ids"], p["max_new"]), 0., 0
                else:
                    LAM = lam
                    toks, tv, flips = long_ticks(A, K, g, B, p["ids"], a, p["max_new"], carry, eps)
                    LAM = lam0
                row, text = long_score(A, p, toks)
                row.update(arm=tag, item=i, kind=p["kind"], mean_tv_from_plain=round(tv, 5),
                           steps_where_ticks_changed_the_token=flips, text=text)
                f.write(json.dumps(row) + "\n")
                f.flush()
                b = by.setdefault(p["kind"], dict(n=0, correct=0, answered=0, ended=0, tokens=0, steps_right=0, steps=0,
                                                  changed=0))
                b["n"] += 1
                for k in ("correct", "answered", "ended", "tokens"):
                    b[k] += int(row[k])
                b["steps_right"] += row.get("steps_right", 0)
                b["steps"] += row.get("steps", 0)
                b["changed"] += flips
            sec = time.perf_counter() - t0
            ntok = sum(b["tokens"] for b in by.values())
            row = dict(arm=tag, n=len(items), correct=sum(b["correct"] for b in by.values()),
                       steps_right_before_first_error=sum(b["steps_right"] for b in by.values()),
                       steps=sum(b["steps"] for b in by.values()), tokens=ntok, seconds=round(sec, 1),
                       tokens_per_second=round(ntok / max(sec, 1e-9), 2), by_kind=by)
            print("HORIZON", json.dumps(row), flush=True)
            summary.append(row)
    return summary


# ---------------------------------------------------------------- generator training
def gen_backward(K, G, run):
    """Send each span's gradient through the kernel's backward pass into the generator. Returns diagnostics."""
    t0 = time.perf_counter()
    dsn = dxn = 0.
    used = 0
    for rec in run.recs:
        gr = rec["src"].grad
        if gr is None:
            continue
        ds = gr.detach().float().cpu().numpy()
        if not np.isfinite(ds).all() or not ds.any():
            continue
        DX = K.dx(rec, ds)
        if not np.isfinite(DX).all():
            continue
        (torch.from_numpy(DX) * gen_replay(G, rec)).sum().backward()
        dsn += float(np.square(ds).sum())
        dxn += float(np.square(DX).sum())
        used += 1
    T["back"] += time.perf_counter() - t0
    return dict(spans=used, ds_norm=math.sqrt(dsn), dx_norm=math.sqrt(dxn))


def item_loss(A, K, G, B, p, a):
    """Cross-entropy between the discriminator's belief over the candidate answers and the tick-driven anchor's."""
    g = G.np()
    run = Run(A, K, p["ids"], a.rho)
    lp1, _ = run.token_step(g, B, a.spans, True)
    base = run.snap()
    nxt = run.next
    ls = []
    for cand in p["cands"]:
        ids = A.answer_ids(cand)
        run.restore(base)
        run.next = nxt
        lp = lp1[ids[0]]
        for prev, tok in zip(ids, ids[1:]):
            run.push(prev)
            lpj, _ = run.token_step(g, B, a.spans, True)
            lp = lp + lpj[tok]
        run.push(ids[-1])
        lpj, _ = run.token_step(g, B, a.spans, True)
        # the number ends here: the next token is not a digit
        lp = lp + torch.log1p(-lpj[A.digits].exp().sum().clamp(max=1 - 1e-6))
        ls.append(lp)
    ls = torch.stack(ls)
    target = torch.tensor(p["target"], device=ls.device)
    loss = -(target * ls.log_softmax(0)).sum()
    return loss, run, float(ls.log_softmax(0).exp()[0])


def train_gen(A, K, G, B, items, a, minutes, opt, log, rnd):
    t_end = time.perf_counter() + minutes * 60
    rng = random.Random(a.seed + rnd)
    order, step, seen = [], 0, 0
    hist = []
    while time.perf_counter() < t_end:
        opt.zero_grad()
        tot = pc = dsn = dxn = 0.
        n = 0
        for _ in range(a.batch):
            if not order:
                order = list(range(len(items)))
                rng.shuffle(order)
            p = items[order.pop()]
            loss, run, pcorrect = item_loss(A, K, G, B, p, a)
            (loss / a.batch).backward()
            info = gen_backward(K, G, run)
            tot += float(loss)
            pc += pcorrect
            dsn += info["ds_norm"]
            dxn += info["dx_norm"]
            n += 1
            seen += 1
        gn = float(torch.nn.utils.clip_grad_norm_(G.parameters(), a.clip))
        bn = float(B.grad.norm()) if B.grad is not None else 0.
        opt.step()
        step += 1
        row = dict(round=rnd, step=step, items=seen, loss=tot / n, p_first_candidate=pc / n, grad_generator=gn,
                   grad_bridge=bn, ds_norm=dsn / n, dx_norm=dxn / n)
        hist.append(row)
        if step % a.log_every == 0 or step == 1:
            print("TRAIN", json.dumps(row), flush=True)
    log.append(dict(round=rnd, steps=step, items=seen, first_loss=hist[0]["loss"] if hist else None,
                    last_loss=sum(h["loss"] for h in hist[-5:]) / max(1, len(hist[-5:])),
                    first5_loss=sum(h["loss"] for h in hist[:5]) / max(1, len(hist[:5])),
                    mean_grad_generator=sum(h["grad_generator"] for h in hist) / max(1, len(hist))))
    return hist


def candidates(A, D, items, rng, a, extra=None):
    """Each item's candidate answers and the discriminator's belief over them (or the exact label)."""
    for i, p in enumerate(items):
        cands = [p["ans"]]
        for v in ([p["base"]] if p["base"] is not None else []) + list((extra or {}).get(i, [])):
            if v is not None and v >= 0 and v not in cands:
                cands.append(v)
        for v in wrongs(p["ans"], rng, 4):
            if len(cands) >= a.cands:
                break
            if v not in cands:
                cands.append(v)
        cands = cands[:a.cands]
        if a.labels == "exact" or D is None:
            target = [1.] + [0.] * (len(cands) - 1)
        else:
            sc = torch.tensor([disc_score(A, D, p, c) for c in cands])
            target = (sc / a.temp).softmax(0).tolist()
        p["cands"], p["target"] = cands, target


def disc_rows(A, items, rng, extra=None):
    rows = []
    for i, p in enumerate(items):
        seen = {p["ans"]}
        rows.append(dict(kind=p["kind"], ids=p["ids"], cand=p["ans"], label=1, src="gold"))
        if p["base"] is not None and p["base"] >= 0:
            if p["base"] != p["ans"]:
                seen.add(p["base"])
            rows.append(dict(kind=p["kind"], ids=p["ids"], cand=p["base"], label=int(p["base"] == p["ans"]), src="base"))
        for v in (extra or {}).get(i, []):
            if v is not None and v >= 0 and v not in seen:
                seen.add(v)
                rows.append(dict(kind=p["kind"], ids=p["ids"], cand=v, label=0, src="tick"))
        for v in wrongs(p["ans"], rng, 2):
            if v not in seen:
                seen.add(v)
                rows.append(dict(kind=p["kind"], ids=p["ids"], cand=v, label=0, src="edit"))
    for r in rows:
        r["f"] = feature(A, r)
    return rows


# ---------------------------------------------------------------- checks
def checks(A, K, G, a, items):
    rep = {}
    # 1. With no tick state, the injected read equals the plain anchor.
    p = items[0]
    run = Run(A, K, p["ids"], a.rho)
    run.open()
    with torch.no_grad():
        z, z0 = run.read()
    rep["zero_state_max_abs_logit_diff"] = float((z - z0[None]).abs().max())
    rep["zero_state_top1_equal"] = bool((z.argmax(-1) == z0.argmax()).all())
    # 2. With the bridge and rho at zero the tick-driven tokens are the plain anchor's tokens.
    same = 0
    for p in items[:6]:
        zero = torch.zeros_like(A.B)
        rho, a.rho = a.rho, 0.
        toks, _, _ = decode(A, K, G.np(), zero, p, a, a.spans, None)
        a.rho = rho
        same += int(toks == A.greedy(p["ids"], 8))
    rep["ticks_off_equals_plain_generation"] = f"{same}/6"
    # 3. The replayed generator output equals what the compiled kernel fed the regions.
    st = K.fresh()
    x = np.tanh(np.random.RandomState(0).randn(10)).astype(np.float32)
    g = G.np()
    errs = []
    for _ in range(4):
        rec, st = K.step(x, st, g)
        errs.append(replay_error(G, rec))
    rep["generator_replay_max_abs_error"] = max(errs)
    # 4. Finite differences on the generator's output bias against the kernel backward + replay.
    rs = np.random.RandomState(1)
    ds = rs.randn(6, 4).astype(np.float32)
    st0 = st

    def value(Gx):
        rec, _ = K.step(x, copy.deepcopy(st0), Gx.np())
        return float((rec["tape"][8][137] * ds).sum()), rec
    _, rec = value(G)
    G.zero_grad()
    (torch.from_numpy(K.dx(rec, ds)) * gen_replay(G, rec)).sum().backward()
    ana = G.x.bias.grad.clone().numpy()
    num = np.zeros(10)
    for i in range(10):
        vals = []
        for sgn in (1, -1):
            G2 = copy.deepcopy(G)
            with torch.no_grad():
                G2.x.bias[i] += sgn * a.fd
            vals.append(value(G2)[0])
        num[i] = (vals[0] - vals[1]) / (2 * a.fd)
    G.zero_grad()
    cos = float((ana * num).sum() / (np.linalg.norm(ana) * np.linalg.norm(num) + 1e-12))
    rep["gradient_check"] = dict(cosine=cos, analytic_norm=float(np.linalg.norm(ana)),
                                 numeric_norm=float(np.linalg.norm(num)), analytic=ana.round(5).tolist(),
                                 numeric=num.round(5).tolist())
    print("CHECK", json.dumps(rep), flush=True)
    return rep


@torch.no_grad()
def grip(A, K, gens, B, items, a):
    """How far each generator moves the anchor's first answer token away from the plain anchor and from each other."""
    lp = {k: [] for k in gens}
    base = []
    for p in items:
        for k, G in gens.items():
            run = Run(A, K, p["ids"], a.rho)
            l1, l0 = run.token_step(G.np(), B, a.spans, False)
            lp[k].append(l1.exp())
        base.append(l0.exp())
    tv = lambda u, v: float(sum((x - y).abs().sum() / 2 for x, y in zip(u, v)) / len(u))
    keys = list(gens)
    rep = {f"tv_{k}_vs_plain": tv(lp[k], base) for k in keys}
    for i, k in enumerate(keys):
        for j in keys[i + 1:]:
            rep[f"tv_{k}_vs_{j}"] = tv(lp[k], lp[j])
    print("GRIP", json.dumps(rep), flush=True)
    return rep


@torch.no_grad()
def speed(A, K, G, B, a):
    ids = A.tok(A.tok.apply_chat_template(
        [{"role": "user", "content": "Explain in a few sentences why the sky is blue."}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False), add_special_tokens=False).input_ids
    A.greedy(ids, 4)
    t0 = time.perf_counter()
    n0 = len(A.greedy(ids, a.speed_tokens))
    plain = n0 / (time.perf_counter() - t0)
    g = G.np()
    run = Run(A, K, ids, a.rho)
    run.token_step(g, B, 1, False)
    for k in T:
        T[k] = 0.
    run = Run(A, K, ids, a.rho)
    t0 = time.perf_counter()
    n1 = 0
    for _ in range(a.speed_tokens):
        lp1, lp0 = run.token_step(g, B, a.spans, False)
        q, _ = tilt(lp0, lp1, a.eps)
        tok = int(q.argmax())
        n1 += 1
        if tok == A.eos:
            break
        run.push(tok)
    sec = time.perf_counter() - t0
    rep = dict(plain_tokens_per_second=round(plain, 2), tick_tokens_per_second=round(n1 / sec, 2), tick_tokens=n1,
               ticks_per_token=105 * a.spans, seconds_by_part={k: round(v, 3) for k, v in T.items()},
               note="one request at a time, six regional copies, no batching across requests")
    print("SPEED", json.dumps(rep), flush=True)
    return rep


def main(a):
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    Rec.open(out, script="tick_generator_train", mode=a.mode, settings={k: v for k, v in vars(a).items()
                                                                        if isinstance(v, (int, float, str, bool))})
    K = Kernel(a.kernel, a.checkpoint)
    A = Anchor(a)
    G_old = Gen(K.weights)
    G = Gen(K.weights)
    torch.manual_seed(a.seed + 7)
    G_rand = Gen()
    G_zero = Gen(K.weights)
    with torch.no_grad():
        G_zero.x.weight.zero_()
        G_zero.x.bias.zero_()
    B0 = A.B.detach().clone()
    report = dict(anchor=A.base, anchor_layers=len(A.m.model.layers), tick_layer=A.L, device=str(A.dev),
                  dtype=str(A.dtype), checkpoint_sha256=K.sha, ticks_per_token=105 * a.spans, rho=a.rho, eps=a.eps,
                  args=vars(a), generator_weights=sum(p.numel() for p in G.parameters()))
    print("START", json.dumps(report), flush=True)
    if a.mode == "horizon":
        Gh = G_old
        if a.generator:
            Gh = Gen(K.weights)
            sd = torch.load(a.generator, map_location="cpu")
            Gh.load_state_dict({k.removeprefix("generator."): v for k, v in sd.items()})
        report["horizon"] = horizon(A, K, Gh, B0, a, out)
        (out / "report.json").write_text(json.dumps(report, indent=1))
        return
    rng = random.Random(a.seed)

    def prep(items):
        for p in items:
            Rec.ctx = dict(arm="plain_first_pass", kind=p["kind"], q=p["q"], gold=p["ans"])
            p["ids"] = A.prompt(p["q"], p["pre"])
            p["base"] = parse(A, A.greedy(p["ids"], 8))
        return items
    # Pick the kinds of problem on which the plain anchor is neither always right nor always wrong.
    probe = {}
    for kind in a.kinds.split(","):
        items = prep(problems(kind, a.probe, rng))
        probe[kind] = sum(p["base"] == p["ans"] for p in items) / len(items)
        print("SAMPLE", json.dumps([dict(q=p["q"], gold=p["ans"], reply=A.tok.decode(A.greedy(p["ids"], 8)), read_as=p["base"])
                                    for p in items[:3]]), flush=True)
    print("PROBE", json.dumps(probe), flush=True)
    kinds = [k for k, v in probe.items() if .1 <= v <= .9] or [min(probe, key=lambda k: abs(probe[k] - .5))]
    report["plain_accuracy_by_kind"], report["kinds_used"] = probe, kinds
    pool = []
    per = (a.n_train + a.n_dev + a.n_test) // len(kinds) + 1
    for kind in kinds:
        pool += problems(kind, per, rng)
    seen, uniq = set(), []
    for p in pool:
        if p["q"] not in seen:
            seen.add(p["q"])
            uniq.append(p)
    rng.shuffle(uniq)
    train, dev, test = (prep(uniq[:a.n_train]), prep(uniq[a.n_train:a.n_train + a.n_dev]),
                        prep(uniq[a.n_train + a.n_dev:a.n_train + a.n_dev + a.n_test]))
    report["sizes"] = dict(train=len(train), dev=len(dev), test=len(test))
    report["checks"] = checks(A, K, G_old, a, dev)
    if a.mode == "check":
        (out / "report.json").write_text(json.dumps(report, indent=1))
        return
    if a.mode == "control":
        # Does the gain from "discriminator picks" need ticks? Same judge, same number of extra proposals,
        # proposals made with ticks and without.
        a.rerank_rhos = [float(v) for v in a.rerank_rhos.split(",")]
        D, drep = train_disc(A, disc_rows(A, train, rng, None), disc_rows(A, dev, rng, None), a.seed + 1)
        report["discriminator"] = [drep]
        evals = [plain_eval(A, test)[0]]
        evals.append(rerank_plain(A, D, test, a, "picks_among_plain_and_sampled_plain_answers", "sampled"))
        evals.append(rerank_plain(A, D, test, a, "picks_among_plain_and_next_best_plain_answers", "next_best"))
        evals.append(rerank(A, K, G_old, B0, D, test, a, "picks_among_plain_and_tick_answers"))
        report["evals"] = evals
        (out / "report.json").write_text(json.dumps(report, indent=1))
        print("DONE", json.dumps(dict(evals=[(e["arm"], e["correct"], e["n"], e.get("right_answer_among_candidates"))
                                             for e in evals])), flush=True)
        return
    report["speed"] = speed(A, K, G_old, B0, a)
    report["grip"] = grip(A, K, dict(old=G_old, zero_output=G_zero, random=G_rand), B0, dev[:a.grip], a)
    evals = []
    evals.append(plain_eval(A, test)[0])
    report["plain_dev"] = dict(n=len(dev), correct=sum(p["base"] == p["ans"] for p in dev))
    report["plain_train"] = dict(n=len(train), correct=sum(p["base"] == p["ans"] for p in train))
    print("PLAIN", json.dumps(dict(dev=report["plain_dev"], train=report["plain_train"])), flush=True)
    evals.append(evaluate(A, K, G_old, B0, test, a, a.eps, tag="ticks_old_generator")[0])
    if not a.lean:
        evals.append(evaluate(A, K, G_rand, B0, test, a, a.eps, tag="ticks_random_generator")[0])
        evals.append(evaluate(A, K, G_old, B0, test, a, None, tag="ticks_old_generator_no_trust_region")[0])
    report["evals"] = evals
    (out / "report.json").write_text(json.dumps(report, indent=1))

    params = list(G.parameters())
    groups = [dict(params=params, lr=a.lr)]
    reach = report["grip"]["tv_old_vs_zero_output"]
    a.train_bridge = a.train_bridge == "yes" or (a.train_bridge == "auto" and reach < a.reach)
    report["generator_reach_tv"], report["bridge_trained"] = reach, a.train_bridge
    print("REACH", json.dumps(dict(tv_old_vs_zero_output=reach, threshold=a.reach, bridge_trained=a.train_bridge)), flush=True)
    if a.train_bridge:
        groups.append(dict(params=[A.B], lr=a.lr_bridge))
    opt = torch.optim.Adam(groups)
    extra_train, extra_dev = {}, {}
    report["discriminator"], report["generator_rounds"], report["dev_by_round"] = [], [], []
    best, D = None, None
    for rnd in range(1, a.rounds + 1):
        D, drep = train_disc(A, disc_rows(A, train, rng, extra_train), disc_rows(A, dev, rng, extra_dev), a.seed + rnd)
        drep["round"] = rnd
        print("DISC", json.dumps(drep), flush=True)
        report["discriminator"].append(drep)
        candidates(A, D, train, rng, a, extra_train)
        train_gen(A, K, G, A.B, train, a, a.minutes, opt, report["generator_rounds"], rnd)
        Bc = A.B.detach().clone()
        row, _ = evaluate(A, K, G, Bc, dev, a, a.eps, tag=f"dev_round{rnd}_trained")
        report["dev_by_round"].append(row)
        if best is None or row["accuracy"] >= best[0]:
            best = (row["accuracy"], copy.deepcopy(G.state_dict()), Bc.clone(), rnd)
        torch.save(dict(generator={"generator." + k: v for k, v in G.state_dict().items()}, bridge=Bc.cpu(),
                        bridge_trained=a.train_bridge), out / f"generator_round{rnd}.pt")
        # The tick-driven model's own wrong answers become the next round's negatives.
        if rnd < a.rounds:
            for store, items in ((extra_train, train), (extra_dev, dev)):
                _, ans = evaluate(A, K, G, Bc, items[:a.mine], a, None, tag=f"mine_round{rnd}")
                for i, v in enumerate(ans):
                    if v is not None and v != items[i]["ans"]:
                        store.setdefault(i, []).append(v)
        (out / "report.json").write_text(json.dumps(report, indent=1))
    G.load_state_dict(best[1])
    Bt = best[2]
    report["chosen_round"] = best[3]
    final = [("ticks_trained_generator", a.eps, None), ("ticks_trained_generator_no_trust_region", None, None)]
    if not a.lean:
        final += [("ticks_trained_generator_discriminator_retry", a.eps, D),
                  ("ticks_old_generator_discriminator_retry", a.eps, D)]
    for tag, eps, Dx in final:
        Gx = G_old if "old" in tag else G
        Bx = B0 if "old" in tag else Bt
        evals.append(evaluate(A, K, Gx, Bx, test, a, eps, D=Dx, tag=tag)[0])
    a.rerank_rhos = [float(v) for v in a.rerank_rhos.split(",")]
    evals.append(rerank(A, K, G, Bt, D, test, a, "discriminator_picks_among_plain_and_trained_tick_answers"))
    evals.append(rerank(A, K, G_old, B0, D, test, a, "discriminator_picks_among_plain_and_old_tick_answers"))
    (out / "report.json").write_text(json.dumps(report, indent=1))
    report["grip_after"] = grip(A, K, dict(old=G_old, trained=G), Bt, dev[:a.grip], a)
    # The swap: a new checkpoint in which only the generator differs. The original file is not written to.
    q = copy.deepcopy(K.q)
    changed = []
    for k, v in G.state_dict().items():
        key = "generator." + k
        assert key in q["model"] and q["model"][key].shape == v.shape
        if not torch.equal(q["model"][key].float(), v):
            changed.append(key)
        q["model"][key] = v.clone().to(q["model"][key].dtype)
    same = all(torch.equal(q["model"][k], K.weights[k]) for k in K.weights
               if torch.is_tensor(K.weights[k]) and not k.startswith("generator."))
    assert same
    torch.save(q, out / "checkpoint_trained_generator.pt")
    torch.save({"generator." + k: v for k, v in G.state_dict().items()}, out / "generator_trained.pt")
    if a.train_bridge:
        torch.save(dict(bridge=Bt.cpu()), out / "bridge_trained.pt")
    report["swap"] = dict(file=str(out / "checkpoint_trained_generator.pt"), changed_keys=changed,
                          every_other_weight_identical=same,
                          sha256=hashlib.sha256((out / "checkpoint_trained_generator.pt").read_bytes()).hexdigest(),
                          bridge_trained=bool(a.train_bridge))
    report["seconds_by_part"] = {k: round(v, 1) for k, v in T.items()}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print("DONE", json.dumps(dict(evals=evals, swap=report["swap"])), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="train", choices=["train", "check", "horizon", "control"])
    p.add_argument("--kernel", required=True, help="folder with oracle_kernel.py and the seed's train.py")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--loader", required=True, help="file that defines load_model(device, layers) and BASE")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--layers", type=int, default=0, help="truncate the anchor (mechanics check on CPU only)")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=20261214)
    p.add_argument("--kinds", default="mul2,mod,mod4,mulmod,div,addsub")
    p.add_argument("--probe", type=int, default=40)
    p.add_argument("--n-train", type=int, default=400)
    p.add_argument("--n-dev", type=int, default=100)
    p.add_argument("--n-test", type=int, default=200)
    p.add_argument("--spans", type=int, default=5, help="105-tick spans per token (5 = 525 ticks)")
    p.add_argument("--rho", type=float, default=.1)
    p.add_argument("--eps", type=float, default=.1)
    p.add_argument("--cands", type=int, default=3)
    p.add_argument("--labels", default="disc", choices=["disc", "exact"])
    p.add_argument("--temp", type=float, default=1.)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--minutes", type=float, default=25.)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr-bridge", type=float, default=1e-4)
    p.add_argument("--train-bridge", default="auto", choices=["auto", "yes", "no"],
                   help="auto: also train the region-to-model bridge when the generator barely moves the anchor")
    p.add_argument("--clip", type=float, default=1.)
    p.add_argument("--reach", type=float, default=.01)
    p.add_argument("--mine", type=int, default=150)
    p.add_argument("--grip", type=int, default=40)
    p.add_argument("--fd", type=float, default=1e-3)
    p.add_argument("--speed-tokens", type=int, default=48)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--lean", action="store_true", help="skip the random-generator and no-trust-region baselines")
    p.add_argument("--rerank-rhos", default="1,3,10", help="multiples of rho used to propose answers for reranking")
    p.add_argument("--no-trust", action="store_true", help="horizon mode: no trust region on any tick arm")
    p.add_argument("--control-temp", type=float, default=1., help="temperature of the sampled plain proposals")
    p.add_argument("--chains", default="8,16,24", help="lengths of the running computations (horizon mode)")
    p.add_argument("--n-chain", type=int, default=8, help="problems per length")
    p.add_argument("--gsm", default="", help="jsonl of word problems with 'problem' and 'gold'")
    p.add_argument("--n-gsm", type=int, default=16)
    p.add_argument("--max-new", type=int, default=320)
    p.add_argument("--lams", default="0.99,0.999", help="memory of the carried tick state; 0.99 is about 20 tokens")
    p.add_argument("--generator", default="", help="state dict of a trained generator to use in horizon mode")
    main(p.parse_args())
