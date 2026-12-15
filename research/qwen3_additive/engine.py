"""One frozen Qwen3-0.6B, six regional states, one persistent native clock per reply."""
import argparse
import copy
import json
import math
import re
import sys
import time
from collections import deque
from contextlib import nullcontext, contextmanager
from pathlib import Path
from types import SimpleNamespace

import torch
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM

import clock
import wse

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import qwen_recovery_smoke as recovery

MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
MODES = ("base", "wse", "fresh", "centered", "routed", "full", "silent")
SYSTEM = "Follow the user's instructions precisely. Return only the requested answer."
# Same endpoints for all recurrent controls. Vary phase inside each 105-tick period.
OFFSETS = (7, 15, 23, 31, 39, 47, 52, 60, 68, 76, 84, 92, 100, 104)


def normalized(d, scale):
    return d * (scale / d.square().mean((1, 2), keepdim=True).sqrt().clamp_min(1e-6))


def route(history, public, choices, indices, t, start):
    """Read the most recent transmitted innovation at or before the requested tick."""
    messages = torch.zeros(6, 1024)
    edges = []
    for i in range(6):
        if not public[i]:
            continue
        c = int(choices[i])
        targets = [((i + s) % 6, start + int(indices[i, k]) - 33)
                   for k, s in enumerate((-1, 1))]
        if 1 <= c <= 3:
            targets.append(((i + c + 1) % 6, start + t - 1))
        for j, requested in targets:
            if not public[j]:
                continue
            for when, visible, sent in reversed(history):
                if when <= requested:
                    if visible[j]:
                        messages[i] += sent[j] / len(targets)
                        edges.append([j, when, i, requested])
                    break
    return messages, edges


class Session:
    def __init__(self, model, mode):
        core = model.get_base_model().model
        self.r = SimpleNamespace(model=model, layer=core.layers[21], d=1024,
                                 bridge=clock.B, recv=torch.zeros(16, 1024))
        self.mode = mode
        self.state = copy.deepcopy(clock.runtime)
        self.history = deque(maxlen=16)

    def step(self, ids):
        r, mode = self.r, self.mode
        wse.shared_bind(r, ids, True)
        if mode != "wse":
            r.s[:, r._common:] = 0
        x = torch.tanh((r.h0[0, -1] @ clock.P) / r.scale)
        start = int(self.state["clock"])
        (states, active, isolated, choices, indices), self.state = clock.advance(x, self.state)
        if mode not in ("wse", "fresh"):
            # The reference is independent of the mutable regional history.
            ref = wse.cached_layers(r, r.h0, "reference_bank", [r.layer])
            reference = normalized(ref.float() - r.h0[:, -1:], r.scale)
        observations, events = [], []
        for t in OFFSETS:
            live = active[t]
            public = live & ~isolated[t]
            gate = clock.weights["gates"][(start+t) % 105].reshape(6).float()
            edges = []
            if mode in ("wse", "fresh"):
                wse.update_tail(r, states[t], live, isolated[t], gate, torch.zeros(6, 16))
            else:
                s = r.s[:, -1:]
                if mode == "centered":
                    visible = s[:, 0] * public[:, None]
                    incoming = (visible.roll(1, 0) + visible.roll(-1, 0)) * .5 * public[:, None]
                elif mode == "silent":
                    incoming = torch.zeros(6, r.d)
                else:
                    incoming, edges = route(self.history, public, choices[t], indices[t], t, start)
                bridge = (torch.tanh(states[t]/4) @ clock.B) * math.sqrt(r.d/4) * r.scale * .05
                h = r.h0 + r.s
                h[:, -1] += .25 * incoming + bridge
                raw = wse.cached_layers(r, h, "rec_bank", [r.layer]).float() - h[:, -1:]
                innovation = (normalized(raw, r.scale) - reference) * gate[:, None, None]
                self.history.append((start+t, public.clone(), innovation[:, 0].clone()))
                r.s[:, -1:] = torch.where(live[:, None, None], .99*s + innovation, s)
            events.append(dict(tick=start+t, public=public.tolist(), edges=edges,
                               rms=float(r.s[:, -1].square().mean().sqrt())))
            if t == 104 or (t == 52 and mode in ("full", "silent")):
                logits = wse.cached_read(r, r.h0 + .05*r.s)
                if not torch.isfinite(logits).all():
                    raise FloatingPointError("nonfinite readout")
                observations.append(logits.softmax(-1))
        probs = torch.stack(observations)
        pooled = probs.mean((0, 1))
        p, top = pooled.topk(2)
        chosen = int(top[0])
        return chosen, dict(clock=int(self.state["clock"]), events=events,
                            candidates=top.tolist(), margin=float(p[0]-p[1]),
                            region_votes=probs.argmax(-1).tolist(),
                            support=probs[:, :, chosen].tolist())


class Qwen:
    def __init__(self, answer_adapter=None):
        self.sha = recovery.verify_local_checkpoint()
        self.tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        base = AutoModelForCausalLM.from_pretrained(
            MODEL, revision=REVISION, dtype=torch.float32, attn_implementation="eager")
        self.net = PeftModel.from_pretrained(base, str(recovery.ADAPTER)).eval().requires_grad_(False)
        self.answer_adapter = answer_adapter
        if answer_adapter:
            self.net.load_adapter(str(answer_adapter), adapter_name="answer", is_trainable=False)
            self.net.set_adapter("default")
            self.net.eval().requires_grad_(False)
        end = self.net.generation_config.eos_token_id
        self.ends = set(end if isinstance(end, list) else [end]) | {self.tok.eos_token_id}

    @contextmanager
    def answer_weights(self):
        if not self.answer_adapter:
            with self.net.disable_adapter():
                yield
        else:
            self.net.set_adapter("answer")
            self.net.requires_grad_(False)
            try:
                yield
            finally:
                self.net.set_adapter("default")
                self.net.requires_grad_(False)

    def encode(self, system, user):
        return self.tok.apply_chat_template(
            [dict(role="system", content=system), dict(role="user", content=user)],
            tokenize=True, add_generation_prompt=True, enable_thinking=False, return_tensors="pt")

    @torch.inference_mode()
    def generate(self, user, mode="full", limit=256, protocol=False, system=None, prefix=""):
        if mode not in MODES or limit < 1:
            raise ValueError("Invalid mode or token budget")
        system = system or (recovery.SYSTEM if protocol else SYSTEM)
        ids = self.encode(system, user)
        if prefix:
            pending = self.tok(prefix, add_special_tokens=False, return_tensors="pt").input_ids
            ids = torch.cat((ids, pending), dim=1)
        t0 = time.perf_counter()
        trace = []
        with (nullcontext() if protocol else self.answer_weights()):
            if mode == "base":
                out = self.net.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                        max_new_tokens=limit, pad_token_id=self.tok.eos_token_id)
                tokens = out[0, ids.shape[1]:].tolist()
            else:
                session = Session(self.net, mode)
                tokens = []
                for _ in range(limit):
                    token, row = session.step(ids)
                    trace.append(row)
                    tokens.append(token)
                    if token in self.ends:
                        break
                    ids = torch.cat((ids, torch.tensor([[token]])), dim=1)
        return dict(system=system, prompt=user, prefix=prefix, mode=mode, adapter=protocol, ids=tokens,
                    answer_adapter=bool(self.answer_adapter and not protocol),
                    text=self.tok.decode(tokens, skip_special_tokens=True).strip(),
                    ended=tokens[-1] in self.ends, ticks=len(trace)*105, trace=trace,
                    seconds=time.perf_counter()-t0)

    def handoff(self, x, y):
        """The receiver has access only to the actual learned symbols."""
        if x not in range(8) or y not in range(8):
            raise ValueError("Protocol values must be integers 0..7")
        def ask(p):
            return self.generate(p, "base", 24, True)
        a = ask(f"ROLE: ENCODE X\nVALUE: X={x}\nSYMBOL:")
        b = ask(f"ROLE: ENCODE Y\nVALUE: Y={y}\nSYMBOL:")
        signal = a["text"] + "|" + b["text"]
        received = ask(f"ROLE: RECEIVE\nMESSAGE: {signal}\nOUTPUT X AND Y:")
        record = dict(sender=[a, b], signal=signal, receiver=received, values=None)
        m = re.fullmatch(r"X=([0-7]),Y=([0-7])", received["text"].replace(" ", ""))
        if m and all(r["ended"] for r in (a, b, received)):
            record["values"] = list(map(int, m.groups()))
        return record

    def calculate(self, record, mode="full"):
        if record["values"] is None:
            return None
        x, y = record["values"]
        if mode == "calc":
            return self.generate(f"ROLE: CALCULATE\nVALUES: X={x},Y={y}\nOPERATION: SUM\nANSWER:",
                                 "base", 24, True)
        return self.generate(f"Evaluate this expression exactly: {x} + {y} = ?\nOutput the number only.",
                             mode, 24, system=recovery.SYSTEM)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    arg = parser.add_mutually_exclusive_group(required=True)
    arg.add_argument("--prompt")
    arg.add_argument("--pair", type=int, nargs=2)
    parser.add_argument("--mode", choices=MODES, default="full")
    parser.add_argument("--limit", type=int, default=256)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--answer-adapter", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    model = Qwen(args.answer_adapter)
    if args.pair:
        handoff = model.handoff(*args.pair)
        result = model.calculate(handoff, args.mode)
        if result is None:
            raise SystemExit("Invalid receiver output: " + json.dumps(handoff))
        result["handoff"] = handoff
    else:
        result = model.generate(args.prompt, args.mode, args.limit)
    print(result["text"])
    if args.trace:
        args.trace.write_text(json.dumps(result, allow_nan=False, indent=2))
