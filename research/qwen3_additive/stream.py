"""Restart a Qwen working-state continuation without replaying native ticks.

Only resume your own trusted files. Saved states include the prompt and output.
"""
import argparse
import json
from pathlib import Path

import torch

import clock
import wse
from engine import MODEL, SYSTEM, Qwen, Session


class Stream:
    def __init__(self, model, prompt, mode="full"):
        self.model = model
        self.session = Session(model.net, mode)
        self.ids = model.encode(SYSTEM, prompt)
        self.initial = self.ids.shape[1]
        self.done = False

    @torch.inference_mode()
    def advance(self, limit):
        if limit < 1 or self.done:
            raise ValueError("Need positive token budget and an unfinished turn")
        trace = []
        with self.model.net.disable_adapter():
            for _ in range(limit):
                token, event = self.session.step(self.ids)
                self.ids = torch.cat([self.ids, torch.tensor([[token]])], dim=1)
                trace.append(event)
                if token in self.model.ends:
                    self.done = True
                    break
        return trace

    def text(self):
        return self.model.tok.decode(self.ids[0, self.initial:], skip_special_tokens=True)

    def save(self, path):
        if self.done or self.ids.shape[1] <= self.initial:
            raise ValueError("Save after an emission and before EOS")
        # Positions before the prompt's last token never acquire a regional update.
        # Drop those zeros and cache banks. Retain every acquired regional delta.
        r = self.session.r
        assert torch.equal(r._prefix_ids, self.ids[:, :-1])
        record = dict(version=1, model=MODEL, revision=self.model.net.config._commit_hash,
                      checkpoint=clock.digest, mode=self.session.mode, ids=self.ids,
                      initial=self.initial, native=self.session.state,
                      history=list(self.session.history),
                      deltas=r.s[:, self.initial-1:].clone())
        torch.save(record, path)

    @classmethod
    @torch.inference_mode()
    def restore(cls, model, path):
        z = torch.load(path, weights_only=True, map_location="cpu")
        if (z["version"], z["model"], z["revision"], z["checkpoint"]) != (
                1, MODEL, model.net.config._commit_hash, clock.digest):
            raise ValueError("Incompatible working state")
        obj = cls.__new__(cls)
        obj.model, obj.done = model, False
        obj.ids, obj.initial = z["ids"], z["initial"]
        obj.session = Session(model.net, z["mode"])
        obj.session.state = z["native"]
        obj.session.history.extend(z["history"])
        count = obj.ids.shape[1]-obj.initial
        if (count < 1 or z["deltas"].shape != (6, count, 1024) or
                int(z["native"]["clock"]) != 463365000+105*count):
            raise ValueError("Clock, state and prefix disagree")
        # Rebuild caches with the original prefill and single-token append shapes.
        # The most recent decision is pending ingestion, just as before the save.
        r = obj.session.r
        with model.net.disable_adapter():
            for index in range(count):
                wse.shared_bind(r, obj.ids[:, :obj.initial+index], True)
                r.s[:, -1] = z["deltas"][:, index]
                for name, h, layers in (
                    ("rec_bank", r.h0+r.s, [r.layer]),
                    ("reference_bank", r.h0, [r.layer]),
                    ("suffix_bank", r.h0+.05*r.s, r._core.layers[r._idx:]),
                ):
                    wse.cached_layers(r, h, name, layers)
        return obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prompt")
    group.add_argument("--resume", type=Path)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--tokens", type=int, default=64)
    args = parser.parse_args()
    torch.set_num_threads(2)
    model = Qwen()
    stream = Stream.restore(model, args.resume) if args.resume else Stream(model, args.prompt)
    stream.advance(args.tokens)
    print(stream.text())
    if args.save and not stream.done:
        stream.save(args.save)
    print(json.dumps(dict(clock=int(stream.session.state["clock"]), ended=stream.done,
                          saved=bool(args.save and not stream.done))))
