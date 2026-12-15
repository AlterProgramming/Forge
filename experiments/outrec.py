"""One writer for everything a model writes in an experiment: outputs.jsonl in the run's folder.

Every reply is saved whole, with its question, arm, token ids and, for each token, the top candidates of the
distribution it was chosen from (and of the plain anchor's, when the two differ). Standard library only; the
tensors are read through .topk, so this file needs no import of torch."""
import json
import time

TOP = 8


class Rec:
    f = None
    ctx = {}
    steps = []
    meta = {}

    @classmethod
    def open(cls, out, **meta):
        cls.f = open(out / "outputs.jsonl", "a")
        cls.meta = meta
        cls.f.write(json.dumps(dict(header=True, time=time.strftime("%Y-%m-%dT%H:%M:%S"), **meta)) + "\n")

    @classmethod
    def step(cls, z, plain=None):
        """z: the scores (or log-probabilities) the next token is chosen from; plain: the plain anchor's."""
        if cls.f is None:
            return

        def top(v):
            lp, ix = v.float().log_softmax(-1).topk(TOP)
            return [[int(i), round(float(l), 3)] for i, l in zip(ix.tolist(), lp.tolist())]
        cls.steps.append(dict(top=top(z), **({"plain_top": top(plain)} if plain is not None else {})))

    @classmethod
    def add(cls, tok, toks, eos=None, **kw):
        if cls.f is None:
            cls.steps = []
            return
        try:                                      # recording must never stop a run
            row = dict(cls.ctx, **kw, tokens=[int(t) for t in toks], text=tok.decode([t for t in toks if t != eos]),
                       steps=cls.steps[-len(toks):] if cls.steps else [])
            cls.f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            cls.f.flush()
        except Exception as e:
            print("REC-ERROR", repr(e), flush=True)
        cls.steps = []

    @classmethod
    def note(cls, **kw):
        """A row that is not a reply: for example which candidate a judge picked, with every candidate's score."""
        if cls.f is not None:
            try:                                  # recording must never stop a run
                cls.f.write(json.dumps(kw, ensure_ascii=False, default=str) + "\n")
                cls.f.flush()
            except Exception as e:
                print("REC-ERROR", repr(e), flush=True)
