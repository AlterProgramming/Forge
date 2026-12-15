"""Addition only. Compare answer contexts without computing a reference sum at inference."""
import argparse
import json
import re
from pathlib import Path

import torch
from engine import Qwen, recovery

ADAPTER = Path(__file__).resolve().parents[2]/"models/qwen3-0.6b-answer-lora-v1"
METHODS = ("continue","trained","verbal")


def solve(net, x, y, method):
    if method not in METHODS or not all(type(n) is int and n >= 0 for n in (x,y)):
        raise ValueError("Expected an addition method and two nonnegative integers")
    if method == "trained" and "answer" not in net.net.peft_config:
        raise ValueError("Load the answer adapter before using the trained method")
    old = net.answer_adapter
    try:
        net.answer_adapter = ADAPTER if method == "trained" else None
        if method == "trained":
            result = net.generate(f"Calculate {x} + {y}. Reply with the integer only.", "full", 12)
        else:
            question = f"How much is {x} plus {y}? Answer with a single numerical value."
            prefix = f"{x} + {y} = " if method == "continue" else ""
            result = net.generate(question, "full", 16, system=recovery.SYSTEM, prefix=prefix)
    finally:
        net.answer_adapter = old
    # Accept a complete bare integer or an equation matching both operands in order.
    match = re.fullmatch(rf"(?:{x}\s*\+\s*{y}\s*=\s*)?([0-9]+)\.?", result["text"])
    result["answer"] = match[1] if match and result["ended"] else None
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("x",type=int)
    parser.add_argument("y",type=int)
    parser.add_argument("--handoff",action="store_true")
    parser.add_argument("--method", choices=METHODS, default="continue")
    parser.add_argument("--trace",type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    net = Qwen(ADAPTER if args.method=="trained" else None)
    pair = [args.x,args.y]
    record = None
    if args.handoff:
        record = net.handoff(*pair)
        if record["values"] is None:
            raise SystemExit("Invalid receiver output")
        pair = record["values"]
    result = solve(net,*pair,args.method)
    if args.trace:
        args.trace.write_text(json.dumps(dict(handoff=record,output=result), allow_nan=False))
    if result["answer"] is None:
        raise SystemExit("No complete numerical response. Raw output " + repr(result["text"]))
    print(result["answer"])


if __name__ == "__main__":
    main()
