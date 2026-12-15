import json
import tempfile
from pathlib import Path
import torch
from stream import Stream, Qwen


def main():
    torch.set_num_threads(2)
    net = Qwen()
    run = Stream(net, "Write a paragraph explaining how rainfall forms.")
    run.advance(4)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"saved.pt"
        run.save(path)
        size = path.stat().st_size
        restored = Stream.restore(net,path)
    a, b = run.advance(12), restored.advance(12)
    result = dict(prompt_tokens=run.initial, state_bytes=size, continuation=len(a),
                  same_tokens=torch.equal(run.ids, restored.ids), same_trace=a==b,
                  same_state=torch.equal(run.session.r.s,restored.session.r.s),
                  clock=int(run.session.state["clock"]), text=run.text(), restored=restored.text())
    print("RESTART",json.dumps(result))
    Path("restart.json").write_text(json.dumps(result))
    assert result["same_tokens"] and result["same_trace"] and result["same_state"]


if __name__ == "__main__":
    main()
