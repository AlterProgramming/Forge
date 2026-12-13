# Forge production model candidate — release gate v1

**Status: candidate, not a deployed service or a qualified production release.**

The 0.6B/36-region experiment is not the production model. Its any-tick oracle uses gold labels for scoring and has not delivered robust answer selection. The production baseline uses a stronger pretrained backbone with conventional serving and no speculative recurrent feedback. Research remains intact on its existing branches.

## Candidates
- Qwen2.5-0.5B Q4_K_M: small-model control, not a proposed production default.
- Qwen3-8B official Q4_K_M: larger dense candidate.
- Qwen3.5-9B Q4_K_M (bartowski conversion): larger candidate with third-party quantization; verify source license, provenance and numerical quality before release.
- GPU candidate: Qwen3-30B-A3B-Instruct-2507, approximately 30B total and 3B active per token. It requires a separately provisioned backend and its own measured release gate. It is not tested by this CPU workflow.

## Run the endpoint
Use Docker on an authorized host. Keep the endpoint on loopback, behind an authenticated application gateway. No tools, shell execution or filesystem access are provided to model outputs.
```bash
export MODEL_PATH=/absolute/path/to/model.gguf
# Obtain a secret from the deployment environment; do not commit it.
export FORGE_API_KEY="$(openssl rand -hex 32)"
export FORGE_IMAGE=ghcr.io/ggml-org/llama.cpp:server
bash production/serve.sh
python production/benchmark.py --model forge-primary
```
Replace the mutable image tag with the tested digest for deployment. CI records the exact model revision, file SHA-256, image digest, model output, server logs, and latency. For GPU use, select a compatible GPU image, set FORGE_GPU=1 and choose FORGE_GPU_LAYERS appropriate for the measured device. Do not assume the CPU image supports GPU.

Existing applications can use the OpenAI-compatible endpoint http://127.0.0.1:8080/v1, model forge-primary, and a server-side key. Bind application authentication, per-tenant budgets, request size and generation limits, rate limits, queue admission and timeouts at the gateway; never expose the loopback server or its key to browser clients. Streaming and tool calling require separate acceptance tests.

## Gate
40 fixed exact/JSON tasks include 25 previous research prompts and 15 broader tasks. Test actual final generated strings, not top-k or any-tick oracle. The endpoint is exercised at 1, 4 and 8 concurrent client workers, with 8 requests per concurrency condition. This is a smoke/load comparison, not a capacity certification. Proposed release criteria: zero service errors on this suite, at least 36/40 correct, at least 13/15 broader tasks, no regression versus the small baseline, and a separate blinded application-specific test (including failure/abuse cases). Do not select a winner just from parameter count. CI exit status currently checks transport errors; accuracy gates must be reviewed using the recorded results.

For a thousand hackathon users, establish concurrent request arrivals, prompt/output distributions and latency SLOs on the actual GPU host, run sustained load tests, cap queues and verify isolation; measure WSE-based memory optimizations separately against ordinary inference. No claim that any candidate currently supports 1000 concurrent requests. If a larger model cannot meet both quality and resource requirements, use a larger authorized GPU backend instead of silently falling back to an unqualified small model.
