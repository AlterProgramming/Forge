# Working State Engine (WSE)

**Research direction adopted 2026-12-10.** Authority: [Agent Command Center canonical memory](https://github.com/AlterProgramming/Agent-Command-Center/blob/main/memory/registry.json), decision `qwen.working-state-engine.v1`.

## Definition
Working State is information retained from earlier computation that can participate in later computation. The Working State Engine (WSE) is the system that acquires, represents, organizes, transforms, makes available, composes, persists, and reuses that information. The conventional KV cache is one baseline representation, not the boundary of the design. Use that term only for the conventional baseline or the internal key/value operation; retain historical file names, experiment IDs and measurements.

## Governing direction
Previous computation is a resource whose representation, organization and availability can themselves be improved. Extend the current WSE rather than repeatedly redesigning relative to ordinary Qwen alone. A new version may improve acquisition, organization, composition, transformation, persistence, reuse, scheduling, resource use, or correctness without reducing storage. Compare with the previous WSE version and suitable classical/dense controls. Preserve negative results; do not imply a novel capability from a name or a proxy measurement.

## Existing implementations and measured boundaries
- Frozen Qwen3-0.6B; [reconstruction and verification wave](https://github.com/AlterProgramming/Forge/actions/runs/48472792611); [temporary-memory audit](https://github.com/AlterProgramming/Forge/actions/runs/48474322253); [4-bit storage](https://github.com/AlterProgramming/Forge/actions/runs/48478612134); [partial reuse](https://github.com/AlterProgramming/Forge/actions/runs/48478615858).
- [Application ladder](https://github.com/AlterProgramming/Forge/actions/runs/48486347314): matched ordinary Qwen on 44 interactions, not necessarily correct answers.
- [Runtime context](https://github.com/AlterProgramming/Forge/actions/runs/48495797169): 100,034 independently processed token positions, 1.47 GB archive versus 22.95 GB FP32-equivalent KV (15.6x; 7.8x versus BF16). Full 100K greedy answer tests failed. Selective loading uses supplied document identifiers in that wave.
- [Final adaptive wave](https://github.com/AlterProgramming/Forge/actions/runs/48607205954), [report and raw data](https://github.com/AlterProgramming/Forge/actions/runs/48607205954/artifacts/16436547304): adaptive constrained answers 10/16 vs lexical 9/16, fixed Qwen 7/16, oracle 14/16; evidence-complete adaptive 9/16; not a reliable stop criterion. This is a small synthetic study, not production certification.
- Source starting points (preserve filenames): `research/qwen-kv-waves3-4`, `experiments/qwen_kv_waves34.py`; `research/qwen-application-ladder-16`, `experiments/qwen_kv_application_ladder.py`; `research/qwen-context-runtime-16`, `experiments/qwen_kv_context_runtime_16.py`; `research/qwen-final-adaptive-context`, `experiments/qwen_final_adaptive_context.py`.

## Next work and integration
Treat state ingestion, access, composition, shared immutable prefixes, transformations, branch/delta persistence, verification and execution scheduling as independent improvement surfaces. Require matched prior-WSE baselines and appropriate text/dense controls, task correctness and exactness as separate measures, end-to-end compute/storage/latency including setup and reconstruction, and independent held-out cases. For AgentBuilder or hackathon use, establish workload-specific capacity with concurrent sessions, isolation, backpressure, recovery and fallback; 1,000 users is a target, not a verified result. Separate verified replay from approximate direct archive use; do not assume arbitrary composition, autonomous routing, continuous 100K context or deployment is established.

Do not rename historical experimental code or artifacts, alter model weights, or launch new experiments solely to propagate this convention.
