# Qwen3-0.6B research integration

[Setup, commands, controls, results and raw traces](../../docs/qwen3-additive/README.md)

From the repository root, run `python research/qwen3_additive/addition.py 2 6 --handoff` for the learned protocol or `python research/qwen3_additive/addition.py 43 98` for direct addition. The trained short-answer adapter is available separately through `engine.py --answer-adapter models/qwen3-0.6b-answer-lora-v1`.
