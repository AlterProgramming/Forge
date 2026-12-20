# Qwen prompt reinforcement and withdrawal

[Run 50568273899, attempt 1](https://github.com/AlterProgramming/Forge/actions/runs/50568273899) succeeded on research/qwen-input-reinforcement-20261219 at ef54adcf5a2ccb8ab7222b2357d310ad148c7e25. This comparison extends runs 50564429876 and 50564548144. It supersedes neither.

## Protocol

The two jobs used the same 32 problems, half requiring a single digit and half requiring three digits. The equation condition supplies an unsolved expression ending in an equals sign. The direct condition uses the question alone. The six regional outputs are correlated. The writer is region 1. Any-region coverage is an oracle diagnostic.

Frozen Qwen3-0.6B c1899de289a04d12100db370d81485cdf75e47ca ran on CPU in FP32. Communication LoRA SHA256 4ea165d25f8e4e11f8a306ddee3d27558043051699e969cd13ad251db6e8143f was verified and unloaded without merging as in the parents. All arms resumed the same tick 105 state within each format, with the existing 1B rhythm generator, clock and peer exchange. No training or answer feedback.

The original prompt signal is already present. On designated ticks the extra intervention replaces state s with (1-d)s + a c/0.05, where c is the last-position block 21 prompt representation. Weak uses d=a=0.1 and strong uses d=a=0.5. The wrong cue uses a matched RMS representation from a different same-width problem. Decay alone uses d=0.5 and a=0. Addition alone uses d=0 and a=0.5. The 35-tick schedule had 45 pulses starting at 140. The 105-tick schedule had 15 starting at 210. Both ended at 1680. Tick 1785 follows 105 more ticks with no extra interventions.

## Equation results

| Condition | Writer at 1680 /32 | Any at 1680 /32 | Writer at 1785 /32 | Any at 1785 /32 | Individual correct at 1785 /192 |
|---|---:|---:|---:|---:|---:|
| Unchanged | 1 | 2 | 1 | 2 | 3 |
| Weak every 35 | 1 | 15 | 0 | 14 | 28 |
| Strong every 35 | 15 | 15 | 15 | 15 | 90 |
| Strong every 105 | 12 | 16 | 5 | 17 | 69 |
| Wrong every 35 | 1 | 1 | 3 | 6 | 22 |
| Decay alone every 35 | 15 | 15 | 0 | 12 | 35 |
| Addition alone every 35 | 8 | 8 | 13 | 15 | 77 |

Strong every 35 and decay alone gave identical answers on all 192 readouts at 1680, then diverged after withdrawal. Strong every 35 reproduced greedy Qwen on all 192 readouts at every sampled point from 210 through 1785, including mistakes. It preserved the original 15 solutions. Strong every 105 covered two additional single-digit problems at 1785 across the six regions, but the writer only solved five total. No condition added a three-digit solution at any observation. Coverage at one or more checkpoints reached 20/32 in the unchanged equation arm. Occasional single-digit hits can arise by chance.

## Direct results

At 1680, strong every 35 produced 136/192 correctly formatted outputs with zero correct. Wrong cues also gave 136 valid formats, decay alone gave 133 and unchanged gave 20. At 1785 the strong writer solved 1/32. Format recovery provides little evidence of improved reasoning.

## Verification

Both jobs reproduced all 192 parent readouts at tick 105. Checks compared the starting tensors to the parent snapshots, verified pulse arithmetic at 140, 210 and 1680, and independently rescored answers at 105, 210, 420, 840, 1679, 1680 and 1785. Archive SHA256 values matched downloads.

- Direct artifact 17341843557, 2f6f2d1a7d353e08e4a24c1db2cb40370375aff908c1f717949792f9ddb8bcf0
- Equation artifact 17342302678, 80abd49250d5e4aaeb81ded5b42b59bf2c625284da25c5cc6777ec7997246a8b
