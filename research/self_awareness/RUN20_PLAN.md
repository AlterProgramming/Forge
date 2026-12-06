# Run 20 — Causal recoverability and route diversity

## Falsifiable question
Does disrupting selected internal Qwen computations create genuinely complementary successes across two independently fixed prompt routes? Can information read after route A improve the decision to invoke route B on held-out problems relative to external confidence alone?

## Protocol
Qwen/Qwen3-0.6B pinned to c1899de289a04d12100db370d81485cdf75e47ca. Seeds 46,47,48. 72 distinct arithmetic tasks (24 calibration, 48 holdout). 2 prompts per task. Four conditions: clean, sham hook, layer-14 MLP suppressed, layer-12-to-19 MLP suppressed. 576 deterministic generations. Predefined exact equation parser assesses complete answers and records raw text. Results include paired route accuracy, oracle ceiling, rescue counts and parse rate.

External and activation monitors are separately fit only on calibration rows. Hidden data is reduced to four PCs (fit on calibration only); shuffle control randomizes features within intervention type. Holdout is never used for fitting or threshold tuning. Track performance and second-route fraction.

## Interpretation restrictions
The model weights are frozen. Probes are external, and direct probes are classical statistical baselines. No self-awareness or phenomenal consciousness claim can be inferred from this. If both routes fail or one dominates, report that failure; do not reinterpret an oracle as a feasible controller. A sham hook tests instrumentation, not matched intervention severity. This is not equal compute across all selector policies when a second generation is invoked; record such cost explicitly.

## Execution
Workflow .github/workflows/self-awareness-run20.yml runs on push to research/qwen-self-awareness-run20-20261206 and saves rows20.json and results20.json.

## Follow-up
If recoverable route diversity is established, test a *model-owned* learned signal to choose additional computation and compare it against equivalent direct predictors. Otherwise redesign task difficulty and intervention strength based on calibration only.
