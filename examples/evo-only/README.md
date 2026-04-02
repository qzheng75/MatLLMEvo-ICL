# Evo-Only CSP

This directory contains a CSP-only implementation of the paper's `Evo-Only` setting.

Paper setting:
- `Evo-Only`: do not provide reference structures in the prompt
- `Evo`: keep the iterative generate -> evaluate -> select loop

Important note:
- The paper defines `Evo-Only` in the CSG ablation.
- This entrypoint implements the CSP analogue by forcing iteration 1 to use the no-reference CSP prompt, then reusing the repository's standard CSP evolutionary loop for later rounds.

## Usage

```bash
python examples/evo-only/run_csp_evo_only.py \
  --compound Ag6O2 \
  --model openai/gpt-5-mini \
  --population-size 10 \
  --max-iter 10 \
  --parent-size 2 \
  --reproduction-size 5
```

Outputs are written under:

```bash
examples/evo-only/logs/<save_label>/
```

Files:
- `generations.csv`: generated children that pass CSP composition filtering
- `metrics.csv`: per-iteration metrics from the iterative CSP run
- `trajectory.csv`: one-row-per-child summary with filter, evaluation, and selection signals
- `trajectory.jsonl`: full child-level trajectory record including raw parsed text and pre/post-relax structures
- `llm_calls.csv`: per-prompt summary including parent IDs and token usage
- `llm_calls.jsonl`: full prompt/response log for each LLM call
- `population_history.csv`: selected population after each iteration
- `children_pre_relax.xyz`: all parsed child structures before relaxation as a multi-frame XYZ
- `children_post_relax.xyz`: all available relaxed child structures as a multi-frame XYZ
