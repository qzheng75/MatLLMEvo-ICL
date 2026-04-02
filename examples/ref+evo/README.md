# Ref+Evo CSP

This directory contains a CSP-only implementation of the paper's `Ref+Evo` setting.

Paper setting:
- `Ref`: provide reference seed structures in the prompt
- `Evo`: keep the iterative generate -> evaluate -> select loop

Important note:
- The paper defines `Ref+Evo` as the full MatLLMSearch setting in its CSG ablation.
- This entrypoint implements the CSP analogue by reusing the repository's CSP workflow, while forcing reference-guided initialization and saving the exact references used for prompting.

## Usage

```bash
python examples/ref+evo/run_csp_ref_plus_evo.py \
  --compound Ag6O2 \
  --model openai/gpt-5-mini \
  --population-size 10 \
  --max-iter 10 \
  --parent-size 2 \
  --reproduction-size 5
```

Outputs are written under:

```bash
examples/ref+evo/logs/<save_label>/
```

Files:
- `references.csv`: prompt reference structures used to initialize the run
- `generations.csv`: generated children that pass CSP composition filtering
- `metrics.csv`: per-iteration metrics from the iterative CSP run
- `trajectory.csv`: one-row-per-child summary with filter, evaluation, and selection signals
- `trajectory.jsonl`: full child-level trajectory record including raw parsed text and pre/post-relax structures
- `llm_calls.csv`: per-prompt summary including parent IDs and token usage
- `llm_calls.jsonl`: full prompt/response log for each LLM call
- `population_history.csv`: selected population after each iteration
- `children_pre_relax.xyz`: all parsed child structures before relaxation as a multi-frame XYZ
- `children_post_relax.xyz`: all available relaxed child structures as a multi-frame XYZ
