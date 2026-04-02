# Ref-1Shot CSP

This directory contains a CSP-only implementation of the paper's `Ref-1Shot` setting.

Paper setting:
- `Ref`: provide reference seed structures in the prompt
- `1Shot`: run only one generation round
- No iterative evolution: do not merge parents and children into a next generation

Important note:
- The paper defines `Ref-1Shot` explicitly in the CSG ablation.
- This entrypoint implements the CSP analogue of that setting by reusing the repository's CSP seed-selection, prompt construction, structure parsing, and oracle evaluation code.

## Usage

```bash
python examples/ref-1shot/run_csp_ref_1shot.py \
  --compound Ag6O2 \
  --model openai/gpt-5-mini \
  --population-size 10 \
  --parent-size 2 \
  --reproduction-size 5
```

Outputs are written under:

```bash
examples/ref-1shot/logs/<save_label>/
```

Files:
- `references.csv`: prompt reference structures actually used
- `generations.csv`: generated children after CSP composition filtering
- `metrics.csv`: summary metrics for the one-shot child set
- `token_usage_summary.json`: aggregated token counts
