# Plain Zero-Shot CSP Baseline

This example runs a plain one-shot CSP zero-shot baseline for a target composition.
It uses the repository's existing CSP prompt and evaluation stack, but does not use:
- EM trajectory memory
- reference structures
- iterative evolution

The script writes prompt files, LLM call logs, parsed generations, relax-before/after structures,
and evaluation metrics in the same output schema as the memory-augmented runner so the results can
be compared directly.

## Run

```bash
conda activate matllmsearch
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

python examples/zero-shot/run_csp_zero_shot.py \
  --compound Na3AlCl6 \
  --model openai/gpt-5-mini \
  --population-size 10 \
  --save-label na3alcl6_plain_zero
```

Outputs are written to `examples/zero-shot/logs/<save-label>/`.
