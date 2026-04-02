# Memory-Augmented CSP

This directory contains a minimal pipeline for turning CSP evolutionary trajectories into in-context memory and then using that memory to run a stronger one-shot generation baseline.

## Scripts

- `select_csp_memory.py`
  - Reads a CSP `trajectory.jsonl` artifact.
  - Selects `top-k` low-energy survivors and `worst-k` high-energy failures.
  - Writes `memory_examples.json` and `memory_examples.csv`.
- `render_csp_memory_prompt.py`
  - Builds prompt previews from `memory_examples.json`.
  - Supports both `zero-shot` and `ref-1shot` prompt layouts.
  - Writes `memory_block.txt`, `prompt_*.txt`, and optional `references.csv`.
- `run_csp_memory_augmented.py`
  - Builds or loads memory.
  - Renders prompts.
  - Calls the LLM and evaluates generated children.
  - Writes `llm_calls.csv/jsonl`, `generations.csv`, `trajectory.csv/jsonl`, `children_pre_relax.xyz`, `children_post_relax.xyz`, and `metrics.csv`.

## Example workflow

Select memory from a finished Evo-Only trajectory:

```bash
python examples/memory-icl/select_csp_memory.py   --compound Na3AlCl6   --trajectory-path examples/evo-only/logs/Na3AlCl6_evo_only   --output-dir examples/memory-icl/artifacts   --save-label na3alcl6_top3_worst3   --top-k 3   --worst-k 3
```

Render prompt previews for zero-shot memory augmentation:

```bash
python examples/memory-icl/render_csp_memory_prompt.py   --compound Na3AlCl6   --mode zero-shot   --memory-json examples/memory-icl/artifacts/na3alcl6_top3_worst3/memory_examples.json   --output-dir examples/memory-icl/prompts   --save-label na3alcl6_zero_preview
```

Run the full memory-augmented generator:

```bash
python examples/memory-icl/run_csp_memory_augmented.py   --compound Na3AlCl6   --mode zero-shot   --model openai/gpt-5-mini   --trajectory-path examples/evo-only/logs/Na3AlCl6_evo_only   --top-k 3   --worst-k 3   --population-size 10   --save-label na3alcl6_memory_zero
```

Reference-guided one-shot is the same entrypoint with `--mode ref-1shot`.

## Notes

- `best_available` memory stage prefers relaxed structures when they exist, and falls back to pre-relax structures.
- `--include-pre-relax-memory` adds pre/post-relax comparisons into the prompt memory block. This is more informative but also increases prompt length.
- The one-shot runner assigns a pseudo-rank to generated children by objective and marks the top `population_size` valid outputs as `SelectedPseudoPopulation`. This keeps the output schema close to the evolutionary logs.
