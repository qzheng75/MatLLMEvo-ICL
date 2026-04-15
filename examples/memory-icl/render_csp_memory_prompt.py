#!/usr/bin/env python3
"""Render CSP memory-augmented prompt files without calling the model."""

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.trajectory_memory import (
    build_csp_memory_prompts,
    build_memory_bundle,
    load_memory_bundle,
    render_memory_block,
    write_memory_bundle,
)


VALID_COMPOUNDS = ["Ag6O2", "Bi2F8", "Co2Sb2", "Co4B2", "Cr4Si4", "KZnF3", "Na3AlCl6", "Sr2O4", "YMg3"]


def _slugify(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]", "_", value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render CSP memory-augmented prompt previews")
    parser.add_argument("--compound", required=True, choices=VALID_COMPOUNDS)
    parser.add_argument("--mode", required=True, choices=["zero-shot", "ref-1shot"])
    parser.add_argument("--trajectory-path", default=None, help="Trajectory directory/jsonl used to build memory on the fly")
    parser.add_argument("--memory-json", default=None, help="Existing memory_examples.json bundle")
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "examples/memory-icl/prompts"))
    parser.add_argument("--save-label", default=None)
    parser.add_argument("--data-path", default=str(PROJECT_ROOT / "data/band_gap_processed_5000.csv"))
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--worst-k", type=int, default=3)
    parser.add_argument("--structure-stage", choices=["post_relax", "pre_relax", "best_available"], default="best_available")
    parser.add_argument("--hard-negative-min-gap", type=float, default=0.03)
    parser.add_argument("--population-size", type=int, default=10)
    parser.add_argument("--parent-size", type=int, default=2)
    parser.add_argument("--reproduction-size", type=int, default=5)
    parser.add_argument("--fmt", choices=["poscar", "cif"], default="poscar")
    parser.add_argument("--include-pre-relax-memory", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def _load_or_build_bundle(args) -> dict:
    if args.memory_json:
        return load_memory_bundle(args.memory_json)
    if not args.trajectory_path:
        raise ValueError("Either --memory-json or --trajectory-path must be provided")
    return build_memory_bundle(
        trajectory_path=args.trajectory_path,
        compound=args.compound,
        top_k=args.top_k,
        worst_k=args.worst_k,
        structure_stage=args.structure_stage,
        hard_negative_min_gap=args.hard_negative_min_gap,
    )


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.save_label is None:
        args.save_label = f"{_slugify(args.compound)}_{_slugify(args.mode)}"

    output_path = Path(args.output_dir) / args.save_label
    output_path.mkdir(parents=True, exist_ok=True)

    bundle = _load_or_build_bundle(args)
    write_memory_bundle(bundle, str(output_path))

    memory_block = render_memory_block(
        bundle=bundle,
        fmt=args.fmt,
        include_pre_relax=args.include_pre_relax_memory,
    )
    (output_path / "memory_block.txt").write_text(memory_block)

    prompt_records, reference_rows = build_csp_memory_prompts(
        bundle=bundle,
        mode=args.mode,
        compound=args.compound,
        fmt=args.fmt,
        population_size=args.population_size,
        parent_size=args.parent_size,
        reproduction_size=args.reproduction_size,
        data_path=args.data_path,
        random_seed=args.seed,
        include_pre_relax=args.include_pre_relax_memory,
    )

    prompt_manifest = []
    for prompt_record in prompt_records:
        prompt_name = f"prompt_{prompt_record['prompt_index']:03d}.txt"
        (output_path / prompt_name).write_text(prompt_record["prompt_text"])
        prompt_manifest.append({
            "prompt_index": prompt_record["prompt_index"],
            "prompt_file": prompt_name,
            "reference_group_index": prompt_record["reference_group_index"],
            "reference_indices": prompt_record["reference_indices"],
            "reference_formulas": prompt_record["reference_formulas"],
        })

    with open(output_path / "prompt_manifest.json", "w") as f:
        json.dump(prompt_manifest, f, indent=2)

    if reference_rows:
        pd.DataFrame(reference_rows).to_csv(output_path / "references.csv", index=False)

    summary = {
        "compound": args.compound,
        "mode": args.mode,
        "output_path": str(output_path),
        "num_prompts": len(prompt_records),
        "references_used": len(reference_rows),
        "memory_examples": bundle["selected_top_k"] + bundle["selected_worst_k"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
