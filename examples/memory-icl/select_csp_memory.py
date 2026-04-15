#!/usr/bin/env python3
"""Select top-k and worst-k CSP trajectory memories for prompt construction."""

import argparse
import json
import re
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.trajectory_memory import build_memory_bundle, write_memory_bundle


VALID_COMPOUNDS = ["Ag6O2", "Bi2F8", "Co2Sb2", "Co4B2", "Cr4Si4", "KZnF3", "Na3AlCl6", "Sr2O4", "YMg3"]


def _slugify(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]", "_", value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Select top-k and worst-k CSP trajectory memories")
    parser.add_argument("--compound", required=True, choices=VALID_COMPOUNDS)
    parser.add_argument("--trajectory-path", required=True, help="CSP trajectory directory or trajectory.jsonl path")
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "examples/memory-icl/artifacts"))
    parser.add_argument("--save-label", default=None)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--worst-k", type=int, default=3)
    parser.add_argument("--structure-stage", choices=["post_relax", "pre_relax", "best_available"], default="best_available")
    parser.add_argument("--hard-negative-min-gap", type=float, default=0.03)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.save_label is None:
        args.save_label = f"{_slugify(args.compound)}_top{args.top_k}_worst{args.worst_k}"

    output_path = Path(args.output_dir) / args.save_label
    bundle = build_memory_bundle(
        trajectory_path=args.trajectory_path,
        compound=args.compound,
        top_k=args.top_k,
        worst_k=args.worst_k,
        structure_stage=args.structure_stage,
        hard_negative_min_gap=args.hard_negative_min_gap,
    )
    write_memory_bundle(bundle, str(output_path))

    summary = {
        "compound": args.compound,
        "trajectory_path": args.trajectory_path,
        "output_path": str(output_path),
        "selected_top_k": bundle["selected_top_k"],
        "selected_worst_k": bundle["selected_worst_k"],
        "selection_summary": bundle["selection_summary"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
