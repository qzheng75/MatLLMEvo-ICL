#!/usr/bin/env python3
"""
CSP Ref-1Shot entrypoint for MatLLMSearch.

This implements the paper's Ref-1Shot setting adapted to CSP:
- Ref: reference seed structures are provided in the prompt
- 1Shot: only one generation round is executed
- No iterative evolution: no parent/child merge, no next-generation selection
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from pymatgen.core.composition import Composition


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.modes.csp import MatLLMSearchCSP
from src.utils.data_loader import matches_composition, matches_unit_cell_pattern


VALID_COMPOUNDS = ["Ag6O2", "Bi2F8", "Co2Sb2", "Co4B2", "Cr4Si4", "KZnF3", "Na3AlCl6", "Sr2O4", "YMg3"]


def _extract_model_name(model_path: str) -> str:
    model_name = model_path.split("/")[-1]
    return re.sub(r"[^a-zA-Z0-9._-]", "_", model_name)


class Ref1ShotCSP(MatLLMSearchCSP):
    """One-shot, reference-guided CSP variant."""

    def run(self, **kwargs) -> Dict[str, Any]:
        print(f"Starting CSP Ref-1Shot for {self.args.compound}")
        print(f"Model: {self.args.model}")
        print(
            f"Reference groups: {self.args.population_size}, "
            f"parent size: {self.args.parent_size}, "
            f"offspring per group: {self.args.reproduction_size}"
        )

        random.seed(self.args.seed)
        np.random.seed(self.args.seed)

        seed_structures = self._load_target_compound_structures()
        if not seed_structures:
            raise RuntimeError(
                "Ref-1Shot requires reference seed structures, but none were found for the target compound."
            )

        reference_structures = seed_structures[: self.args.population_size * self.args.parent_size]
        if not reference_structures:
            raise RuntimeError(
                "Ref-1Shot could not assemble a non-empty reference set for prompting."
            )

        return self._run_ref_1shot(reference_structures)

    def _run_ref_1shot(self, reference_structures) -> Dict[str, Any]:
        output_path = Path(self.args.log_dir) / self.args.save_label
        output_path.mkdir(parents=True, exist_ok=True)

        print(f"Using {len(reference_structures)} reference structures for prompting")

        new_structures = self.structure_generator.generate(
            reference_structures,
            num_offspring=self.args.reproduction_size,
        )
        print(f"Generated {len(new_structures)} raw children")

        target_comp = Composition(self.args.compound)
        filtered_structures = []
        for structure in new_structures:
            if structure and (
                matches_composition(structure.composition, target_comp)
                or matches_unit_cell_pattern(structure.composition, target_comp)
            ):
                filtered_structures.append(structure)

        print(
            f"Accepted {len(filtered_structures)} children matching "
            f"{self.args.compound} composition or unit-cell pattern"
        )

        if filtered_structures:
            print("Evaluating generated children...")
            child_evaluations = self.oracle.evaluate(filtered_structures)
        else:
            child_evaluations = []

        token_usage = self._collect_token_usage()

        reference_data = []
        for idx, structure in enumerate(reference_structures):
            reference_data.append(
                {
                    "ReferenceIndex": idx,
                    "Structure": json.dumps(structure.as_dict()),
                    "Composition": str(structure.composition),
                }
            )

        generation_data = []
        num_structures = len(filtered_structures)
        tokens_per_structure = {
            "input": token_usage["total_input_tokens"] // num_structures if num_structures else 0,
            "output": token_usage["total_output_tokens"] // num_structures if num_structures else 0,
            "total": token_usage["total_tokens"] // num_structures if num_structures else 0,
        }

        for idx, (structure, evaluation) in enumerate(zip(filtered_structures, child_evaluations)):
            generation_data.append(
                {
                    "ChildIndex": idx,
                    "Structure": json.dumps(structure.as_dict()),
                    "Composition": str(structure.composition),
                    "EHullDistance": evaluation.e_hull_distance,
                    "EnergyRelaxed": evaluation.energy_relaxed,
                    "Objective": evaluation.objective,
                    "Valid": evaluation.valid,
                    "InputTokens": tokens_per_structure["input"],
                    "OutputTokens": tokens_per_structure["output"],
                    "TotalTokens": tokens_per_structure["total"],
                }
            )

        metrics = self.oracle.get_metrics(child_evaluations) if child_evaluations else {}
        metrics.update(
            {
                "mode": "csp_ref_1shot",
                "compound": self.args.compound,
                "references_used": len(reference_structures),
                "raw_children": len(new_structures),
                "accepted_children": len(filtered_structures),
                "parent_size": self.args.parent_size,
                "population_size": self.args.population_size,
                "reproduction_size": self.args.reproduction_size,
                **token_usage,
            }
        )

        pd.DataFrame(reference_data).to_csv(output_path / "references.csv", index=False)
        pd.DataFrame(generation_data).to_csv(output_path / "generations.csv", index=False)
        pd.DataFrame([metrics]).to_csv(output_path / "metrics.csv", index=False)

        with open(output_path / "token_usage_summary.json", "w") as f:
            json.dump(token_usage, f, indent=2)

        results = {
            "mode": "csp_ref_1shot",
            "target_compound": self.args.compound,
            "references_used": len(reference_structures),
            "raw_children": len(new_structures),
            "accepted_children": len(filtered_structures),
            "output_path": str(output_path),
            "final_metrics": metrics,
            "token_usage": token_usage,
        }

        print(f"Saved outputs to {output_path}")
        return results

    def _collect_token_usage(self) -> Dict[str, int]:
        total_input_tokens = 0
        total_output_tokens = 0
        total_tokens = 0

        for usage in getattr(self.structure_generator, "_last_token_usage", []):
            total_input_tokens += usage.get("input_tokens", 0)
            total_output_tokens += usage.get("output_tokens", 0)
            total_tokens += usage.get("total_tokens", 0)

        return {
            "total_input_tokens": total_input_tokens,
            "total_output_tokens": total_output_tokens,
            "total_tokens": total_tokens,
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reference-guided one-shot CSP entrypoint for MatLLMSearch",
    )
    parser.add_argument("--compound", type=str, required=True, choices=VALID_COMPOUNDS)
    parser.add_argument("--model", type=str, required=True, help="LLM model name from config/models.yaml")
    parser.add_argument("--log-dir", type=str, default=str(PROJECT_ROOT / "examples/ref-1shot/logs"))
    parser.add_argument("--save-label", type=str, default=None)
    parser.add_argument("--data-path", type=str, default=str(PROJECT_ROOT / "data/band_gap_processed_5000.csv"))
    parser.add_argument("--mlip", type=str, default="mattersim", choices=["chgnet", "mattersim", "orb-v3"])
    parser.add_argument("--mlip-load-path", type=str, default=None)
    parser.add_argument("--ppd-path", type=str, default=str(PROJECT_ROOT / "data/2023-02-07-ppd-mp.pkl.gz"))
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=8000)
    parser.add_argument("--population-size", type=int, default=10)
    parser.add_argument("--parent-size", type=int, default=2)
    parser.add_argument("--reproduction-size", type=int, default=5)
    parser.add_argument("--fmt", choices=["poscar", "cif"], default="poscar")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.save_label is None:
        model_name = _extract_model_name(args.model)
        args.save_label = f"csp_ref1shot_{args.compound}_{model_name}"

    runner = Ref1ShotCSP(args=args)
    results = runner.run()

    print("\nRun summary")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
