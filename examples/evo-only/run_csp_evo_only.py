#!/usr/bin/env python3
"""
CSP Evo-Only entrypoint for MatLLMSearch.

This implements the paper's Evo-Only setting adapted to CSP:
- Evo-Only: do not provide reference seed structures to the LLM
- Iterative evolution is preserved: one zero-shot round initializes the pool,
  then subsequent rounds evolve the current population
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.modes.csp import MatLLMSearchCSP


VALID_COMPOUNDS = ["Ag6O2", "Bi2F8", "Co2Sb2", "Co4B2", "Cr4Si4", "KZnF3", "Na3AlCl6", "Sr2O4", "YMg3"]


def _extract_model_name(model_path: str) -> str:
    model_name = model_path.split("/")[-1]
    return re.sub(r"[^a-zA-Z0-9._-]", "_", model_name)


class EvoOnlyCSP(MatLLMSearchCSP):
    """Iterative CSP without reference structures."""

    def run(self, **kwargs) -> Dict[str, Any]:
        print(f"Starting CSP Evo-Only for {self.args.compound}")
        print(f"Model: {self.args.model}")
        print(
            f"Population size: {self.args.population_size}, "
            f"Max iterations: {self.args.max_iter}, "
            f"Parent size: {self.args.parent_size}, "
            f"Offspring per group: {self.args.reproduction_size}"
        )

        random.seed(self.args.seed)
        np.random.seed(self.args.seed)

        seed_structures = self._load_target_compound_structures()
        return self._run_csp_workflow(seed_structures)

    def _load_target_compound_structures(self):
        print(
            f"Evo-Only disables reference seeds for {self.args.compound}; "
            "iteration 1 will use CSP zero-shot generation."
        )
        return []


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evolution-only CSP entrypoint for MatLLMSearch",
    )
    parser.add_argument("--compound", type=str, required=True, choices=VALID_COMPOUNDS)
    parser.add_argument("--model", type=str, required=True, help="LLM model name from config/models.yaml")
    parser.add_argument("--log-dir", type=str, default=str(PROJECT_ROOT / "examples/evo-only/logs"))
    parser.add_argument("--save-label", type=str, default=None)
    parser.add_argument("--data-path", type=str, default=str(PROJECT_ROOT / "data/band_gap_processed_5000.csv"))
    parser.add_argument("--mlip", type=str, default="mattersim", choices=["chgnet", "mattersim", "orb-v3"])
    parser.add_argument("--mlip-load-path", type=str, default=None)
    parser.add_argument("--ppd-path", type=str, default=str(PROJECT_ROOT / "data/2023-02-07-ppd-mp.pkl.gz"))
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=8000)
    parser.add_argument("--population-size", type=int, default=10)
    parser.add_argument("--max-iter", type=int, default=10)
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
        args.save_label = f"csp_evo_only_{args.compound}_{model_name}"

    runner = EvoOnlyCSP(args=args)
    results = runner.run()

    print("\nRun summary")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
