"""
sun_nocorr.py  (sun_ppd_mp)
============================
Same S.U.N. pipeline as sun.py but uses the repo's EHullCalculator
(src/utils/e_hull_calculator.py) for the E_hull step — i.e. NO MP2020
energy corrections are applied to the query entries.

This is intentionally inconsistent with the corrected PPD reference
and is meant for quick toy experiments only.

Usage
-----
  python sun_nocorr.py \
      --generated  ./generated_cifs/ \
      --ppd        ../data/2023-02-07-ppd-mp.pkl.gz \
      --output     sun_nocorr_results.csv
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pymatgen.analysis.structure_matcher import StructureMatcher

warnings.filterwarnings("ignore")

# Reuse helpers from sun.py
from sun import (
    load_ppd,
    extract_reference_structures,
    relax_structures,
    compute_uniqueness,
    compute_novelty,
    load_generated_structures,
)

# Use the repo's EHullCalculator (no corrections)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
print(sys.path[0])
from src.utils.e_hull_calculator import EHullCalculator


def main(args: argparse.Namespace) -> None:
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*60}")
    print("  S.U.N. Score  —  NO correction (EHullCalculator)")
    print(f"  Device     : {device}")
    print(f"{'='*60}\n")

    # 1. Generated structures
    labeled_gen = load_generated_structures(args.generated)
    labels = [lbl for lbl, _ in labeled_gen]
    gen_structures = [s for _, s in labeled_gen]
    n_total = len(gen_structures)
    if n_total == 0:
        print("ERROR: no generated structures loaded. Exiting.")
        sys.exit(1)

    # 2. Load PPD reference
    ppd = load_ppd(args.ppd)
    ref_structures = extract_reference_structures(ppd)

    # 3. Relax with MatterSim
    relaxed_triples = relax_structures(
        gen_structures, device, args.fmax, args.steps,
    )
    relaxed_structures = [r for r, _, _ in relaxed_triples]
    raw_energies       = [e for _, e, _ in relaxed_triples]
    converged_flags    = [c for _, _, c in relaxed_triples]

    # 4. E_hull via repo's EHullCalculator (no MP2020 correction)
    print("\n[ehull] Computing energy above hull (no correction) …")
    ehull_calc = EHullCalculator(args.ppd)

    se_list = []
    for struct, energy in zip(relaxed_structures, raw_energies):
        se_list.append({"structure": struct, "energy": energy})

    seh_list = ehull_calc.get_e_hull(se_list)

    # seh_list is sorted by e_hull — rebuild in original order via identity
    ehull_map = {id(d["structure"]): d["e_hull"] for d in seh_list}
    e_above_hull_vals = [
        ehull_map.get(id(s), float("inf"))
        for s in relaxed_structures
    ]

    stable_flags = [e <= args.ehull_tol for e in e_above_hull_vals]

    # 5. Uniqueness
    print()
    matcher = StructureMatcher(
        ltol=args.ltol,
        stol=args.stol,
        angle_tol=args.angle_tol,
        primitive_cell=True,
        scale=True,
        attempt_supercell=False,
    )
    unique_flags = compute_uniqueness(relaxed_structures, matcher)

    # 6. Novelty
    print()
    novel_flags = compute_novelty(gen_structures, ref_structures, matcher)

    # 7. S.U.N.
    sun_flags = [
        s and u and n
        for s, u, n in zip(stable_flags, unique_flags, novel_flags)
    ]

    # 8. Report
    n_stable      = sum(stable_flags)
    n_unique      = sum(unique_flags)
    n_novel       = sum(novel_flags)
    n_sun         = sum(sun_flags)
    n_unconverged = sum(not c for c in converged_flags)
    n_no_ehull    = sum(np.isinf(e) for e in e_above_hull_vals)

    print(f"\n{'='*60}")
    print("  Results  (no MP2020 correction)")
    print(f"{'='*60}")
    print(f"  Total structures            : {n_total}")
    print(f"  Unconverged relaxations     : {n_unconverged:4d}  "
          f"({100*n_unconverged/n_total:.1f}%)")
    print(f"  No ehull (outside PPD)      : {n_no_ehull:4d}  "
          f"({100*n_no_ehull/n_total:.1f}%)")
    print(f"  Stable  (≤ {args.ehull_tol} eV/at)    : {n_stable:4d}  "
          f"({100*n_stable/n_total:.1f}%)")
    print(f"  Unique                      : {n_unique:4d}  "
          f"({100*n_unique/n_total:.1f}%)")
    print(f"  Novel                       : {n_novel:4d}  "
          f"({100*n_novel/n_total:.1f}%)")
    print(f"  S.U.N.                      : {n_sun:4d}  "
          f"({100*n_sun/n_total:.1f}%)")
    print(f"{'='*60}\n")

    # 9. Write CSV
    energies_per_atom = [
        e / max(len(s), 1) if not np.isnan(e) else np.nan
        for e, s in zip(raw_energies, relaxed_structures)
    ]
    results_df = pd.DataFrame({
        "label":                     labels,
        "formula": [
            s.composition.reduced_formula for s in relaxed_structures
        ],
        "mattersim_total_energy_eV": raw_energies,
        "mattersim_energy_per_atom": energies_per_atom,
        "e_above_hull_eV_atom": [
            "inf" if np.isinf(e) else round(e, 6)
            for e in e_above_hull_vals
        ],
        "relaxation_converged": converged_flags,
        "stable":  stable_flags,
        "unique":  unique_flags,
        "novel":   novel_flags,
        "sun":     sun_flags,
    })
    results_df.to_csv(args.output, index=False)
    print(f"[output] Results saved to: {args.output}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compute S.U.N. score (no MP2020 correction).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--generated", required=True,
                   help="Directory of CIF files or a .xyz file.")
    p.add_argument("--ppd", default="data/2023-02-07-ppd-mp.pkl.gz",
                   help="Path to PatchedPhaseDiagram gzipped pickle.")
    p.add_argument("--ehull_tol", type=float, default=0.1,
                   help="E_above_hull threshold for 'stable' (eV/atom).")
    p.add_argument("--ltol", type=float, default=0.2,
                   help="StructureMatcher length tolerance.")
    p.add_argument("--stol", type=float, default=0.3,
                   help="StructureMatcher site tolerance.")
    p.add_argument("--angle_tol", type=float, default=5.0,
                   help="StructureMatcher angle tolerance (degrees).")
    p.add_argument("--fmax", type=float, default=0.05,
                   help="Force convergence for MatterSim relaxation (eV/Å).")
    p.add_argument("--steps", type=int, default=500,
                   help="Max relaxation steps.")
    p.add_argument("--device", type=str, default=None,
                   help="Torch device. Auto-detected if not set.")
    p.add_argument("--output", type=str, default="sun_nocorr_results.csv",
                   help="Output CSV path.")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
