"""
sun.py  (sun_ppd_mp)
====================
Compute the S.U.N. (Stable, Unique, Novel) score for a batch of generated
crystal structures using the Materials Project PatchedPhaseDiagram (PPD)
as the reference dataset.

Energy pipeline
---------------
  1. Relax generated structures with MatterSim.
  2. Apply MP2020 energy corrections via VasprunLike so that query entries
     are on the same corrected-DFT energy scale as the PPD reference.
  3. Compute E_above_hull via ``PatchedPhaseDiagram.get_e_above_hull()``.

The PPD (``2023-02-07-ppd-mp.pkl.gz``) was built from Materials Project
``ComputedStructureEntry`` objects with MP2020 corrections applied.
MatterSim raw energies approximate GGA-PBE total energies, so the same
MP2020 correction is applied to query entries for scale consistency.

Usage
-----
  python sun.py \\
      --generated  ./generated_cifs/ \\
      --ppd        ../data/2023-02-07-ppd-mp.pkl.gz \\
      --output     sun_ppd_results.csv

Dependencies
------------
  pip install mattersim pymatgen ase torch pandas tqdm
"""

from __future__ import annotations

import argparse
import gzip
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from pymatgen.analysis.phase_diagram import PatchedPhaseDiagram
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from pymatgen.entries.compatibility import MaterialsProject2020Compatibility
from pymatgen.entries.computed_entries import ComputedStructureEntry
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.cif import CifParser

from correction import VasprunLike

warnings.filterwarnings("ignore")


def load_ppd(ppd_path: str) -> PatchedPhaseDiagram:
    """Load a PatchedPhaseDiagram from a gzipped pickle file."""
    print(f"[ppd] Loading {ppd_path} …")
    with gzip.open(ppd_path, "rb") as f:
        ppd = pickle.load(f)
    if not isinstance(ppd, PatchedPhaseDiagram):
        raise TypeError(
            f"Expected PatchedPhaseDiagram, got {type(ppd).__name__}"
        )
    print(f"[ppd] Loaded PatchedPhaseDiagram with "
          f"{len(ppd.all_entries)} entries.")
    return ppd


def extract_reference_structures(ppd: PatchedPhaseDiagram) -> list[Structure]:
    """Extract reference structures from the PPD for novelty matching."""
    structures = []
    for entry in ppd.all_entries:
        if hasattr(entry, "structure") and entry.structure is not None:
            structures.append(entry.structure)
    print(f"[ppd] Extracted {len(structures)} reference structures "
          f"for novelty matching.")
    return structures


def mattersim_to_corrected_entry(
    structure: Structure,
    mattersim_total_energy: float,
    correction_scheme: MaterialsProject2020Compatibility,
) -> ComputedStructureEntry | None:
    """Convert a MatterSim total energy to a corrected ComputedStructureEntry.

    Applies VasprunLike + MP2020 correction so the entry is on the same
    energy scale as the PPD reference entries.
    """
    if np.isnan(mattersim_total_energy):
        return None
    try:
        vrl = VasprunLike(structure=structure, energy=mattersim_total_energy)
        return vrl.get_computed_entry(
            inc_structure=True,
            energy_correction_scheme=correction_scheme,
        )
    except Exception as exc:
        print(f"  WARNING: correction failed for "
              f"{structure.composition.reduced_formula}: {exc}")
        return None


def compute_energy_above_hull(
    entry: ComputedStructureEntry,
    ppd: PatchedPhaseDiagram,
) -> float:
    """Compute energy above hull (eV/atom) using the PatchedPhaseDiagram.

    Returns ``float('inf')`` if the composition is outside the PPD's
    chemical space or computation fails.
    """
    try:
        return float(ppd.get_e_above_hull(entry, allow_negative=True))
    except Exception as exc:
        print(f"  WARNING: E_hull failed for "
              f"{entry.structure.composition.reduced_formula}: {exc}")
        return float("inf")


def relax_structures(
    structures: list[Structure],
    device: str,
    fmax: float,
    steps: int,
) -> list[tuple[Structure, float, bool]]:
    """Relax structures with MatterSim.

    Returns list of (relaxed_structure, total_energy_eV, converged).
    """
    from mattersim.forcefield.potential import MatterSimCalculator
    from mattersim.applications.relax import Relaxer

    print(f"\n[mattersim] Relaxing {len(structures)} structures "
          f"on device='{device}' …")
    adaptor = AseAtomsAdaptor()
    calculator = MatterSimCalculator(device=device)
    relaxer = Relaxer()

    results: list[tuple[Structure, float, bool]] = []
    n_unconverged = 0

    for i, struct in enumerate(tqdm(structures, desc="  relaxing")):
        try:
            atoms = adaptor.get_atoms(struct)
            atoms.calc = calculator
            converged, relaxed_atoms = relaxer.relax(
                atoms, fmax=fmax, steps=steps,
            )
            if not converged:
                n_unconverged += 1
                print(f"  WARNING: structure {i} did not converge "
                      f"within {steps} steps.")
            total_energy = float(relaxed_atoms.get_potential_energy())
            relaxed_struct = adaptor.get_structure(relaxed_atoms)
            results.append((relaxed_struct, total_energy, converged))
        except Exception as exc:
            print(f"  WARNING: relaxation failed for structure {i}: {exc}")
            results.append((struct, float("nan"), False))

    if n_unconverged:
        print(f"[mattersim] {n_unconverged}/{len(structures)} "
              "did not converge.")
    return results


def compute_uniqueness(
    structures: list[Structure],
    matcher: StructureMatcher,
) -> list[bool]:
    """True for each structure with no duplicate in the batch."""
    n = len(structures)
    unique = [True] * n
    for i in tqdm(range(n), desc="[unique] pairwise matching"):
        if not unique[i]:
            continue
        for j in range(i + 1, n):
            if not unique[j]:
                continue
            try:
                if matcher.fit(structures[i], structures[j]):
                    unique[j] = False
            except Exception:
                pass
    return unique


def compute_novelty(
    generated: list[Structure],
    ref_structures: list[Structure],
    matcher: StructureMatcher,
) -> list[bool]:
    """True for each generated structure not found in the reference."""
    novel = []
    for gen in tqdm(generated, desc="[novel]  vs. reference"):
        is_novel = True
        for ref in ref_structures:
            try:
                if matcher.fit(gen, ref):
                    is_novel = False
                    break
            except Exception:
                pass
        novel.append(is_novel)
    return novel


def load_generated_structures(path: str) -> list[tuple[str, Structure]]:
    """Load CIF files from a directory or a single .cif file."""
    p = Path(path)
    results, skipped = [], 0

    if p.is_dir():
        cif_files = sorted(p.glob("*.cif"))
        if not cif_files:
            raise FileNotFoundError(f"No CIF files found in: {path}")
        
        for cif_file in tqdm(cif_files, desc="[generated] loading CIFs"):
            try:
                parser = CifParser(str(cif_file))
                structs = parser.parse_structures(primitive=True)
                if structs:
                    results.append((cif_file.stem, structs[0]))
                else:
                    skipped += 1
            except Exception as exc:
                print(f"  WARNING: could not parse {cif_file.name}: {exc}")
                skipped += 1
    elif p.is_file() and p.suffix.lower() == ".xyz":
        from ase.io import read as ase_read
        adaptor = AseAtomsAdaptor()
        atoms_list = ase_read(str(p), index=":")
        for i, atoms in enumerate(tqdm(atoms_list, desc="[generated] loading XYZ")):
            try:
                struct = adaptor.get_structure(atoms)
                sid = atoms.info.get("structure_id", str(i))
                results.append((str(sid), struct))
            except Exception as exc:
                print(f"  WARNING: could not convert structure {i}: {exc}")
                skipped += 1
    else:
        raise ValueError(
            f"--generated must be a directory or a .xyz file. Got: {path}"
        )

    print(f"[generated] {len(results)} structures loaded ({skipped} skipped).")
    return results


def main(args: argparse.Namespace) -> None:
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    correction_scheme = MaterialsProject2020Compatibility()

    print(f"\n{'='*60}")
    print("  S.U.N. Score  —  PPD-MP reference + MatterSim")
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

    # 4. Correction: MatterSim total → corrected total energy (MP2020)
    print("\n[correction] Applying VasprunLike + MP2020 correction …")
    corrected_entries: list[ComputedStructureEntry | None] = []
    for struct, e_raw in tqdm(
        zip(relaxed_structures, raw_energies),
        total=n_total,
        desc="  correcting",
    ):
        corrected_entries.append(
            mattersim_to_corrected_entry(struct, e_raw, correction_scheme)
        )

    # 5. Energy above hull via PPD
    print("\n[ehull] Computing energy above hull via PPD …")
    e_above_hull_vals: list[float] = []
    for entry in tqdm(corrected_entries, desc="  querying hull"):
        if entry is None:
            e_above_hull_vals.append(float("inf"))
        else:
            e_above_hull_vals.append(compute_energy_above_hull(entry, ppd))

    stable_flags = [e <= args.ehull_tol for e in e_above_hull_vals]

    # 6. Uniqueness (intra-batch, relaxed structures)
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

    # 7. Novelty (vs. PPD reference structures, pre-relaxation)
    print()
    novel_flags = compute_novelty(gen_structures, ref_structures, matcher)

    # 8. S.U.N.
    sun_flags = [
        s and u and n
        for s, u, n in zip(stable_flags, unique_flags, novel_flags)
    ]

    # 9. Report
    n_stable      = sum(stable_flags)
    n_unique      = sum(unique_flags)
    n_novel       = sum(novel_flags)
    n_sun         = sum(sun_flags)
    n_unconverged = sum(not c for c in converged_flags)
    n_no_ehull    = sum(np.isinf(e) for e in e_above_hull_vals)

    print(f"\n{'='*60}")
    print("  Results")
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

    # 10. Write CSV
    corrected_energies_per_atom = [
        entry.energy / max(len(entry.structure), 1)
        if entry is not None else np.nan
        for entry in corrected_entries
    ]
    results_df = pd.DataFrame({
        "label":                     labels,
        "formula": [
            s.composition.reduced_formula for s in relaxed_structures
        ],
        "mattersim_total_energy_eV": raw_energies,
        "mattersim_energy_per_atom": [
            e / max(len(s), 1) if not np.isnan(e) else np.nan
            for e, s in zip(raw_energies, relaxed_structures)
        ],
        "corrected_energy_per_atom": corrected_energies_per_atom,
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
        description="Compute S.U.N. score using PPD-MP reference.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--generated", required=True,
                   help="Directory of CIF files or a single .cif file or a .xyz file containing generated structures.")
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
    p.add_argument("--output", type=str, default="sun_ppd_results.csv",
                   help="Output CSV path.")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
