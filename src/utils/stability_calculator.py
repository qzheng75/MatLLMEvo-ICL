"""Stability calculator for SDE-harness integration."""

from __future__ import annotations

import warnings
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch
from ase.eos import calculate_eos
from pymatgen.core.structure import Structure
from pymatgen.io.ase import AseAtomsAdaptor

from .e_hull_calculator import EHullCalculator

try:
    from chgnet.graph import CrystalGraphConverter
    from chgnet.model import CHGNet, StructOptimizer
    from chgnet.model.dynamics import EquationOfState
except Exception:  # pragma: no cover - optional dependency guard
    CrystalGraphConverter = None
    CHGNet = None
    StructOptimizer = None
    EquationOfState = None

try:
    from mattersim.applications.relax import Relaxer as MatterSimRelaxer
    from mattersim.forcefield import MatterSimCalculator
except Exception:  # pragma: no cover - optional dependency guard
    MatterSimRelaxer = None
    MatterSimCalculator = None


@dataclass
class StabilityResult:
    """Result of stability calculation."""

    energy: float = np.inf
    energy_relaxed: float = np.inf
    delta_e: float = np.inf
    e_hull_distance: float = np.inf
    bulk_modulus: float = -np.inf
    bulk_modulus_relaxed: float = -np.inf
    structure_relaxed: Optional[Structure] = None


class StabilityCalculator:
    """Stability calculator using a configurable MLIP backend and EHullCalculator."""

    SUPPORTED_MLIPS = {"chgnet", "mattersim", "orb-v3"}

    def __init__(
        self,
        mlip: str = "mattersim",
        ppd_path: str = "",
        device: str = "cuda:0",
        mlip_load_path: Optional[str] = None,
    ):
        self.device = self._normalize_device(device)
        self.requested_mlip = mlip
        self.mlip = self._normalize_mlip_name(mlip)
        self.ppd_path = ppd_path
        self.mlip_load_path = mlip_load_path
        self.e_hull = EHullCalculator(ppd_path)
        self.adaptor = AseAtomsAdaptor()
        self.num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1

        self.chgnet = None
        self.relaxer = None
        self.EquationOfState = None
        self.mattersim_calculator = None
        self.mattersim_relaxer = None

        self._initialize_backend()

        backend_label = self.mlip
        if self.requested_mlip != self.mlip:
            backend_label = f"{self.mlip} (requested: {self.requested_mlip})"
        print(f"Initialized stability calculator with {backend_label} on {self.device}")

    @staticmethod
    def _normalize_device(device: Optional[str]) -> str:
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        device = str(device)
        if device.startswith("cuda") and not torch.cuda.is_available():
            warnings.warn("CUDA requested for MLIP backend, but CUDA is unavailable. Falling back to CPU.")
            return "cpu"
        return device

    @classmethod
    def _normalize_mlip_name(cls, mlip: Optional[str]) -> str:
        name = (mlip or "chgnet").strip().lower()
        aliases = {
            "orb-v3": "chgnet",
            "orb_v3": "chgnet",
            "orb": "chgnet",
        }
        normalized = aliases.get(name, name)
        if normalized not in {"chgnet", "mattersim"}:
            supported = ", ".join(sorted(cls.SUPPORTED_MLIPS))
            raise ValueError(f"Unsupported mlip '{mlip}'. Supported values: {supported}")
        if name != normalized:
            warnings.warn(
                f"MLIP '{mlip}' is not implemented in this repository; using '{normalized}' instead."
            )
        return normalized

    def _initialize_backend(self) -> None:
        if self.mlip == "chgnet":
            self._initialize_chgnet_backend()
        elif self.mlip == "mattersim":
            self._initialize_mattersim_backend()
        else:  # pragma: no cover - guarded by _normalize_mlip_name
            raise ValueError(f"Unsupported normalized MLIP backend: {self.mlip}")

    def _initialize_chgnet_backend(self) -> None:
        if CHGNet is None or StructOptimizer is None or CrystalGraphConverter is None:
            raise ImportError("CHGNet is not available in the current environment.")

        self.chgnet = CHGNet.load().to(self.device)
        converter = CrystalGraphConverter(
            atom_graph_cutoff=6,
            bond_graph_cutoff=3,
            algorithm="fast",
            on_isolated_atoms="warn",
        )
        self.chgnet.graph_converter = converter
        self.relaxer = StructOptimizer(model=self.chgnet, use_device=self.device)
        self.EquationOfState = EquationOfState

    def _initialize_mattersim_backend(self) -> None:
        if MatterSimCalculator is None or MatterSimRelaxer is None:
            raise ImportError("MatterSim is not available in the current environment.")

        if self.mlip_load_path:
            self.mattersim_calculator = MatterSimCalculator.from_checkpoint(
                load_path=self.mlip_load_path,
                device=self.device,
            )
        else:
            self.mattersim_calculator = MatterSimCalculator(device=self.device)

        self.mattersim_relaxer = MatterSimRelaxer(
            optimizer="FIRE",
            filter="FrechetCellFilter",
            constrain_symmetry=False,
        )

    def compute_stability(
        self,
        structures: List[Structure],
        wo_ehull: bool = False,
        wo_bulk: bool = True,
    ) -> List[Optional[StabilityResult]]:
        """Compute stability metrics for structures."""
        results = []
        for structure in structures:
            result = self._process_single_structure(structure, wo_ehull, wo_bulk)
            results.append(result)
        return results

    def _process_single_structure(
        self,
        structure: Structure,
        wo_ehull: bool,
        wo_bulk: bool,
    ) -> Optional[StabilityResult]:
        """Process single structure with timeout protection."""
        if structure.composition.num_atoms == 0:
            return None

        try:
            relaxation_result = self._safe_timeout_wrapper(self._relax_structure, 120, structure)
            if not relaxation_result:
                return None

            initial_energy = relaxation_result["initial_energy"] / structure.num_sites
            final_total_energy = float(relaxation_result["final_energy"])
            final_energy = final_total_energy / structure.num_sites
            final_structure = relaxation_result["final_structure"]
            delta_e = final_energy - initial_energy

            if not wo_ehull:
                try:
                    se_list = [{"structure": final_structure, "energy": final_total_energy}]
                    seh_list = self.e_hull.get_e_hull(se_list)
                    e_hull_distance = seh_list[0]["e_hull"]
                    print(f"E-hull distance: {e_hull_distance}")
                except Exception as ehull_error:
                    print(f"E-hull calculation error: {ehull_error}")
                    e_hull_distance = np.inf
            else:
                e_hull_distance = np.inf

            if not wo_bulk:
                try:
                    bulk_modulus, bulk_modulus_relaxed = self._compute_bulk_modulus(final_structure)
                except Exception as bulk_error:
                    print(f"Bulk modulus calculation error: {bulk_error}")
                    bulk_modulus = -np.inf
                    bulk_modulus_relaxed = -np.inf
            else:
                bulk_modulus = -np.inf
                bulk_modulus_relaxed = -np.inf

            return StabilityResult(
                energy=initial_energy,
                energy_relaxed=final_energy,
                delta_e=delta_e,
                e_hull_distance=e_hull_distance,
                bulk_modulus=bulk_modulus,
                bulk_modulus_relaxed=bulk_modulus_relaxed,
                structure_relaxed=final_structure,
            )
        except Exception as e:
            print(f"Error processing structure: {e}")
            return None

    def _compute_bulk_modulus(self, structure: Structure) -> Tuple[float, float]:
        if self.mlip == "chgnet":
            eos = self.EquationOfState(model=self.chgnet)
            eos.fit(atoms=structure, steps=500, fmax=0.1, verbose=False)
            bulk_eva3 = float(eos.get_bulk_modulus(unit="eV/A^3"))
        elif self.mlip == "mattersim":
            atoms = self.adaptor.get_atoms(structure)
            atoms.calc = self.mattersim_calculator
            eos = calculate_eos(atoms, npoints=7, eps=0.04, trajectory=None)
            _, _, bulk_eva3 = eos.fit(warn=False)
        else:  # pragma: no cover - guarded by backend initialization
            raise ValueError(f"Unsupported MLIP backend for bulk modulus: {self.mlip}")

        bulk_modulus_relaxed = bulk_eva3 * 160.2176621
        bulk_modulus = bulk_modulus_relaxed
        if np.isnan(bulk_modulus_relaxed) or np.isinf(bulk_modulus_relaxed) or bulk_modulus_relaxed <= 0:
            bulk_modulus = -np.inf
            bulk_modulus_relaxed = -np.inf
        return bulk_modulus, bulk_modulus_relaxed

    def _relax_structure(self, structure: Structure) -> Optional[dict]:
        if self.mlip == "mattersim":
            return self._relax_structure_mattersim(structure)
        return self._relax_structure_chgnet(structure)

    def _relax_structure_chgnet(self, structure: Structure) -> Optional[dict]:
        """Relax structure using CHGNet."""
        try:
            initial_prediction = self.chgnet.predict_structure(structure)
            initial_energy = initial_prediction["e"] * structure.num_sites

            relaxation = self.relaxer.relax(
                structure,
                fmax=0.1,
                steps=500,
                relax_cell=True,
                ase_filter="FrechetCellFilter",
                verbose=True,
            )
            final_structure = relaxation["final_structure"]

            final_prediction = self.chgnet.predict_structure(final_structure)
            final_energy = final_prediction["e"] * final_structure.num_sites

            return {
                "initial_energy": initial_energy,
                "final_energy": final_energy,
                "final_structure": final_structure,
            }
        except Exception as e:
            print(f"Relaxation error: {e}")
            return None

    def _relax_structure_mattersim(self, structure: Structure) -> Optional[dict]:
        """Relax structure using MatterSim."""
        try:
            atoms = self.adaptor.get_atoms(structure)
            atoms.calc = self.mattersim_calculator
            initial_energy = float(atoms.get_potential_energy())

            _, relaxed_atoms = self.mattersim_relaxer.relax(
                atoms,
                steps=500,
                fmax=0.1,
                params_filter={"scalar_pressure": 0.0},
            )
            final_energy = float(relaxed_atoms.get_potential_energy())
            final_structure = self.adaptor.get_structure(relaxed_atoms)

            return {
                "initial_energy": initial_energy,
                "final_energy": final_energy,
                "final_structure": final_structure,
            }
        except Exception as e:
            print(f"Relaxation error: {e}")
            return None

    def _safe_timeout_wrapper(self, func, timeout_seconds: int, *args, **kwargs):
        """Execute function with timeout protection."""
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(func, *args, **kwargs)
            try:
                return future.result(timeout=timeout_seconds)
            except FutureTimeoutError:
                print(f"Operation timed out after {timeout_seconds} seconds")
                return None
            except Exception as e:
                print(f"Operation failed: {e}")
                return None
