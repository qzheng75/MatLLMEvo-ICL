"""Crystal Structure Prediction (CSP) mode implementation"""

import json
import os
import sys
import random
import numpy as np
from pathlib import Path
from typing import Dict, Any, List

from ..utils.materials_oracle import MaterialsOracle
from ..utils.data_loader import load_seed_structures, matches_composition, matches_unit_cell_pattern
from ..utils.structure_generator import StructureGenerator
from pymatgen.core.composition import Composition


class MatLLMSearchCSP:
    """MatLLMSearch Crystal Structure Prediction project using SDE-harness framework"""
    
    def __init__(self, args):
        """Initialize MatLLMSearch CSP"""
        self.args = args
        
        # Initialize structure generator for CSP
        self.structure_generator = StructureGenerator(
            model=self.args.model,
            temperature=self.args.temperature,
            max_tokens=self.args.max_tokens,
            fmt=self.args.fmt,
            task="csp",
            args=self.args
        )
        
        # Initialize materials oracle
        self.oracle = MaterialsOracle(
            opt_goal="e_hull_distance",
            mlip=getattr(self.args, "mlip", "mattersim"),
            ppd_path=getattr(self.args, "ppd_path", "data/2023-02-07-ppd-mp.pkl.gz"),
            device=getattr(self.args, "device", "cuda:0"),
            mlip_load_path=getattr(self.args, "mlip_load_path", None),
        )
    
    def run(self, **kwargs) -> Dict[str, Any]:
        """Run the CSP workflow"""
        print(f"Starting Crystal Structure Prediction for {self.args.compound}")
        print(f"Model: {self.args.model}")
        print(f"Population size: {self.args.population_size}, Max iterations: {self.args.max_iter}")
        
        seed_structures = self._load_target_compound_structures()
        
        random.seed(self.args.seed)
        np.random.seed(self.args.seed)
        
        results = self._run_csp_workflow(seed_structures)
        
        return results
    
    def _run_csp_workflow(self, seed_structures):
        """Run CSP workflow - similar to CSG but focused on target compound"""
        import pandas as pd
        
        output_path = Path(self.args.log_dir) / self.args.save_label
        output_path.mkdir(parents=True, exist_ok=True)
        
        target_comp = Composition(self.args.compound)
        parent_size = getattr(self.args, 'parent_size', 2)

        initial_structures = seed_structures[:self.args.population_size * parent_size] if seed_structures else []
        current_population = []
        initial_population_records = []
        next_structure_id = 1

        if initial_structures:
            print(f"Evaluating initial population of {len(initial_structures)} structures...")
            current_evaluations = self.oracle.evaluate(initial_structures)
            for seed_index, evaluation in enumerate(current_evaluations):
                structure_id = next_structure_id
                next_structure_id += 1
                current_population.append({
                    "structure_id": structure_id,
                    "evaluation": evaluation,
                })
                initial_population_records.append({
                    "seed_index": seed_index,
                    "structure_id": structure_id,
                    "composition": str(evaluation.structure.composition) if evaluation and evaluation.structure else "",
                    "reduced_formula": (
                        evaluation.structure.composition.reduced_formula
                        if evaluation and evaluation.structure else ""
                    ),
                    "valid": bool(evaluation.valid) if evaluation else False,
                    "energy": self._safe_number(evaluation.energy if evaluation else None),
                    "energy_relaxed": self._safe_number(evaluation.energy_relaxed if evaluation else None),
                    "delta_e": self._safe_number(evaluation.delta_e if evaluation else None),
                    "e_hull_distance": self._safe_number(evaluation.e_hull_distance if evaluation else None),
                    "objective": self._safe_number(evaluation.objective if evaluation else None),
                    "structure_json": self._serialize_structure_json(evaluation.structure if evaluation else None),
                    "structure_relaxed_json": self._serialize_structure_json(
                        evaluation.structure_relaxed if evaluation else None
                    ),
                })
        
        all_generations = []
        all_metrics = []
        trajectory_records = []
        llm_call_records = []
        population_history = []
        
        for iteration in range(self.args.max_iter):
            print(f"\n=== Iteration {iteration + 1}/{self.args.max_iter} ===")
            
            current_population_structures = [
                item["evaluation"].structure for item in current_population if item.get("evaluation")
            ]
            current_population_ids = [item["structure_id"] for item in current_population]

            if current_population_structures:
                print(f"Generating {self.args.reproduction_size} offspring from {len(current_population_structures)} parents")
                new_structures = self.structure_generator.generate(
                    current_population_structures, 
                    num_offspring=self.args.reproduction_size
                )
            else:
                print("Zero-shot generation - no parent structures available")
                new_structures = self.structure_generator.generate(
                    [],
                    num_offspring=self.args.population_size
                )

            generation_records = getattr(self.structure_generator, "_last_generation_records", [])
            child_structure_ids = []
            for _ in new_structures:
                child_structure_ids.append(next_structure_id)
                next_structure_id += 1

            parent_group_ids = self._group_ids(current_population_ids, parent_size)
            parent_group_formulas = self._group_parent_formulas(current_population, parent_size)
            child_metadata_by_global_index = {}
            for generation_record in generation_records:
                instruction_index = generation_record["instruction_index"]
                call_id = f"iter{iteration + 1:03d}_call{instruction_index:03d}"
                parent_ids = parent_group_ids[instruction_index] if instruction_index < len(parent_group_ids) else []
                parent_formulas = (
                    parent_group_formulas[instruction_index]
                    if instruction_index < len(parent_group_formulas) else []
                )
                produced_child_ids = []

                for parsed_child in generation_record.get("parsed_children", []):
                    global_child_index = parsed_child.get("global_child_index")
                    if global_child_index is None or global_child_index >= len(child_structure_ids):
                        continue
                    child_id = child_structure_ids[global_child_index]
                    produced_child_ids.append(child_id)
                    child_metadata_by_global_index[global_child_index] = {
                        "llm_call_id": call_id,
                        "instruction_index": instruction_index,
                        "parent_structure_ids": parent_ids,
                        "parent_formulas": parent_formulas,
                        "local_child_index": parsed_child.get("local_child_index"),
                        "match_index": parsed_child.get("match_index"),
                        "raw_structure_text": parsed_child.get("raw_structure_text", ""),
                        "normalized_structure_text": parsed_child.get("normalized_structure_text", ""),
                    }

                llm_call_records.append({
                    "iteration": iteration + 1,
                    "llm_call_id": call_id,
                    "instruction_index": instruction_index,
                    "is_zero_shot": not current_population_structures,
                    "parent_structure_ids": parent_ids,
                    "parent_formulas": parent_formulas,
                    "child_structure_ids": produced_child_ids,
                    "parsed_children_count": len(produced_child_ids),
                    "input_tokens": generation_record.get("token_usage", {}).get("input_tokens", 0),
                    "output_tokens": generation_record.get("token_usage", {}).get("output_tokens", 0),
                    "total_tokens": generation_record.get("token_usage", {}).get("total_tokens", 0),
                    "prompt_text": generation_record.get("instruction", ""),
                    "response_text": generation_record.get("response", ""),
                })

            iteration_input_tokens = 0
            iteration_output_tokens = 0
            iteration_total_tokens = 0
            for usage in getattr(self.structure_generator, "_last_token_usage", []):
                iteration_input_tokens += usage.get("input_tokens", 0)
                iteration_output_tokens += usage.get("output_tokens", 0)
                iteration_total_tokens += usage.get("total_tokens", 0)
            
            filtered_structures = []
            filtered_child_population = []
            generation_data = []
            pending_filtered_records = []

            for structure in new_structures:
                if structure and (matches_composition(structure.composition, target_comp) or 
                                matches_unit_cell_pattern(structure.composition, target_comp)):
                    filtered_structures.append(structure)
            
            print(f"Generated {len(new_structures)} structures, {len(filtered_structures)} match target compound")

            child_evaluations = []
            if filtered_structures:
                print("Evaluating new structures...")
                child_evaluations = self.oracle.evaluate(filtered_structures)
            
            evaluation_cursor = 0
            for child_index, structure in enumerate(new_structures):
                if structure is None:
                    continue

                structure_id = child_structure_ids[child_index]
                child_metadata = child_metadata_by_global_index.get(child_index, {})
                exact_match = matches_composition(structure.composition, target_comp)
                unit_cell_match = matches_unit_cell_pattern(structure.composition, target_comp)
                passes_target_filter = exact_match or unit_cell_match

                evaluation = None
                filter_status = "target_mismatch"
                if exact_match:
                    filter_status = "exact_composition_match"
                elif unit_cell_match:
                    filter_status = "unit_cell_pattern_match"

                if passes_target_filter and evaluation_cursor < len(child_evaluations):
                    evaluation = child_evaluations[evaluation_cursor]
                    evaluation_cursor += 1
                    filtered_child_population.append({
                        "structure_id": structure_id,
                        "evaluation": evaluation,
                    })

                record = {
                    "structure_id": structure_id,
                    "iteration": iteration + 1,
                    "llm_call_id": child_metadata.get("llm_call_id", ""),
                    "instruction_index": child_metadata.get("instruction_index"),
                    "child_local_index": child_metadata.get("local_child_index"),
                    "match_index": child_metadata.get("match_index"),
                    "parent_structure_ids": child_metadata.get("parent_structure_ids", []),
                    "parent_structure_ids_json": json.dumps(child_metadata.get("parent_structure_ids", [])),
                    "parent_formulas": child_metadata.get("parent_formulas", []),
                    "parent_formulas_json": json.dumps(child_metadata.get("parent_formulas", [])),
                    "composition": str(structure.composition),
                    "reduced_formula": structure.composition.reduced_formula,
                    "num_sites": int(structure.num_sites),
                    "volume_pre_relax": self._safe_number(structure.volume),
                    "matches_exact_composition": exact_match,
                    "matches_unit_cell_pattern": unit_cell_match,
                    "passes_target_filter": passes_target_filter,
                    "filter_status": filter_status,
                    "evaluated": evaluation is not None,
                    "valid": bool(evaluation.valid) if evaluation else False,
                    "energy": self._safe_number(evaluation.energy if evaluation else None),
                    "energy_relaxed": self._safe_number(evaluation.energy_relaxed if evaluation else None),
                    "delta_e": self._safe_number(evaluation.delta_e if evaluation else None),
                    "e_hull_distance": self._safe_number(evaluation.e_hull_distance if evaluation else None),
                    "bulk_modulus_relaxed": self._safe_number(
                        evaluation.bulk_modulus_relaxed if evaluation else None
                    ),
                    "objective": self._safe_number(evaluation.objective if evaluation else None),
                    "selected_for_next_population": False,
                    "population_rank": None,
                    "raw_structure_text": child_metadata.get("raw_structure_text", ""),
                    "normalized_structure_text": child_metadata.get("normalized_structure_text", ""),
                    "pre_relax_structure_json": self._serialize_structure_json(structure),
                    "pre_relax_structure_text": self._serialize_structure_text(structure),
                    "post_relax_structure_json": self._serialize_structure_json(
                        evaluation.structure_relaxed if evaluation else None
                    ),
                    "post_relax_structure_text": self._serialize_structure_text(
                        evaluation.structure_relaxed if evaluation else None
                    ),
                    "_pre_relax_structure_obj": structure,
                    "_post_relax_structure_obj": evaluation.structure_relaxed if evaluation else None,
                }
                trajectory_records.append(record)

                if passes_target_filter:
                    pending_filtered_records.append(record)
                    generation_data.append({
                        'Iteration': iteration + 1,
                        'StructureID': structure_id,
                        'LLMCallID': record["llm_call_id"],
                        'ParentStructureIDs': record["parent_structure_ids_json"],
                        'Structure': record["pre_relax_structure_json"],
                        'StructureText': record["pre_relax_structure_text"],
                        'StructureRelaxed': record["post_relax_structure_json"],
                        'StructureRelaxedText': record["post_relax_structure_text"],
                        'Composition': record["composition"],
                        'EHullDistance': record["e_hull_distance"],
                        'Energy': record["energy"],
                        'EnergyRelaxed': record["energy_relaxed"],
                        'DeltaE': record["delta_e"],
                        'Objective': record["objective"],
                        'Valid': record["valid"],
                        'SelectedForNextPopulation': False,
                        'PopulationRank': None,
                    })

            filtered_parent_population = []
            for population_item in current_population:
                evaluation = population_item["evaluation"]
                try:
                    if evaluation.structure and (
                        matches_composition(evaluation.structure.composition, target_comp) or 
                        matches_unit_cell_pattern(evaluation.structure.composition, target_comp)
                    ):
                        filtered_parent_population.append(population_item)
                except Exception:
                    continue
            
            all_population = filtered_parent_population + filtered_child_population
            all_evaluations = [item["evaluation"] for item in all_population]
            print(
                f"Merged {len(filtered_parent_population)} parent evaluations (filtered) "
                f"with {len(filtered_child_population)} child evaluations"
            )
            
            metrics = self.oracle.get_metrics(all_evaluations) if all_evaluations else {}
            metrics['iteration'] = iteration + 1
            metrics['raw_children'] = len(new_structures)
            metrics['accepted_children'] = len(filtered_structures)
            metrics['input_tokens'] = iteration_input_tokens
            metrics['output_tokens'] = iteration_output_tokens
            metrics['total_tokens'] = iteration_total_tokens
            all_metrics.append(metrics)
            
            print(f"Metrics: {metrics}")
            
            valid_population = [item for item in all_population if item["evaluation"].valid]
            if valid_population:
                ranked_evaluations = self.oracle.rank_structures(
                    [item["evaluation"] for item in valid_population],
                    ascending=True,
                )
                valid_population_by_eval_id = {
                    id(item["evaluation"]): item for item in valid_population
                }
                ranked_population = [
                    valid_population_by_eval_id[id(evaluation)]
                    for evaluation in ranked_evaluations
                ]
                current_population = ranked_population[:self.args.population_size]
                print(f"Updated population: {len(current_population)} structures")

                selected_structure_ids = {
                    item["structure_id"] for item in current_population
                }
                population_rank_by_structure_id = {
                    item["structure_id"]: rank + 1
                    for rank, item in enumerate(ranked_population)
                }

                for record in pending_filtered_records:
                    structure_id = record["structure_id"]
                    record["selected_for_next_population"] = structure_id in selected_structure_ids
                    record["population_rank"] = population_rank_by_structure_id.get(structure_id)

                for row in generation_data:
                    structure_id = row["StructureID"]
                    row["SelectedForNextPopulation"] = structure_id in selected_structure_ids
                    row["PopulationRank"] = population_rank_by_structure_id.get(structure_id)

                child_structure_id_set = set(child_structure_ids)
                for rank, population_item in enumerate(current_population, start=1):
                    evaluation = population_item["evaluation"]
                    population_history.append({
                        "iteration": iteration + 1,
                        "population_rank": rank,
                        "structure_id": population_item["structure_id"],
                        "origin": (
                            "child" if population_item["structure_id"] in child_structure_id_set else "parent"
                        ),
                        "composition": str(evaluation.structure.composition) if evaluation.structure else "",
                        "reduced_formula": (
                            evaluation.structure.composition.reduced_formula
                            if evaluation.structure else ""
                        ),
                        "objective": self._safe_number(evaluation.objective),
                        "e_hull_distance": self._safe_number(evaluation.e_hull_distance),
                        "energy_relaxed": self._safe_number(evaluation.energy_relaxed),
                        "valid": bool(evaluation.valid),
                    })
            else:
                print("No valid structures found, keeping previous population")

            all_generations.extend(generation_data)

            if not filtered_structures:
                print("No structures match target compound, ending optimization")
                break
        
        # Save results
        if all_generations:
            generations_df = pd.DataFrame(all_generations)
            generations_df.to_csv(output_path / "generations.csv", index=False)
        
        if all_metrics:
            metrics_df = pd.DataFrame(all_metrics)
            metrics_df.to_csv(output_path / "metrics.csv", index=False)

        self._save_csp_trajectory_artifacts(
            output_path=output_path,
            initial_population_records=initial_population_records,
            llm_call_records=llm_call_records,
            trajectory_records=trajectory_records,
            population_history=population_history,
        )
        
        results = {
            'total_structures': len(all_generations),
            'iterations': len(all_metrics),
            'final_metrics': all_metrics[-1] if all_metrics else {},
            'output_path': str(output_path),
            'target_compound': self.args.compound,
            'trajectory_records': len(trajectory_records),
            'llm_calls': len(llm_call_records),
        }
        
        return results

    def _group_ids(self, ids: List[int], group_size: int) -> List[List[int]]:
        """Group structure IDs using the same parent grouping policy as generation."""
        return [ids[i:i + group_size] for i in range(0, len(ids), group_size)]

    def _group_parent_formulas(self, population: List[Dict[str, Any]], group_size: int) -> List[List[str]]:
        """Group parent reduced formulas aligned with generation groups."""
        formulas = []
        for population_item in population:
            evaluation = population_item.get("evaluation")
            if evaluation and evaluation.structure:
                formulas.append(evaluation.structure.composition.reduced_formula)
            else:
                formulas.append("")
        return [formulas[i:i + group_size] for i in range(0, len(formulas), group_size)]

    def _serialize_structure_json(self, structure) -> str:
        """Serialize pymatgen Structure to JSON string."""
        if structure is None:
            return ""
        return json.dumps(structure.as_dict())

    def _serialize_structure_text(self, structure) -> str:
        """Serialize Structure to the generator's configured text format."""
        if structure is None:
            return ""
        try:
            return self.structure_generator.structure_to_string(structure)
        except Exception:
            return ""

    def _safe_number(self, value):
        """Convert numpy / NaN / inf values to JSON-safe Python scalars."""
        if value is None:
            return None
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
            return None
        return value

    def _to_jsonable(self, value):
        """Recursively convert Python / numpy containers to JSON-safe values."""
        if isinstance(value, dict):
            return {key: self._to_jsonable(val) for key, val in value.items()}
        if isinstance(value, list):
            return [self._to_jsonable(item) for item in value]
        if isinstance(value, tuple):
            return [self._to_jsonable(item) for item in value]
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
            return None
        return value

    def _strip_runtime_fields(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Remove in-memory helper fields before persistence."""
        return {
            key: self._to_jsonable(value)
            for key, value in record.items()
            if not key.startswith("_")
        }

    def _write_jsonl(self, path: Path, records: List[Dict[str, Any]]) -> None:
        """Write records as JSONL."""
        with open(path, "w") as f:
            for record in records:
                f.write(json.dumps(self._strip_runtime_fields(record)) + "\n")

    def _write_xyz_bundle(self, path: Path, records: List[Dict[str, Any]], structure_key: str, stage: str) -> None:
        """Write multi-frame extended XYZ preserving periodic metadata in the comment line."""
        from ase.io import write as ase_write
        from pymatgen.io.ase import AseAtomsAdaptor

        adaptor = AseAtomsAdaptor()
        atoms_list = []

        for record in records:
            structure = record.get(structure_key)
            if structure is None:
                continue

            atoms = adaptor.get_atoms(structure)
            atoms.info = {
                "structure_id": int(record["structure_id"]),
                "iteration": int(record["iteration"]),
                "llm_call_id": str(record.get("llm_call_id", "")),
                "stage": stage,
                "composition": str(record.get("composition", "")),
                "selected_for_next_population": int(bool(record.get("selected_for_next_population", False))),
                "valid": int(bool(record.get("valid", False))),
                "passes_target_filter": int(bool(record.get("passes_target_filter", False))),
                "population_rank": int(record["population_rank"]) if record.get("population_rank") is not None else -1,
                "objective": (
                    float(record["objective"]) if record.get("objective") is not None else float("nan")
                ),
                "e_hull_distance": (
                    float(record["e_hull_distance"]) if record.get("e_hull_distance") is not None else float("nan")
                ),
                "parent_structure_ids": str(record.get("parent_structure_ids_json", "[]")),
            }
            atoms_list.append(atoms)

        if atoms_list:
            ase_write(path, atoms_list, format="extxyz")

    def _save_csp_trajectory_artifacts(
        self,
        output_path: Path,
        initial_population_records: List[Dict[str, Any]],
        llm_call_records: List[Dict[str, Any]],
        trajectory_records: List[Dict[str, Any]],
        population_history: List[Dict[str, Any]],
    ) -> None:
        """Persist detailed CSP evolutionary trajectory artifacts."""
        import pandas as pd

        if initial_population_records:
            pd.DataFrame(initial_population_records).to_csv(
                output_path / "initial_population.csv", index=False
            )

        if llm_call_records:
            llm_call_summary = []
            for record in llm_call_records:
                llm_call_summary.append({
                    "iteration": record["iteration"],
                    "llm_call_id": record["llm_call_id"],
                    "instruction_index": record["instruction_index"],
                    "is_zero_shot": record["is_zero_shot"],
                    "parent_structure_ids": json.dumps(record["parent_structure_ids"]),
                    "parent_formulas": json.dumps(record["parent_formulas"]),
                    "child_structure_ids": json.dumps(record["child_structure_ids"]),
                    "parsed_children_count": record["parsed_children_count"],
                    "input_tokens": record["input_tokens"],
                    "output_tokens": record["output_tokens"],
                    "total_tokens": record["total_tokens"],
                })
            pd.DataFrame(llm_call_summary).to_csv(output_path / "llm_calls.csv", index=False)
            self._write_jsonl(output_path / "llm_calls.jsonl", llm_call_records)

        if trajectory_records:
            trajectory_summary = []
            for record in trajectory_records:
                trajectory_summary.append({
                    "structure_id": record["structure_id"],
                    "iteration": record["iteration"],
                    "llm_call_id": record["llm_call_id"],
                    "instruction_index": record["instruction_index"],
                    "child_local_index": record["child_local_index"],
                    "parent_structure_ids": record["parent_structure_ids_json"],
                    "parent_formulas": record["parent_formulas_json"],
                    "composition": record["composition"],
                    "reduced_formula": record["reduced_formula"],
                    "num_sites": record["num_sites"],
                    "volume_pre_relax": record["volume_pre_relax"],
                    "matches_exact_composition": record["matches_exact_composition"],
                    "matches_unit_cell_pattern": record["matches_unit_cell_pattern"],
                    "passes_target_filter": record["passes_target_filter"],
                    "filter_status": record["filter_status"],
                    "evaluated": record["evaluated"],
                    "valid": record["valid"],
                    "energy": record["energy"],
                    "energy_relaxed": record["energy_relaxed"],
                    "delta_e": record["delta_e"],
                    "e_hull_distance": record["e_hull_distance"],
                    "bulk_modulus_relaxed": record["bulk_modulus_relaxed"],
                    "objective": record["objective"],
                    "selected_for_next_population": record["selected_for_next_population"],
                    "population_rank": record["population_rank"],
                })
            pd.DataFrame(trajectory_summary).to_csv(output_path / "trajectory.csv", index=False)
            self._write_jsonl(output_path / "trajectory.jsonl", trajectory_records)
            self._write_xyz_bundle(
                output_path / "children_pre_relax.xyz",
                trajectory_records,
                structure_key="_pre_relax_structure_obj",
                stage="pre_relax",
            )
            self._write_xyz_bundle(
                output_path / "children_post_relax.xyz",
                trajectory_records,
                structure_key="_post_relax_structure_obj",
                stage="post_relax",
            )

        if population_history:
            pd.DataFrame(population_history).to_csv(
                output_path / "population_history.csv", index=False
            )
    
    def _load_target_compound_structures(self):
        """Load seed structures that match the target compound pattern"""
        
        all_seeds = load_seed_structures(
            data_path=self.args.data_path,  # Use specified data path
            task="csp",
            random_seed=self.args.seed
        )
        
        if not all_seeds:
            print(f"No seed structures found, using zero-shot generation for {self.args.compound}")
            return []
        
        # Filter structures that match the target compound pattern
        target_comp = Composition(self.args.compound)
        matching_structures = []
        
        for structure in all_seeds:
            if structure is None:
                continue
                
            try:
                if matches_unit_cell_pattern(structure.composition, target_comp):
                    matching_structures.append(structure)
                elif matches_composition(structure.composition, target_comp):
                    matching_structures.append(structure)
            except Exception as e:
                print(f"Error checking structure composition: {e}")
                continue
        
        print(f"Found {len(matching_structures)} seed structures matching {self.args.compound} pattern")
        
        if not matching_structures:
            print(f"No exact matches found, using structures with similar element count")
            target_elem_count = len(target_comp.elements)
            
            for structure in all_seeds[:100]:  # Limit to first 100 for efficiency
                if structure is None:
                    continue
                    
                try:
                    if len(structure.composition.elements) == target_elem_count:
                        matching_structures.append(structure)
                except Exception:
                    continue
            
            print(f"Found {len(matching_structures)} structures with {target_elem_count} elements")
        
        return matching_structures[:50]


def run_csp(args) -> Dict[str, Any]:
    """Run Crystal Structure Prediction mode"""
    
    valid_compounds = ["Ag6O2", "Bi2F8", "Co2Sb2", "Co4B2", "Cr4Si4", "KZnF3", "Na3AlCl6", "Sr2O4", "YMg3"]
    if args.compound not in valid_compounds:
        raise ValueError(f"Compound {args.compound} not supported. Choose from: {valid_compounds}")
    
    project = MatLLMSearchCSP(args=args)
    results = project.run()
    
    return results
