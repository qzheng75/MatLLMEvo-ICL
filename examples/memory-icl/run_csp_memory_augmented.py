#!/usr/bin/env python3
"""Run memory-augmented CSP one-shot generation from EM trajectory prompts."""

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core.composition import Composition


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.modes.csp import MatLLMSearchCSP
from src.utils.data_loader import matches_composition, matches_unit_cell_pattern
from src.utils.trajectory_memory import (
    build_csp_memory_prompts,
    build_memory_bundle,
    collect_memory_structure_pool,
    load_memory_bundle,
    render_memory_block,
    write_memory_bundle,
)


VALID_COMPOUNDS = ["Ag6O2", "Bi2F8", "Co2Sb2", "Co4B2", "Cr4Si4", "KZnF3", "Na3AlCl6", "Sr2O4", "YMg3"]


def _extract_model_name(model_path: str) -> str:
    model_name = model_path.split("/")[-1]
    return re.sub(r"[^a-zA-Z0-9._-]", "_", model_name)


class MemoryAugmentedCSP(MatLLMSearchCSP):
    """One-shot CSP generation conditioned on trajectory-derived memory."""

    def run(self, **kwargs) -> Dict[str, Any]:
        print(f"Starting memory-augmented CSP for {self.args.compound}")
        print(f"Model: {self.args.model}")
        print(f"Mode: {self.args.mode}")

        random.seed(self.args.seed)
        np.random.seed(self.args.seed)

        output_path = Path(self.args.log_dir) / self.args.save_label
        output_path.mkdir(parents=True, exist_ok=True)

        bundle = self._load_or_build_memory_bundle()
        write_memory_bundle(bundle, str(output_path))

        memory_block = render_memory_block(
            bundle=bundle,
            fmt=self.args.fmt,
            include_pre_relax=self.args.include_pre_relax_memory,
        )
        (output_path / "memory_block.txt").write_text(memory_block)

        prompt_records, reference_rows = build_csp_memory_prompts(
            bundle=bundle,
            mode=self.args.mode,
            compound=self.args.compound,
            fmt=self.args.fmt,
            population_size=self.args.population_size,
            parent_size=self.args.parent_size,
            reproduction_size=self.args.reproduction_size,
            data_path=self.args.data_path,
            random_seed=self.args.seed,
            include_pre_relax=self.args.include_pre_relax_memory,
        )
        self._save_prompt_artifacts(output_path, prompt_records, reference_rows)

        diverse_children, llm_call_records, similarity_rejections, raw_children = self._generate_diverse_children(
            prompt_records=prompt_records,
            bundle=bundle,
        )

        target_comp = Composition(self.args.compound)
        filtered_structures: List[Any] = []
        filtered_structure_ids: List[int] = []
        for child in diverse_children:
            structure = child["structure"]
            if structure and (
                matches_composition(structure.composition, target_comp)
                or matches_unit_cell_pattern(structure.composition, target_comp)
            ):
                filtered_structures.append(structure)
                filtered_structure_ids.append(child["structure_id"])

        print(f"Generated {raw_children} raw children before diversity filtering")
        print(f"Kept {len(diverse_children)} unique children after diversity filtering")
        print(f"Accepted {len(filtered_structures)} children matching {self.args.compound}")

        child_evaluations = self.oracle.evaluate(filtered_structures) if filtered_structures else []
        evaluation_by_structure_id = {
            filtered_structure_ids[index]: evaluation
            for index, evaluation in enumerate(child_evaluations)
        }

        generation_detail_records = []
        for child in diverse_children:
            structure = child["structure"]
            evaluation = evaluation_by_structure_id.get(child["structure_id"])
            exact_match = matches_composition(structure.composition, target_comp)
            unit_cell_match = matches_unit_cell_pattern(structure.composition, target_comp)
            passes_target_filter = exact_match or unit_cell_match

            if exact_match:
                filter_status = "exact_composition_match"
            elif unit_cell_match:
                filter_status = "unit_cell_pattern_match"
            else:
                filter_status = "target_mismatch"

            generation_detail_records.append({
                "structure_id": child["structure_id"],
                "iteration": 1,
                "llm_call_id": child["llm_call_id"],
                "instruction_index": child["prompt_index"],
                "child_local_index": child.get("child_local_index"),
                "match_index": child.get("match_index"),
                "prompt_index": child["prompt_index"],
                "attempt_index": child["attempt_index"],
                "reference_indices": child["reference_indices"],
                "reference_indices_json": json.dumps(child["reference_indices"]),
                "reference_formulas": child["reference_formulas"],
                "reference_formulas_json": json.dumps(child["reference_formulas"]),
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
                "bulk_modulus_relaxed": self._safe_number(evaluation.bulk_modulus_relaxed if evaluation else None),
                "objective": self._safe_number(evaluation.objective if evaluation else None),
                "selected_for_next_population": False,
                "population_rank": None,
                "raw_structure_text": child.get("raw_structure_text", ""),
                "normalized_structure_text": child.get("normalized_structure_text", ""),
                "pre_relax_structure_json": self._serialize_structure_json(structure),
                "pre_relax_structure_text": self._serialize_structure_text(structure),
                "post_relax_structure_json": self._serialize_structure_json(evaluation.structure_relaxed if evaluation else None),
                "post_relax_structure_text": self._serialize_structure_text(evaluation.structure_relaxed if evaluation else None),
                "_pre_relax_structure_obj": structure,
                "_post_relax_structure_obj": evaluation.structure_relaxed if evaluation else None,
            })

        self._rank_generated_children(generation_detail_records)
        self._save_generation_artifacts(
            output_path=output_path,
            llm_call_records=llm_call_records,
            generation_detail_records=generation_detail_records,
            reference_rows=reference_rows,
            bundle=bundle,
            similarity_rejections=similarity_rejections,
        )

        metrics = self.oracle.get_metrics(child_evaluations) if child_evaluations else {}
        token_usage = self._collect_token_usage(llm_call_records)
        metrics.update({
            "mode": f"csp_memory_{self.args.mode}",
            "compound": self.args.compound,
            "raw_children": raw_children,
            "unique_children_after_diversity_filter": len(diverse_children),
            "accepted_children": len(filtered_structures),
            "references_used": len(reference_rows),
            "memory_top_k": bundle["selected_top_k"],
            "memory_worst_k": bundle["selected_worst_k"],
            "memory_lessons": bundle.get("selected_lesson_k", 0),
            "llm_calls": len(llm_call_records),
            "similarity_rejections": len(similarity_rejections),
            **token_usage,
        })
        pd.DataFrame([metrics]).to_csv(output_path / "metrics.csv", index=False)
        with open(output_path / "token_usage_summary.json", "w") as f:
            json.dump(token_usage, f, indent=2)

        results = {
            "mode": f"csp_memory_{self.args.mode}",
            "target_compound": self.args.compound,
            "raw_children": raw_children,
            "unique_children_after_diversity_filter": len(diverse_children),
            "accepted_children": len(filtered_structures),
            "references_used": len(reference_rows),
            "output_path": str(output_path),
            "final_metrics": metrics,
            "memory_examples": bundle["selected_top_k"] + bundle["selected_worst_k"],
            "token_usage": token_usage,
        }
        print(json.dumps(results, indent=2))
        return results

    def _load_or_build_memory_bundle(self) -> Dict[str, Any]:
        if self.args.memory_json:
            return load_memory_bundle(self.args.memory_json)
        if not self.args.trajectory_path:
            raise ValueError("Either --memory-json or --trajectory-path must be provided")
        return build_memory_bundle(
            trajectory_path=self.args.trajectory_path,
            compound=self.args.compound,
            top_k=self.args.top_k,
            worst_k=self.args.worst_k,
            structure_stage=self.args.structure_stage,
            hard_negative_min_gap=self.args.hard_negative_min_gap,
        )

    def _save_prompt_artifacts(self, output_path: Path, prompt_records: List[Dict[str, Any]], reference_rows: List[Dict[str, Any]]) -> None:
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

    def _build_attempt_prompt(
        self,
        base_prompt: str,
        prompt_index: int,
        attempt_index: int,
        accepted_children: List[Dict[str, Any]],
        prompt_rejections: List[Dict[str, Any]],
    ) -> str:
        if attempt_index == 1 and not accepted_children and not prompt_rejections:
            return base_prompt

        lines = [
            "Dynamic diversity constraints for this attempt:",
            "- Do not output a structure that is symmetry-equivalent or near-duplicate to any memory example or previously accepted candidate.",
            "- Deliberately explore a different low-energy variant than the structures already seen.",
            "- Change at least two of the following relative to nearby memory motifs: lattice aspect ratios or angles, volume per atom, cation ordering, anion framework distortion, local coordination distortion, symmetry-breaking pattern.",
        ]

        if accepted_children:
            lines.append("Already accepted candidates to diversify away from:")
            for child in accepted_children[-3:]:
                lines.append(
                    f"- Accepted candidate {child['structure_id']} from prompt {child['prompt_index']} attempt {child['attempt_index']} with reduced formula {child['reduced_formula']}."
                )

        recent_rejections = [record for record in prompt_rejections if record["prompt_index"] == prompt_index][-3:]
        if recent_rejections:
            lines.append("Recent rejected near-duplicates for this prompt:")
            for record in recent_rejections:
                family_note = f" family F{record['matched_family_id']}" if record.get("matched_family_id") is not None else ""
                lines.append(
                    f"- Too similar to {record['matched_source_type']} {record['matched_source_id']}{family_note}; keep composition but move to a different motif basin."
                )

        lines.append(
            f"For prompt {prompt_index} attempt {attempt_index}, produce a genuinely different low-energy candidate while remaining chemically plausible for {self.args.compound}."
        )
        return base_prompt + "\n\n" + "\n".join(lines)

    def _find_similarity_match(
        self,
        structure,
        pool: List[Dict[str, Any]],
        matcher: StructureMatcher,
    ) -> Optional[Dict[str, Any]]:
        for entry in pool:
            try:
                if matcher.fit(structure, entry["structure"]):
                    return entry
            except Exception:
                continue
        return None

    def _generate_diverse_children(
        self,
        prompt_records: List[Dict[str, Any]],
        bundle: Dict[str, Any],
    ) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], int]:
        matcher = StructureMatcher(primitive_cell=False, scale=True, attempt_supercell=False)
        memory_pool = collect_memory_structure_pool(bundle)
        accepted_pool: List[Dict[str, Any]] = []
        accepted_children: List[Dict[str, Any]] = []
        llm_call_records: List[Dict[str, Any]] = []
        similarity_rejections: List[Dict[str, Any]] = []
        next_structure_id = 1
        raw_children = 0

        for prompt_record in prompt_records:
            prompt_index = prompt_record["prompt_index"]
            prompt_rejections: List[Dict[str, Any]] = []
            accepted_this_prompt = False

            for attempt_index in range(1, self.args.max_attempts_per_prompt + 1):
                attempt_prompt = self._build_attempt_prompt(
                    base_prompt=prompt_record["prompt_text"],
                    prompt_index=prompt_index,
                    attempt_index=attempt_index,
                    accepted_children=accepted_children,
                    prompt_rejections=prompt_rejections,
                )
                print(f"Prompt {prompt_index + 1}/{len(prompt_records)} attempt {attempt_index}/{self.args.max_attempts_per_prompt}")

                generation_error = None
                structures = []
                generation_record = {
                    "parsed_children": [],
                    "response": "",
                    "token_usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
                }
                try:
                    structures = self.structure_generator.generate_from_instructions([attempt_prompt])
                    generation_records = getattr(self.structure_generator, "_last_generation_records", [])
                    if generation_records:
                        generation_record = generation_records[0]
                except Exception as exc:
                    generation_error = str(exc)

                parsed_children = generation_record.get("parsed_children", [])
                raw_children += len(parsed_children)
                llm_call_id = f"call{len(llm_call_records):03d}"
                accepted_child_ids = []
                accepted_from_call = []
                call_rejections = []

                dynamic_pool = memory_pool + accepted_pool
                for parsed_child in parsed_children:
                    global_child_index = parsed_child.get("global_child_index")
                    structure = None
                    if global_child_index is not None and global_child_index < len(structures):
                        structure = structures[global_child_index]
                    if structure is None:
                        structure = parsed_child.get("structure")
                    if structure is None:
                        continue

                    match = self._find_similarity_match(
                        structure=structure,
                        pool=dynamic_pool + [entry["pool_entry"] for entry in accepted_from_call],
                        matcher=matcher,
                    )
                    if match is not None:
                        rejection_record = {
                            "prompt_index": prompt_index,
                            "attempt_index": attempt_index,
                            "llm_call_id": llm_call_id,
                            "child_local_index": parsed_child.get("local_child_index"),
                            "match_index": parsed_child.get("match_index"),
                            "matched_source_type": match.get("source_type"),
                            "matched_source_id": match.get("source_id"),
                            "matched_family_id": match.get("family_id"),
                            "raw_structure_text": parsed_child.get("raw_structure_text", ""),
                            "normalized_structure_text": parsed_child.get("normalized_structure_text", ""),
                            "rejected_reason": "structure_matcher_duplicate",
                        }
                        similarity_rejections.append(rejection_record)
                        prompt_rejections.append(rejection_record)
                        call_rejections.append(rejection_record)
                        continue

                    structure_id = next_structure_id
                    next_structure_id += 1
                    child_record = {
                        "structure_id": structure_id,
                        "structure": structure,
                        "llm_call_id": llm_call_id,
                        "prompt_index": prompt_index,
                        "attempt_index": attempt_index,
                        "reference_indices": prompt_record["reference_indices"],
                        "reference_formulas": prompt_record["reference_formulas"],
                        "raw_structure_text": parsed_child.get("raw_structure_text", ""),
                        "normalized_structure_text": parsed_child.get("normalized_structure_text", ""),
                        "child_local_index": parsed_child.get("local_child_index"),
                        "match_index": parsed_child.get("match_index"),
                        "reduced_formula": structure.composition.reduced_formula,
                    }
                    pool_entry = {
                        "source_type": "accepted_candidate",
                        "source_id": structure_id,
                        "family_id": None,
                        "structure": structure,
                        "summary": f"accepted candidate {structure_id}",
                    }
                    accepted_children.append(child_record)
                    accepted_from_call.append({"record": child_record, "pool_entry": pool_entry})
                    accepted_pool.append(pool_entry)
                    accepted_child_ids.append(structure_id)

                llm_call_records.append({
                    "iteration": 1,
                    "llm_call_id": llm_call_id,
                    "instruction_index": prompt_index,
                    "prompt_index": prompt_index,
                    "attempt_index": attempt_index,
                    "mode": self.args.mode,
                    "reference_indices": prompt_record["reference_indices"],
                    "reference_indices_json": json.dumps(prompt_record["reference_indices"]),
                    "reference_formulas": prompt_record["reference_formulas"],
                    "reference_formulas_json": json.dumps(prompt_record["reference_formulas"]),
                    "child_structure_ids": accepted_child_ids,
                    "child_structure_ids_json": json.dumps(accepted_child_ids),
                    "parsed_children_count": len(parsed_children),
                    "accepted_children_count": len(accepted_child_ids),
                    "similarity_rejections_count": len(call_rejections),
                    "input_tokens": generation_record.get("token_usage", {}).get("input_tokens", 0),
                    "output_tokens": generation_record.get("token_usage", {}).get("output_tokens", 0),
                    "total_tokens": generation_record.get("token_usage", {}).get("total_tokens", 0),
                    "prompt_text": attempt_prompt,
                    "response_text": generation_record.get("response", ""),
                    "error": generation_error or generation_record.get("error"),
                })

                if accepted_from_call:
                    accepted_this_prompt = True
                    break

            if not accepted_this_prompt:
                print(f"Prompt {prompt_index + 1}: no unique child accepted after {self.args.max_attempts_per_prompt} attempts")

        return accepted_children, llm_call_records, similarity_rejections, raw_children

    def _rank_generated_children(self, generation_detail_records: List[Dict[str, Any]]) -> None:
        valid_records = [
            record for record in generation_detail_records
            if record.get("evaluated") and record.get("valid") and record.get("objective") is not None
        ]
        ranked_records = sorted(valid_records, key=lambda record: record["objective"])
        selected_ids = {
            record["structure_id"]
            for record in ranked_records[: self.args.population_size]
        }
        for rank, record in enumerate(ranked_records, start=1):
            record["population_rank"] = rank
            record["selected_for_next_population"] = record["structure_id"] in selected_ids

    def _save_generation_artifacts(
        self,
        output_path: Path,
        llm_call_records: List[Dict[str, Any]],
        generation_detail_records: List[Dict[str, Any]],
        reference_rows: List[Dict[str, Any]],
        bundle: Dict[str, Any],
        similarity_rejections: List[Dict[str, Any]],
    ) -> None:
        if llm_call_records:
            llm_calls_csv_rows = []
            for record in llm_call_records:
                llm_calls_csv_rows.append({
                    "iteration": record["iteration"],
                    "llm_call_id": record["llm_call_id"],
                    "instruction_index": record["instruction_index"],
                    "prompt_index": record["prompt_index"],
                    "attempt_index": record["attempt_index"],
                    "mode": record["mode"],
                    "reference_indices": record["reference_indices_json"],
                    "reference_formulas": record["reference_formulas_json"],
                    "child_structure_ids": record["child_structure_ids_json"],
                    "parsed_children_count": record["parsed_children_count"],
                    "accepted_children_count": record["accepted_children_count"],
                    "similarity_rejections_count": record["similarity_rejections_count"],
                    "input_tokens": record["input_tokens"],
                    "output_tokens": record["output_tokens"],
                    "total_tokens": record["total_tokens"],
                    "error": record["error"],
                })
            pd.DataFrame(llm_calls_csv_rows).to_csv(output_path / "llm_calls.csv", index=False)
            self._write_jsonl(output_path / "llm_calls.jsonl", llm_call_records)

        if similarity_rejections:
            pd.DataFrame(similarity_rejections).to_csv(output_path / "rejected_similarity.csv", index=False)
            self._write_jsonl(output_path / "rejected_similarity.jsonl", similarity_rejections)

        if generation_detail_records:
            generation_rows = []
            trajectory_summary = []
            for record in generation_detail_records:
                generation_rows.append({
                    "StructureID": record["structure_id"],
                    "LLMCallID": record["llm_call_id"],
                    "PromptIndex": record["prompt_index"],
                    "AttemptIndex": record["attempt_index"],
                    "ReferenceIndices": record["reference_indices_json"],
                    "ReferenceFormulas": record["reference_formulas_json"],
                    "Structure": record["pre_relax_structure_json"],
                    "StructureText": record["pre_relax_structure_text"],
                    "StructureRelaxed": record["post_relax_structure_json"],
                    "StructureRelaxedText": record["post_relax_structure_text"],
                    "Composition": record["composition"],
                    "FilterStatus": record["filter_status"],
                    "EHullDistance": record["e_hull_distance"],
                    "Energy": record["energy"],
                    "EnergyRelaxed": record["energy_relaxed"],
                    "DeltaE": record["delta_e"],
                    "Objective": record["objective"],
                    "Valid": record["valid"],
                    "SelectedPseudoPopulation": record["selected_for_next_population"],
                    "PopulationRank": record["population_rank"],
                })
                trajectory_summary.append({
                    "structure_id": record["structure_id"],
                    "iteration": record["iteration"],
                    "llm_call_id": record["llm_call_id"],
                    "instruction_index": record["instruction_index"],
                    "child_local_index": record["child_local_index"],
                    "parent_structure_ids": record["reference_indices_json"],
                    "parent_formulas": record["reference_formulas_json"],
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
            pd.DataFrame(generation_rows).to_csv(output_path / "generations.csv", index=False)
            pd.DataFrame(trajectory_summary).to_csv(output_path / "trajectory.csv", index=False)
            self._write_jsonl(output_path / "trajectory.jsonl", generation_detail_records)
            self._write_xyz_bundle(
                output_path / "children_pre_relax.xyz",
                generation_detail_records,
                structure_key="_pre_relax_structure_obj",
                stage="pre_relax",
            )
            self._write_xyz_bundle(
                output_path / "children_post_relax.xyz",
                generation_detail_records,
                structure_key="_post_relax_structure_obj",
                stage="post_relax",
            )

        if reference_rows:
            pd.DataFrame(reference_rows).to_csv(output_path / "references.csv", index=False)

        with open(output_path / "memory_summary.json", "w") as f:
            json.dump({
                "compound": bundle["compound"],
                "source_trajectory_dir": bundle["source_trajectory_dir"],
                "selected_top_k": bundle["selected_top_k"],
                "selected_worst_k": bundle["selected_worst_k"],
                "selected_lesson_k": bundle.get("selected_lesson_k", 0),
                "selection_summary": bundle["selection_summary"],
                "family_summary": bundle.get("family_summary", []),
            }, f, indent=2)

    def _collect_token_usage(self, llm_call_records: List[Dict[str, Any]]) -> Dict[str, int]:
        total_input_tokens = 0
        total_output_tokens = 0
        total_tokens = 0
        for record in llm_call_records:
            total_input_tokens += int(record.get("input_tokens", 0) or 0)
            total_output_tokens += int(record.get("output_tokens", 0) or 0)
            total_tokens += int(record.get("total_tokens", 0) or 0)
        return {
            "total_input_tokens": total_input_tokens,
            "total_output_tokens": total_output_tokens,
            "total_tokens": total_tokens,
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Memory-augmented CSP one-shot generation")
    parser.add_argument("--compound", required=True, choices=VALID_COMPOUNDS)
    parser.add_argument("--mode", required=True, choices=["zero-shot", "ref-1shot"])
    parser.add_argument("--model", required=True, help="LLM model name from config/models.yaml")
    parser.add_argument("--trajectory-path", default=None, help="Trajectory directory/jsonl used to build memory on the fly")
    parser.add_argument("--memory-json", default=None, help="Existing memory_examples.json bundle")
    parser.add_argument("--log-dir", default=str(PROJECT_ROOT / "examples/memory-icl/logs"))
    parser.add_argument("--save-label", default=None)
    parser.add_argument("--data-path", default=str(PROJECT_ROOT / "data/band_gap_processed_5000.csv"))
    parser.add_argument("--mlip", type=str, default="mattersim", choices=["chgnet", "mattersim", "orb-v3"])
    parser.add_argument("--mlip-load-path", type=str, default=None)
    parser.add_argument("--ppd-path", type=str, default=str(PROJECT_ROOT / "data/2023-02-07-ppd-mp.pkl.gz"))
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=8000)
    parser.add_argument("--population-size", type=int, default=10)
    parser.add_argument("--parent-size", type=int, default=2)
    parser.add_argument("--reproduction-size", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--worst-k", type=int, default=3)
    parser.add_argument("--hard-negative-min-gap", type=float, default=0.03)
    parser.add_argument("--max-attempts-per-prompt", type=int, default=3)
    parser.add_argument("--structure-stage", choices=["post_relax", "pre_relax", "best_available"], default="best_available")
    parser.add_argument("--fmt", choices=["poscar", "cif"], default="poscar")
    parser.add_argument("--include-pre-relax-memory", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.save_label is None:
        model_name = _extract_model_name(args.model)
        args.save_label = f"csp_memory_{args.mode}_{args.compound}_{model_name}"

    runner = MemoryAugmentedCSP(args=args)
    runner.run()


if __name__ == "__main__":
    main()
