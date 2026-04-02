"""Utilities for building CSP in-context memory from evolutionary trajectories."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
from pymatgen.core.composition import Composition
from pymatgen.core.structure import Structure

from .config import (
    PROMPT_PATTERN_CSP_MEMORY_REF,
    PROMPT_PATTERN_CSP_MEMORY_ZEROSHOT,
)
from .data_loader import load_seed_structures, matches_composition, matches_unit_cell_pattern


def resolve_trajectory_dir(path_like: str) -> Path:
    """Resolve a trajectory directory from either a directory or a trajectory file path."""
    path = Path(path_like)
    if path.is_dir():
        return path
    if path.name in {"trajectory.jsonl", "trajectory.csv"}:
        return path.parent
    raise FileNotFoundError(f"Unsupported trajectory path: {path_like}")


def load_trajectory_records(path_like: str) -> List[Dict[str, Any]]:
    """Load full CSP trajectory records from a JSONL artifact."""
    trajectory_dir = resolve_trajectory_dir(path_like)
    jsonl_path = trajectory_dir / "trajectory.jsonl"
    if not jsonl_path.exists():
        raise FileNotFoundError(
            f"Trajectory JSONL not found at {jsonl_path}. "
            "A completed CSP run with detailed trajectory logging is required."
        )

    records: List[Dict[str, Any]] = []
    with open(jsonl_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def load_memory_bundle(memory_json_path: str) -> Dict[str, Any]:
    """Load a previously materialized memory bundle."""
    with open(memory_json_path, "r") as f:
        return json.load(f)


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return bool(value)


def _as_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_int(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return []
        try:
            loaded = json.loads(value)
        except json.JSONDecodeError:
            return [value]
        if isinstance(loaded, list):
            return loaded
        return [loaded]
    return [value]


def _normalize_structure_text(text: str) -> str:
    normalized = (text or "").strip()
    normalized = normalized.replace("\\n", "\n").replace("\n", "\n")
    return "\n".join(line.rstrip() for line in normalized.splitlines()).strip()


def _choose_structure_text(record: Dict[str, Any], structure_stage: str) -> Tuple[str, str]:
    stage_order = {
        "post_relax": ["post_relax_structure_text", "pre_relax_structure_text"],
        "pre_relax": ["pre_relax_structure_text", "post_relax_structure_text"],
        "best_available": ["post_relax_structure_text", "pre_relax_structure_text"],
    }
    if structure_stage not in stage_order:
        raise ValueError(
            f"Unsupported structure_stage={structure_stage}. "
            "Choose from post_relax, pre_relax, best_available."
        )

    for key in stage_order[structure_stage]:
        text = _normalize_structure_text(record.get(key, ""))
        if text:
            if key.startswith("post_relax"):
                return text, "post_relax"
            return text, "pre_relax"
    return "", structure_stage


def _build_memory_entry(
    record: Dict[str, Any],
    label: str,
    rank: int,
    chosen_structure_text: str,
    chosen_structure_stage: str,
) -> Dict[str, Any]:
    objective = _as_float(record.get("objective"))
    e_hull_distance = _as_float(record.get("e_hull_distance"))
    delta_e = _as_float(record.get("delta_e"))
    population_rank = _as_int(record.get("population_rank"))
    iteration = _as_int(record.get("iteration"))
    selected = _as_bool(record.get("selected_for_next_population"))

    if label == "positive":
        summary = (
            f"Low-energy survivor from iteration {iteration} with objective "
            f"{objective:.6f} eV/atom and e_hull {e_hull_distance:.6f} eV/atom."
        )
    else:
        summary = (
            f"Rejected high-energy example from iteration {iteration} with objective "
            f"{objective:.6f} eV/atom and e_hull {e_hull_distance:.6f} eV/atom."
        )

    return {
        "memory_label": label,
        "memory_rank": rank,
        "structure_id": _as_int(record.get("structure_id")),
        "iteration": iteration,
        "llm_call_id": record.get("llm_call_id", ""),
        "parent_structure_ids": _as_list(record.get("parent_structure_ids")),
        "parent_formulas": _as_list(record.get("parent_formulas")),
        "composition": record.get("composition", ""),
        "reduced_formula": record.get("reduced_formula", ""),
        "objective": objective,
        "e_hull_distance": e_hull_distance,
        "energy": _as_float(record.get("energy")),
        "energy_relaxed": _as_float(record.get("energy_relaxed")),
        "delta_e": delta_e,
        "valid": _as_bool(record.get("valid")),
        "passes_target_filter": _as_bool(record.get("passes_target_filter")),
        "selected_for_next_population": selected,
        "population_rank": population_rank,
        "matches_exact_composition": _as_bool(record.get("matches_exact_composition")),
        "matches_unit_cell_pattern": _as_bool(record.get("matches_unit_cell_pattern")),
        "pre_relax_structure_text": _normalize_structure_text(record.get("pre_relax_structure_text", "")),
        "post_relax_structure_text": _normalize_structure_text(record.get("post_relax_structure_text", "")),
        "chosen_structure_stage": chosen_structure_stage,
        "chosen_structure_text": chosen_structure_text,
        "summary": summary,
    }


def build_memory_bundle(
    trajectory_path: str,
    compound: str,
    top_k: int = 3,
    worst_k: int = 3,
    structure_stage: str = "best_available",
) -> Dict[str, Any]:
    """Select top-k and worst-k children from a CSP trajectory."""
    records = load_trajectory_records(trajectory_path)
    evaluated_candidates = []

    for record in records:
        if not _as_bool(record.get("evaluated")):
            continue
        if not _as_bool(record.get("valid")):
            continue
        if not _as_bool(record.get("passes_target_filter")):
            continue
        objective = _as_float(record.get("objective"))
        e_hull_distance = _as_float(record.get("e_hull_distance"))
        if objective is None or e_hull_distance is None:
            continue
        chosen_structure_text, chosen_stage = _choose_structure_text(record, structure_stage)
        if not chosen_structure_text:
            continue

        enriched = dict(record)
        enriched["_objective"] = objective
        enriched["_e_hull_distance"] = e_hull_distance
        enriched["_chosen_structure_text"] = chosen_structure_text
        enriched["_chosen_structure_stage"] = chosen_stage
        enriched["_population_rank"] = _as_int(record.get("population_rank"))
        evaluated_candidates.append(enriched)

    if not evaluated_candidates:
        raise RuntimeError(
            "No evaluated, valid, target-matching trajectory records with structure text were found."
        )

    selected_ids = set()

    positive_candidates = sorted(
        evaluated_candidates,
        key=lambda rec: (
            0 if _as_bool(rec.get("selected_for_next_population")) else 1,
            rec["_objective"],
            rec["_population_rank"] if rec["_population_rank"] is not None else 10**9,
            -(_as_int(rec.get("iteration")) or 0),
        ),
    )
    negative_candidates = sorted(
        evaluated_candidates,
        key=lambda rec: (
            0 if not _as_bool(rec.get("selected_for_next_population")) else 1,
            -rec["_objective"],
            _as_int(rec.get("iteration")) or 0,
        ),
    )

    def take_examples(candidates: Sequence[Dict[str, Any]], label: str, k: int) -> List[Dict[str, Any]]:
        examples: List[Dict[str, Any]] = []
        seen_structure_texts = set()

        for candidate in candidates:
            if len(examples) >= k:
                break
            structure_id = _as_int(candidate.get("structure_id"))
            if structure_id in selected_ids:
                continue

            dedupe_key = _normalize_structure_text(candidate["_chosen_structure_text"])
            if dedupe_key in seen_structure_texts:
                continue

            examples.append(
                _build_memory_entry(
                    record=candidate,
                    label=label,
                    rank=len(examples) + 1,
                    chosen_structure_text=candidate["_chosen_structure_text"],
                    chosen_structure_stage=candidate["_chosen_structure_stage"],
                )
            )
            selected_ids.add(structure_id)
            seen_structure_texts.add(dedupe_key)

        return examples

    top_examples = take_examples(positive_candidates, "positive", top_k)
    worst_examples = take_examples(negative_candidates, "negative", worst_k)

    objective_series = pd.Series([record["_objective"] for record in evaluated_candidates])
    return {
        "compound": compound,
        "source_trajectory_dir": str(resolve_trajectory_dir(trajectory_path)),
        "structure_stage": structure_stage,
        "requested_top_k": top_k,
        "requested_worst_k": worst_k,
        "selected_top_k": len(top_examples),
        "selected_worst_k": len(worst_examples),
        "selection_summary": {
            "num_records_total": len(records),
            "num_records_eligible": len(evaluated_candidates),
            "best_objective": float(objective_series.min()),
            "median_objective": float(objective_series.median()),
            "worst_objective": float(objective_series.max()),
        },
        "top_examples": top_examples,
        "worst_examples": worst_examples,
    }


def write_memory_bundle(bundle: Dict[str, Any], output_dir: str) -> None:
    """Persist selected memory examples in JSON and CSV form."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    with open(output_path / "memory_examples.json", "w") as f:
        json.dump(bundle, f, indent=2)

    flat_rows = []
    for key in ["top_examples", "worst_examples"]:
        for example in bundle.get(key, []):
            flat_rows.append({
                "memory_label": example["memory_label"],
                "memory_rank": example["memory_rank"],
                "structure_id": example["structure_id"],
                "iteration": example["iteration"],
                "objective": example["objective"],
                "e_hull_distance": example["e_hull_distance"],
                "selected_for_next_population": example["selected_for_next_population"],
                "population_rank": example["population_rank"],
                "parent_formulas": json.dumps(example["parent_formulas"]),
                "chosen_structure_stage": example["chosen_structure_stage"],
                "summary": example["summary"],
            })
    pd.DataFrame(flat_rows).to_csv(output_path / "memory_examples.csv", index=False)


def _render_memory_example(example: Dict[str, Any], fmt: str, include_pre_relax: bool) -> str:
    lines = [
        f"[{example['memory_label'].upper()} {example['memory_rank']}]",
        f"Iteration: {example['iteration']}",
        f"Objective: {example['objective']:.6f} eV/atom",
        f"E-hull distance: {example['e_hull_distance']:.6f} eV/atom",
        f"Selection outcome: {'selected' if example['selected_for_next_population'] else 'rejected'}",
        f"Population rank after merge: {example['population_rank'] if example['population_rank'] is not None else 'n/a'}",
        f"Parent formulas: {', '.join(example['parent_formulas']) if example['parent_formulas'] else 'n/a'}",
        f"Summary: {example['summary']}",
    ]

    if include_pre_relax and example.get("pre_relax_structure_text"):
        lines.extend([
            f"Pre-relax {fmt}:",
            f"```{fmt}",
            example["pre_relax_structure_text"],
            "```",
        ])

    lines.extend([
        f"{example['chosen_structure_stage'].replace('_', '-').title()} {fmt}:",
        f"```{fmt}",
        example["chosen_structure_text"],
        "```",
    ])
    return "\n".join(lines)


def render_memory_block(
    bundle: Dict[str, Any],
    fmt: str,
    include_pre_relax: bool = False,
) -> str:
    """Render top-k and worst-k memories into a prompt-ready text block."""
    lines = [
        f"Target composition: {bundle['compound']}",
        f"Memory source: {bundle['source_trajectory_dir']}",
        "Positive examples: lower objective / lower e_hull_distance is better.",
    ]

    for example in bundle.get("top_examples", []):
        lines.extend(["", _render_memory_example(example, fmt, include_pre_relax)])

    lines.extend(["", "Negative examples: these structures were rejected or much higher in energy."])
    for example in bundle.get("worst_examples", []):
        lines.extend(["", _render_memory_example(example, fmt, include_pre_relax)])

    return "\n".join(lines).strip()


def render_csp_memory_prompt(
    bundle: Dict[str, Any],
    compound: str,
    fmt: str,
    mode: str,
    rep_size: int,
    include_pre_relax: bool = False,
    references_text: Optional[str] = None,
) -> str:
    """Render a CSP memory-augmented prompt."""
    memory_block = render_memory_block(bundle, fmt=fmt, include_pre_relax=include_pre_relax)

    if mode == "zero-shot":
        return PROMPT_PATTERN_CSP_MEMORY_ZEROSHOT.format(
            compound=compound,
            fmt=fmt,
            rep_size=rep_size,
            memory=memory_block,
        )
    if mode == "ref-1shot":
        if not references_text:
            raise ValueError("references_text is required for ref-1shot mode")
        return PROMPT_PATTERN_CSP_MEMORY_REF.format(
            compound=compound,
            fmt=fmt,
            rep_size=rep_size,
            references=references_text,
            memory=memory_block,
        )
    raise ValueError(f"Unsupported mode: {mode}")


def _to_poscar_string(structure: Structure, precision: int = 8) -> str:
    species = []
    counts = []
    current_sp = None
    count = 0

    for site in structure:
        if site.species_string != current_sp:
            if current_sp is not None:
                species.append(current_sp)
                counts.append(count)
            current_sp = site.species_string
            count = 1
        else:
            count += 1

    species.append(current_sp)
    counts.append(count)
    fmt_str = f"{{:.{precision}f}}"

    lines = [
        " ".join(f"{sp}{cnt}" for sp, cnt in zip(species, counts)),
        "1.0",
        "\n".join(
            "  " + " ".join(fmt_str.format(x) for x in row)
            for row in structure.lattice.matrix
        ),
        " ".join(species),
        " ".join(map(str, counts)),
        "direct",
        "\n".join(
            "   " + " ".join(fmt_str.format(x) for x in site.frac_coords) + f" {site.species_string}"
            for site in structure
        ),
    ]
    return "\n".join(lines)


def structure_to_format_string(structure: Structure, fmt: str) -> str:
    """Serialize a structure without initializing StructureGenerator."""
    if fmt.lower() == "poscar":
        return _to_poscar_string(structure)
    if fmt.lower() == "cif":
        return str(structure.to(fmt="cif"))
    return str(structure.to(fmt=fmt))


def serialize_structures_for_prompt(structures: Sequence[Structure], fmt: str) -> str:
    """Serialize reference structures in the same JSON-like form used by CSP prompts."""
    structures_dict = {}
    for index, structure in enumerate(structures):
        structures_dict[str(index)] = {
            "formula": structure.composition.reduced_formula,
            fmt: structure_to_format_string(structure, fmt),
        }
    return json.dumps(structures_dict, indent=2)


def load_csp_reference_structures(
    compound: str,
    data_path: str,
    random_seed: int,
    max_structures: int = 50,
) -> List[Structure]:
    """Load CSP reference structures matching the target composition pattern."""
    all_seeds = load_seed_structures(
        data_path=data_path,
        task="csp",
        random_seed=random_seed,
    )
    if not all_seeds:
        return []

    target_comp = Composition(compound)
    matching_structures: List[Structure] = []
    for structure in all_seeds:
        if structure is None:
            continue
        try:
            if matches_unit_cell_pattern(structure.composition, target_comp):
                matching_structures.append(structure)
            elif matches_composition(structure.composition, target_comp):
                matching_structures.append(structure)
        except Exception:
            continue

    if not matching_structures:
        target_elem_count = len(target_comp.elements)
        for structure in all_seeds[:100]:
            if structure is None:
                continue
            try:
                if len(structure.composition.elements) == target_elem_count:
                    matching_structures.append(structure)
            except Exception:
                continue

    return matching_structures[:max_structures]



def build_csp_memory_prompts(
    bundle: Dict[str, Any],
    mode: str,
    compound: str,
    fmt: str,
    population_size: int,
    parent_size: int,
    reproduction_size: int,
    data_path: str,
    random_seed: int,
    include_pre_relax: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Build prompt records and reference metadata for memory-augmented CSP generation."""
    if mode == "zero-shot":
        prompt_text = render_csp_memory_prompt(
            bundle=bundle,
            compound=compound,
            fmt=fmt,
            mode=mode,
            rep_size=1,
            include_pre_relax=include_pre_relax,
        )
        prompt_records = []
        for prompt_index in range(population_size):
            prompt_records.append({
                "prompt_index": prompt_index,
                "prompt_text": prompt_text,
                "reference_group_index": None,
                "reference_indices": [],
                "reference_formulas": [],
            })
        return prompt_records, []

    if mode != "ref-1shot":
        raise ValueError(f"Unsupported mode: {mode}")

    max_structures = population_size * parent_size
    reference_structures = load_csp_reference_structures(
        compound=compound,
        data_path=data_path,
        random_seed=random_seed,
        max_structures=max_structures,
    )
    if not reference_structures:
        raise RuntimeError(
            f"No reference seed structures were found for {compound}; ref-1shot prompting cannot proceed."
        )

    reference_rows: List[Dict[str, Any]] = []
    prompt_records: List[Dict[str, Any]] = []
    for group_index in range(0, len(reference_structures), parent_size):
        group = reference_structures[group_index:group_index + parent_size]
        if not group:
            continue
        prompt_index = group_index // parent_size
        reference_indices = list(range(group_index, group_index + len(group)))
        reference_formulas = [structure.composition.reduced_formula for structure in group]
        references_text = serialize_structures_for_prompt(group, fmt)
        prompt_text = render_csp_memory_prompt(
            bundle=bundle,
            compound=compound,
            fmt=fmt,
            mode=mode,
            rep_size=reproduction_size,
            include_pre_relax=include_pre_relax,
            references_text=references_text,
        )
        prompt_records.append({
            "prompt_index": prompt_index,
            "prompt_text": prompt_text,
            "reference_group_index": prompt_index,
            "reference_indices": reference_indices,
            "reference_formulas": reference_formulas,
        })
        for local_index, structure in enumerate(group):
            reference_rows.append({
                "ReferenceGroup": prompt_index,
                "ReferenceIndex": reference_indices[local_index],
                "Formula": structure.composition.reduced_formula,
                "Composition": str(structure.composition),
                "Structure": json.dumps(structure.as_dict()),
            })

    return prompt_records[:population_size], reference_rows
