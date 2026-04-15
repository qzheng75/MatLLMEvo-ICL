"""Utilities for building CSP in-context memory from evolutionary trajectories."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
from pymatgen.analysis.structure_matcher import StructureMatcher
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
    normalized = normalized.replace("\\n", "\n")
    return "\n".join(line.rstrip() for line in normalized.splitlines()).strip()


def _structure_from_serialized(serialized: Any, fallback_text: str = "") -> Optional[Structure]:
    if serialized:
        try:
            if isinstance(serialized, str):
                payload = json.loads(serialized)
            else:
                payload = serialized
            if isinstance(payload, dict):
                return Structure.from_dict(payload)
        except Exception:
            pass

    fallback_text = _normalize_structure_text(fallback_text)
    if fallback_text:
        for fmt in ["poscar", "cif"]:
            try:
                return Structure.from_str(fallback_text, fmt=fmt)
            except Exception:
                continue
    return None


def _choose_structure_payload(
    record: Dict[str, Any],
    structure_stage: str,
) -> Tuple[str, str, str, Optional[Structure]]:
    stage_order = {
        "post_relax": [
            ("post_relax_structure_text", "post_relax_structure_json"),
            ("pre_relax_structure_text", "pre_relax_structure_json"),
        ],
        "pre_relax": [
            ("pre_relax_structure_text", "pre_relax_structure_json"),
            ("post_relax_structure_text", "post_relax_structure_json"),
        ],
        "best_available": [
            ("post_relax_structure_text", "post_relax_structure_json"),
            ("pre_relax_structure_text", "pre_relax_structure_json"),
        ],
    }
    if structure_stage not in stage_order:
        raise ValueError(
            f"Unsupported structure_stage={structure_stage}. "
            "Choose from post_relax, pre_relax, best_available."
        )

    for text_key, json_key in stage_order[structure_stage]:
        text = _normalize_structure_text(record.get(text_key, ""))
        serialized_json = record.get(json_key, "")
        structure = _structure_from_serialized(serialized_json, fallback_text=text)
        if text or structure is not None:
            chosen_stage = "post_relax" if text_key.startswith("post_relax") else "pre_relax"
            if isinstance(serialized_json, dict):
                serialized_json = json.dumps(serialized_json)
            elif serialized_json is None:
                serialized_json = ""
            return text, str(serialized_json), chosen_stage, structure

    return "", "", structure_stage, None


def _positive_sort_key(record: Dict[str, Any]) -> Tuple[int, float, int, int]:
    return (
        0 if _as_bool(record.get("selected_for_next_population")) else 1,
        record["_objective"],
        record["_population_rank"] if record["_population_rank"] is not None else 10**9,
        _as_int(record.get("iteration")) or 10**9,
    )


def _negative_sort_key(record: Dict[str, Any], target_objective: float) -> Tuple[int, float, float, int]:
    return (
        0 if not _as_bool(record.get("selected_for_next_population")) else 1,
        max(record["_objective"] - target_objective, 0.0),
        record["_objective"],
        _as_int(record.get("iteration")) or 10**9,
    )


def _build_candidate(record: Dict[str, Any], structure_stage: str) -> Optional[Dict[str, Any]]:
    if not _as_bool(record.get("evaluated")):
        return None
    if not _as_bool(record.get("valid")):
        return None
    if not _as_bool(record.get("passes_target_filter")):
        return None

    objective = _as_float(record.get("objective"))
    e_hull_distance = _as_float(record.get("e_hull_distance"))
    if objective is None or e_hull_distance is None:
        return None

    chosen_text, chosen_json, chosen_stage, chosen_structure = _choose_structure_payload(record, structure_stage)
    if chosen_structure is None:
        return None

    enriched = dict(record)
    enriched["_objective"] = objective
    enriched["_e_hull_distance"] = e_hull_distance
    enriched["_population_rank"] = _as_int(record.get("population_rank"))
    enriched["_chosen_structure_text"] = chosen_text
    enriched["_chosen_structure_json"] = chosen_json
    enriched["_chosen_structure_stage"] = chosen_stage
    enriched["_chosen_structure_obj"] = chosen_structure
    enriched["_pre_relax_structure_obj"] = _structure_from_serialized(
        record.get("pre_relax_structure_json"),
        fallback_text=record.get("pre_relax_structure_text", ""),
    )
    enriched["_post_relax_structure_obj"] = _structure_from_serialized(
        record.get("post_relax_structure_json"),
        fallback_text=record.get("post_relax_structure_text", ""),
    )
    return enriched


def _select_diverse_positive_families(
    candidates: Sequence[Dict[str, Any]],
    top_k: int,
    matcher: StructureMatcher,
) -> Tuple[List[Dict[str, Any]], set[int]]:
    sorted_candidates = sorted(candidates, key=_positive_sort_key)
    pool_size = min(len(sorted_candidates), max(200, top_k * 50))
    selected_families: List[Dict[str, Any]] = []
    used_ids: set[int] = set()
    seen_text = set()

    def try_add_candidate(candidate: Dict[str, Any]) -> bool:
        structure_id = _as_int(candidate.get("structure_id"))
        if structure_id in used_ids:
            return False
        dedupe_key = candidate.get("_chosen_structure_text", "") or candidate.get("_chosen_structure_json", "")
        if dedupe_key and dedupe_key in seen_text:
            return False
        for family in selected_families:
            try:
                if matcher.fit(candidate["_chosen_structure_obj"], family["representative_structure"]):
                    return False
            except Exception:
                continue
        family_id = len(selected_families)
        selected_families.append({
            "family_id": family_id,
            "representative_structure": candidate["_chosen_structure_obj"],
            "best_member": candidate,
        })
        if structure_id is not None:
            used_ids.add(structure_id)
        if dedupe_key:
            seen_text.add(dedupe_key)
        return True

    for candidate in sorted_candidates[:pool_size]:
        if len(selected_families) >= top_k:
            break
        try_add_candidate(candidate)

    for candidate in sorted_candidates[pool_size:]:
        if len(selected_families) >= top_k:
            break
        try_add_candidate(candidate)

    return selected_families, used_ids


def _collect_family_members(
    candidates: Sequence[Dict[str, Any]],
    family: Dict[str, Any],
    matcher: StructureMatcher,
) -> List[Dict[str, Any]]:
    members: List[Dict[str, Any]] = []
    representative = family["representative_structure"]
    for candidate in candidates:
        try:
            if matcher.fit(candidate["_chosen_structure_obj"], representative):
                members.append(candidate)
        except Exception:
            continue
    members.sort(key=_positive_sort_key)
    return members


def _build_selected_family_summaries(
    candidates: Sequence[Dict[str, Any]],
    selected_families: Sequence[Dict[str, Any]],
    matcher: StructureMatcher,
) -> List[Dict[str, Any]]:
    families: List[Dict[str, Any]] = []
    for family in selected_families:
        members = _collect_family_members(candidates, family, matcher)
        best_member = members[0] if members else family["best_member"]
        families.append({
            "family_id": family["family_id"],
            "representative_structure": family["representative_structure"],
            "best_member": best_member,
            "members": members,
            "size": len(members),
            "best_objective": best_member["_objective"],
            "best_e_hull_distance": best_member["_e_hull_distance"],
        })
    return families


def _pick_same_family_hard_negative(
    family: Dict[str, Any],
    positive_entry: Dict[str, Any],
    used_ids: set[int],
    min_objective_gap: float,
) -> Optional[Dict[str, Any]]:
    target_objective = positive_entry["objective"]
    candidates = []
    for member in family["members"]:
        structure_id = _as_int(member.get("structure_id"))
        if structure_id in used_ids:
            continue
        if member["_objective"] <= target_objective + min_objective_gap:
            continue
        candidates.append(member)

    if not candidates:
        for member in family["members"]:
            structure_id = _as_int(member.get("structure_id"))
            if structure_id in used_ids:
                continue
            if member["_objective"] > target_objective:
                candidates.append(member)

    if not candidates:
        return None

    candidates.sort(key=lambda record: _negative_sort_key(record, target_objective))
    return candidates[0]


def _build_memory_entry(
    record: Dict[str, Any],
    label: str,
    rank: int,
    family: Dict[str, Any],
    paired_positive: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    objective = _as_float(record.get("objective"))
    e_hull_distance = _as_float(record.get("e_hull_distance"))
    delta_e = _as_float(record.get("delta_e"))
    population_rank = _as_int(record.get("population_rank"))
    iteration = _as_int(record.get("iteration"))
    selected = _as_bool(record.get("selected_for_next_population"))

    role = "diverse_family_anchor" if label == "positive" else "hard_negative"
    if label == "positive":
        summary = (
            f"Low-energy family anchor from family F{family['family_id']} with objective "
            f"{objective:.6f} eV/atom after relaxation."
        )
        objective_gap = None
        paired_positive_id = None
    else:
        gap = None
        paired_positive_id = None
        if paired_positive is not None and paired_positive.get("objective") is not None:
            gap = objective - paired_positive["objective"]
            paired_positive_id = paired_positive.get("structure_id")
        objective_gap = gap
        if gap is None:
            summary = (
                f"Structurally plausible but higher-energy rejection from family F{family['family_id']} "
                f"with objective {objective:.6f} eV/atom."
            )
        else:
            summary = (
                f"Hard negative from family F{family['family_id']}; objective is worse than the paired "
                f"positive by {gap:.6f} eV/atom."
            )

    chosen_structure_text = record.get("_chosen_structure_text", "")
    chosen_structure_json = record.get("_chosen_structure_json", "")
    chosen_structure_stage = record.get("_chosen_structure_stage", "best_available")

    return {
        "memory_label": label,
        "memory_role": role,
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
        "pre_relax_structure_json": record.get("pre_relax_structure_json", ""),
        "post_relax_structure_text": _normalize_structure_text(record.get("post_relax_structure_text", "")),
        "post_relax_structure_json": record.get("post_relax_structure_json", ""),
        "chosen_structure_stage": chosen_structure_stage,
        "chosen_structure_text": chosen_structure_text,
        "chosen_structure_json": chosen_structure_json,
        "family_id": family["family_id"],
        "family_size": family["size"],
        "family_best_objective": family["best_objective"],
        "family_best_e_hull_distance": family["best_e_hull_distance"],
        "paired_positive_structure_id": paired_positive_id,
        "objective_gap_vs_paired_positive": objective_gap,
        "summary": summary,
    }


def _build_trajectory_lessons(
    positives: Sequence[Dict[str, Any]],
    negatives: Sequence[Dict[str, Any]],
    max_lessons: int = 3,
) -> List[Dict[str, Any]]:
    negatives_by_family = {entry["family_id"]: entry for entry in negatives}
    lessons: List[Dict[str, Any]] = []

    for positive in positives:
        if len(lessons) >= max_lessons:
            break
        negative = negatives_by_family.get(positive["family_id"])
        summary = (
            f"Family F{positive['family_id']} contains a low-energy basin with relaxed objective "
            f"{positive['objective']:.6f} eV/atom."
        )
        if negative is not None and negative.get("objective") is not None:
            gap = negative["objective"] - positive["objective"]
            summary += (
                f" A structurally related hard negative in the same family is worse by {gap:.6f} eV/atom; "
                "use the contrast to infer which distortions survive relaxation well."
            )
        else:
            summary += " Use the pre-relax to post-relax change to infer which distortions survive relaxation well."

        lessons.append({
            "lesson_rank": len(lessons) + 1,
            "family_id": positive["family_id"],
            "family_size": positive["family_size"],
            "summary": summary,
            "positive": positive,
            "negative": negative,
        })

    return lessons


def build_memory_bundle(
    trajectory_path: str,
    compound: str,
    top_k: int = 3,
    worst_k: int = 3,
    structure_stage: str = "best_available",
    hard_negative_min_gap: float = 0.03,
) -> Dict[str, Any]:
    """Select diverse positive anchors, hard negatives, and short trajectory lessons."""
    records = load_trajectory_records(trajectory_path)
    candidates = []

    for record in records:
        candidate = _build_candidate(record, structure_stage=structure_stage)
        if candidate is not None:
            candidates.append(candidate)

    if not candidates:
        raise RuntimeError(
            "No evaluated, valid, target-matching trajectory records with structure payloads were found."
        )

    matcher = StructureMatcher(primitive_cell=False, scale=True, attempt_supercell=False)
    selected_family_reps, used_ids = _select_diverse_positive_families(candidates=candidates, top_k=top_k, matcher=matcher)
    families = _build_selected_family_summaries(candidates=candidates, selected_families=selected_family_reps, matcher=matcher)

    positives: List[Dict[str, Any]] = []
    positive_by_family: Dict[int, Dict[str, Any]] = {}
    for family in families:
        entry = _build_memory_entry(
            record=family["best_member"],
            label="positive",
            rank=len(positives) + 1,
            family=family,
        )
        positives.append(entry)
        positive_by_family[family["family_id"]] = entry
        if entry["structure_id"] is not None:
            used_ids.add(entry["structure_id"])

    negatives: List[Dict[str, Any]] = []
    for family in families:
        if len(negatives) >= worst_k:
            break
        positive_entry = positive_by_family[family["family_id"]]
        candidate = _pick_same_family_hard_negative(
            family=family,
            positive_entry=positive_entry,
            used_ids=used_ids,
            min_objective_gap=hard_negative_min_gap,
        )
        if candidate is None:
            continue
        entry = _build_memory_entry(
            record=candidate,
            label="negative",
            rank=len(negatives) + 1,
            family=family,
            paired_positive=positive_entry,
        )
        negatives.append(entry)
        if entry["structure_id"] is not None:
            used_ids.add(entry["structure_id"])

    lessons = _build_trajectory_lessons(positives=positives, negatives=negatives, max_lessons=min(3, len(positives)))
    objective_series = pd.Series([record["_objective"] for record in candidates])
    family_summary = []
    for family in families:
        best_member = family["best_member"]
        family_summary.append({
            "family_id": family["family_id"],
            "size": family["size"],
            "best_objective": family["best_objective"],
            "best_e_hull_distance": family["best_e_hull_distance"],
            "best_structure_id": _as_int(best_member.get("structure_id")),
            "best_iteration": _as_int(best_member.get("iteration")),
            "best_reduced_formula": best_member.get("reduced_formula", ""),
        })

    return {
        "compound": compound,
        "source_trajectory_dir": str(resolve_trajectory_dir(trajectory_path)),
        "structure_stage": structure_stage,
        "requested_top_k": top_k,
        "requested_worst_k": worst_k,
        "selected_top_k": len(positives),
        "selected_worst_k": len(negatives),
        "selected_lesson_k": len(lessons),
        "hard_negative_min_gap": hard_negative_min_gap,
        "selection_summary": {
            "num_records_total": len(records),
            "num_records_eligible": len(candidates),
            "num_families": len(families),
            "candidate_pool_size_for_family_selection": min(len(candidates), max(200, top_k * 50)),
            "best_objective": float(objective_series.min()),
            "median_objective": float(objective_series.median()),
            "worst_objective": float(objective_series.max()),
        },
        "family_summary": family_summary,
        "top_examples": positives,
        "worst_examples": negatives,
        "trajectory_lessons": lessons,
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
                "memory_role": example.get("memory_role", ""),
                "memory_rank": example["memory_rank"],
                "family_id": example["family_id"],
                "family_size": example.get("family_size"),
                "structure_id": example["structure_id"],
                "iteration": example["iteration"],
                "objective": example["objective"],
                "e_hull_distance": example["e_hull_distance"],
                "selected_for_next_population": example["selected_for_next_population"],
                "population_rank": example["population_rank"],
                "parent_formulas": json.dumps(example["parent_formulas"]),
                "chosen_structure_stage": example["chosen_structure_stage"],
                "objective_gap_vs_paired_positive": example.get("objective_gap_vs_paired_positive"),
                "summary": example["summary"],
            })
    pd.DataFrame(flat_rows).to_csv(output_path / "memory_examples.csv", index=False)

    lesson_rows = []
    for lesson in bundle.get("trajectory_lessons", []):
        lesson_rows.append({
            "lesson_rank": lesson["lesson_rank"],
            "family_id": lesson["family_id"],
            "family_size": lesson["family_size"],
            "positive_structure_id": lesson["positive"].get("structure_id"),
            "positive_objective": lesson["positive"].get("objective"),
            "negative_structure_id": lesson.get("negative", {}).get("structure_id") if lesson.get("negative") else None,
            "negative_objective": lesson.get("negative", {}).get("objective") if lesson.get("negative") else None,
            "summary": lesson["summary"],
        })
    pd.DataFrame(lesson_rows).to_csv(output_path / "trajectory_lessons.csv", index=False)


def _render_memory_example(example: Dict[str, Any], fmt: str, include_pre_relax: bool) -> str:
    lines = [
        f"[{example['memory_label'].upper()} {example['memory_rank']} | FAMILY F{example['family_id']}]",
        f"Role: {example.get('memory_role', example['memory_label'])}",
        f"Iteration: {example['iteration']}",
        f"Objective: {example['objective']:.6f} eV/atom",
        f"E-hull distance: {example['e_hull_distance']:.6f} eV/atom",
        f"Family size: {example.get('family_size', 'n/a')}",
        f"Family best objective: {example.get('family_best_objective', float('nan')):.6f} eV/atom",
        f"Selection outcome: {'selected' if example['selected_for_next_population'] else 'rejected'}",
        f"Population rank after merge: {example['population_rank'] if example['population_rank'] is not None else 'n/a'}",
        f"Parent formulas: {', '.join(example['parent_formulas']) if example['parent_formulas'] else 'n/a'}",
        f"Summary: {example['summary']}",
    ]

    if example.get("objective_gap_vs_paired_positive") is not None:
        lines.append(
            f"Objective gap vs paired positive: {example['objective_gap_vs_paired_positive']:.6f} eV/atom"
        )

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


def _render_trajectory_lesson(lesson: Dict[str, Any], fmt: str) -> str:
    positive = lesson["positive"]
    negative = lesson.get("negative")

    lines = [
        f"[LESSON {lesson['lesson_rank']} | FAMILY F{lesson['family_id']}]",
        f"Family size: {lesson['family_size']}",
        f"Summary: {lesson['summary']}",
        f"Positive anchor structure_id={positive['structure_id']} objective={positive['objective']:.6f} eV/atom",
    ]

    if positive.get("pre_relax_structure_text"):
        lines.extend([
            f"Positive proposal before relaxation ({fmt}):",
            f"```{fmt}",
            positive["pre_relax_structure_text"],
            "```",
        ])
    if positive.get("post_relax_structure_text"):
        lines.extend([
            f"Positive relaxed outcome ({fmt}):",
            f"```{fmt}",
            positive["post_relax_structure_text"],
            "```",
        ])

    if negative:
        lines.append(
            f"Hard negative structure_id={negative['structure_id']} objective={negative['objective']:.6f} eV/atom"
        )
        if negative.get("pre_relax_structure_text"):
            lines.extend([
                f"Hard negative proposal before relaxation ({fmt}):",
                f"```{fmt}",
                negative["pre_relax_structure_text"],
                "```",
            ])
        if negative.get("post_relax_structure_text"):
            lines.extend([
                f"Hard negative relaxed outcome ({fmt}):",
                f"```{fmt}",
                negative["post_relax_structure_text"],
                "```",
            ])

    return "\n".join(lines)


def render_memory_block(
    bundle: Dict[str, Any],
    fmt: str,
    include_pre_relax: bool = False,
) -> str:
    """Render diverse positives, hard negatives, and trajectory lessons into prompt text."""
    lines = [
        f"Target composition: {bundle['compound']}",
        f"Memory source: {bundle['source_trajectory_dir']}",
        f"Eligible trajectory records: {bundle['selection_summary']['num_records_eligible']}",
        f"Identified structure families: {bundle['selection_summary']['num_families']}",
        "Family overview:",
    ]

    for family in bundle.get("family_summary", [])[: max(bundle.get("selected_top_k", 0), 1)]:
        lines.append(
            f"- FAMILY F{family['family_id']}: size={family['size']}, "
            f"best_objective={family['best_objective']:.6f} eV/atom, "
            f"best_structure_id={family['best_structure_id']}"
        )

    lines.extend(["", "Diverse positive family anchors:"])
    for example in bundle.get("top_examples", []):
        lines.extend(["", _render_memory_example(example, fmt, include_pre_relax)])

    lines.extend(["", "Structurally related hard negatives:"])
    for example in bundle.get("worst_examples", []):
        lines.extend(["", _render_memory_example(example, fmt, include_pre_relax)])

    if bundle.get("trajectory_lessons"):
        lines.extend(["", "Trajectory lessons (proposal -> relaxation -> score):"])
        for lesson in bundle.get("trajectory_lessons", []):
            lines.extend(["", _render_trajectory_lesson(lesson, fmt)])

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


def collect_memory_structure_pool(bundle: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Return memory structures as runtime objects for similarity checking."""
    pool = []
    seen = set()
    for label in ["top_examples", "worst_examples"]:
        for example in bundle.get(label, []):
            structure_id = example.get("structure_id")
            if structure_id in seen:
                continue
            structure = _structure_from_serialized(
                example.get("chosen_structure_json"),
                fallback_text=example.get("chosen_structure_text", ""),
            )
            if structure is None:
                continue
            pool.append({
                "source_type": f"memory_{example['memory_label']}",
                "source_id": structure_id,
                "family_id": example.get("family_id"),
                "structure": structure,
                "summary": example.get("summary", ""),
            })
            seen.add(structure_id)
    return pool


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
