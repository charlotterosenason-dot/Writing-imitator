"""Local JSON storage for reusable writing context."""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any
from datetime import datetime, timezone

DATA_DIR = Path(__file__).parent / "data"
PROFILE_PATH = DATA_DIR / "style_profile.json"
SAMPLES_PATH = DATA_DIR / "writing_samples.json"
WORKSPACE_PATH = DATA_DIR / "assignment_workspace.json"


def save_profile(profile: dict[str, Any], path: Path = PROFILE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")


def load_profile(path: Path = PROFILE_PATH) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def load_samples(path: Path = SAMPLES_PATH) -> list[dict[str, str]]:
    if not path.exists():
        return []
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return value if isinstance(value, list) else []


def append_samples(samples: list[dict[str, str]], path: Path = SAMPLES_PATH) -> None:
    """Append independent samples and preserve every existing original text value."""
    existing = load_samples(path)
    now = datetime.now(timezone.utc).isoformat()
    prepared = []
    for sample in samples:
        item = dict(sample)
        item.setdefault("sample_id", uuid.uuid4().hex)
        item.setdefault("created_at", now)
        item.setdefault("analyzed_at", None)
        item.setdefault("subject", "")
        item.setdefault("included_in_profile", True)
        prepared.append(item)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(existing + prepared, ensure_ascii=False, indent=2), encoding="utf-8")


def save_samples(samples: list[dict[str, Any]], path: Path = SAMPLES_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")


def save_workspace(workspace: dict[str, Any], path: Path = WORKSPACE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(workspace, ensure_ascii=False, indent=2), encoding="utf-8")


def load_workspace(path: Path = WORKSPACE_PATH) -> dict[str, Any]:
    if not path.exists():
        return {"assignment": "", "notes": "", "document": "", "messages": [], "history": [], "pending": None}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"assignment": "", "notes": "", "document": "", "messages": [], "history": [], "pending": None}
    if not isinstance(value, dict):
        return {"assignment": "", "notes": "", "document": "", "messages": [], "history": [], "pending": None}
    return {"assignment": value.get("assignment", ""), "notes": value.get("notes", ""),
            "document": value.get("document", ""), "messages": value.get("messages", []),
            "history": value.get("history", []), "pending": value.get("pending")}


def reset_workspace(path: Path = WORKSPACE_PATH) -> None:
    """Clear only Assignment Workspace content while keeping its local file in place."""
    save_workspace({"assignment": "", "notes": "", "document": "", "messages": [], "history": [], "pending": None}, path)


def update_sample(sample_id: str, changes: dict[str, Any], path: Path = SAMPLES_PATH) -> list[dict[str, Any]]:
    samples = load_samples(path)
    for sample in samples:
        if sample.get("sample_id") == sample_id:
            sample.update(changes)
            break
    save_samples(samples, path)
    return samples


def delete_sample(sample_id: str, path: Path = SAMPLES_PATH) -> list[dict[str, Any]]:
    samples = [sample for sample in load_samples(path) if sample.get("sample_id") != sample_id]
    save_samples(samples, path)
    return samples


def rebuild_library(samples: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Reanalyze included samples, retaining excluded samples and their analyses."""
    from style_engine import analyze_samples

    all_text_samples = [item for item in samples if item.get("text", "").strip()]
    included = [item for item in samples if item.get("included_in_profile", True) and item.get("text", "").strip()]
    analyzed_at = datetime.now(timezone.utc).isoformat()
    if all_text_samples:
        library_analysis = analyze_samples([(item.get("name", "Untitled sample"), item["text"], item.get("subject", "")) for item in all_text_samples])
        for item, analysis in zip(all_text_samples, library_analysis["individual_profiles"]):
            item["analysis"] = analysis
            item["analyzed_at"] = analyzed_at
    if included:
        profile = analyze_samples([(item.get("name", "Untitled sample"), item["text"], item.get("subject", "")) for item in included])
        profile["all_sample_count"] = len(samples)
        profile["excluded_sample_count"] = len(samples) - len(included)
        for item, analysis in zip(included, profile["individual_profiles"]):
            item["analysis"] = analysis
            item["analyzed_at"] = analyzed_at
        profiles = profile["individual_profiles"]
        total = len(profiles)
        pattern_checks = {
            "sentence length varies within sample": [p["sentence_length_range"][0] != p["sentence_length_range"][1] for p in profiles],
            "sample uses multiple sentence length bands": [sum(p["sentence_construction"][key] > 0 for key in ("short_under_12_words", "middle_12_to_24_words", "long_25_plus_words")) >= 2 for p in profiles],
            "sample contains connective signals": [p["sentence_construction"]["sentence_connective_word_count"] > 0 for p in profiles],
            "sample contains more than one paragraph": [p["paragraph_count"] > 1 and p.get("paragraph_organization", {}).get("paragraph_boundary_confidence") in {"high", "medium"} for p in profiles],
            "sample contains explanation signals": [p["argumentation_reasoning"]["explanation signal count"] > 0 for p in profiles],
            "sample contains at least one tracked evidence or causal signal": [any(p["argumentation_reasoning"]["evidence"].get(k, 0) > 0 for k in ("evidence/interpretation verbs", "quote/quotation markers", "example markers", "causal markers")) for p in profiles],
        }
        profile["master_profile"]["cross_sample_patterns"] = {
            label: {"samples_with_signal": sum(values), "sample_count": total,
                    "support_ratio": round(sum(values) / total, 3) if total else 0,
                    "interpretation": "A measured proxy present in this many included samples; not a quality score."}
            for label, values in pattern_checks.items()
        }
        by_subject: dict[str, list[dict[str, Any]]] = {}
        for item, analyzed in zip(included, profiles):
            by_subject.setdefault(analyzed.get("subject_context", "Unclassified"), []).append(analyzed)
        profile["master_profile"]["subject_statistics"] = {
            subject: {"sample_count": len(group),
                      "mean_of_sample_sentence_means": round(sum(x["sentence_construction"]["average_words"] for x in group) / len(group), 1),
                      "samples_with_paragraph_boundaries": sum(x["paragraph_organization"].get("paragraph_boundary_confidence") in {"high", "medium"} for x in group),
                      "mean_of_sample_paragraph_means": (round(sum(x["paragraph_organization"]["average_words"] for x in group if x["paragraph_organization"].get("paragraph_boundary_confidence") in {"high", "medium"}) /
                                                          sum(x["paragraph_organization"].get("paragraph_boundary_confidence") in {"high", "medium"} for x in group), 1)
                                                     if any(x["paragraph_organization"].get("paragraph_boundary_confidence") in {"high", "medium"} for x in group) else None),
                      "sample_sentence_mean_range": [min(x["sentence_construction"]["average_words"] for x in group), max(x["sentence_construction"]["average_words"] for x in group)],
                      "sample_paragraph_mean_range": ([min(x["paragraph_organization"]["average_words"] for x in group if x["paragraph_organization"].get("paragraph_boundary_confidence") in {"high", "medium"}),
                                                        max(x["paragraph_organization"]["average_words"] for x in group if x["paragraph_organization"].get("paragraph_boundary_confidence") in {"high", "medium"})]
                                                       if any(x["paragraph_organization"].get("paragraph_boundary_confidence") in {"high", "medium"} for x in group) else [0, 0])}
            for subject, group in by_subject.items()
        }
        by_assignment_type: dict[str, list[dict[str, Any]]] = {}
        for analyzed in profiles:
            by_assignment_type.setdefault(analyzed.get("assignment_type", "general writing"), []).append(analyzed)
        profile["assignment_type_variations"] = {kind: [item["name"] for item in group]
                                                   for kind, group in by_assignment_type.items()}
        profile["master_profile"]["assignment_type_statistics"] = {
            kind: {"sample_count": len(group),
                   "mean_of_sample_sentence_means": round(sum(item["sentence_construction"]["average_words"] for item in group) / len(group), 1),
                   "samples_with_paragraph_boundaries": sum(item["paragraph_organization"].get("paragraph_boundary_confidence") in {"high", "medium"} for item in group),
                   "mean_of_sample_paragraph_means": (round(sum(item["paragraph_organization"]["average_words"] for item in group if item["paragraph_organization"].get("paragraph_boundary_confidence") in {"high", "medium"}) /
                                                       sum(item["paragraph_organization"].get("paragraph_boundary_confidence") in {"high", "medium"} for item in group), 1)
                                                  if any(item["paragraph_organization"].get("paragraph_boundary_confidence") in {"high", "medium"} for item in group) else None)}
            for kind, group in by_assignment_type.items()
        }
        profile["master_profile"]["sample_balanced_statistics"] = {
            "sample_count": total,
            "mean_of_sample_sentence_means": round(sum(p["sentence_construction"]["average_words"] for p in profiles) / total, 1),
            "mean_of_sample_paragraph_means": round(sum(p["paragraph_organization"]["average_words"] for p in profiles) / total, 1),
            "mean_style_vocabulary_diversity": round(sum(p["vocabulary_diction"]["style_vocabulary_unique_word_ratio"] for p in profiles) / total, 3),
            "interpretation": "Each included sample contributes one value regardless of length, so a long sample cannot dominate these comparisons. Pooled corpus counts are also retained separately."
        }
    else:
        profile = {"schema_version": 2, "created_at": datetime.now(timezone.utc).isoformat(),
                   "sample_count": 0, "all_sample_count": len(samples), "excluded_sample_count": len(samples),
                   "word_count": 0, "sentence_count": 0, "paragraph_count": 0,
                   "individual_profiles": [], "subject_variations": {}, "master_profile": {}}
    return samples, profile


def reset_writing_profile(profile_path: Path = PROFILE_PATH, samples_path: Path = SAMPLES_PATH) -> None:
    """Remove only the two Style Lab persistence files."""
    for path in (profile_path, samples_path):
        try:
            path.unlink()
        except FileNotFoundError:
            pass
