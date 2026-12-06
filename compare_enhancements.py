import json
from pathlib import Path

from .baseline import assessment_events, load_public_inputs
from .evaluate import evaluate, load_development_references, ratio, score
from .run_log import read_events, run_path
from .schemas import json_hash, write_json


def reference_provenance(entries: list[dict], reference: dict) -> dict:
    """Keep the original annotations and identify pairs with exclusively starred sources."""
    by_control = {key: {} for key in reference["labels"]}
    annotations = []
    for row in entries:
        labels = by_control.get(row["example_id"])
        if labels is None:
            continue
        starred = row["starred"]
        if not isinstance(starred, bool) or starred != row["raw_token"].strip().endswith("*"):
            raise ValueError("inconsistent asterisk provenance in the reference audit")
        labels.setdefault(row["label_id"], set()).add(starred)
        annotations.append(row)

    starred_only = {}
    for example_id, observed in by_control.items():
        if set(observed) != set(reference["labels"][example_id]):
            raise ValueError("reference audit pairs differ from the frozen development labels")
        starred_only[example_id] = sorted((label for label, flags in observed.items() if flags == {True}), key=int)
    return {
        "mapping_sha256": reference["mapping_sha256"],
        "development_reference_sha256": json_hash(reference),
        "annotations": annotations,
        "starred_only": starred_only,
    }


def comparison_scores(
    ids: list[str], predictions: dict[str, set[str]], references: dict[str, set[str]],
    starred_only: dict[str, set[str]], universe: set[str],
) -> dict:
    pairs = [(references[key], predictions[key]) for key in ids]
    masks = [starred_only[key] for key in ids]
    starred_count = sum(map(len, masks))
    other_count = sum(len(truth) for truth, _ in pairs) - starred_count
    starred_hits = sum(len(predictions[key] & starred_only[key]) for key in ids)
    all_metrics = score(pairs, universe)
    other_hits = all_metrics["tp"] - starred_hits
    return {
        "agreement": all_metrics,
        "starred_only": {"matched": starred_hits, "reference_pairs": starred_count, "recall": ratio(starred_hits, starred_count)},
        "other_mappings": {"matched": other_hits, "reference_pairs": other_count, "recall": ratio(other_hits, other_count)},
        "masked_starred_only": score(pairs, universe, masks=masks),
    }


def compare_enhancements(root: Path, data_dir: Path, base_run_id: str, enhanced_run_id: str) -> dict:
    run_ids = {"base_only": base_run_id, "base_with_enhancements": enhanced_run_id}
    paths = {mode: run_path(root, run_id) for mode, run_id in run_ids.items()}
    metadata = {mode: json.loads((path / "metadata.json").read_text(encoding="utf-8")) for mode, path in paths.items()}
    base, enhanced = metadata.values()
    for mode, meta in metadata.items():
        if (meta["config"].get("control_input_mode", "base_only") != mode
                or meta["provenance"]["experiment"] != "sl3-direct-development"):
            raise ValueError(f"{mode} requires a development run with that control input mode")
    shared_inputs = ("target_example_ids", "public_benchmark_sha256", "split_sha256", "context_sha256", "prompt_sha256")
    if any(base["provenance"][key] != enhanced["provenance"][key] for key in shared_inputs):
        raise ValueError("runs must share the development controls, benchmark, context, and prompt fingerprints")
    provider_settings = [{key: value for key, value in meta["config"]["provider"].items() if key != "max_request_bytes"}
                         for meta in metadata.values()]
    if provider_settings[0] != provider_settings[1] or base["mode"] != enhanced["mode"]:
        raise ValueError("the comparison requires matching provider settings and execution mode")

    benchmark, split = load_public_inputs(data_dir)
    targets = split["development"]
    universe = {candidate.id for candidate in benchmark.context.candidates}
    reference = load_development_references(data_dir, split)
    audit = json.loads((data_dir / "labels" / "audit.json").read_text(encoding="utf-8"))
    provenance = reference_provenance(audit["entries"], reference)
    reference_path = data_dir / "labels" / "development_reference_provenance.json"
    write_json(reference_path, provenance)
    starred_only = {key: set(labels) for key, labels in provenance["starred_only"].items()}
    references = {key: set(labels) for key, labels in reference["labels"].items()}

    reports = {}
    predictions = {}
    message_hashes = {}
    for mode, path in paths.items():
        reports[mode] = evaluate(root, data_dir, run_ids[mode])
        events = read_events(path)
        _, finished = assessment_events(events, targets)
        predictions[mode] = {
            key: {item["label_id"] for item in record["assessment"]["relationships"]}
            for key, record in finished.items() if record["status"] == "ok"
        }
        if len(predictions[mode]) != reports[mode]["valid_assessments"]:
            raise ValueError(f"{mode} has an invalid assessment recorded as successful")
        message_hashes[mode] = {row["example_id"]: row["message_sha256"] for row in events
                                if row["event"] in ("example_started", "assessment_reused")}

    paired = [key for key in targets if all(key in results for results in predictions.values())]
    changed = [key for key in paired if message_hashes["base_only"][key] != message_hashes["base_with_enhancements"][key]]
    unchanged = [key for key in paired if key not in changed]
    results = {}
    for mode, report in reports.items():
        predictions_by_id = predictions[mode]
        results[mode] = {
            "run_report": report["report"], "valid_assessments": report["valid_assessments"], "coverage": report["coverage"],
            "statuses": report["statuses"],
            **comparison_scores(paired, predictions_by_id, references, starred_only, universe),
            "input_tokens": report["input_tokens"], "completion_tokens": report["output_tokens"],
            "responses_with_usage": report["responses_with_usage"], "estimated_cost_usd": report["estimated_cost_usd"],
            "new_provider_attempts": report["new_provider_work"]["provider_attempts"],
            "new_estimated_cost_usd": report["new_provider_work"]["estimated_cost_usd"],
            "input_changed": comparison_scores(changed, predictions_by_id, references, starred_only, universe),
            "input_unchanged": comparison_scores(unchanged, predictions_by_id, references, starred_only, universe),
        }
    result = {
        "split": "development", "model": base["model"], "reasoning_effort": provider_settings[0]["reasoning_effort"],
        "prompt_version": base["prompt_version"], "prompt_sha256": base["provenance"]["prompt_sha256"],
        "context_sha256": base["provenance"]["context_sha256"], "runs": run_ids,
        "reference_provenance_sha256": json_hash(provenance),
        "target_controls": len(targets), "paired_controls": len(paired),
        "paired_changed_inputs": len(changed), "paired_unchanged_inputs": len(unchanged),
        "masked_starred_only_pairs": sum(len(starred_only[key]) for key in paired),
        "results": results,
    }
    report_path = paths["base_with_enhancements"] / f"enhancement-comparison-{json_hash(result)[:12]}.json"
    write_json(report_path, result)
    return {**result, "report": str(report_path.relative_to(root)), "reference_provenance": str(reference_path)}
