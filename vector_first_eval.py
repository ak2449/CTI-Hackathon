from collections import Counter
from pathlib import Path

from .architecture import PAIRWISE_VERSION, SCORE_THRESHOLDS
from .architecture_eval import active_seconds, score_run
from .evaluate import load_development_references, score, summarize_inference
from .run_log import read_events, read_json, run_path
from .schemas import json_hash, write_json
from .vector_first import PROMPT_VERSION, VectorAssessment, assessment_error, prepare_requests, vector_events


DEFAULT_CUTOFFS = (3, 5, 7, 9)


def transpose_scores(targets: list[str], finished: dict[str, dict]) -> dict[str, dict[str, int]]:
    scores: dict[str, dict[str, int]] = {key: {} for key in targets}
    for label_id, row in finished.items():
        if row["status"] != "ok":
            continue
        assessment = VectorAssessment.model_validate(row["assessment"])
        error = assessment_error(assessment, label_id, targets)
        if error:
            raise ValueError(f"invalid saved vector assessment: {error}")
        for item in assessment.assessments:
            scores[item.example_id][label_id] = item.score
    return scores


def compare_vector_first(root: Path, data_dir: Path, vector_run_id: str, pairwise_run_id: str,
                         cutoffs: tuple[int, ...] = DEFAULT_CUTOFFS) -> dict:
    thresholds = sorted(set(cutoffs))
    if not thresholds or any(type(value) is not int or value not in SCORE_THRESHOLDS for value in thresholds):
        raise ValueError("cutoffs must be integers from 1 to 10")
    expected, messages = prepare_requests(root, data_dir)
    targets = expected["target_example_ids"]
    universe = set(expected["target_label_ids"])
    path = run_path(root, vector_run_id)
    vector_meta = read_json(path / "metadata.json")
    pair_meta = read_json(run_path(root, pairwise_run_id) / "metadata.json")
    if (vector_meta["prompt_version"] != PROMPT_VERSION
            or any(vector_meta["provenance"].get(key) != value for key, value in expected.items())):
        raise ValueError("vector-first run differs from the frozen development inputs")
    matching = ("endpoint", "model", "reasoning_effort", "temperature", "service_tier")
    if (pair_meta["prompt_version"] != PAIRWISE_VERSION or pair_meta["mode"] != vector_meta["mode"]
            or pair_meta["provenance"].get("experiment") != "sl3-pairwise-development"
            or pair_meta["provenance"].get("target_example_ids") != targets
            or pair_meta["provenance"].get("inputs_sha256") != expected["inputs_sha256"]
            or any(pair_meta["config"]["provider"][key] != vector_meta["config"]["provider"][key] for key in matching)):
        raise ValueError("comparison requires matching scored pairwise development inputs and model settings")

    events = read_events(path)
    started, finished = vector_events(events, messages)
    vector_scores = transpose_scores(targets, finished)
    observed = set(vector_scores[targets[0]])
    missing = universe - observed
    masks = [missing] * len(targets) if missing else None
    split = read_json(data_dir / "splits/sl3.json")
    reference = load_development_references(data_dir, split)
    truth = {key: set(reference["labels"][key]) for key in targets}
    results = []
    for threshold in thresholds:
        pair_report, pairwise = score_run(root, data_dir, pairwise_run_id, "pairwise", threshold=threshold)
        if set(pairwise) != set(targets) or pair_report["valid_requests"] != len(targets) * len(universe):
            raise ValueError("comparison requires the complete pairwise score grid")
        vector_pairs = [(truth[key], {label for label, value in vector_scores[key].items() if value >= threshold})
                        for key in targets]
        vector_score = score(vector_pairs, universe, masks=masks)
        pairwise_score = score([(truth[key], pairwise[key]) for key in targets], universe, masks=masks)
        results.append({"minimum_mapping_score": threshold, "vector_first": vector_score,
                        "pairwise": pairwise_score, "pairwise_report": pair_report["report"]})

    statuses = Counter(finished.get(label, {}).get("status", "interrupted" if label in started else "missing")
                       for label in universe)
    generations = [row for row in events if row["event"] == "generation_finished"]
    vector_timing = [{**row, "example_id": row["label_id"]} for row in events
                     if row["event"] in ("vector_started", "vector_finished")]
    inference = {
        **summarize_inference(generations),
        "provider_attempts": sum(row["event"] == "attempt_started" for row in events),
        "retries": sum(row["retry_count"] for row in generations),
        "active_seconds": active_seconds(vector_timing, "vector_started", "vector_finished"),
    }
    result = {
        "split": "development", "vector_run_id": vector_run_id, "pairwise_run_id": pairwise_run_id,
        "model": vector_meta["model"], "vector_prompt_version": PROMPT_VERSION, "pairwise_prompt_version": PAIRWISE_VERSION,
        "inputs_sha256": expected["inputs_sha256"], "development_reference_sha256": json_hash(reference),
        "target_controls": len(targets), "target_vectors": len(universe), "valid_vectors": len(observed),
        "intended_pairs": len(targets) * len(universe), "common_scored_pairs": len(targets) * len(observed),
        "reference_positive_pairs": sum(map(len, truth.values())), "request_statuses": dict(sorted(statuses.items())),
        "primary_cutoff": 3 if 3 in thresholds else None, "threshold_rule": "score >= minimum_mapping_score",
        "vector_first_usage": inference,
        "pairwise_usage": {key: pair_report[key] for key in ("provider_attempts", "input_tokens", "output_tokens",
                                                            "estimated_cost_usd", "active_seconds", "retries")},
        "thresholds": results,
    }
    report = path / f"vector-first-comparison-{json_hash(result)[:12]}.json"
    write_json(report, result)
    return {**result, "report": str(report.relative_to(root))}
