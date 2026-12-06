from pathlib import Path

from .architecture import SCORE_THRESHOLDS
from .evaluate import load_development_references, score, summarize_inference
from .exhaustive_grid import PROMPT_VERSION, ExhaustiveGrid, assessment_error, prepare_request
from .run_log import read_events, read_json, run_path, single_attempts_completed
from .schemas import json_hash, write_json
from .vector_first_eval import DEFAULT_CUTOFFS


def score_exhaustive_grid(root: Path, data_dir: Path, run_id: str,
                         cutoffs: tuple[int, ...] = DEFAULT_CUTOFFS) -> dict:
    if not cutoffs or any(type(value) is not int or value not in SCORE_THRESHOLDS for value in cutoffs):
        raise ValueError("cutoffs must be integers from 1 to 10")
    path = run_path(root, run_id)
    metadata = read_json(path / "metadata.json")
    expected, messages = prepare_request(root, data_dir)
    if (metadata["prompt_version"] != PROMPT_VERSION
            or any(metadata["provenance"].get(key) != value for key, value in expected.items())):
        raise ValueError("exhaustive run differs from the frozen development inputs")
    events = read_events(path)
    started = [row for row in events if row["event"] == "grid_started"]
    finished = [row for row in events if row["event"] == "grid_finished"]
    if (len(started) != 1 or started[0]["message_sha256"] != json_hash(messages)
            or len(finished) != 1 or finished[0]["status"] != "ok" or not single_attempts_completed(events, 1)):
        raise ValueError("scoring requires one complete, validated exhaustive response")
    targets = expected["target_example_ids"]
    labels = expected["target_label_ids"]
    assessment = ExhaustiveGrid.model_validate(finished[0]["assessment"])
    error = assessment_error(assessment, targets, labels)
    if error:
        raise ValueError(f"invalid saved exhaustive assessment: {error}")

    split = read_json(data_dir / "splits/sl3.json")
    reference = load_development_references(data_dir, split)
    truth = {key: set(reference["labels"][key]) for key in targets}
    by_control = {control.example_id: control.assessments for control in assessment.controls}
    universe = set(labels)
    results = []
    for cutoff in sorted(set(cutoffs)):
        pairs = [(truth[key], {item.label_id for item in by_control[key] if item.score >= cutoff}) for key in targets]
        results.append({"minimum_mapping_score": cutoff, "agreement": score(pairs, universe)})
    generations = [row for row in events if row["event"] == "generation_finished"]
    inference = summarize_inference(generations)
    result = {
        "run_id": run_id, "split": "development", "mode": metadata["mode"], "model": metadata["model"],
        "prompt_version": PROMPT_VERSION, "inputs_sha256": expected["inputs_sha256"],
        "development_reference_sha256": json_hash(reference),
        "target_controls": len(targets), "target_vectors": len(labels), "valid_scores": len(targets) * len(labels),
        "reference_positive_pairs": sum(map(len, truth.values())),
        **inference, "active_seconds": inference["inference_latency_ms_sum"] / 1000,
        "primary_cutoff": 3 if 3 in cutoffs else None, "threshold_rule": "score >= minimum_mapping_score",
        "thresholds": results,
    }
    report = path / f"exhaustive-grid-thresholds-{json_hash(result)[:12]}.json"
    write_json(report, result)
    return {**result, "report": str(report.relative_to(root))}
