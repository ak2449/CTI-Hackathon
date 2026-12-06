from collections import Counter
from datetime import datetime
from itertools import combinations
from pathlib import Path
from random import Random
from statistics import quantiles

from .architecture import (INPUTS_PATH, NumericDecision, NumericPairAssessment, ScoredDecision, ScoredPairAssessment,
                           assessment_records, checked_inputs, decision_events, decision_messages, decision_spec,
                           read_json, work_items)
from .baseline import assessment_events, check_logged_inputs
from .compare_enhancements import comparison_scores, reference_provenance
from .config import RunConfig
from .evaluate import aggregate, load_development_references, load_references, ratio, summarize_inference
from .run_log import read_events, run_path
from .schemas import EvidenceAssessment, ScoreProjection, json_hash, write_json


def active_seconds(events: list[dict], started_event: str, finished_event: str) -> float:
    starts = {}
    intervals = []
    for row in events:
        if row["event"] in (started_event, finished_event):
            key = row["example_id"], row.get("candidate_id")
            stamp = datetime.fromisoformat(row["timestamp_utc"])
            if row["event"] == started_event:
                starts[key] = stamp
            else:
                intervals.append((starts[key], stamp))
    seconds, end = 0.0, None
    for start, stop in sorted(intervals):
        if end is not None:
            start = max(start, end)
        if stop > start:
            seconds += (stop - start).total_seconds()
            end = stop
    return round(seconds, 3)


def score_run(root: Path, data_dir: Path, run_id: str, method: str, limit: int | None = None, *,
              threshold: int | None = None) -> tuple[dict, dict]:
    if method != "pairwise" and threshold is not None:
        raise ValueError("a score threshold applies only to numeric pairwise runs")
    path = run_path(root, run_id)
    meta = read_json(path / "metadata.json")
    config = RunConfig.model_validate(meta["config"])
    provenance = meta["provenance"]
    experiment = provenance.get("experiment")
    split_name = "development" if experiment == f"sl3-{method}-development" and method != "direct" else "smoke"
    if experiment == f"sl3-{method}-validation" and method != "direct":
        split_name = "validation"
    if experiment == "sl3-pairwise-test" and method == "pairwise":
        split_name = "test"
    if experiment != f"sl3-{method}-{split_name}":
        raise ValueError(f"expected a matching {method} architecture run")
    benchmark, split, inputs = checked_inputs(root, data_dir, config, split_name=split_name)
    targets, candidates = split[split_name], inputs["candidate_ids"]
    test_protocol = None
    if split_name == "test":
        from .pairwise_protocol import checked_protocol

        if threshold is not None or limit is not None:
            raise ValueError("held-out scoring uses the frozen threshold and full test split")
        test_protocol = checked_protocol(root, data_dir, config)
        threshold = test_protocol["minimum_mapping_score"]
    limit = len(targets) if limit is None else limit
    if not 1 <= limit <= len(targets):
        raise ValueError(f"scoring limit must be between 1 and {len(targets)} for the {split_name} run")
    full_split = limit == len(targets)
    controls = {control.example_id: control for control in benchmark.controls}
    context = benchmark.context.model_dump(mode="json")
    events = read_events(path)
    assessment_schema = EvidenceAssessment
    if method == "direct":
        if (meta["prompt_version"] != inputs["direct_prompt_version"]
                or provenance["prompt_sha256"] != inputs["direct_prompt_sha256"]
                or provenance["smoke_example_ids"] != targets
                or any(provenance[key] != inputs[key] for key in
                       ("context_sha256", "public_benchmark_sha256", "split_sha256"))):
            raise ValueError("direct baseline differs from the frozen comparison inputs")
        started, finished = assessment_events(events, targets)
        check_logged_inputs(events, controls, context, inputs["context_sha256"],
                            instructions=provenance["prompt_instructions"])
        sent, received = "example_started", "assessment_finished"
        jobs = {(key, None) for key in targets[:limit]}
        observed = {(key, None): row for key, row in finished.items()}
        begun = {(key, None) for key in started}
    else:
        version, instructions, schema = decision_spec(method, meta["prompt_version"])
        if (meta["prompt_version"] != version or provenance["inputs_sha256"] != json_hash(inputs)
                or provenance["target_example_ids"] != targets or provenance["prompt_instructions"] != instructions
                or provenance["response_schema"] != schema.model_json_schema()):
            raise ValueError("decision run differs from the frozen comparison inputs")
        scored = schema in (ScoredPairAssessment, NumericPairAssessment)
        if scored and threshold is None:
            raise ValueError("choose a minimum mapping score for a numeric pairwise run")
        if not scored and threshold is not None:
            raise ValueError("a score threshold applies only to numeric pairwise runs")
        if schema is NumericPairAssessment:
            assessment_schema = ScoreProjection
        pairwise = method == "pairwise"
        jobs = set(work_items(targets[:limit], candidates, pairwise))
        messages = {job: decision_messages(controls[job[0]], context, job[1], version=version)
                    for job in work_items(targets, candidates, pairwise)}
        begun, observed = decision_events(events, meta, messages)
        if test_protocol is not None:
            from .pairwise_protocol import verify_test_completion

            verify_test_completion(test_protocol, meta, events, targets, candidates, observed)
        started, finished = assessment_records(controls, candidates, begun, observed, pairwise,
                                               threshold=threshold,
                                               scored_schema=ScoredDecision if schema is ScoredPairAssessment else NumericDecision)
        sent, received = "decision_started", "decision_finished"

    targets = targets[:limit]
    reference_name = split_name if split_name in ("validation", "test") else "development"
    reference = load_references(data_dir, split, reference_name)
    if test_protocol is not None and json_hash(reference) != test_protocol["test_reference_sha256"]:
        raise ValueError("test references changed after the protocol freeze")
    training_reference = load_development_references(data_dir, split) if reference_name != "development" else None
    metrics = aggregate(targets, started, finished, reference["labels"], benchmark,
                        development=reference_name == "development", assessment_schema=assessment_schema,
                        training_references=training_reference["labels"] if training_reference else None)
    predictions = {key: {item["label_id"] for item in finished[key]["assessment"]["relationships"]}
                   for key in targets if finished.get(key, {}).get("status") == "ok"}
    if len(predictions) != metrics["valid_assessments"]:
        raise ValueError("a saved successful assessment failed scoring validation")
    journal = [row for row in events if row["event"] in (sent, received) and row["example_id"] in targets]
    responses = [observed[job] for job in jobs if job in observed]
    generations = [row for row in events if row["event"] == "generation_finished"] if full_split else responses
    inference = summarize_inference(generations)
    if full_split:
        inference["provider_attempts"] = sum(row["event"] == "attempt_started" for row in events)
    statuses = Counter(observed.get(job, {}).get("status", "interrupted" if job in begun else "missing")
                       for job in jobs)
    result = {
        "run_id": run_id, "mode": meta["mode"], "architecture": method, "prompt_version": meta["prompt_version"],
        "config_sha256": meta["config_sha256"], "inputs_sha256": json_hash(inputs),
        f"{reference_name}_reference_sha256": json_hash(reference),
        "concurrency": config.provider.concurrency, "output_token_cap": config.provider.max_output_tokens,
        "target_example_ids": targets, "completed_example_ids": list(predictions),
        "target_controls": len(targets), "valid_assessments": len(predictions), "coverage": metrics["coverage"],
        "planned_requests": len(jobs), "valid_requests": statuses["ok"], "request_statuses": dict(sorted(statuses.items())),
        "failure_reasons": dict(sorted(Counter(row["error_code"] for row in responses if row.get("error_code")).items())),
        "retries": sum(row.get("retry_count", 0) for row in generations),
        "active_seconds": active_seconds(journal, sent, received),
        **inference, **{key: metrics[key] for key in ("agreement", "failure_inclusive", "reference",
                                                     "mean_predicted_labels_valid", "exact_set_agreement_valid")},
    }
    if threshold is not None:
        result["minimum_mapping_score"] = threshold
    if split_name != "smoke":
        result.update(split=split_name, model_requested=meta["model"], reasoning_effort=config.provider.reasoning_effort)
    if test_protocol is not None:
        result["protocol_sha256"] = json_hash(test_protocol)
    report = path / f"architecture-{method}-{limit}-{json_hash(result)[:12]}.json"
    write_json(report, result)
    return {**result, "report": str(report.relative_to(root))}, predictions


def score_thresholds(root: Path, data_dir: Path, run_id: str, thresholds: list[int], limit: int | None = None) -> dict:
    if not thresholds:
        raise ValueError("provide at least one minimum mapping score")
    reports = [score_run(root, data_dir, run_id, "pairwise", limit, threshold=threshold)[0]
               for threshold in sorted(set(thresholds))]
    first = reports[0]
    result = {
        **{key: first[key] for key in ("run_id", "prompt_version", "target_controls", "valid_assessments",
                                      "coverage", "valid_requests", "provider_attempts", "input_tokens",
                                      "output_tokens", "estimated_cost_usd")},
        "threshold_rule": "score >= minimum_mapping_score",
        "thresholds": [{key: row[key] for key in ("minimum_mapping_score", "agreement", "failure_inclusive",
                                                 "mean_predicted_labels_valid", "report")} for row in reports],
    }
    if "split" in first:
        result.update({key: first[key] for key in ("split", "model_requested", "reasoning_effort", "planned_requests",
                                                   "request_statuses", "retries", "failure_reasons", "active_seconds",
                                                   "inference_latency_ms_sum", "reference")})
    path = run_path(root, run_id) / f"pairwise-thresholds-{first['target_controls']}-{json_hash(result)[:12]}.json"
    write_json(path, result)
    return {**result, "report": str(path.relative_to(root))}


def paired_bootstrap(targets: list[str], truth: dict[str, set[str]], predictions: dict[str, dict],
                     draws: int = 5000, seed: int = 2026) -> dict:
    counts = {name: [(len(truth[key] & model[key]), len(truth[key]) + len(model[key])) for key in targets]
              for name, model in predictions.items()}
    pairs = list(combinations(predictions, 2))
    deltas = {pair: [] for pair in pairs}
    rng = Random(seed)
    for _ in range(draws if targets else 0):
        indices = rng.choices(range(len(targets)), k=len(targets))
        sample = {name: ratio(2 * sum(rows[i][0] for i in indices), sum(rows[i][1] for i in indices))
                  for name, rows in counts.items()}
        for before, after in pairs:
            if sample[before] is not None and sample[after] is not None:
                deltas[before, after].append(100 * (sample[after] - sample[before]))
    result = {}
    for before, after in pairs:
        sample = deltas[before, after]
        observed_before, observed_after = (ratio(2 * sum(row[0] for row in counts[name]),
                                                 sum(row[1] for row in counts[name])) for name in (before, after))
        interval = quantiles(sample, n=40, method="inclusive") if len(sample) > 1 else None
        result[f"{after}_minus_{before}"] = {
            "observed_pp": (100 * (observed_after - observed_before)
                            if observed_before is not None and observed_after is not None else None),
            "percentile_95_pp": [interval[0], interval[-1]] if interval else None, "valid_draws": len(sample),
        }
    return {"resampling_unit": "control", "draws": draws, "seed": seed, "differences": result}


def compare_architectures(root: Path, data_dir: Path, direct_id: str, exhaustive_id: str, pairwise_id: str, *,
                          pairwise_threshold: int | None = None) -> dict:
    runs = {"direct": direct_id, "exhaustive": exhaustive_id, "pairwise": pairwise_id}
    reports, predictions = {}, {}
    for method, run_id in runs.items():
        threshold = pairwise_threshold if method == "pairwise" else None
        reports[method], predictions[method] = score_run(root, data_dir, run_id, method, threshold=threshold)
    if len({report["mode"] for report in reports.values()}) != 1:
        raise ValueError("comparison requires the same execution mode for all architectures")
    inputs = read_json(root / INPUTS_PATH)
    targets, universe = inputs["target_example_ids"], set(inputs["candidate_ids"])
    if any(report["target_example_ids"] != targets for report in reports.values()):
        raise ValueError("architecture comparison requires the same five smoke controls")
    split = read_json(data_dir / "splits/sl3.json")
    reference = load_development_references(data_dir, split)
    audit = read_json(data_dir / "labels/development_reference_provenance.json")
    provenance = reference_provenance(audit["annotations"], reference)
    if provenance != audit:
        raise ValueError("development asterisk provenance differs from the frozen annotations")
    truth = {key: set(reference["labels"][key]) for key in targets}
    stars = {key: set(provenance["starred_only"][key]) for key in targets}
    common = [key for key in targets if all(key in method for method in predictions.values())]
    for method, report in reports.items():
        guessed = predictions[method]
        report["common_completed"] = comparison_scores(common, guessed, truth, stars, universe)
        report["common_completed"].update(
            reference_mean_labels=ratio(sum(len(truth[key]) for key in common), len(common)),
            predicted_mean_labels=ratio(sum(len(guessed[key]) for key in common), len(common)),
            exact_sets=sum(truth[key] == guessed[key] for key in common),
        )
    b, c = predictions["exhaustive"], predictions["pairwise"]
    articulated = [key for key in targets if key in b and key in c]
    result = {
        "split": "development_smoke", "inputs_sha256": json_hash(inputs), "target_controls": len(targets),
        "paired_controls": len(common), "results": reports, "reference_provenance_sha256": json_hash(provenance),
        "paired_micro_f1_bootstrap": paired_bootstrap(common, truth, predictions),
        "exhaustive_pairwise_agreement": {
            "completed_controls": len(articulated), "candidate_pairs": len(articulated) * len(universe),
            "both_positive": sum(len(b[key] & c[key]) for key in articulated),
            "both_negative": sum(len(universe - (b[key] | c[key])) for key in articulated),
            "exhaustive_only": sum(len(b[key] - c[key]) for key in articulated),
            "pairwise_only": sum(len(c[key] - b[key]) for key in articulated),
        },
    }
    output = root / "reports" / f"sl3-architecture-smoke-{json_hash(result)[:12]}.json"
    write_json(output, result)
    return {**result, "report": str(output.relative_to(root))}
