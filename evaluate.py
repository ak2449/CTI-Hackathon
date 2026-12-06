import json
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Literal

from pydantic import ValidationError

from .baseline import assessment_events, check_logged_inputs, load_public_inputs
from .control_inputs import prepare_control_inputs
from .prompts import SL3_DIRECT_V1_INSTRUCTIONS
from .run_log import read_events, run_path
from .schemas import Assessment, Control, EvidenceAssessment, PublicBenchmark, check_assessment, json_hash, write_json


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def score(
    pairs: list[tuple[set[str], set[str]]], universe: set[str], *, masks: list[set[str]] | None = None,
) -> dict:
    """Score valid (reference, prediction) sets with optional per-control label exclusions."""
    tp = fp = fn = tn = 0
    jaccards = []
    scored = []
    exclusions = [set() for _ in pairs] if masks is None else masks
    for (truth, predicted), excluded in zip(pairs, exclusions, strict=True):
        if (truth | predicted | excluded) - universe:
            raise ValueError("unknown label in scored pairs or exclusions")
        truth, predicted = truth - excluded, predicted - excluded
        scored.append((truth, predicted))
        union = truth | predicted
        both = len(truth & predicted)
        tp += both
        fp += len(predicted - truth)
        fn += len(truth - predicted)
        eligible = universe - excluded
        tn += len(eligible - union)
        if eligible or masks is None:
            jaccards.append(both / len(union) if union else 1.0)

    label_f1 = []
    for label in sorted(universe):
        label_tp = sum(label in truth and label in predicted for truth, predicted in scored)
        support = sum((label in truth) + (label in predicted) for truth, predicted in scored)
        if support:
            label_f1.append(2 * label_tp / support)
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
        "micro_f1": ratio(2 * tp, 2 * tp + fp + fn),
        "macro_f1": sum(label_f1) / len(label_f1) if label_f1 else None,
        "macro_labels_defined": len(label_f1), "taxonomy_labels": len(universe),
        "mean_jaccard": sum(jaccards) / len(jaccards) if jaccards else None,
    }


def summarize_inference(responses: list[dict]) -> dict:
    usage = [row["usage"] for row in responses if row.get("usage") is not None]
    costs = [Decimal(row["estimated_cost_usd"]) for row in responses if row.get("estimated_cost_usd") is not None]
    return {
        "provider_attempts": sum(row["attempt_count"] for row in responses),
        "models_returned": sorted({row["returned_model"] for row in responses if row.get("returned_model")}),
        "inference_latency_ms_sum": round(sum(row["latency_ms"] for row in responses), 3),
        "responses_with_usage": len(usage), "input_tokens": sum(row["prompt_tokens"] for row in usage),
        "output_tokens": sum(row["completion_tokens"] for row in usage),
        "estimated_cost_usd": str(sum(costs)) if costs else None,
    }


def fit_frequency_comparator(training_labels: list[set[str]]) -> set[str]:
    """Use the most frequent labels up to the rounded mean training cardinality."""
    if not training_labels:
        return set()
    counts = Counter(label for labels in training_labels for label in labels)
    count = len(training_labels)
    label_limit = (2 * sum(counts.values()) + count) // (2 * count)
    return set(sorted(counts, key=lambda label: (-counts[label], int(label)))[:label_limit])


def aggregate(
    targets: list[str], started: set[str], finished: dict[str, dict], references: dict[str, list[str]],
    benchmark: PublicBenchmark, *, development: bool = False, controls: dict[str, Control] | None = None,
    assessment_schema: type[Assessment] | type[EvidenceAssessment] = Assessment,
    training_references: dict[str, list[str]] | None = None, compare_all_targets: bool = False,
) -> dict:
    if controls is None:
        controls = {control.example_id: control for control in benchmark.controls}
    universe = {candidate.id for candidate in benchmark.context.candidates}
    statuses: Counter = Counter()
    pairs: dict[str, tuple[set[str], set[str]]] = {}
    responses = []
    for example_id in targets:
        reference = references.get(example_id)
        if reference is None or (set(reference) - universe) or len(set(reference)) != len(reference):
            raise ValueError(f"missing or invalid development reference for {example_id}")
        row = finished.get(example_id)
        if row is None:
            statuses["interrupted" if example_id in started else "missing"] += 1
            continue
        responses.append(row)
        if row["status"] != "ok":
            statuses[row["status"]] += 1
            continue
        try:
            assessment = assessment_schema.model_validate(row["assessment"])
        except ValidationError:
            statuses["invalid_assessment_record"] += 1
            continue
        if check_assessment(assessment, controls[example_id], universe):
            statuses["invalid_assessment_record"] += 1
            continue
        statuses["ok"] += 1
        pairs[example_id] = (set(reference), {item.label_id for item in assessment.relationships})

    result = {
        "target_controls": len(targets), "started_controls": len(set(targets) & started),
        "valid_assessments": len(pairs), "coverage": ratio(len(pairs), len(targets)),
        "statuses": dict(statuses), **summarize_inference(responses),
        "agreement": score(list(pairs.values()), universe),
    }
    if development or training_references is not None:
        all_truth = {example_id: set(references[example_id]) for example_id in targets}
        comparator_truth = list(all_truth.values()) if compare_all_targets else [truth for truth, _ in pairs.values()]
        if training_references is None:
            training = {example_id: set(labels) for example_id, labels in references.items()}
            frequency_name = "leave_one_out_frequency"
            frequency_pairs = [
                (truth, fit_frequency_comparator([labels for key, labels in training.items() if key != example_id]))
                for example_id, (truth, _) in pairs.items()
            ]
        else:
            if set(targets) & training_references.keys():
                raise ValueError("frequency training controls overlap evaluation controls")
            common_labels = fit_frequency_comparator([set(labels) for labels in training_references.values()])
            frequency_name = "development_frequency"
            frequency_pairs = [(truth, common_labels) for truth in comparator_truth]
        exact_matches = sum(truth == prediction for truth, prediction in pairs.values())
        positives = sum(map(len, all_truth.values()))
        agreement = result["agreement"]
        tp, fp = agreement["tp"], agreement["fp"]
        missed = sum(len(truth) for key, truth in all_truth.items() if key not in pairs)
        total_fn = agreement["fn"] + missed
        reused = [row for row in responses if row.get("event") == "assessment_reused"]
        fresh = [row for row in responses if row.get("event") != "assessment_reused"]
        fresh_pairs = [pair for key, pair in pairs.items() if finished[key].get("event") != "assessment_reused"]
        result.update(
            failure_rate=ratio(len(targets) - len(pairs), len(targets)),
            exact_set_agreement_valid=ratio(exact_matches, len(pairs)),
            mean_predicted_labels_valid=ratio(sum(len(prediction) for _, prediction in pairs.values()), len(pairs)),
            reference={
                "positive_pairs": positives, "candidate_pairs": len(targets) * len(universe),
                "positive_prevalence": ratio(positives, len(targets) * len(universe)),
                "mean_labels_per_control": ratio(positives, len(targets)),
            },
            failure_inclusive={
                "missed_reference_positives_from_failures": missed,
                "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + total_fn),
                "micro_f1": ratio(2 * tp, 2 * tp + fp + total_fn),
                "exact_set_agreement": ratio(exact_matches, len(targets)),
                "mean_jaccard": ratio(len(pairs), len(targets)) * (agreement["mean_jaccard"] or 0.0) if targets else None,
            },
            reused_assessments=len(reused), new_provider_work=summarize_inference(fresh),
            new_controls_agreement={"scored_controls": len(fresh_pairs), **score(fresh_pairs, universe)},
            comparators={
                "scored_controls": len(comparator_truth),
                "all_negative": score([(truth, set()) for truth in comparator_truth], universe),
                frequency_name: score(frequency_pairs, universe),
            },
        )
    return result


def load_references(data_dir: Path, split: dict, name: Literal["development", "validation", "test"]) -> dict:
    if name not in ("development", "validation", "test"):
        raise ValueError("unknown reference split")
    source_manifest = json.loads((data_dir / "manifests" / "sources.json").read_text(encoding="utf-8"))
    label_manifest = json.loads((data_dir / "labels" / "manifest.json").read_text(encoding="utf-8"))
    reference = json.loads((data_dir / "labels" / f"{name}.json").read_text(encoding="utf-8"))
    if (reference["split_sha256"] != json_hash(split)
        or reference["mapping_sha256"] != source_manifest["sources"]["SL3_mappings.xlsx"]["sha256"]
        or json_hash(reference) != label_manifest[name]
        or set(reference["labels"]) != set(split[name])):
        raise ValueError(f"reference provenance does not match the frozen {name} split and workbook")
    return reference


def load_development_references(data_dir: Path, split: dict) -> dict:
    return load_references(data_dir, split, "development")


def evaluate(root: Path, data_dir: Path, run_id: str, limit: int | None = None) -> dict:
    path = run_path(root, run_id)
    meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    provenance = meta.get("provenance") or {}
    split_name = {"sl3-direct-smoke": "smoke", "sl3-direct-development": "development",
                  "sl3-direct-validation": "validation", "sl3-direct-test": "test"}.get(provenance.get("experiment"))
    if split_name is None:
        raise ValueError("evaluation requires an SL3 baseline run")
    development = split_name == "development"
    validation = split_name == "validation"
    test = split_name == "test"
    if test and limit is not None:
        raise ValueError("held-out evaluation uses the full frozen test split")
    schemas = {schema.__name__: schema for schema in (Assessment, EvidenceAssessment)}
    assessment_schema = schemas.get(provenance.get("response_schema", Assessment.__name__))
    if assessment_schema is None:
        raise ValueError("run uses an unrecognized assessment schema")
    instructions = provenance.get("prompt_instructions")
    if instructions is None and meta["prompt_version"] == "sl3-direct-v1":
        instructions = SL3_DIRECT_V1_INSTRUCTIONS
    if not isinstance(instructions, str) or provenance["prompt_sha256"] != json_hash({
        "instructions": instructions, "schema": assessment_schema.model_json_schema(),
    }):
        raise ValueError("run prompt or schema does not match the recorded fingerprint")

    benchmark, split = load_public_inputs(data_dir)
    context = benchmark.context.model_dump(mode="json")
    context_sha = json_hash(context)
    split_sha = json_hash(split)
    smoke = split["smoke"]
    targets = split[split_name]
    if (provenance["smoke_example_ids"] != smoke or provenance["split_sha256"] != split_sha
        or provenance["public_benchmark_sha256"] != json_hash(benchmark.model_dump(mode="json"))
        or provenance["context_sha256"] != context_sha):
        raise ValueError("run provenance does not match the frozen benchmark and split")
    if split_name != "smoke" and provenance["target_example_ids"] != targets:
        raise ValueError(f"run target IDs do not match the frozen {split_name} split")
    events = read_events(path) if not test or (path / "events.jsonl").exists() else []
    started, finished = assessment_events(events, targets)
    for row in events:
        if row["event"] == "assessment_reused" and (
            not development or row["example_id"] not in smoke
            or row["source_run_id"] != provenance["reused_smoke_run_id"]
        ):
            raise ValueError("a reused assessment does not match its recorded smoke source")
    input_mode = meta["config"].get("control_input_mode", "base_only")
    controls, input_provenance = prepare_control_inputs(benchmark, data_dir, input_mode)
    if any(provenance.get(key) != value for key, value in input_provenance.items()):
        raise ValueError("run enhancement inputs do not match the frozen bundle artifact")
    check_logged_inputs(events, controls, context, context_sha, instructions=instructions)

    if test:
        from .phase4 import verify_completed_run

        protocol = verify_completed_run(root, meta, events, targets, finished)

    reference_name = split_name if validation or test else "development"
    reference = load_references(data_dir, split, reference_name)
    reference_sha = json_hash(reference)
    training_reference = load_development_references(data_dir, split) if validation or test else None
    if test and (reference_sha != protocol["reference_sha256"]["test"]
                 or reference["mapping_sha256"] != protocol["mapping_sha256"]
                 or json_hash(training_reference) != protocol["reference_sha256"]["development"]):
        raise ValueError("held-out evaluation references changed after the protocol freeze")

    limit = len(targets) if limit is None else limit
    result = {
        "run_id": run_id, "mode": meta["mode"], "model_requested": meta["model"],
        "config_sha256": meta["config_sha256"], "prompt_version": meta["prompt_version"],
        "context_sha256": context_sha, "appendix_sha256": provenance["appendix_sha256"],
        "mapping_sha256": reference["mapping_sha256"], f"{reference_name}_reference_sha256": reference_sha,
        **aggregate(targets[:limit], started, finished, reference["labels"], benchmark,
                    development=development, controls=controls, assessment_schema=assessment_schema,
                    training_references=training_reference["labels"] if training_reference else None,
                    compare_all_targets=test),
        **input_provenance,
    }
    if split_name != "smoke":
        result.update(split=split_name, reused_smoke_run_id=provenance["reused_smoke_run_id"])
    if training_reference is not None:
        result["frequency_training_reference_sha256"] = json_hash(training_reference)
    if test:
        result["protocol_sha256"] = provenance["protocol_sha256"]
        result["primary_metric"] = protocol["primary_metric"]
    report_path = path / f"metrics-{limit}-{json_hash(result)[:12]}.json"
    write_json(report_path, result)
    return {**result, "report": str(report_path.relative_to(root))}
