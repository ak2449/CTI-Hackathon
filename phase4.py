import json
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Literal

from .baseline import INSTRUCTIONS, PROMPT_VERSION, build_messages, load_public_inputs, run_baseline
from .config import RunConfig
from .provider import request_payload
from .run_log import held_out_run_id, read_json, run_path, single_attempts_completed
from .schemas import EvidenceAssessment, json_hash, write_json


PROTOCOL_PATH = Path("reports/sl3-phase4-protocol.json")
SPLIT_COUNTS = {"development": 20, "validation": 20, "test": 100}


def public_protocol(data_dir: Path, config: RunConfig) -> dict:
    benchmark, split = load_public_inputs(data_dir)
    controls = {control.example_id: control for control in benchmark.controls}
    split_ids = [key for name in SPLIT_COUNTS for key in split[name]]
    if (any(len(split[name]) != count for name, count in SPLIT_COUNTS.items())
            or len(split_ids) != len(set(split_ids)) or set(split_ids) != controls.keys()):
        raise ValueError("held-out protocol requires disjoint frozen 20/20/100 splits covering the public controls")
    context = benchmark.context.model_dump(mode="json")
    schema = EvidenceAssessment.model_json_schema()
    payloads = [request_payload(build_messages(controls[key], context), EvidenceAssessment, config)
                for key in split["test"]]
    peak_bytes = max(len(json.dumps(payload)) for payload in payloads)
    if config.provider.max_request_bytes is None or peak_bytes > config.provider.max_request_bytes:
        raise ValueError("a held-out request exceeds the configured size cap")
    if (config.control_input_mode != "base_only" or config.provider.max_retries != 0
            or config.max_requests != len(payloads)
            or len(payloads) * config.provider.reservation_usd > config.max_reserved_cost_usd):
        raise ValueError("held-out protocol requires base controls and a budget for one attempt per control")
    return {
        "config": config.model_dump(mode="json"),
        "control_input_mode": config.control_input_mode,
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": json_hash({"instructions": INSTRUCTIONS, "schema": schema}),
        "prompt_instructions": INSTRUCTIONS,
        "response_schema": schema,
        "context_sha256": json_hash(context),
        "context_version": benchmark.context.version,
        "public_benchmark_sha256": json_hash(benchmark.model_dump(mode="json")),
        "split_sha256": json_hash(split),
        "split_counts": SPLIT_COUNTS,
        "test_ids_sha256": json_hash(split["test"]),
        "test_request_payloads_sha256": json_hash(payloads),
        "largest_request_bytes": peak_bytes,
    }


def freeze_protocol(root: Path, data_dir: Path, config: RunConfig, validation_id: str) -> dict:
    from .evaluate import evaluate

    protocol = public_protocol(data_dir, config)
    validation = read_json(run_path(root, validation_id) / "metadata.json")
    before = validation["config"]["provider"].copy()
    after = protocol["config"]["provider"].copy()
    for settings in (before, after):
        settings.pop("concurrency")
    public_keys = ("prompt_sha256", "context_sha256", "public_benchmark_sha256", "split_sha256")
    if (validation["mode"] != "live" or validation["prompt_version"] != PROMPT_VERSION
            or validation["config"].get("control_input_mode", "base_only") != config.control_input_mode
            or validation["provenance"]["experiment"] != "sl3-direct-validation" or before != after
            or any(validation["provenance"][key] != protocol[key] for key in public_keys)):
        raise ValueError("held-out inference settings and inputs must match the live validation run")
    metrics = evaluate(root, data_dir, validation_id)
    if metrics["valid_assessments"] != SPLIT_COUNTS["validation"] or metrics["provider_attempts"] != SPLIT_COUNTS["validation"]:
        raise ValueError("freeze requires a complete single-attempt validation run")
    labels = read_json(data_dir / "labels" / "manifest.json")
    path = root / PROTOCOL_PATH
    frozen_at = read_json(path)["frozen_at_utc"] if path.exists() else datetime.now(UTC).isoformat()
    protocol.update(
        protocol_version="sl3-phase4-v1", validation_run_id=validation_id, validation_report=metrics["report"],
        frozen_at_utc=frozen_at,
        reference_sha256={name: labels[name] for name in SPLIT_COUNTS}, mapping_sha256=metrics["mapping_sha256"],
        evaluator_sha256=sha256(Path(__file__).with_name("evaluate.py").read_bytes()).hexdigest(),
        primary_metric="failure_inclusive_micro_f1", starred_reference_policy="include",
        comparators={
            "all_negative": "empty prediction for every held-out control",
            "development_frequency": "top labels from development references only, up to the rounded mean development cardinality, with ascending numeric-ID tie breaks",
        },
    )
    write_json(path, protocol)
    return {"protocol": str(PROTOCOL_PATH), "protocol_sha256": json_hash(protocol),
            "target_controls": SPLIT_COUNTS["test"], "largest_request_bytes": protocol["largest_request_bytes"]}


def run_held_out(root: Path, data_dir: Path, config: RunConfig, *, mode: Literal["mock", "live"],
                 api_key: str | None) -> dict:
    protocol = read_json(root / PROTOCOL_PATH)
    if protocol["evaluator_sha256"] != sha256(Path(__file__).with_name("evaluate.py").read_bytes()).hexdigest():
        raise ValueError("the evaluator changed after the protocol freeze")
    if any(protocol.get(key) != value for key, value in public_protocol(data_dir, config).items()):
        raise ValueError("held-out inputs or configuration changed after the protocol freeze")
    if mode == "live" and not api_key:
        raise ValueError("missing API key for the held-out run")
    with held_out_run_id(root, mode, "sl3-direct-test", f".sl3-test-{mode}.lock") as resume_id:
        return run_baseline(root, data_dir, config, mode=mode, api_key=api_key, split_name="test",
                            resume_id=resume_id, protocol_sha256=json_hash(protocol))


def verify_completed_run(root: Path, meta: dict, events: list[dict], targets: list[str], finished: dict) -> dict:
    protocol = read_json(root / PROTOCOL_PATH)
    provenance = meta["provenance"]
    if (meta["mode"] != "live" or provenance["protocol_sha256"] != json_hash(protocol)
            or meta["config"] != protocol["config"] or meta["prompt_version"] != protocol["prompt_version"]
            or json_hash(targets) != protocol["test_ids_sha256"]
            or any(provenance[key] != protocol[key] for key in
                   ("prompt_sha256", "context_sha256", "public_benchmark_sha256", "split_sha256"))
            or protocol["evaluator_sha256"] != sha256(Path(__file__).with_name("evaluate.py").read_bytes()).hexdigest()):
        raise ValueError("held-out scoring requires the frozen live run and evaluator")
    if (set(finished) != set(targets) or any(row["attempt_count"] != 1 for row in finished.values())
            or not single_attempts_completed(events, len(targets))):
        raise ValueError("complete all single-attempt held-out assessments before opening test references")
    return protocol
