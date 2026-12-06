from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Literal

from .architecture import (PAIRWISE_VERSION, NumericPairAssessment, checked_inputs, decision_spec,
                           run_decisions, work_items)
from .config import RunConfig
from .run_log import held_out_run_id, read_json, run_path, single_attempts_completed
from .schemas import json_hash, write_json


PROTOCOL_PATH = Path("reports/sl3-luna-pairwise-held-out-protocol.json")
VALIDATION_CUTOFFS = (3, 5, 7, 9)
SCORING_FILES = ("architecture_eval.py", "evaluate.py", "schemas.py")


def protocol_settings(data_dir: Path, root: Path, config: RunConfig) -> dict:
    _, split, inputs = checked_inputs(root, data_dir, config, split_name="test")
    _, instructions, schema = decision_spec("pairwise")
    requests = len(split["test"]) * len(inputs["candidate_ids"])
    if (config.max_requests != requests or config.provider.max_retries
            or config.max_reserved_cost_usd < requests * config.provider.reservation_usd):
        raise ValueError("the held-out budget must cover one attempt for each frozen test pair")
    return {
        "config": config.model_dump(mode="json"), "inputs_sha256": json_hash(inputs),
        "test_ids_sha256": json_hash(split["test"]), "planned_requests": requests,
        "prompt_version": PAIRWISE_VERSION, "prompt_sha256": json_hash(instructions),
        "schema_sha256": json_hash(schema.model_json_schema()),
        "scoring_sha256": {name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                           for name in SCORING_FILES},
    }


def freeze_pairwise_protocol(root: Path, data_dir: Path, config: RunConfig, validation_run_id: str) -> dict:
    from .architecture_eval import score_thresholds

    settings = protocol_settings(data_dir, root, config)
    validation = read_json(run_path(root, validation_run_id) / "metadata.json")
    provenance = validation["provenance"]
    if (validation["mode"] != "live" or provenance["experiment"] != "sl3-pairwise-validation"
            or validation["prompt_version"] != PAIRWISE_VERSION
            or validation["config"]["provider"] != settings["config"]["provider"]
            or provenance["inputs_sha256"] != settings["inputs_sha256"]):
        raise ValueError("test settings and public inputs must match the live pairwise validation run")
    scores = score_thresholds(root, data_dir, validation_run_id, list(VALIDATION_CUTOFFS))
    if (scores["provider_attempts"] != scores["planned_requests"]
            or scores["request_statuses"].get("missing", 0) or scores["request_statuses"].get("interrupted", 0)
            or not scores["valid_assessments"]):
        raise ValueError("complete the validation requests before selecting a threshold")
    observed = [row for row in scores["thresholds"] if row["failure_inclusive"]["micro_f1"] is not None]
    if not observed:
        raise ValueError("validation micro-F1 is undefined for every candidate threshold")
    best = max(observed, key=lambda row: (row["failure_inclusive"]["micro_f1"], -row["minimum_mapping_score"]))
    labels = read_json(data_dir / "labels/manifest.json")
    path = root / PROTOCOL_PATH
    frozen_at = read_json(path)["frozen_at_utc"] if path.exists() else datetime.now(UTC).isoformat()
    protocol = {
        **settings, "protocol_version": "sl3-luna-pairwise-held-out-v1", "frozen_at_utc": frozen_at,
        "validation_run_id": validation_run_id, "validation_report": scores["report"],
        "validation_cutoffs": list(VALIDATION_CUTOFFS),
        "selection_rule": "highest validation failure-inclusive micro-F1; ties use the lower cutoff",
        "minimum_mapping_score": best["minimum_mapping_score"], "primary_metric": "failure_inclusive_micro_f1",
        "validation_reference_sha256": labels["validation"], "test_reference_sha256": labels["test"],
        "starred_reference_policy": "include",
    }
    write_json(path, protocol)
    return {**protocol, "protocol": str(PROTOCOL_PATH), "protocol_sha256": json_hash(protocol)}


def checked_protocol(root: Path, data_dir: Path, config: RunConfig) -> dict:
    protocol = read_json(root / PROTOCOL_PATH)
    if any(protocol.get(key) != value for key, value in protocol_settings(data_dir, root, config).items()):
        raise ValueError("held-out inputs, settings, or scoring code differ from the frozen protocol")
    return protocol


def run_pairwise_test(root: Path, data_dir: Path, config: RunConfig, *, mode: Literal["mock", "live"],
                      api_key: str | None) -> dict:
    protocol = checked_protocol(root, data_dir, config)
    with held_out_run_id(root, mode, "sl3-pairwise-test", f".sl3-pairwise-test-{mode}.lock",
                         label="held-out pairwise") as resume_id:
        return run_decisions(root, data_dir, config, mode=mode, api_key=api_key, through="all",
                             resume_id=resume_id, architecture="pairwise",
                             split_name="test", protocol_sha256=json_hash(protocol))


def verify_test_completion(protocol: dict, meta: dict, events: list[dict], targets: list[str],
                           candidates: list[str], observed: dict) -> None:
    provenance = meta["provenance"]
    if (meta["mode"] != "live" or meta["prompt_version"] != protocol["prompt_version"]
            or provenance.get("protocol_sha256") != json_hash(protocol)
            or provenance["target_example_ids"] != targets or json_hash(targets) != protocol["test_ids_sha256"]
            or provenance["inputs_sha256"] != protocol["inputs_sha256"]
            or provenance["response_schema"] != NumericPairAssessment.model_json_schema()):
        raise ValueError("held-out scoring requires the frozen live pairwise run")
    jobs = set(work_items(targets, candidates, pairwise=True))
    if (set(observed) != jobs or any(row["attempt_count"] != 1 for row in observed.values())
            or not single_attempts_completed(events, len(jobs))):
        raise ValueError("complete all held-out pair requests before opening test references")
