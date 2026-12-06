import json
from collections import Counter
from pathlib import Path
from typing import Literal

import httpx
from pydantic import Field

from .architecture import NumericDecision, SCORE_RUBRIC
from .config import RunConfig
from .provider import Message, mock_completion, provider_session, request_payload
from .public_inputs import development_batch
from .run_log import run_writer
from .schemas import Record, canonical_json, json_hash


PROMPT_VERSION = "sl3-exhaustive-grid-v1"
INSTRUCTIONS = f"""On a scale from 0 to 10, how relevant is each control to each attack vector?

{SCORE_RUBRIC}

Assess each control and vector independently using that control's own passages
and the selected vector definition. Return all 20 controls in the supplied order,
copying each `example_id` exactly once. For each control, return all 31 decisions
in the supplied vector order with the exact `label_id`, integer `score`, and one
concise justification per pair. Include a score of 0 when appropriate. Complete
all 620 decisions in this single response."""


class ControlAssessment(Record):
    example_id: str
    assessments: list[NumericDecision] = Field(min_length=31, max_length=31)


class ExhaustiveGrid(Record):
    controls: list[ControlAssessment] = Field(min_length=20, max_length=20)


def prepare_request(root: Path, data_dir: Path) -> tuple[dict, list[Message]]:
    batch, controls, vectors = development_batch(root, data_dir)
    provenance = {
        "experiment": "sl3-exhaustive-grid-development", **batch,
        "prompt_instructions": INSTRUCTIONS, "response_schema": ExhaustiveGrid.model_json_schema(),
    }
    public = canonical_json({"controls": controls, "attack_vectors": vectors})
    return provenance, [{"role": "user", "content": f"{INSTRUCTIONS}\n\n{public}"}]


def assessment_error(assessment: ExhaustiveGrid, targets: list[str], labels: list[str]) -> str | None:
    if Counter(row.example_id for row in assessment.controls) != Counter(targets):
        return "control_ids_mismatch"
    expected_labels = Counter(labels)
    for control in assessment.controls:
        if Counter(row.label_id for row in control.assessments) != expected_labels:
            return "label_ids_mismatch"
        if any(not row.justification.strip() for row in control.assessments):
            return "empty_justification"
    return None


def mock_reply(request: httpx.Request) -> httpx.Response:
    message = json.loads(request.content)["messages"][0]["content"]
    public = json.loads(message.rsplit("\n\n", 1)[1])
    output = {"controls": [{
        "example_id": control["example_id"],
        "assessments": [{"label_id": vector["id"], "score": 0, "justification": "Fixture."}
                        for vector in public["attack_vectors"]],
    } for control in public["controls"]]}
    return mock_completion("sl3-mock", json.dumps(output))


def run_exhaustive_grid(root: Path, data_dir: Path, config: RunConfig, *, mode: Literal["mock", "live"],
                        api_key: str | None) -> dict:
    provenance, messages = prepare_request(root, data_dir)
    provider = config.provider
    if mode == "live" and not api_key:
        raise ValueError("missing API key for the exhaustive run")
    if (config.control_input_mode != "base_only" or provider.max_retries or config.max_requests != 1
            or config.max_reserved_cost_usd < provider.reservation_usd):
        raise ValueError("the exhaustive budget must cover one attempt using base controls")
    request_bytes = len(json.dumps(request_payload(messages, ExhaustiveGrid, config)))
    if provider.max_request_bytes is None or request_bytes > provider.max_request_bytes:
        raise ValueError("the exhaustive request exceeds the configured byte cap")
    provenance["request_bytes"] = request_bytes
    with run_writer(root, config, mode=mode, prompt_version=PROMPT_VERSION, provenance=provenance,
                    secret=api_key, resume_id=None) as run:
        run.record("grid_started", message_sha256=json_hash(messages))
        with provider_session(run, mock_reply, api_key=api_key) as session:
            response = session.generate(messages, ExhaustiveGrid, config)
        assessment = None
        status, error = response.status, response.error_code or response.budget_block
        if status == "ok":
            parsed = ExhaustiveGrid.model_validate(response.parsed_output)
            error = assessment_error(parsed, provenance["target_example_ids"], provenance["target_label_ids"])
            if error:
                status = "invalid_assessment"
            else:
                assessment = parsed.model_dump(mode="json")
        run.record("grid_finished", status=status, error_code=error, assessment=assessment)
    return {"run_id": run.run_id, "status": status, "error_code": error,
            "attempt_count": response.attempt_count, "valid_scores": 620 if status == "ok" else 0,
            "request_bytes": request_bytes, "usage": response.usage.model_dump(mode="json") if response.usage else None,
            "estimated_cost_usd": response.estimated_cost_usd, "latency_ms": response.latency_ms}
