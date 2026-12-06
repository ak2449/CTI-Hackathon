import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import httpx
from pydantic import Field

from .architecture import SCORE_RUBRIC
from .config import RunConfig
from .provider import Message, mock_completion, provider_session, request_payload
from .public_inputs import development_batch
from .run_log import read_events, read_json, run_path, run_writer
from .schemas import Record, canonical_json, json_hash, write_json


PROMPT_VERSION = "sl3-vector-first-v1"
INSTRUCTIONS = f"""On a scale from 0 to 10, how relevant is each control to this attack vector?

{SCORE_RUBRIC}

Assess each supplied control independently using its own passages and the attack
vector definition. Copy the vector ID as `label_id`. Return one assessment per
supplied `example_id`, including a score of 0 when appropriate. Each assessment
requires the integer `score` and one concise justification."""
BINARY_PROMPT_VERSION = "sl3-vector-first-binary-v1"
BINARY_INSTRUCTIONS = """For this attack vector, decide which of the supplied development controls address it.

Assess each control independently using its own passages and the supplied RAND
definition. Set `relevant` to true when the control supports a meaningful indirect
or stronger defensive contribution. Set it to false when the connection is weak,
highly indirect, or absent.

Copy the vector ID as `label_id`. Return one explicit true or false decision and
one concise justification for each of the 20 supplied `example_id` values."""
DecisionMode = Literal["score", "binary"]


class ControlScore(Record):
    example_id: str
    score: int = Field(ge=0, le=10)
    justification: str


class VectorAssessment(Record):
    label_id: str
    assessments: list[ControlScore]


class ControlDecision(Record):
    example_id: str
    relevant: bool
    justification: str


class VectorDecisions(Record):
    label_id: str
    assessments: list[ControlDecision] = Field(min_length=20, max_length=20)


ASSESSMENT_FORMATS = {
    "score": (PROMPT_VERSION, INSTRUCTIONS, VectorAssessment, "sl3-vector-first-development"),
    "binary": (BINARY_PROMPT_VERSION, BINARY_INSTRUCTIONS, VectorDecisions, "sl3-vector-first-binary-development"),
}


def prepare_requests(root: Path, data_dir: Path, *, decision_mode: DecisionMode = "score") -> tuple[dict, dict[str, list[Message]]]:
    batch, control_batch, vectors = development_batch(root, data_dir)
    _, instructions, schema, experiment = ASSESSMENT_FORMATS[decision_mode]
    messages = {
        vector["id"]: [{"role": "user", "content": f"{instructions}\n\n" + canonical_json({
            "attack_vector": vector, "controls": control_batch,
        })}]
        for vector in vectors
    }
    provenance = {
        "experiment": experiment, **batch,
        "prompt_instructions": instructions, "response_schema": schema.model_json_schema(),
    }
    return provenance, messages


def preview_vector(root: Path, data_dir: Path, label_id: str, *, decision_mode: DecisionMode = "score") -> dict:
    _, messages = prepare_requests(root, data_dir, decision_mode=decision_mode)
    if label_id not in messages:
        raise ValueError(f"unknown attack vector ID: {label_id}")
    return {"prompt_version": ASSESSMENT_FORMATS[decision_mode][0], "messages": messages[label_id]}


def assessment_error(assessment: VectorAssessment | VectorDecisions, label_id: str, targets: list[str]) -> str | None:
    if assessment.label_id != label_id:
        return "label_id_mismatch"
    if Counter(row.example_id for row in assessment.assessments) != Counter(targets):
        return "control_ids_mismatch"
    if any(not row.justification.strip() for row in assessment.assessments):
        return "empty_justification"
    return None


def mock_reply(request: httpx.Request) -> httpx.Response:
    payload = json.loads(request.content)
    message = payload["messages"][0]["content"]
    public = json.loads(message.rsplit("\n\n", 1)[1])
    binary = payload["response_format"]["json_schema"]["name"] == VectorDecisions.__name__
    rating = {"relevant": False} if binary else {"score": 0}
    output = {
        "label_id": public["attack_vector"]["id"],
        "assessments": [{"example_id": row["example_id"], **rating, "justification": "Fixture."}
                        for row in public["controls"]],
    }
    return mock_completion("sl3-mock", json.dumps(output))


def vector_events(events: list[dict], messages: dict[str, list[Message]]) -> tuple[set[str], dict[str, dict]]:
    started, finished = set(), {}
    for row in events:
        if row["event"] == "vector_started":
            label_id = row["label_id"]
            if (label_id in started or label_id not in messages
                    or row["message_sha256"] != json_hash(messages[label_id])):
                raise ValueError("duplicate or changed vector request")
            started.add(label_id)
        elif row["event"] == "vector_finished":
            label_id = row["label_id"]
            if label_id not in started or label_id in finished:
                raise ValueError("unexpected or duplicate vector result")
            finished[label_id] = row
    return started, finished


def run_vector_first(root: Path, data_dir: Path, config: RunConfig, *, mode: Literal["mock", "live"],
                     api_key: str | None, through: Literal["one", "all"], resume_id: str | None = None,
                     decision_mode: DecisionMode = "score", candidate_id: str | None = None) -> dict:
    if through == "all" and resume_id is None:
        raise ValueError("start with one vector before expanding")
    version, _, schema, _ = ASSESSMENT_FORMATS[decision_mode]
    provenance, messages = prepare_requests(root, data_dir, decision_mode=decision_mode)
    provider = config.provider
    if mode == "live" and not api_key:
        raise ValueError("missing API key for the vector-first run")
    if (config.control_input_mode != "base_only" or provider.max_retries or config.max_requests != len(messages)
            or config.max_reserved_cost_usd < len(messages) * provider.reservation_usd):
        raise ValueError("vector-first budget must cover one attempt per vector using base controls")
    largest_request = max(len(json.dumps(request_payload(message, schema, config))) for message in messages.values())
    if provider.max_request_bytes is None or largest_request > provider.max_request_bytes:
        raise ValueError("a vector-first request exceeds the configured byte cap")
    provenance["largest_request_bytes"] = largest_request
    labels = provenance["target_label_ids"]
    targets = provenance["target_example_ids"]
    if candidate_id is None and resume_id is not None:
        previous = read_json(run_path(root, resume_id) / "metadata.json")
        candidate_id = previous["provenance"].get("pilot_label_id")
    if candidate_id is not None:
        if candidate_id not in messages:
            raise ValueError(f"unknown attack vector ID: {candidate_id}")
        provenance["pilot_label_id"] = candidate_id
    pilot = labels[0] if candidate_id is None else candidate_id
    decision_file = None
    with run_writer(root, config, mode=mode, prompt_version=version, provenance=provenance,
                    secret=api_key, resume_id=resume_id) as run:
        started, finished = vector_events(read_events(run.path, missing_ok=True), messages)
        if through == "all" and finished.get(pilot, {}).get("status") != "ok":
            raise ValueError("complete the pilot vector before expanding")
        planned = [pilot] if through == "one" else labels
        pending = [label for label in planned if label not in started]
        with provider_session(run, mock_reply, api_key=api_key) as session:

            def assess(label: str) -> tuple[str, dict]:
                run.record("vector_started", label_id=label, message_sha256=json_hash(messages[label]))
                response = session.generate(messages[label], schema, config)
                assessment = None
                status, error = response.status, response.error_code or response.budget_block
                if status == "ok":
                    parsed = schema.model_validate(response.parsed_output)
                    error = assessment_error(parsed, label, targets)
                    if error:
                        status = "invalid_assessment"
                    else:
                        assessment = parsed.model_dump(mode="json")
                row = {"label_id": label, "assessment": assessment, "status": status, "error_code": error,
                       **response.model_dump(mode="json", include={"attempt_count", "retry_count", "latency_ms",
                                                                  "returned_model", "estimated_cost_usd", "usage"})}
                run.record("vector_finished", **row)
                return label, row

            if pending:
                with ThreadPoolExecutor(max_workers=provider.concurrency) as executor:
                    finished.update(executor.map(assess, pending))
        if decision_mode == "binary" and through == "one" and finished.get(pilot, {}).get("status") == "ok":
            decision_file = run.path / "pilot-decisions.json"
            write_json(decision_file, finished[pilot]["assessment"])
    statuses = Counter(finished.get(label, {}).get("status", "interrupted" if label in started else "missing")
                       for label in planned)
    result = {"run_id": run.run_id, "target_controls": len(targets), "planned_requests": len(planned),
              "valid_requests": statuses["ok"], "statuses": dict(statuses), "largest_request_bytes": largest_request}
    outcome_count = statuses["ok"] * len(targets)
    if decision_mode == "score":
        result["valid_scores"] = outcome_count
    else:
        result["valid_decisions"] = outcome_count
    if decision_file is not None:
        result["decisions"] = str(decision_file.relative_to(root))
    return result
