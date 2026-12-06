import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from typing import Literal, Sequence

import httpx
import yaml
from pydantic import Field

from .baseline import INSTRUCTIONS, PROMPT_VERSION, build_messages, control_message
from .config import RunConfig, load_config
from .ingest import APPENDIX, CONTROLS, TAXONOMY, build_context, read_controls, read_taxonomy
from .provider import Message, mock_completion, provider_session, request_payload
from .public_inputs import INPUTS_PATH, load_frozen_public_inputs, load_public_inputs, public_fingerprints
from .run_log import read_events, read_json, run_path, run_writer
from .schemas import (Control, EvidenceAssessment, EvidenceRelationship, Record, ScoreProjection,
                      check_assessment, json_hash, write_json)


RUBRIC, _ = INSTRUCTIONS.split("\n\nCheck all candidates", 1)
RUBRIC += "\n\nWhere two labels overlap, apply each RAND definition independently and retain both when the evidence supports each one."
DECISION_INSTRUCTIONS = """For each requested classification, return the exact candidate ID in `label_id`, a
boolean `relevant`, and one concise sentence justifying the decision from the
supplied control and RAND definition. Cite the nonempty control passage IDs in
`evidence_ids` when they support the decision. A positive decision requires at
least one citation. A negative decision may use an empty citation list. Copy
the example ID exactly."""
EXHAUSTIVE_INSTRUCTIONS = f"""{RUBRIC}

Classify every candidate in the supplied catalogue. Return an `assessments` list
with exactly one decision per candidate, including every negative decision.

{DECISION_INSTRUCTIONS}"""
EXHAUSTIVE_VERSION = "sl3-exhaustive-v1"
PAIRWISE_V1_INSTRUCTIONS = f"""{RUBRIC}

Classify only the requested candidate in the supplied catalogue. Return exactly
one result in `decision`, including when the answer is negative.

{DECISION_INSTRUCTIONS}

Requested candidate ID: {{candidate_id}}"""
PAIRWISE_V1_VERSION = "sl3-pairwise-v1"
PAIRWISE_V2_INSTRUCTIONS = """Does this control address this attack vector in any capacity?

A direct, partial, or indirect defensive contribution supported by the control counts.
Return one decision. Copy `example_id` and the attack vector ID (as `label_id`).
Set `relevant` to true or false and give one concise justification. Cite supporting
control passage IDs in `evidence_ids` for a yes decision."""
PAIRWISE_V2_VERSION = "sl3-pairwise-v2"
SCORE_RUBRIC = """Assign one integer score using the rubric below.
0    No identifiable defensive relationship
1–2  Weak or highly indirect relationship
3–4  Indirect but meaningful defensive contribution
5–6  Addresses a specific aspect of the attack vector
7–8  Directly addresses a substantial aspect of the attack vector
9–10 Directly and comprehensively addresses the attack mechanism"""
PAIRWISE_INSTRUCTIONS = f"""On a scale from 0 to 10, how relevant is this control to this attack vector?

{SCORE_RUBRIC}

Use the supplied control and attack vector definition. Copy `example_id` and the
attack vector ID (as `label_id`). Return the integer `score` and one concise
justification."""
PAIRWISE_V3_INSTRUCTIONS = PAIRWISE_INSTRUCTIONS + """ For a score above 0, cite the supporting nonempty control passage
IDs in `evidence_ids`. Use an empty citation list when the control offers no support."""
PAIRWISE_V3_VERSION = "sl3-pairwise-v3"
PAIRWISE_VERSION = "sl3-pairwise-v4"
SCORE_THRESHOLDS = range(1, 11)
Architecture = Literal["exhaustive", "pairwise"]
ArchitectureSplit = Literal["smoke", "development", "validation", "test"]
Job = tuple[str, str | None]


class CandidateDecision(Record):
    label_id: str
    relevant: bool
    evidence_ids: list[str]
    justification: str


class ExhaustiveAssessment(Record):
    example_id: str
    assessments: list[CandidateDecision]


class PairAssessment(Record):
    example_id: str
    decision: CandidateDecision


class ScoredDecision(Record):
    label_id: str
    score: int = Field(ge=0, le=10)
    evidence_ids: list[str]
    justification: str


class ScoredPairAssessment(Record):
    example_id: str
    decision: ScoredDecision


class NumericDecision(Record):
    label_id: str
    score: int = Field(ge=0, le=10)
    justification: str


class NumericPairAssessment(Record):
    example_id: str
    decision: NumericDecision


Decision = CandidateDecision | ScoredDecision | NumericDecision


ARCHITECTURES = {
    "exhaustive": (EXHAUSTIVE_VERSION, EXHAUSTIVE_INSTRUCTIONS, ExhaustiveAssessment),
    "pairwise": (PAIRWISE_VERSION, PAIRWISE_INSTRUCTIONS, NumericPairAssessment),
}
ARCHIVED_PAIRWISE = {
    PAIRWISE_V1_VERSION: (PAIRWISE_V1_VERSION, PAIRWISE_V1_INSTRUCTIONS, PairAssessment),
    PAIRWISE_V2_VERSION: (PAIRWISE_V2_VERSION, PAIRWISE_V2_INSTRUCTIONS, PairAssessment),
    PAIRWISE_V3_VERSION: (PAIRWISE_V3_VERSION, PAIRWISE_V3_INSTRUCTIONS, ScoredPairAssessment),
}


def decision_spec(architecture: Architecture, saved_version: str | None = None):
    if architecture == "pairwise" and saved_version in ARCHIVED_PAIRWISE:
        return ARCHIVED_PAIRWISE[saved_version]
    return ARCHITECTURES[architecture]


def provider_signature(config: RunConfig) -> dict:
    return config.provider.model_dump(mode="json", exclude={"max_output_tokens", "max_request_bytes", "concurrency"})


def freeze_inputs(root: Path, data_dir: Path) -> dict:
    benchmark, split = load_public_inputs(data_dir)
    raw = {name: (data_dir / "raw" / name).read_bytes() for name in (CONTROLS, TAXONOMY, APPENDIX)}
    template = (root / "configs/rand-appendix-a.yaml").read_bytes()
    hashes = {name: sha256(content).hexdigest() for name, content in raw.items()}
    taxonomy = read_taxonomy(raw[TAXONOMY])
    controls, _ = read_controls(raw[CONTROLS])
    context, _ = build_context(raw[APPENDIX], taxonomy, yaml.safe_load(template))
    if (hashes[CONTROLS] != benchmark.controls_sha256 or hashes[TAXONOMY] != benchmark.taxonomy_sha256
            or controls != benchmark.controls or context != benchmark.context or len(controls) != 140
            or len(taxonomy) != 31):
        raise ValueError("public SL3 snapshot differs from its source inputs")
    partitions = [key for name in ("development", "validation", "test") for key in split[name]]
    if ([len(split[name]) for name in ("development", "validation", "test")] != [20, 20, 100]
            or len(set(partitions)) != 140 or set(partitions) != {control.example_id for control in controls}):
        raise ValueError("invalid frozen SL3 split")
    direct_config = load_config(root / "configs/sl3-smoke-terra-medium.yaml")
    inputs = {
        **public_fingerprints(data_dir, benchmark, split), "source_sha256": hashes,
        "context_yaml_sha256": sha256(template).hexdigest(), "control_input_mode": "base_only",
        "provider_signature": provider_signature(direct_config), "direct_prompt_version": PROMPT_VERSION,
        "direct_prompt_sha256": json_hash({"instructions": INSTRUCTIONS, "schema": EvidenceAssessment.model_json_schema()}),
        "relevance_rubric_sha256": json_hash(RUBRIC),
    }
    write_json(root / INPUTS_PATH, inputs)
    return {"inputs": str(INPUTS_PATH), "inputs_sha256": json_hash(inputs), "controls": len(split["smoke"])}


def checked_inputs(root: Path, data_dir: Path, config: RunConfig, *, split_name: ArchitectureSplit = "smoke"):
    benchmark, split, inputs = load_frozen_public_inputs(root, data_dir)
    if config.control_input_mode != inputs["control_input_mode"] or json_hash(RUBRIC) != inputs["relevance_rubric_sha256"]:
        raise ValueError("control scope or rubric differs from the frozen comparison")
    if split_name == "smoke" and provider_signature(config) != inputs["provider_signature"]:
        raise ValueError("provider settings differ from the frozen smoke comparison")
    return benchmark, split, inputs


def decisions_error(example_id: str, decisions: Sequence[Decision], control: Control,
                    candidates: list[str]) -> str | None:
    if example_id != control.example_id:
        return "example_id_mismatch"
    ids = [decision.label_id for decision in decisions]
    if len(ids) != len(set(ids)):
        return "duplicate_label_id"
    if set(ids) - set(candidates):
        return "unexpected_label_id"
    if set(candidates) - set(ids):
        return "missing_label_id"
    allowed = {key for key, text in control.passages.items() if text and text.strip()}
    for decision in decisions:
        if not isinstance(decision, NumericDecision):
            cited = set(decision.evidence_ids)
            needs_evidence = decision.score > 0 if isinstance(decision, ScoredDecision) else decision.relevant
            if cited - allowed or len(cited) != len(decision.evidence_ids) or (needs_evidence and not cited):
                return "invalid_evidence_ids"
        if not decision.justification.strip():
            return "empty_justification"
    return None


def project_assessment(control: Control, decisions: Sequence[Decision],
                       candidates: list[str], *, threshold: int = 1) -> EvidenceAssessment:
    error = decisions_error(control.example_id, decisions, control, candidates)
    if error:
        raise ValueError(error)
    by_id = {decision.label_id: decision for decision in decisions}
    positives = {
        decision.label_id for decision in decisions
        if (decision.relevant if isinstance(decision, CandidateDecision) else decision.score >= threshold)
    }
    projection = ScoreProjection if any(isinstance(decision, NumericDecision) for decision in decisions) else EvidenceAssessment
    assessment = projection(example_id=control.example_id, relationships=[
        EvidenceRelationship(label_id=label, evidence_ids=getattr(by_id[label], "evidence_ids", []))
        for label in candidates if label in positives
    ])
    if check_assessment(assessment, control, set(candidates)):
        raise ValueError("projected prediction failed baseline validation")
    return assessment


def decision_messages(control: Control, context: dict, candidate_id: str | None,
                      *, version: str | None = None) -> list[Message]:
    if candidate_id is None:
        return build_messages(control, context, instructions=EXHAUSTIVE_INSTRUCTIONS)
    if version == PAIRWISE_V1_VERSION:
        instructions = PAIRWISE_V1_INSTRUCTIONS.format(candidate_id=json.dumps(candidate_id))
        return build_messages(control, context, instructions=instructions)
    candidate = next((item for item in context["candidates"] if item["id"] == candidate_id), None)
    if candidate is None:
        raise ValueError(f"unknown attack vector ID: {candidate_id}")
    _, instructions, _ = decision_spec("pairwise", version)
    vector = {key: candidate[key] for key in ("id", "name", "definition")}
    return control_message(control, instructions, attack_vector=vector)


def preview_pair(data_dir: Path, example_id: str | None, candidate_id: str) -> dict:
    benchmark, split = load_public_inputs(data_dir)
    key = split["smoke"][0] if example_id is None else example_id
    control = next((control for control in benchmark.controls if control.example_id == key), None)
    if control is None:
        raise ValueError(f"unknown example ID: {key}")
    context = benchmark.context.model_dump(mode="json")
    return {"prompt_version": PAIRWISE_VERSION, "messages": decision_messages(control, context, candidate_id)}


def mock_decision_reply(request: httpx.Request) -> httpx.Response:
    payload = json.loads(request.content)
    instructions, message = payload["messages"][0]["content"].rsplit("\n\n", 1)
    public = json.loads(message)
    schema_name = payload["response_format"]["json_schema"]["name"]
    scored = schema_name in (ScoredPairAssessment.__name__, NumericPairAssessment.__name__)
    pairwise = scored or schema_name == PairAssessment.__name__
    if pairwise:
        candidate = public.get("attack_vector")
        selected = candidate["id"] if candidate else json.loads(instructions.rsplit("\nRequested candidate ID: ", 1)[1])
        ids = [selected]
    else:
        ids = [candidate["id"] for candidate in public["rand_appendix_a"]["candidates"]]
    rating = {"score": 0} if scored else {"relevant": False}
    citations = {} if schema_name == NumericPairAssessment.__name__ else {"evidence_ids": []}
    decisions = [{"label_id": label, **rating, **citations,
                  "justification": "No supporting passage in the fixture."} for label in ids]
    result = {"decision": decisions[0]} if pairwise else {"assessments": decisions}
    output = {"example_id": public["example_id"], **result}
    return mock_completion("sl3-mock", json.dumps(output))


def request_key(meta: dict, job: Job) -> str:
    return json_hash([meta["run_id"], meta["config_sha256"], meta["prompt_version"],
                      meta["provenance"]["inputs_sha256"], *job])


def decision_events(events: list[dict], meta: dict, messages: dict[Job, list]) -> tuple[set[Job], dict[Job, dict]]:
    started, finished = set(), {}
    for row in events:
        if row["event"] not in ("decision_started", "decision_finished"):
            continue
        job = row["example_id"], row["candidate_id"]
        if job not in messages or row["request_key_sha256"] != request_key(meta, job):
            raise ValueError("decision journal has an unexpected request key")
        if row["event"] == "decision_started":
            if job in started or row["message_sha256"] != json_hash(messages[job]):
                raise ValueError("duplicate or changed decision request")
            started.add(job)
        else:
            if job not in started or job in finished:
                raise ValueError("unexpected or duplicate decision result")
            finished[job] = row
    return started, finished


def work_items(targets: list[str], candidates: list[str], pairwise: bool) -> list[Job]:
    return [(key, label) for key in targets for label in candidates] if pairwise else [(key, None) for key in targets]


def assessment_records(controls: dict[str, Control], candidates: list[str], started: set[Job],
                       finished: dict[Job, dict], pairwise: bool, *,
                       threshold: int | None = None,
                       scored_schema: type[ScoredDecision] | type[NumericDecision] = NumericDecision) -> tuple[set[str], dict[str, dict]]:
    started_controls = {key for key, _ in started}
    records = {}
    decision_schema = CandidateDecision if threshold is None else scored_schema
    minimum_score = 1 if threshold is None else threshold
    if type(minimum_score) is not int or minimum_score not in SCORE_THRESHOLDS:
        raise ValueError("the minimum mapping score must be an integer from 1 to 10")
    for key in started_controls:
        jobs = work_items([key], candidates, pairwise)
        rows = [finished[job] for job in jobs if job in finished]
        if not rows:
            continue
        status, assessment = "incomplete_decisions", None
        if len(rows) == len(jobs) and all(row["status"] == "ok" for row in rows):
            decisions = [decision_schema.model_validate(item) for row in rows for item in row["decisions"]]
            assessment = project_assessment(controls[key], decisions, candidates,
                                            threshold=minimum_score).model_dump(mode="json")
            status = "ok"
        records[key] = {"example_id": key, "status": status, "assessment": assessment,
                        "attempt_count": sum(row["attempt_count"] for row in rows),
                        "latency_ms": sum(row["latency_ms"] for row in rows)}
    return started_controls, records


def run_decisions(root: Path, data_dir: Path, config: RunConfig, *, mode: Literal["mock", "live"],
                  api_key: str | None, through: str, resume_id: str | None = None,
                  architecture: Architecture = "exhaustive", split_name: ArchitectureSplit = "smoke",
                  protocol_sha256: str | None = None) -> dict:
    if split_name not in ("smoke", "development", "validation", "test"):
        raise ValueError("unsupported architecture split")
    if split_name == "test" and (protocol_sha256 is None or architecture != "pairwise" or through != "all"):
        raise ValueError("held-out pairwise inference requires a frozen protocol and the full split")
    benchmark, split, inputs = checked_inputs(root, data_dir, config, split_name=split_name)
    targets = split[split_name]
    candidate_ids = inputs["candidate_ids"]
    pairwise = architecture == "pairwise"
    jobs = work_items(targets, candidate_ids, pairwise)
    one_control = len(candidate_ids) if pairwise else 1
    stages = {"one": one_control, "five": 5 * one_control, "all": len(jobs)}
    if pairwise:
        stages["pair"] = 1
    if through not in stages:
        raise ValueError("the pair stage applies only to pairwise classification")
    frontier = stages[through]
    if mode == "live" and not api_key:
        raise ValueError("missing API key for the architecture run")
    if config.max_requests != len(jobs) or len(jobs) * config.provider.reservation_usd > config.max_reserved_cost_usd:
        raise ValueError(f"architecture budget must cover the {len(jobs)} planned requests")
    controls = {control.example_id: control for control in benchmark.controls}
    context = benchmark.context.model_dump(mode="json")
    saved_version = None
    if resume_id is not None:
        saved_version = read_json(run_path(root, resume_id) / "metadata.json")["prompt_version"]
    version, instructions, schema = decision_spec(architecture, saved_version)
    messages = {job: decision_messages(controls[job[0]], context, job[1], version=version) for job in jobs}
    peak_bytes = max(len(json.dumps(request_payload(value, schema, config))) for value in messages.values())
    if config.provider.max_request_bytes is None or peak_bytes > config.provider.max_request_bytes:
        raise ValueError("an architecture request exceeds the configured size cap")
    provenance = {
        "experiment": f"sl3-{architecture}-{split_name}", "inputs_sha256": json_hash(inputs),
        "target_example_ids": targets, "target_candidate_count": len(candidate_ids),
        "prompt_instructions": instructions, "response_schema": schema.model_json_schema(),
        "largest_request_bytes": peak_bytes,
    }
    if protocol_sha256 is not None:
        provenance["protocol_sha256"] = protocol_sha256
    full_evaluation_split = split_name in ("validation", "test") and through == "all"
    if resume_id is None and frontier != 1 and not full_evaluation_split:
        raise ValueError("start with one live pilot before expanding")
    with run_writer(root, config, mode=mode, prompt_version=version, secret=api_key,
                    provenance=provenance, resume_id=resume_id,
                    busy_message="this architecture run already has an active writer") as run:
        meta = read_json(run.path / "metadata.json")
        events = read_events(run.path, missing_ok=True)
        started, finished = decision_events(events, meta, messages)
        pilot_count = one_control if through in ("all", "five") else 1
        if frontier > 1 and not full_evaluation_split and any(finished.get(job, {}).get("status") != "ok" for job in jobs[:pilot_count]):
            raise ValueError("expansion requires the previous pilot to complete successfully")
        pending = [job for job in jobs[:frontier] if job not in started]
        with provider_session(run, mock_decision_reply, api_key=api_key) as provider:

            def classify(job: Job) -> tuple[Job, dict]:
                key, candidate_id = job
                identity = {"example_id": key, "candidate_id": candidate_id, "request_key_sha256": request_key(meta, job)}
                run.record("decision_started", **identity, message_sha256=json_hash(messages[job]))
                response = provider.generate(messages[job], schema, config)
                status, error = response.status, response.error_code or response.budget_block
                decisions = None
                if status == "ok":
                    parsed = schema.model_validate(response.parsed_output)
                    batch = parsed.assessments if isinstance(parsed, ExhaustiveAssessment) else [parsed.decision]
                    expected = [candidate_id] if candidate_id is not None else candidate_ids
                    error = decisions_error(parsed.example_id, batch, controls[key], expected)
                    if error:
                        status = "invalid_decisions"
                    else:
                        decisions = [decision.model_dump(mode="json") for decision in batch]
                row = {**identity, "status": status, "error_code": error, "decisions": decisions,
                       "attempt_count": response.attempt_count, "retry_count": response.retry_count,
                       "latency_ms": response.latency_ms, "returned_model": response.returned_model,
                       "estimated_cost_usd": response.estimated_cost_usd,
                       "usage": response.usage.model_dump(mode="json") if response.usage else None}
                run.record("decision_finished", **row)
                return job, row

            if pending:
                with ThreadPoolExecutor(max_workers=config.provider.concurrency) as executor:
                    finished.update(executor.map(classify, pending))
    statuses = Counter(finished.get(job, {}).get("status", "interrupted" if job in started else "missing")
                       for job in jobs[:frontier])
    return {"run_id": meta["run_id"], "attempted_stage": through, "planned_requests": frontier,
            "valid_requests": statuses["ok"], "statuses": dict(statuses), "largest_request_bytes": peak_bytes}
