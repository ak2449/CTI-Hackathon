import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import httpx

from .config import RunConfig
from .control_inputs import prepare_control_inputs
from .provider import Message, mock_completion, provider_session
from .public_inputs import control_text, load_public_inputs
from .run_log import read_events, read_json, run_path, run_writer
from .schemas import Control, EvidenceAssessment, canonical_json, check_assessment, json_hash


PROMPT_VERSION = "sl3-direct-v4"
INSTRUCTIONS = """Assess the defensive relevance of the supplied SL3 base control to each candidate
vector using the RAND Appendix A definitions. Consider prevention, detection,
containment, and impact reduction.

Select a candidate when a supplied control passage supports both of these points:
1. A specific requirement or measure applies to the asset, activity, or condition
   described by the candidate.
2. That measure has a concrete defensive effect relevant to the candidate.

Direct, partial, and indirect contributions can qualify. For an indirect contribution,
the intermediate defensive effect must follow reasonably from the cited wording.
Omit links based on shared terminology, general security improvement, or measures
that would have to come from a separate control.

Check all candidates before finalizing. Where two labels overlap, apply each RAND
definition independently and retain both when the evidence supports each one.

For each selected candidate, return its exact ID once, cite the nonempty control
passage IDs that support the relationship. Copy the example ID exactly and
return an empty list when no candidate meets the evidence criteria."""


def control_message(control: Control, instructions: str, **context: dict) -> list[Message]:
    public_input = {
        "example_id": control.example_id,
        "control": control_text(control),
        **context,
    }
    return [{"role": "user", "content": f"{instructions}\n\n{canonical_json(public_input)}"}]


def build_messages(control: Control, context_snapshot: dict, *, instructions: str | None = None) -> list[Message]:
    prompt = INSTRUCTIONS if instructions is None else instructions
    return control_message(control, prompt, rand_appendix_a=context_snapshot)


def mock_reply(request: httpx.Request) -> httpx.Response:
    payload = json.loads(request.content)
    _, public_input = payload["messages"][-1]["content"].rsplit("\n\n", 1)
    example_id = json.loads(public_input)["example_id"]
    output = {"example_id": example_id, "relationships": []}
    return mock_completion("sl3-mock", json.dumps(output))


def assessment_events(events: list[dict], targets: list[str]) -> tuple[set[str], dict[str, dict]]:
    allowed = set(targets)
    started = set()
    finished = {}
    for row in events:
        if row["event"] in ("example_started", "assessment_reused"):
            example_id = row["example_id"]
            if example_id not in allowed or example_id in started:
                raise ValueError("unexpected or repeated example start")
            started.add(example_id)
        if row["event"] in ("assessment_finished", "assessment_reused"):
            example_id = row["example_id"]
            if example_id not in started or example_id in finished:
                raise ValueError("unexpected or repeated assessment result")
            finished[example_id] = row
    return started, finished


def check_logged_inputs(
    events: list[dict], controls: dict[str, Control], context: dict, context_hash: str, *, instructions: str | None = None,
) -> None:
    for row in events:
        if row["event"] in ("example_started", "assessment_reused"):
            message_hash = json_hash(build_messages(controls[row["example_id"]], context, instructions=instructions))
            if row["context_sha256"] != context_hash or row["message_sha256"] != message_hash:
                raise ValueError("a logged model input does not match the frozen context and prompt")


def reusable_smoke_results(
    root: Path, run_id: str, config: RunConfig, mode: str, provenance: dict,
    controls: dict[str, Control], context: dict, candidates: set[str],
) -> dict[str, dict]:
    path = run_path(root, run_id)
    metadata = read_json(path / "metadata.json")
    if (metadata["mode"] != mode or metadata["prompt_version"] != PROMPT_VERSION
            or metadata["provenance"] != provenance):
        raise ValueError("the smoke run must match the current mode, prompt, and public inputs")
    local_settings = {"concurrency", "max_request_bytes"}
    before = metadata["config"]["provider"]
    after = config.provider.model_dump(mode="json")
    if ({key: value for key, value in before.items() if key not in local_settings}
            != {key: value for key, value in after.items() if key not in local_settings}):
        raise ValueError("the smoke run must match the current provider settings")

    events = read_events(path)
    smoke = provenance["smoke_example_ids"]
    _, finished = assessment_events(events, smoke)
    check_logged_inputs(events, controls, context, provenance["context_sha256"])
    if set(finished) != set(smoke):
        raise ValueError("reuse requires a completed smoke assessment for each of the five controls")
    for example_id, row in finished.items():
        if row["status"] != "ok" or row["attempt_count"] != 1:
            raise ValueError("reuse requires valid single-attempt smoke assessments")
        assessment = EvidenceAssessment.model_validate(row["assessment"])
        if check_assessment(assessment, controls[example_id], candidates):
            raise ValueError("a smoke assessment failed structural validation")
    return finished


def run_baseline(
    root: Path, data_dir: Path, config: RunConfig, *, mode: Literal["mock", "live"],
    api_key: str | None, limit: Literal[1, 5] | None = None, resume_id: str | None = None,
    split_name: Literal["smoke", "development", "validation", "test"] = "smoke", reuse_smoke_id: str | None = None,
    protocol_sha256: str | None = None,
) -> dict:
    if split_name not in ("smoke", "development", "validation", "test"):
        raise ValueError("unsupported baseline split")
    if (split_name == "test") != (protocol_sha256 is not None):
        raise ValueError("the frozen protocol applies only to the held-out baseline")
    if reuse_smoke_id is not None and split_name != "development":
        raise ValueError("--reuse-smoke applies only to a development run")
    if split_name == "smoke":
        limit = 1 if limit is None else limit
        if (limit, resume_id is not None) not in ((1, False), (5, True)):
            raise ValueError("start with --limit 1, then continue the validated run with --resume and --limit 5")
    elif limit is not None:
        raise ValueError(f"a {split_name} run uses the full frozen split")
    if config.provider.max_retries:
        raise ValueError("this baseline uses one attempt per control; set max_retries to zero")
    benchmark, split = load_public_inputs(data_dir)
    smoke = split["smoke"]
    targets = smoke[:limit] if split_name == "smoke" else split[split_name]
    if split_name == "validation" and set(targets) & (set(split["development"]) | set(split["test"])):
        raise ValueError("validation controls overlap development or test controls")
    if split_name == "test" and set(targets) & (set(split["development"]) | set(split["validation"])):
        raise ValueError("test controls overlap development or validation controls")
    controls, input_provenance = prepare_control_inputs(benchmark, data_dir, config.control_input_mode)
    if len(set(targets)) != len(targets) or not set(targets) <= controls.keys():
        raise ValueError("unexpected duplicate or missing public control ID")
    candidates = {candidate.id for candidate in benchmark.context.candidates}
    if not candidates or len(candidates) != len(benchmark.context.candidates):
        raise ValueError("missing or duplicate public taxonomy ID")
    context = benchmark.context.model_dump(mode="json")
    provenance = {
        "experiment": "sl3-direct-smoke",
        "controls_sha256": benchmark.controls_sha256, "taxonomy_sha256": benchmark.taxonomy_sha256,
        "appendix_sha256": benchmark.context.appendix_sha256, "context_sha256": json_hash(context),
        "context_version": benchmark.context.version, "context_candidate_count": len(candidates),
        "public_benchmark_sha256": json_hash(benchmark.model_dump(mode="json")),
        "split_sha256": json_hash(split), "smoke_example_ids": smoke,
        "prompt_instructions": INSTRUCTIONS,
        "response_schema": EvidenceAssessment.__name__,
        "prompt_sha256": json_hash({"instructions": INSTRUCTIONS, "schema": EvidenceAssessment.model_json_schema()}),
        **input_provenance,
    }
    reused = {}
    if split_name != "smoke":
        if reuse_smoke_id is not None:
            reused = reusable_smoke_results(root, reuse_smoke_id, config, mode, provenance, controls, context, candidates)
        request_count = len(targets) - len(reused)
        if (request_count > config.max_requests
                or request_count * config.provider.reservation_usd > config.max_reserved_cost_usd):
            raise ValueError(f"the {split_name} run budget must cover its uncached controls")
        provenance.update(
            experiment=f"sl3-direct-{split_name}", target_example_ids=targets, reused_smoke_run_id=reuse_smoke_id,
        )
    if protocol_sha256 is not None:
        provenance["protocol_sha256"] = protocol_sha256
    context_hash = provenance["context_sha256"]
    with run_writer(root, config, mode=mode, prompt_version=PROMPT_VERSION, secret=api_key,
                    provenance=provenance, resume_id=resume_id) as run:
        if resume_id is not None:
            events = read_events(run.path, missing_ok=True)
            started, cached = assessment_events(events, smoke if split_name == "smoke" else targets)
            check_logged_inputs(events, controls, context, context_hash)
            if split_name == "smoke" and cached.get(smoke[0], {}).get("status") != "ok":
                raise ValueError("the initial control must have a valid assessment before expansion")
        else:
            started, cached = set(), {}

        for example_id, row in reused.items():
            if example_id in started:
                continue
            reused_fields = {key: value for key, value in row.items() if key not in {"event", "run_id", "timestamp_utc"}}
            run.record("assessment_reused", **reused_fields, source_run_id=reuse_smoke_id,
                       context_sha256=context_hash, message_sha256=json_hash(build_messages(controls[example_id], context)))
            cached[example_id] = reused_fields
            started.add(example_id)

        with provider_session(run, mock_reply, api_key=api_key) as provider:

            def assess(example_id: str) -> dict:
                control = controls[example_id]
                messages = build_messages(control, context)
                run.record("example_started", example_id=example_id, context_sha256=context_hash,
                           message_sha256=json_hash(messages))
                response = provider.generate(messages, EvidenceAssessment, config)
                assessment = None
                status, error = response.status, response.error_code
                if status == "ok":
                    parsed = EvidenceAssessment.model_validate(response.parsed_output)
                    error = check_assessment(parsed, control, candidates)
                    if error:
                        status = "invalid_assessment"
                    else:
                        assessment = parsed.model_dump(mode="json")
                row = {
                    "example_id": example_id, "status": status, "error_code": error,
                    "assessment": assessment, "request_id": response.request_id,
                    "returned_model": response.returned_model, "latency_ms": response.latency_ms,
                    "attempt_count": response.attempt_count,
                    "usage": response.usage.model_dump(mode="json") if response.usage else None,
                    "estimated_cost_usd": response.estimated_cost_usd,
                }
                run.record("assessment_finished", **row)
                return row

            pending = [example_id for example_id in targets if example_id not in started]
            if config.provider.concurrency == 1:
                cached.update((row["example_id"], row) for row in map(assess, pending))
            elif pending:
                with ThreadPoolExecutor(max_workers=config.provider.concurrency) as executor:
                    cached.update((row["example_id"], row) for row in executor.map(assess, pending))

    statuses = [cached.get(example_id, {}).get("status", "interrupted") for example_id in targets]
    result = {
        "run_id": run.run_id, "mode": mode, "target_controls": len(targets),
        "valid_assessments": statuses.count("ok"), "statuses": statuses, "context_sha256": context_hash,
    }
    if split_name != "smoke":
        result.update(split=split_name, reused_assessments=len(reused))
    if input_provenance:
        result.update(control_input_mode=config.control_input_mode)
    return result


def run_smoke(
    root: Path, data_dir: Path, config: RunConfig, *, mode: Literal["mock", "live"],
    api_key: str | None, limit: Literal[1, 5], resume_id: str | None = None,
) -> dict:
    return run_baseline(root, data_dir, config, mode=mode, api_key=api_key, limit=limit, resume_id=resume_id)
