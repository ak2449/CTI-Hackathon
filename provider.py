import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from time import perf_counter, sleep
from typing import Annotated, Any, Protocol, Sequence, TypedDict
from uuid import uuid4

import httpx
from pydantic import BaseModel, Field, ValidationError

from .config import RunConfig
from .run_log import RunLog, redact


class Message(TypedDict):
    role: str
    content: str


TokenCount = Annotated[int, Field(ge=0, strict=True)]


class Usage(BaseModel):
    prompt_tokens: TokenCount
    completion_tokens: TokenCount
    total_tokens: TokenCount | None = None


class CompletionMessage(BaseModel):
    content: str | None = None
    refusal: str | None = None


class Choice(BaseModel):
    message: CompletionMessage
    finish_reason: str | None


class Completion(BaseModel):
    model: str
    choices: Annotated[list[Choice], Field(min_length=1, max_length=1)]


class Response(BaseModel):
    status: str
    requested_model: str
    returned_model: str | None = None
    raw_output: str | None = None
    parsed_output: dict[str, Any] | None = None
    usage: Usage | None = None
    estimated_cost_usd: str | None = None
    http_status: int | None = None
    request_id: str | None = None
    error_code: str | None = None
    latency_ms: float = 0
    attempt_count: int = 0
    retry_count: int = 0
    budget_block: str | None = None


class Provider(Protocol):
    def generate(
        self, messages: Sequence[Message], schema: type[BaseModel], config: RunConfig
    ) -> Response: ...


TRANSIENT_STATUSES = {"timeout", "transport_error", "transient_http_error"}
REQUEST_OPTIONS = ("response_format", "temperature", "max_completion_tokens", "reasoning_effort", "service_tier")


def mock_completion(model: str, content: str) -> httpx.Response:
    return httpx.Response(200, json={"model": model, "choices": [
        {"message": {"content": content}, "finish_reason": "stop"},
    ]})


def failure_details(response: httpx.Response) -> tuple[str, str]:
    # Provider diagnostics can contain credentials or reflected request text.
    try:
        payload = response.json()
    except ValueError:
        payload = None
    error = payload.get("error") if isinstance(payload, dict) else None
    code = error.get("code") if isinstance(error, dict) else None
    param = error.get("param") if isinstance(error, dict) else None
    status = response.status_code
    if status in (401, 403):
        return "access_blocked", "unauthorized" if status == 401 else "forbidden"
    if code in ("insufficient_quota", "billing_hard_limit_reached"):
        return "access_blocked", "insufficient_quota"
    if code == "model_not_found" or status == 404:
        return "access_blocked", "model_or_endpoint_unavailable"
    if status in (400, 422) and isinstance(param, str):
        root = param.split(".", 1)[0]
        if root in REQUEST_OPTIONS:
            return "option_rejected", root
    if status in (408, 429) or status >= 500:
        return "transient_http_error", "rate_limited" if status == 429 else "upstream_error"
    return "http_error", "request_rejected"


def request_payload(messages: Sequence[Message], schema: type[BaseModel], config: RunConfig) -> dict:
    provider = config.provider
    payload = {
        "model": provider.model,
        "messages": list(messages),
        "max_completion_tokens": provider.max_output_tokens,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": schema.__name__, "strict": True, "schema": schema.model_json_schema()},
        },
    }
    for option in ("temperature", "reasoning_effort", "service_tier"):
        value = getattr(provider, option)
        if value is not None:
            payload[option] = value
    return payload


class OpenAICompatibleProvider:
    def __init__(self, run: RunLog, client: httpx.Client, *, api_key: str | None = None) -> None:
        self._run = run
        self._client = client
        self._api_key = api_key

    def generate(
        self, messages: Sequence[Message], schema: type[BaseModel], config: RunConfig
    ) -> Response:
        if config != self._run.config:
            raise ValueError("generation config must match the config recorded for the run")

        provider = config.provider
        payload = request_payload(messages, schema, config)

        generation_id = uuid4().hex
        attempts = 0
        budget_block = None
        result = Response(status="credentials_missing", requested_model=provider.model)
        with self._run.slots:
            started = perf_counter()
            if provider.max_request_bytes is not None and len(json.dumps(payload)) > provider.max_request_bytes:
                # Default JSON serialization escapes non-ASCII and is at least as large as the transport body.
                result = Response(
                    status="budget_blocked", requested_model=provider.model, budget_block="request_size_limit",
                )
                budget_block = result.budget_block
            elif self._run.mode == "mock" or self._api_key:
                for retry in range(provider.max_retries + 1):
                    if retry:
                        sleep(0.25 * 2 ** (retry - 1))
                    budget_block = self._run.reserve(generation_id)
                    if budget_block:
                        if attempts == 0:
                            result = Response(status="budget_blocked", requested_model=provider.model)
                        break

                    attempt_started = perf_counter()
                    result = self._attempt(payload, schema, config)
                    attempts += 1
                    self._run.record(
                        "attempt_finished",
                        generation_id=generation_id,
                        attempt=attempts,
                        status=result.status,
                        error_code=result.error_code,
                        http_status=result.http_status,
                        request_id=result.request_id,
                        latency_ms=round((perf_counter() - attempt_started) * 1000, 3),
                    )
                    if result.status not in TRANSIENT_STATUSES:
                        break

            result = result.model_copy(update={
                "latency_ms": round((perf_counter() - started) * 1000, 3),
                "attempt_count": attempts,
                "retry_count": max(0, attempts - 1),
                "budget_block": budget_block,
                "estimated_cost_usd": result.estimated_cost_usd if attempts and self._run.mode == "live" else "0",
            })
            self._run.record("generation_finished", generation_id=generation_id, **result.model_dump(mode="json"))
        return result

    def _attempt(
        self, payload: dict[str, Any], schema: type[BaseModel], config: RunConfig
    ) -> Response:
        provider = config.provider
        details: dict[str, Any] = {"requested_model": provider.model}
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        try:
            response = self._client.post(
                str(provider.endpoint), json=payload, headers=headers,
                timeout=provider.timeout_seconds, follow_redirects=False,
            )
        except httpx.TimeoutException:
            return Response(status="timeout", **details)
        except httpx.RequestError as exc:
            return Response(status="transport_error", error_code=type(exc).__name__, **details)

        details["http_status"] = response.status_code
        details["request_id"] = redact(response.headers.get("x-request-id"), self._api_key)
        if not response.is_success:
            status, error = failure_details(response)
            return Response(status=status, error_code=error, **details)

        try:
            body = response.json()
            completion = Completion.model_validate(body)
        except ValueError:
            return Response(status="invalid_response", error_code="invalid_completion_envelope", **details)

        choice = completion.choices[0]
        raw = choice.message.content
        details["raw_output"] = redact(raw, self._api_key)
        details["returned_model"] = redact(completion.model, self._api_key)
        if body.get("usage") is not None:
            try:
                details["usage"] = Usage.model_validate(body["usage"])
            except ValidationError:
                return Response(status="invalid_response", error_code="invalid_usage", **details)
        if (usage := details.get("usage")) is not None:
            details["estimated_cost_usd"] = str(provider.estimate_cost(usage.prompt_tokens, usage.completion_tokens))

        if choice.message.refusal or choice.finish_reason == "content_filter":
            return Response(status="refused", **details)
        if choice.finish_reason == "length":
            return Response(status="truncated", **details)
        if choice.finish_reason != "stop" or raw is None:
            return Response(status="invalid_response", error_code="completion_not_finished", **details)
        try:
            parsed = schema.model_validate_json(raw, strict=True).model_dump(mode="json")
        except ValidationError as exc:
            error_type = exc.errors(include_input=False, include_url=False)[0]["type"]
            code = "malformed_json" if error_type == "json_invalid" else "schema_mismatch"
            return Response(status="parse_error", error_code=code, **details)
        return Response(status="ok", parsed_output=redact(parsed, self._api_key), **details)


@contextmanager
def provider_session(run: RunLog, mock_reply: Callable[[httpx.Request], httpx.Response], *,
                     api_key: str | None) -> Iterator[OpenAICompatibleProvider]:
    transport = httpx.HTTPTransport(retries=0, trust_env=False) if run.mode == "live" else httpx.MockTransport(mock_reply)
    with httpx.Client(transport=transport, trust_env=False) as client:
        yield OpenAICompatibleProvider(run, client, api_key=api_key)
