from decimal import Decimal
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator


ControlInputMode = Literal["base_only", "base_with_enhancements"]


class ProviderConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    endpoint: HttpUrl
    api_key_env: Annotated[str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")]
    model: Annotated[str, Field(min_length=1)]
    timeout_seconds: Annotated[float, Field(gt=0)]
    max_retries: Annotated[int, Field(ge=0, le=3, strict=True)]
    max_output_tokens: Annotated[int, Field(gt=0, strict=True)]
    temperature: Annotated[float, Field(ge=0, le=2)] | None = None
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"] | None = None
    service_tier: Literal["default"] | None = None
    concurrency: Annotated[int, Field(gt=0, strict=True)]
    context_window_tokens: Annotated[int, Field(gt=0, strict=True)]
    input_usd_per_million: Annotated[Decimal, Field(ge=0)]
    output_usd_per_million: Annotated[Decimal, Field(ge=0)]
    reservation_multiplier: Annotated[Decimal, Field(ge=1)] = Decimal("1")
    max_request_bytes: Annotated[int, Field(gt=0, strict=True)] | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )

    @field_validator("endpoint")
    @classmethod
    def check_endpoint(cls, url: HttpUrl) -> HttpUrl:
        if url.scheme != "https" or any(
            part is not None for part in (url.username, url.password, url.query, url.fragment)
        ):
            raise ValueError("the endpoint must be an HTTPS URL without credentials, query or fragment")
        return url

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> Decimal:
        return (
            input_tokens * self.input_usd_per_million
            + output_tokens * self.output_usd_per_million
        ) / 1_000_000

    @property
    def reservation_usd(self) -> Decimal:
        input_tokens = self.context_window_tokens
        if self.max_request_bytes is not None:
            # The byte-bound text request includes its schema. Allow extra tokens for provider framing.
            input_tokens = min(input_tokens, self.max_request_bytes + 2048)
        return self.estimate_cost(input_tokens, self.max_output_tokens) * self.reservation_multiplier


class RunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    provider: ProviderConfig
    max_requests: Annotated[int, Field(gt=0, strict=True)]
    max_reserved_cost_usd: Annotated[Decimal, Field(ge=0)]
    control_input_mode: ControlInputMode = Field(default="base_only", exclude_if=lambda mode: mode == "base_only")


def load_config(path: Path) -> RunConfig:
    return RunConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
