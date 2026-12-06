from typing import Literal

from pydantic import BaseModel, ConfigDict

from .provider import Message


SL3_DIRECT_V1_INSTRUCTIONS = """Assess documented defensive relevance for the one published SL3 base control supplied as data.
Use the fixed RAND Appendix A definitions to distinguish candidates. Select an ID only when the supplied
control text independently supports a clear defensive relationship to that candidate. Consider prevention,
detection, containment or impact reduction when the control wording establishes the connection.
Preserve uncertainty by omitting candidates when the connection is ambiguous, merely speculative, or
requires separately listed control enhancements. A supported relationship does not establish full mitigation.
For each selected candidate return its exact ID once, the IDs of supporting control passages, and one concise
sentence explaining the defensive connection. Cite only nonempty control passages. Return an empty list if
none is clearly supported. Copy the example ID exactly. Stay at the level of documented defensive relevance.
Exclude operational details, attack instructions and assessments of real deployments."""


CHECK_PROMPT_VERSION = "phase0-provider-check-v1"
CHECK_MESSAGES: tuple[Message, ...] = (
    {
        "role": "user",
        "content": "Extract the weekday as JSON from this office notice: The office library returns books on Tuesday.",
    },
)


class WeekdayCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")

    weekday: Literal["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
