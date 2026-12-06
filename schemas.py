import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from pydantic import BaseModel, ConfigDict


def canonical_json(data: Any) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def json_hash(data: Any) -> str:
    return hashlib.sha256(canonical_json(data).encode("utf-8")).hexdigest()


def write_frozen(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with NamedTemporaryFile(dir=path.parent) as temporary:
        temporary.write(payload)
        temporary.flush()
        try:
            os.link(temporary.name, path)
        except FileExistsError:
            if path.read_bytes() != payload:
                raise ValueError(f"frozen file differs: {path}; choose a new output directory") from None


def write_json(path: Path, value: Any) -> None:
    payload = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
    write_frozen(path, payload.encode("utf-8"))


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Control(Record):
    example_id: str
    control_id: str
    source_row: int
    family: str
    title: str
    passages: dict[str, str | None]


class Candidate(Record):
    id: str
    category: str
    name: str
    definition: str
    source_id: str


class Category(Record):
    name: str
    definition: str
    source_id: str


class AppendixContext(Record):
    version: str
    appendix_sha256: str
    categories: list[Category]
    candidates: list[Candidate]


class PublicBenchmark(Record):
    controls_sha256: str
    taxonomy_sha256: str
    controls: list[Control]
    context: AppendixContext


class Relationship(Record):
    label_id: str
    evidence_ids: list[str]
    explanation: str


class Assessment(Record):
    example_id: str
    relationships: list[Relationship]


class EvidenceRelationship(Record):
    label_id: str
    evidence_ids: list[str]


class EvidenceAssessment(Record):
    example_id: str
    relationships: list[EvidenceRelationship]


class ScoreProjection(EvidenceAssessment):
    """Prediction set derived from numeric scores that do not supply citations."""


def check_assessment(assessment: Assessment | EvidenceAssessment, control: Control, candidates: set[str]) -> str | None:
    if assessment.example_id != control.example_id:
        return "example_id_mismatch"
    seen: set[str] = set()
    evidence_ids = {key for key, text in control.passages.items() if text and text.strip()}
    requires_evidence = not isinstance(assessment, ScoreProjection)
    for relationship in assessment.relationships:
        label_id = relationship.label_id
        if label_id not in candidates:
            return "unknown_label_id"
        if label_id in seen:
            return "duplicate_label_id"
        cited = set(relationship.evidence_ids)
        if (requires_evidence and not cited) or cited - evidence_ids or len(cited) != len(relationship.evidence_ids):
            return "invalid_evidence_ids"
        if isinstance(relationship, Relationship) and not relationship.explanation.strip():
            return "empty_explanation"
        seen.add(label_id)
    return None
