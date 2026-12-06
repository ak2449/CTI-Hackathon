import re
from pathlib import Path

from .config import ControlInputMode
from .schemas import Control, PublicBenchmark, Record, json_hash


ENHANCEMENTS_FILE = "sl3-enhancements.json"
ENHANCEMENT_ID = re.compile(r"([A-Z]+-\d+)\s*\((\d+)\)")


class Enhancement(Record):
    control_id: str
    source_row: int
    title: str
    passages: dict[str, str | None]


class EnhancementBundles(Record):
    controls_sha256: str
    by_base_id: dict[str, list[Enhancement]]


def enhancement_key(control_id: str, row: int) -> tuple[str, str]:
    match = ENHANCEMENT_ID.fullmatch(control_id.strip())
    if match is None:
        raise ValueError(f"unrecognized supplemental control identifier at controls row {row}")
    parent, number = match.groups()
    return parent, f"{parent} ({int(number)})"


def prepare_control_inputs(
    benchmark: PublicBenchmark, data_dir: Path, mode: ControlInputMode,
) -> tuple[dict[str, Control], dict]:
    controls = {control.example_id: control for control in benchmark.controls}
    if len(controls) != len(benchmark.controls):
        raise ValueError("duplicate base example ID in the public benchmark")
    if mode == "base_only":
        return controls, {}
    if mode != "base_with_enhancements":
        raise ValueError("unrecognized control input mode")

    bundles = EnhancementBundles.model_validate_json((data_dir / "processed" / ENHANCEMENTS_FILE).read_bytes())
    if (bundles.controls_sha256 != benchmark.controls_sha256
            or set(bundles.by_base_id) != {control.control_id for control in benchmark.controls}):
        raise ValueError("enhancement bundles must cover the base controls and match the frozen controls workbook")

    for control in benchmark.controls:
        supplemental = bundles.by_base_id[control.control_id]
        if not supplemental:
            continue
        passages = dict(control.passages)
        seen = set()
        for row in supplemental:
            parent, supplemental_id = enhancement_key(row.control_id, row.source_row)
            if parent != control.control_id or supplemental_id in seen:
                raise ValueError(f"misgrouped or duplicate supplemental control at controls row {row.source_row}")
            if row.passages.keys() != {"nist_description", "nist_discussion", "sl3_text"}:
                raise ValueError(f"unexpected supplemental passage fields at controls row {row.source_row}")
            seen.add(supplemental_id)
            for field, text in {"title": row.title, **row.passages}.items():
                passages[f"enhancement.{supplemental_id}.{field}"] = text
        controls[control.example_id] = control.model_copy(update={"passages": passages})

    return controls, {
        "control_input_mode": mode,
        "enhancement_bundles_sha256": json_hash(bundles.model_dump(mode="json")),
    }
