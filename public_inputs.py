from hashlib import sha256
from pathlib import Path

from .run_log import read_json
from .schemas import Control, PublicBenchmark, json_hash


INPUTS_PATH = Path("reports/sl3-phase5-inputs.json")


def control_text(control: Control) -> dict:
    return {"family": control.family, "title": control.title, "passages": control.passages}


def load_public_inputs(data_dir: Path) -> tuple[PublicBenchmark, dict]:
    benchmark = PublicBenchmark.model_validate_json((data_dir / "processed/sl3.json").read_bytes())
    split = read_json(data_dir / "splits/sl3.json")
    smoke = split["smoke"]
    if len(smoke) != 5 or len(set(smoke)) != 5 or not set(smoke) <= set(split["development"]):
        raise ValueError("the frozen smoke split must contain five distinct development IDs")
    return benchmark, split


def public_fingerprints(data_dir: Path, benchmark: PublicBenchmark, split: dict) -> dict:
    return {
        "processed_file_sha256": sha256((data_dir / "processed/sl3.json").read_bytes()).hexdigest(),
        "split_file_sha256": sha256((data_dir / "splits/sl3.json").read_bytes()).hexdigest(),
        "public_benchmark_sha256": json_hash(benchmark.model_dump(mode="json")),
        "split_sha256": json_hash(split),
        "context_sha256": json_hash(benchmark.context.model_dump(mode="json")),
        "candidate_ids": [candidate.id for candidate in benchmark.context.candidates],
        "target_example_ids": split["smoke"],
    }


def load_frozen_public_inputs(root: Path, data_dir: Path) -> tuple[PublicBenchmark, dict, dict]:
    benchmark, split = load_public_inputs(data_dir)
    inputs = read_json(root / INPUTS_PATH)
    if any(inputs.get(key) != value for key, value in public_fingerprints(data_dir, benchmark, split).items()):
        raise ValueError("public benchmark differs from the frozen comparison inputs")
    return benchmark, split, inputs


def development_batch(root: Path, data_dir: Path) -> tuple[dict, list[dict], list[dict]]:
    benchmark, split, frozen = load_frozen_public_inputs(root, data_dir)
    targets = split["development"]
    labels = frozen["candidate_ids"]
    if len(targets) != 20 or len(set(targets)) != 20:
        raise ValueError("batched assessment requires the 20 frozen development controls")
    if len(labels) != 31 or len(set(labels)) != 31:
        raise ValueError("batched assessment requires the 31 frozen catalogue entries")
    controls = {row.example_id: row for row in benchmark.controls}
    control_batch = [{"example_id": key, "control": control_text(controls[key])} for key in targets]
    vectors = [{"id": row.id, "name": row.name, "definition": row.definition} for row in benchmark.context.candidates]
    provenance = {"inputs_sha256": json_hash(frozen), "target_example_ids": targets, "target_label_ids": labels}
    return provenance, control_batch, vectors
