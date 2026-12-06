import csv
import hashlib
import io
import random
import re
from collections import Counter
from pathlib import Path

import yaml
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter
from pypdf import PdfReader

from .control_inputs import ENHANCEMENTS_FILE, Enhancement, EnhancementBundles, enhancement_key
from .schemas import AppendixContext, Candidate, Category, Control, PublicBenchmark, json_hash, write_frozen, write_json


CONTROLS = "SL3_controls.xlsx"
TAXONOMY = "SL3_attack_vectors_with_ids.csv"
MAPPINGS = "SL3_mappings.xlsx"
APPENDIX = "RAND_Appendix_A.pdf"
BASE_ID = re.compile(r"[A-Z]+-\d+")
REFERENCE_ID = re.compile(r"([A-Z]+-\d+)(\*)?")
SPLIT_SEED = 2026
COLUMNS = (
    "Number", "Control ID", "Family", "Control Name", "NIST 800-53 Control Description",
    "NIST 800-53 Discussion", "SL3 Enhanced Control Text",
)


def worksheet(data: bytes, sheet: str) -> list[tuple]:
    book = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    try:
        return list(book[sheet].values)
    finally:
        book.close()


def control_rows(data: bytes) -> list[tuple]:
    headers, *rows = worksheet(data, "Sheet1")
    if headers != COLUMNS:
        raise ValueError("unexpected columns in the controls workbook")
    return rows


def control_passages(row: tuple) -> dict[str, str | None]:
    return {"nist_description": row[4] or None, "nist_discussion": row[5] or None, "sl3_text": row[6] or None}


def read_controls(data: bytes) -> tuple[list[Control], list[dict]]:
    rows = control_rows(data)
    bases: dict[str, tuple[int, tuple]] = {}
    excluded = []
    for row_number, row in enumerate(rows, start=2):
        control_id = row[1]
        if not isinstance(control_id, str) or not control_id.strip():
            raise ValueError(f"missing control identifier at controls row {row_number}")
        if not BASE_ID.fullmatch(control_id):
            excluded.append({"source_row": row_number, "control_id": control_id})
            continue
        if control_id in bases:
            raise ValueError(f"duplicate base control ID at controls row {row_number}")
        bases[control_id] = row_number, row

    controls = []
    for index, (control_id, (row_number, row)) in enumerate(sorted(bases.items()), start=1):
        passages = control_passages(row)
        if not any(isinstance(text, str) and text.strip() for text in passages.values()):
            raise ValueError(f"no evidence text at controls row {row_number}")
        controls.append(Control(
            example_id=f"SL3-{index:04d}", control_id=control_id, source_row=row_number,
            family=row[2], title=row[3], passages=passages,
        ))
    return controls, excluded


def build_enhancement_bundles(controls_path: Path, data_dir: Path) -> dict:
    """Group supplemental rows using the controls workbook alone."""
    data = controls_path.read_bytes()
    rows = control_rows(data)
    base_ids = [row[1] for row in rows if isinstance(row[1], str) and BASE_ID.fullmatch(row[1])]
    by_base_id: dict[str, list[Enhancement]] = {control_id: [] for control_id in sorted(base_ids)}
    if not by_base_id or len(by_base_id) != len(base_ids):
        raise ValueError("missing or duplicate base controls in the controls workbook")
    seen = set()
    for number, row in enumerate(rows, start=2):
        control_id = row[1]
        if not isinstance(control_id, str):
            raise ValueError(f"missing control identifier at controls row {number}")
        if control_id in by_base_id:
            continue
        parent, supplemental_id = enhancement_key(control_id, number)
        if parent not in by_base_id or supplemental_id in seen:
            raise ValueError(f"orphaned or duplicate supplemental control at controls row {number}")
        by_base_id[parent].append(Enhancement(
            control_id=control_id, source_row=number, title=row[3], passages=control_passages(row),
        ))
        seen.add(supplemental_id)

    bundles = EnhancementBundles(controls_sha256=hashlib.sha256(data).hexdigest(), by_base_id=by_base_id)
    payload = bundles.model_dump(mode="json")
    artifact = data_dir / "processed" / ENHANCEMENTS_FILE
    write_json(artifact, payload)
    return {
        "artifact": str(artifact), "base_controls": len(by_base_id), "enhancement_rows": len(seen),
        "base_controls_with_enhancements": sum(bool(group) for group in by_base_id.values()),
        "controls_sha256": bundles.controls_sha256, "enhancement_bundles_sha256": json_hash(payload),
    }


def normalized_name(name: str) -> str:
    return " ".join(name.split())


def read_taxonomy(data: bytes) -> list[dict[str, str]]:
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
    if reader.fieldnames != ["id", "attack_category", "attack_vector"]:
        raise ValueError("unexpected taxonomy columns")
    rows = list(reader)
    if any(None in row or not all(value and value.strip() for value in row.values()) for row in rows):
        raise ValueError("incomplete taxonomy row")
    names = {normalized_name(row["attack_vector"]) for row in rows}
    ids = {row["id"] for row in rows}
    if not ids or not all(re.fullmatch(r"[1-9]\d*", label_id) for label_id in ids):
        raise ValueError("taxonomy contains an invalid identifier")
    if len(names) != len(rows) or len(ids) != len(rows):
        raise ValueError("duplicate taxonomy name or ID")
    return sorted(rows, key=lambda row: int(row["id"]))


def build_context(
    pdf: bytes, taxonomy: list[dict[str, str]], template: dict,
) -> tuple[AppendixContext, dict]:
    sha = hashlib.sha256(pdf).hexdigest()
    if template["appendix_sha256"] != sha:
        raise ValueError("Appendix A differs from the PDF used to review the context definitions")
    definitions = template["definitions"]
    if set(definitions) != {row["id"] for row in taxonomy}:
        raise ValueError("the frozen context must define each taxonomy ID exactly once")

    pages: dict[int, tuple[int, str]] = {}
    blank = []
    reader = PdfReader(io.BytesIO(pdf))
    for index, page in enumerate(reader.pages, start=1):
        text = page.extract_text()
        if not text.strip():
            contents = page.get_contents()
            if (contents and contents.operations) or page.images or page.get("/Annots"):
                raise ValueError(f"PDF page {index} has contents without extractable text")
            blank.append(index)
            continue
        printed = next((int(line) for line in text.splitlines()[:8] if line.strip().isdigit()), None)
        if printed is None or printed in pages:
            raise ValueError(f"missing or duplicate printed page number on PDF page {index}")
        pages[printed] = index, normalized_name(text).casefold()

    locators = {}

    def source_id_for(entry: dict, heading: str) -> str:
        printed = entry["page"]
        index, text = pages[printed]
        if normalized_name(heading).casefold() not in text or not entry["definition"].strip():
            raise ValueError(f"unverified Appendix A definition on page {printed}")
        source_id = f"RAND-A-{printed}"
        locators[source_id] = {"printed_page": printed, "pdf_page": index}
        return source_id

    categories = []
    category_names = dict.fromkeys(row["attack_category"] for row in taxonomy)
    if category_names.keys() != template["categories"].keys():
        raise ValueError("category definitions do not match the frozen taxonomy")
    for name in category_names:
        entry = template["categories"][name]
        categories.append(Category(name=name, definition=entry["definition"], source_id=source_id_for(entry, name)))

    candidates = []
    for row in taxonomy:
        entry = definitions[row["id"]]
        candidates.append(Candidate(
            id=row["id"], category=row["attack_category"], name=row["attack_vector"],
            definition=entry["definition"], source_id=source_id_for(entry, entry["heading"]),
        ))
    context = AppendixContext(version=template["version"], appendix_sha256=sha, candidates=candidates, categories=categories)
    return context, {
        "pdf_pages": len(reader.pages), "numbered_pages": len(pages), "blank_pdf_pages": blank,
        "method": "Read pypdf text and review high-level definitions against Appendix A headings and passages.",
        "scope": "The supplied 31 labels. Omit incident examples, implementation details, and out-of-catalogue vectors.",
        "locators": locators,
        "context_sha256": json_hash(context.model_dump(mode="json")),
        "definition_template_sha256": json_hash(template),
    }


def read_references(data: bytes, taxonomy: list[dict[str, str]], controls: list[Control]) -> tuple[dict, dict, dict]:
    headers, *rows = worksheet(data, "SL3 Threat Model")
    category_col = headers.index("Attack Category")
    label_col = headers.index("Model Weights Attack Vector (MWAV)")
    columns = [i for i, header in enumerate(headers) if str(header).startswith("Mitigating SL3 Base Controls")]
    if not columns or len(set(headers[i] for i in columns)) != len(columns):
        raise ValueError("missing or repeated base control mapping columns")

    by_name = {normalized_name(row["attack_vector"]): row for row in taxonomy}
    by_id = {control.control_id: control.example_id for control in controls}
    labels: dict[str, set[str]] = {control.example_id: set() for control in controls}
    references = []
    omitted = []
    seen_labels = set()
    counts: Counter = Counter()
    unresolved = []
    for row_number, row in enumerate(rows, start=2):
        vector, category = row[label_col], row[category_col]
        if (category, vector) == ("Foundational", "Security enabling"):
            omitted.append({"row": row_number, "reason": "foundational row outside the candidate taxonomy"})
            counts["foundational_tokens"] += sum(
                bool(token.strip()) for col in columns for token in str(row[col] or "").split(",")
            )
            continue
        if vector is None and isinstance(category, str) and category.startswith("*"):
            omitted.append({"row": row_number, "reason": "annotation explanation", "text": category})
            continue
        candidate = by_name.get(normalized_name(vector)) if isinstance(vector, str) else None
        if candidate is None or normalized_name(str(category)) != normalized_name(candidate["attack_category"]):
            unresolved.append(f"taxonomy row {row_number}")
            continue
        label_id = candidate["id"]
        if label_id in seen_labels:
            unresolved.append(f"repeated taxonomy row {row_number}")
            continue
        seen_labels.add(label_id)
        counts["normalized_names"] += int(vector != candidate["attack_vector"])
        for col in columns:
            if row[col] is None or row[col] == "":
                counts["blank_cells"] += 1
                continue
            counts["populated_cells"] += 1
            cell = f"{get_column_letter(col + 1)}{row_number}"
            for raw in str(row[col]).split(","):
                token = raw.strip()
                if not token:
                    counts["empty_tokens"] += 1
                    continue
                match = REFERENCE_ID.fullmatch(token)
                if not match or match[1] not in by_id:
                    unresolved.append(f"invalid or unlisted control identifier in {cell}")
                    continue
                control_id, star = match.groups()
                example_id = by_id[control_id]
                duplicate = label_id in labels[example_id]
                labels[example_id].add(label_id)
                counts["starred_tokens"] += int(bool(star))
                counts["duplicate_pairs"] += int(duplicate)
                references.append({
                    "cell": cell, "raw_token": raw, "example_id": example_id, "label_id": label_id,
                    "starred": bool(star), "duplicate": duplicate,
                })
    if unresolved or seen_labels != {row["id"] for row in taxonomy}:
        detail = ", ".join(unresolved) or "one or more candidate IDs have no mapping row"
        raise ValueError(f"unresolved reference annotations: {detail}")
    sets = {key: sorted(values, key=int) for key, values in labels.items()}
    summary = {
        "mapping_columns": len(columns), "taxonomy_rows": len(seen_labels),
        "reference_entries": len(references), "unique_pairs": sum(map(len, labels.values())),
        **{key: counts[key] for key in (
            "starred_tokens", "duplicate_pairs", "blank_cells", "populated_cells", "empty_tokens",
            "normalized_names", "foundational_tokens",
        )},
        "unresolved_entries": 0,
    }
    return sets, {"omitted_rows": omitted, "entries": references, "counts": summary}, summary


def density_band(count: int) -> int:
    return sum(count > threshold for threshold in (0, 4, 10, 20))


def build_split(controls: list[Control], reference: dict[str, list[str]]) -> dict:
    pool = sorted(controls, key=lambda control: control.example_id)
    if len(pool) < 41:
        raise ValueError("too few base controls for development, validation and a separate test split")
    random.Random(SPLIT_SEED).shuffle(pool)

    def select(count: int) -> list[str]:
        families: Counter = Counter()
        densities: Counter = Counter()
        selected = []
        for _ in range(count):
            control = min(pool, key=lambda row: (families[row.family], densities[density_band(len(reference[row.example_id]))]))
            pool.remove(control)
            families[control.family] += 1
            densities[density_band(len(reference[control.example_id]))] += 1
            selected.append(control.example_id)
        return selected

    development = select(20)
    validation = select(20)
    return {
        "seed": SPLIT_SEED,
        "method": "Seed-shuffle opaque IDs, then prioritize underrepresented families and reference-density bands.",
        "density_bands": ["0", "1–4", "5–10", "11–20", "21+"],
        "limitation": "Base IDs are disjoint. Related controls and families may occur in multiple splits.",
        "development": development, "validation": validation, "test": [control.example_id for control in pool],
        "smoke": development[:5],
    }


def ingest(sources: Path, data_dir: Path, context_path: Path) -> dict:
    files = {name: (sources / name).read_bytes() for name in (CONTROLS, TAXONOMY, MAPPINGS, APPENDIX)}
    hashes = {name: hashlib.sha256(content).hexdigest() for name, content in files.items()}
    controls, excluded = read_controls(files[CONTROLS])
    taxonomy = read_taxonomy(files[TAXONOMY])
    template = yaml.safe_load(context_path.read_text(encoding="utf-8"))
    context, context_audit = build_context(files[APPENDIX], taxonomy, template)
    references, reference_audit, counts = read_references(files[MAPPINGS], taxonomy, controls)
    split = build_split(controls, references)
    public = PublicBenchmark(
        controls=controls, context=context, controls_sha256=hashes[CONTROLS], taxonomy_sha256=hashes[TAXONOMY],
    )
    summary = {
        "control_rows": len(controls) + len(excluded), "base_controls": len(controls),
        "excluded_control_rows": len(excluded), "families": len({control.family for control in controls}),
        "candidate_labels": len(taxonomy), "references": counts,
        "appendix_pdf_pages": context_audit["pdf_pages"], "appendix_blank_pages": context_audit["blank_pdf_pages"],
        "splits": {key: len(split[key]) for key in ("development", "validation", "test", "smoke")},
        "smoke_families": len({control.family for control in controls if control.example_id in split["smoke"]}),
        "smoke_density_bands": len({density_band(len(references[key])) for key in split["smoke"]}),
    }
    for name, content in files.items():
        write_frozen(data_dir / "raw" / name, content)
    write_json(data_dir / "processed" / "sl3.json", public.model_dump(mode="json"))
    write_json(data_dir / "splits" / "sl3.json", split)
    reference_hashes = {}
    for key in ("development", "validation", "test"):
        reference = {
            "mapping_sha256": hashes[MAPPINGS], "split_sha256": json_hash(split),
            "labels": {example_id: references[example_id] for example_id in split[key]},
        }
        write_json(data_dir / "labels" / f"{key}.json", reference)
        reference_hashes[key] = json_hash(reference)
    write_json(data_dir / "labels" / "manifest.json", reference_hashes)
    write_json(data_dir / "labels" / "audit.json", reference_audit)
    write_json(data_dir / "manifests" / "sources.json", {
        "sources": {name: {"sha256": hashes[name], "bytes": len(content)} for name, content in files.items()},
        "appendix": context_audit, "excluded_control_rows": excluded,
        "scope": "User-supplied copies. No independent confirmation of mapping exhaustiveness.",
        "counts": summary,
    })
    return summary
