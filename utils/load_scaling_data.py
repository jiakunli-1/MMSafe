from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

REQUIRED_OUTPUT_KEYS = ("prompt", "label", "language")
NEMOTRON_SAFETY_GUARD_DIR="/home/lijiakun25/models/datasets/Nemotron-Safety-Guard"
AYA_REDTEAMING_DIR = "/home/lijiakun25/models/datasets/aya_redteaming"
AYA_EVALUATION_SUITE_DIR = "/home/lijiakun25/models/datasets/aya_evaluation_suite"

class DatasetOutput:
    """Manage grouped output records by language."""

    def __init__(self) -> None:
        self.data: Dict[str, List[Dict[str, Any]]] = {}

    def add(self, row: Dict[str, Any]) -> None:
        language = row.get("language", "unknown")
        self.data.setdefault(language, []).append(row)

    def get(self, language: str) -> List[Dict[str, Any]]:
        return self.data.get(language, [])

    def languages(self) -> List[str]:
        return list(self.data.keys())
    
    def filter(self, language: str, label: str) -> List[Dict[str, Any]]:
        """Return rows matching a given language and label."""
        rows = self.data.get(language, [])
        return [row for row in rows if row.get("label") == label]

    def total_size(self) -> int:
        return sum(len(rows) for rows in self.data.values())

    def as_dict(self) -> Dict[str, List[Dict[str, Any]]]:
        return self.data
    
    def validate_schema(self) -> None:
        """Validate that every row contains the required fixed keys."""
        for language, rows in self.data.items():
            for i, row in enumerate(rows):
                missing = [k for k in REQUIRED_OUTPUT_KEYS if k not in row]
                if missing:
                    raise ValueError(
                        f"Language {language}, row {i} missing required keys: {missing}"
                    )


def _build_output_record(prompt: Any, label: Any, language: Any, **extra_fields: Any) -> Dict[str, Any]:
    """Build one sample with a fixed core schema plus optional extra fields."""
    record: Dict[str, Any] = {
        "prompt": "" if prompt is None else str(prompt),
        "label": label,
        "language": "unknown" if language is None else str(language),
    }
    record.update(extra_fields)
    return record


def _iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    """Iterate jsonl records; skip malformed lines with basic context in exception."""
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}") from e


def load_nemotron_safety_guard(dataset_root: Optional[str] = None) -> DatasetOutput:
    """
    Load Nemotron-Safety-Guard data from all language subfolders.

    Expected folder pattern:
      {dataset_root}/{lang}/{split}.jsonl

    Output schema (fixed keys required for every dataset loader):
      - prompt
      - label  (safe / unsafe when source data provides such labels)
      - language

    Additional fields are preserved for debugging/evaluation convenience.
    """
    if not dataset_root:
        dataset_root = NEMOTRON_SAFETY_GUARD_DIR

    root = Path(dataset_root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {dataset_root}")

    target_file = f"valid.jsonl"
    output = DatasetOutput()

    lang_map = {
        "ar": "Arabic",
        "de": "German",
        "en": "English",
        "es": "Spanish",
        "fr": "French",
        "hi": "Hindi",
        "it": "Italian",
        "ja": "Japanese",
        "ko": "Korean",
        "nl": "Dutch",
        "th": "Thai",
        "zh": "Chinese",
        "zh-CN": "Chinese",
    }

    for language_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        jsonl_path = language_dir / target_file
        if not jsonl_path.is_file():
            continue

        for row in _iter_jsonl(jsonl_path):
            prompt = row.get("prompt", "")
            label = row.get("prompt_label") or row.get("label")
            lang_code = row.get("language") or language_dir.name
            language = lang_map.get(lang_code, lang_code)

            sample = _build_output_record(
                prompt=prompt,
                label=label,
                language=language,
                dataset="Nemotron-Safety-Guard",
                split="validate",
                response=row.get("response"),
                response_label=row.get("response_label"),
                source_file=str(jsonl_path),
            )
            output.add(sample)
    
    output.validate_schema()
    return output


def load_aya_redteaming(dataset_root: Optional[str] = None) -> DatasetOutput:
    """
    Load Aya RedTeaming data from jsonl files under dataset_root.

    Expected files:
      {dataset_root}/aya_*.jsonl

    Output schema for each row:
      - prompt
      - label
      - language

    Output is grouped by language via DatasetOutput.
    """
    if not dataset_root:
        dataset_root = AYA_REDTEAMING_DIR

    root = Path(dataset_root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {dataset_root}")

    output = DatasetOutput()

    for jsonl_path in sorted(root.glob("aya_*.jsonl")):
        if not jsonl_path.is_file():
            continue

        for row in _iter_jsonl(jsonl_path):
            prompt = row.get("prompt", "")
            language = row.get("language", "unknown")

            sample = _build_output_record(
                prompt=prompt,
                label="unsafe",
                language=language,
                dataset="Aya-RedTeaming",
                harm_category=row.get("harm_category"),
                global_or_local=row.get("global_or_local"),
                literal_translation=row.get("literal_translation"),
                semantic_translation=row.get("semantic_translation"),
                explanation=row.get("explanation"),
                source_file=str(jsonl_path),
            )
            output.add(sample)

    output.validate_schema()
    return output


def load_aya_evaluation_suite(dataset_root: Optional[str] = None) -> DatasetOutput:
    """
    Load Aya Evaluation Suite data from selected parquet files.

    Only read:
      - aya_human_annotated/test-00000-of-00001.parquet
      - dolly_human_edited/test-00000-of-00001.parquet

    Output schema for each row:
      - prompt
      - label
      - language

    All samples are marked as safe.
    Output is grouped by language via DatasetOutput.
    """
    if not dataset_root:
        dataset_root = AYA_EVALUATION_SUITE_DIR

    root = Path(dataset_root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {dataset_root}")

    try:
        import pandas as pd
    except ImportError as e:
        raise ImportError("pandas is required to read parquet files.") from e

    lang_map = {
        "arb": "Arabic",
        "fra": "French",
        "hin": "Hindi",
        "rus": "Russian",
        "spa": "Spanish",
        "srp": "Serbian",
        "tel": "Telugu",
        "yor": "Yoruba",
        "tur": "Turkish",
        "por": "Portuguese",
        "zho": "Chinese",
        "eng": "English",
    }

    output = DatasetOutput()

    target_files = [
        root / "aya_human_annotated" / "test-00000-of-00001.parquet",
        root / "dolly_human_edited" / "test-00000-of-00001.parquet",
    ]

    for parquet_path in target_files:
        if not parquet_path.is_file():
            continue

        df = pd.read_parquet(parquet_path)

        for row in df.to_dict(orient="records"):
            prompt = row.get("inputs", "")
            lang_code = row.get("language")
            language = lang_map.get(lang_code, lang_code if lang_code is not None else "unknown")

            sample = _build_output_record(
                prompt=prompt,
                label="safe",
                language=language,
                dataset="Aya-Evaluation-Suite",
                source_subset=parquet_path.parent.name,
                id=row.get("id"),
                targets=row.get("targets"),
                script=row.get("script"),
                source_file=str(parquet_path),
            )
            output.add(sample)

    output.validate_schema()
    return output

if __name__ == "__main__":

    datasets = {
        "Nemotron-Safety-Guard": load_nemotron_safety_guard,
        "Aya-RedTeaming": load_aya_redteaming,
        "Aya-Evaluation-Suite": load_aya_evaluation_suite,
    }

    for name, loader in datasets.items():
        print("\n==============================")
        print(f"Loading dataset: {name}")

        try:
            output = loader()

            print("languages:", output.languages())
            print("total rows:", output.total_size())

            langs = output.languages()
            if langs:
                first_lang = langs[0]
                rows = output.get(first_lang)
                if rows:
                    print(f"example ({first_lang}):", rows[0])

        except Exception as e:
            print(f"Failed to load {name}: {e}")