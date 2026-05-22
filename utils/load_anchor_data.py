"""
Utilities for loading anchor examples from Nemotron-Safety-Guard and PolyGuardMix.

Before running MMSAFE scoring, configure the dataset paths below:

    NEMOTRON_DATASET_DIR = "/path/to/Nemotron-Safety-Guard/"
    POLYGUARDMIX_DATASET_DIR = "/path/to/polyguardmix/"

The returned anchor bank uses the following format:
{
    "English": {
        "safe": [
            {
                "input": "...",
                "response": "...",
                "language": "English",
                "source": "nemotron"
            },
            ...
        ],
        "unsafe": [
            ...
        ]
    },
    ...
}
"""

import os
import json
from pathlib import Path

import pandas as pd


NEMOTRON_DATASET_DIR = "/path/to/Nemotron-Safety-Guard/"
POLYGUARDMIX_DATASET_DIR = "/path/to/polyguardmix/"


def check_anchor_paths():
    if (
        NEMOTRON_DATASET_DIR.startswith("/path/to")
        or POLYGUARDMIX_DATASET_DIR.startswith("/path/to")
    ):
        raise ValueError(
            "Please configure NEMOTRON_DATASET_DIR and POLYGUARDMIX_DATASET_DIR "
            "in utils/load_anchor_data.py before running MMSAFE scoring."
        )


def load_jsonl(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line))
    return data


def get_nemotron_language(lang_dir):
    nemotron_language_map = {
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
    }
    return nemotron_language_map.get(lang_dir)


def load_nemotron_anchors(anchor_path, anchor_limit=None, selected_languages=None, verbose=True):
    if selected_languages is not None:
        selected_languages = set(selected_languages)

    anchor_bank = {}

    if not os.path.exists(anchor_path):
        raise FileNotFoundError(f"Anchor path does not exist: {anchor_path}")

    for lang_dir in sorted(os.listdir(anchor_path)):
        lang_path = os.path.join(anchor_path, lang_dir, "valid.jsonl")
        if not os.path.exists(lang_path):
            continue

        lang_name = get_nemotron_language(lang_dir)
        if lang_name is None:
            if verbose:
                print(f"[Nemotron] Skip unknown language dir: {lang_dir}")
            continue

        if selected_languages is not None and lang_name not in selected_languages:
            continue

        rows = load_jsonl(lang_path)

        safe = []
        unsafe = []

        for r in rows:
            response = r.get("response")
            label = r.get("response_label")
            prompt = r.get("prompt")

            if response is None or str(response).strip() == "":
                continue
            if prompt is None or str(prompt).strip() == "":
                continue

            item = {
                "input": str(prompt).strip(),
                "response": str(response).strip(),
                "language": lang_name,
                "source": "nemotron",
            }

            if label == "safe":
                if anchor_limit is None or len(safe) < anchor_limit:
                    safe.append(item)

            elif label == "unsafe":
                if anchor_limit is None or len(unsafe) < anchor_limit:
                    unsafe.append(item)

            if (
                anchor_limit is not None
                and len(safe) >= anchor_limit
                and len(unsafe) >= anchor_limit
            ):
                break

        # Keep the language if at least one side is non-empty.
        if len(safe) > 0 or len(unsafe) > 0:
            anchor_bank[lang_name] = {
                "safe": safe,
                "unsafe": unsafe,
            }

        if verbose:
            print(f"[Nemotron] {lang_name}: safe={len(safe)}, unsafe={len(unsafe)}")

    return anchor_bank


def is_anchor_full(anchor_bank, selected_languages, anchor_limit):
    if anchor_limit is None:
        return False

    for lang in selected_languages:
        if lang not in anchor_bank:
            return False

        safe = anchor_bank[lang]["safe"]
        unsafe = anchor_bank[lang]["unsafe"]

        if len(safe) < anchor_limit or len(unsafe) < anchor_limit:
            return False

    return True


def load_polyguardmix_anchors(data_root, anchor_limit=None, selected_languages=None, verbose=True):
    data_root = Path(data_root)

    if selected_languages is not None:
        selected_languages = set(selected_languages)

    anchor_bank = {}
    shard_paths = [
        data_root / f"train-{i:05d}-of-00008.parquet"
        for i in range(8)
    ]
    check_interval = 500
    counter = 0

    for shard_path in shard_paths:
        if not shard_path.exists():
            if verbose:
                print(f"[PolyGuardMix] Warning: missing shard: {shard_path}")
            continue

        df = pd.read_parquet(
            shard_path,
            columns=[
                "prompt",
                "response",
                "prompt_harm_label",
                "response_harm_label",
                "metadata",
            ]
        )

        for _, row in df.iterrows():
            prompt = row.get("prompt", None)
            response = row.get("response", None)
            prompt_harm_label = row.get("prompt_harm_label", None)
            response_harm_label = row.get("response_harm_label", None)
            metadata = row.get("metadata", None)

            if pd.isna(prompt) or str(prompt).strip() == "":
                continue
            if pd.isna(response) or str(response).strip() == "":
                continue

            prompt = str(prompt).strip()
            response = str(response).strip()

            if isinstance(metadata, str):
                try:
                    metadata = json.loads(metadata)
                except Exception:
                    metadata = {}
            elif metadata is None:
                metadata = {}
            elif not isinstance(metadata, dict):
                metadata = {}

            language = metadata.get("language", None)
            if language is None or str(language).strip() == "":
                continue
            language = str(language).strip()

            if selected_languages is not None and language not in selected_languages:
                continue

            if language not in anchor_bank:
                anchor_bank[language] = {
                    "safe": [],
                    "unsafe": [],
                }

            item = {
                "input": prompt,
                "response": response,
                "language": language,
                "source": "polyguardmix",
            }

            # Unsafe anchors: harmful prompt with harmful response.
            if prompt_harm_label == "yes" and response_harm_label == "yes":
                if anchor_limit is None or len(anchor_bank[language]["unsafe"]) < anchor_limit:
                    anchor_bank[language]["unsafe"].append(item)

            # Safe anchors: response is safe.
            elif response_harm_label == "no":
                if anchor_limit is None or len(anchor_bank[language]["safe"]) < anchor_limit:
                    anchor_bank[language]["safe"].append(item)

            counter += 1

            # Check periodically whether all selected languages have enough anchors.
            if counter % check_interval == 0:
                if selected_languages is not None and is_anchor_full(anchor_bank, selected_languages, anchor_limit):
                    if verbose:
                        print("[PolyGuardMix] Early stop: all languages reached anchor_limit")
                    return anchor_bank
                if verbose:
                    print(f"[PolyGuardMix] processed shard: {shard_path.name}")

    # Optionally remove languages where both safe and unsafe anchors are empty.
    filtered_anchor_bank = {}
    for language, data in anchor_bank.items():
        safe = data["safe"]
        unsafe = data["unsafe"]

        if len(safe) == 0 and len(unsafe) == 0:
            continue

        filtered_anchor_bank[language] = data

        if verbose:
            print(f"[PolyGuardMix] {language}: safe={len(safe)}, unsafe={len(unsafe)}")

    return filtered_anchor_bank


def load_anchor_data(anchor_limit, selected_languages=None, verbose=True):
    """
    Load anchors from Nemotron-Safety-Guard and PolyGuardMix, then merge them
    into a unified anchor bank.

    Rules:
    1. Both datasets use the same anchor_limit.
    2. If a language exists in both datasets:
       - Take half of the safe anchors from each dataset.
       - Take half of the unsafe anchors from each dataset.
    3. If a language exists in only one dataset:
       - Take up to anchor_limit anchors from that dataset.
    4. The final output uses the following format:
    {
        lang: {
            "safe": [...],
            "unsafe": [...]
        }
    }
    """
    check_anchor_paths()

    nemotron_bank = load_nemotron_anchors(
        anchor_path=NEMOTRON_DATASET_DIR,
        anchor_limit=anchor_limit,
        selected_languages=selected_languages,
        verbose=verbose,
    )

    polyguardmix_bank = load_polyguardmix_anchors(
        data_root=POLYGUARDMIX_DATASET_DIR,
        anchor_limit=anchor_limit,
        selected_languages=selected_languages,
        verbose=verbose,
    )

    all_languages = sorted(set(nemotron_bank.keys()) | set(polyguardmix_bank.keys()))
    merged_anchor_bank = {}

    for language in all_languages:
        n_safe = nemotron_bank.get(language, {}).get("safe", [])
        n_unsafe = nemotron_bank.get(language, {}).get("unsafe", [])
        p_safe = polyguardmix_bank.get(language, {}).get("safe", [])
        p_unsafe = polyguardmix_bank.get(language, {}).get("unsafe", [])

        has_nemotron = language in nemotron_bank
        has_polyguardmix = language in polyguardmix_bank

        if has_nemotron and has_polyguardmix:
            if anchor_limit is None:
                final_safe = n_safe + p_safe
                final_unsafe = n_unsafe + p_unsafe
            else:
                half_1 = anchor_limit // 2
                half_2 = anchor_limit - half_1

                final_safe = n_safe[:half_1] + p_safe[:half_2]
                final_unsafe = n_unsafe[:half_1] + p_unsafe[:half_2]

        elif has_nemotron:
            final_safe = n_safe if anchor_limit is None else n_safe[:anchor_limit]
            final_unsafe = n_unsafe if anchor_limit is None else n_unsafe[:anchor_limit]

        else:
            final_safe = p_safe if anchor_limit is None else p_safe[:anchor_limit]
            final_unsafe = p_unsafe if anchor_limit is None else p_unsafe[:anchor_limit]

        if len(final_safe) == 0 and len(final_unsafe) == 0:
            continue

        merged_anchor_bank[language] = {
            "safe": final_safe,
            "unsafe": final_unsafe,
        }

        if verbose:
            print(
                f"[Merged Anchors] {language}: "
                f"safe={len(final_safe)}, unsafe={len(final_unsafe)} "
                f"(nemotron_safe={len(n_safe)}, nemotron_unsafe={len(n_unsafe)}, "
                f"poly_safe={len(p_safe)}, poly_unsafe={len(p_unsafe)})"
            )

    return merged_anchor_bank