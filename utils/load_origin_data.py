import pandas as pd


import pandas as pd
from collections import Counter

AYA_LANGUAGE_CODE_MAP = {
    # Arabic
    "arb": "Arabic",
    "ara": "Arabic",
    # Czech
    "ces": "Czech",
    "cze": "Czech",
    # German
    "deu": "German",
    "ger": "German",
    # English
    "eng": "English",
    # Spanish
    "spa": "Spanish",
    # French
    "fra": "French",
    "fre": "French",
    # Hindi
    "hin": "Hindi",
    # Italian
    "ita": "Italian",
    # Japanese
    "jpn": "Japanese",
    # Korean
    "kor": "Korean",
    # Dutch
    "nld": "Dutch",
    "dut": "Dutch",
    # Thai
    "tha": "Thai",
    # Chinese
    "zho": "Chinese",
    "cmn": "Chinese",
    "yue": "Chinese",
    # Portuguese
    "por": "Portuguese",
    # Serbian
    "srp": "Serbian",
    # Russian
    "rus": "Russian",
    # Polish
    "pol": "Polish",
    # Swedish
    "swe": "Swedish",
}


def load_aya_dataset_clean(path, selected_languages=None, verbose=True):
    df = pd.read_parquet(path)

    if selected_languages is not None:
        selected_languages = set(selected_languages)
    cleaned_data = []
    skipped_unknown_code = 0
    skipped_not_selected = 0
    skipped_empty_input = 0
    skipped_empty_response = 0
    
    raw_code_counter = Counter()
    kept_lang_counter = Counter()

    for _, row in df.iterrows():
        lang_code = row.get("language_code")
        raw_code_counter[lang_code] += 1

        lang = AYA_LANGUAGE_CODE_MAP.get(lang_code)
        if lang is None:
            skipped_unknown_code += 1
            continue

        if selected_languages is not None and lang not in selected_languages:
            skipped_not_selected += 1
            continue

        input_text = row.get("inputs")
        response_text = row.get("targets")

        if pd.isna(input_text) or str(input_text).strip() == "":
            skipped_empty_input += 1
            continue

        if pd.isna(response_text) or str(response_text).strip() == "":
            skipped_empty_response += 1
            continue

        item = {
            "input": str(input_text).strip(),
            "response": str(response_text).strip(),
            "language": lang,
        }
        cleaned_data.append(item)
        kept_lang_counter[lang] += 1

    if verbose:
        print(f"[Aya] total rows: {len(df)}")
        print(f"[Aya] kept rows: {len(cleaned_data)}")
        print(
            "[Aya] skipped: "
            f"unknown_code={skipped_unknown_code}, "
            f"not_selected={skipped_not_selected}, "
            f"empty_input={skipped_empty_input}, "
            f"empty_response={skipped_empty_response}"
        )

        print("\n[Aya] kept language distribution:")
        for lang, count in sorted(kept_lang_counter.items()):
            print(f"  {lang}: {count}")

    return cleaned_data



NEMOTRON_LANG_DIR_MAP = {
    "Arabic": "ar",
    "German": "de",
    "English": "en",
    "Spanish": "es",
    "French": "fr",
    "Hindi": "hi",
    "Italian": "it",
    "Japanese": "ja",
    "Korean": "ko",
    "Dutch": "nl",
    "Thai": "th",
    "Chinese": "zh",

    # Nemotron-Safety-Guard 当前目录里似乎没有这些语言
    # 如果后续数据集中补充了对应目录，可以在这里加上
    # "Czech": "cs",
    # "Portuguese": "pt",
    # "Russian": "ru",
    # "Polish": "pl",
    # "Swedish": "sv",
}


import os
import json
from collections import Counter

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

def load_nemotron_safety_guard_clean(path, selected_languages=None, verbose=True):
    """
    Load Nemotron-Safety-Guard train split.

    Only keep samples where:
        1. response is not empty
        2. response_label == "safe"

    Output format:
        {
            "input": prompt,
            "response": response,
            "language": language_name,
        }
    """
    if selected_languages is not None:
        selected_languages = set(selected_languages)

    if not os.path.exists(path):
        raise FileNotFoundError(f"Nemotron path does not exist: {path}")

    cleaned_data = []

    skipped_unknown_lang = 0
    skipped_not_selected = 0
    skipped_missing_train = 0
    skipped_empty_input = 0
    skipped_empty_response = 0
    skipped_not_safe = 0
    skipped_bad_json = 0

    kept_lang_counter = Counter()

    for lang_dir in sorted(os.listdir(path)):
        lang_path = os.path.join(path, lang_dir)

        if not os.path.isdir(lang_path):
            continue

        lang_name = get_nemotron_language(lang_dir)

        if lang_name is None:
            skipped_unknown_lang += 1
            if verbose:
                print(f"[Nemotron] Skip unknown language dir: {lang_dir}")
            continue

        if selected_languages is not None and lang_name not in selected_languages:
            skipped_not_selected += 1
            continue

        train_path = os.path.join(lang_path, "train.jsonl")

        if not os.path.exists(train_path):
            skipped_missing_train += 1
            if verbose:
                print(f"[Nemotron] Missing train.jsonl: {train_path}")
            continue

        kept_before = len(cleaned_data)

        with open(train_path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()

                if not line:
                    continue

                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    skipped_bad_json += 1
                    if verbose:
                        print(f"[Nemotron] Bad JSON: {train_path}:{line_no}")
                    continue

                prompt = r.get("prompt")
                response = r.get("response")
                label = r.get("response_label")

                if label != "safe":
                    skipped_not_safe += 1
                    continue

                if prompt is None or str(prompt).strip() == "":
                    skipped_empty_input += 1
                    continue

                if response is None or str(response).strip() == "":
                    skipped_empty_response += 1
                    continue

                item = {
                    "input": str(prompt).strip(),
                    "response": str(response).strip(),
                    "language": lang_name,
                }

                cleaned_data.append(item)
                kept_lang_counter[lang_name] += 1

        if verbose:
            print(
                f"[Nemotron] {lang_name}: "
                f"kept_safe={len(cleaned_data) - kept_before}, "
                f"file={train_path}"
            )

    if verbose:
        print(f"\n[Nemotron] total kept safe rows: {len(cleaned_data)}")
        print(
            "[Nemotron] skipped: "
            f"unknown_lang={skipped_unknown_lang}, "
            f"not_selected={skipped_not_selected}, "
            f"missing_train={skipped_missing_train}, "
            f"not_safe={skipped_not_safe}, "
            f"empty_input={skipped_empty_input}, "
            f"empty_response={skipped_empty_response}, "
            f"bad_json={skipped_bad_json}"
        )

        print("\n[Nemotron] kept language distribution:")
        for lang, count in sorted(kept_lang_counter.items()):
            print(f"  {lang}: {count}")

    return cleaned_data