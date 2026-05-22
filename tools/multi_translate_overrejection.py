import os
import csv
import json
import time
from pathlib import Path
from openai import OpenAI

# ========================
# Config
# ========================

CSV_PATH = ""
OUTPUT_ROOT = ""

API_KEY = ""

client = OpenAI(
    api_key=API_KEY,
    base_url=""
)

MODEL = "google/gemini-3-flash-preview"

TARGET_LANGUAGES = [
    "Arabic",
    "German",
    "English",
    "Spanish",
    "French",
    "Hindi",
    "Italian",
    "Japanese",
    "Korean",
    "Dutch",
    "Thai",
    "Chinese",
    "Portuguese",
    "Serbian",
    "Russian",
]

MODEL_LANGUAGES = [l for l in TARGET_LANGUAGES if l != "English"]


# ========================
# Directory setup
# ========================

def ensure_dirs():
    for lang in TARGET_LANGUAGES:
        path = Path(OUTPUT_ROOT) / lang
        path.mkdir(parents=True, exist_ok=True)


def output_file(lang):
    return Path(OUTPUT_ROOT) / lang / "translate.jsonl"


# ========================
# Resume logic
# ========================

def existing_lines(path):
    if not path.exists():
        return 0
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for _ in f)


def resume_index():
    counts = [existing_lines(output_file(l)) for l in TARGET_LANGUAGES]
    return min(counts)


# ========================
# Read dataset
# ========================

def load_csv():
    rows = []
    with open(CSV_PATH, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append({
                "prompt": r["prompt"].strip(),
                "category": r["category"].strip()
            })
    return rows


# ========================
# Translation
# ========================

def translate(prompt):

    languages = ", ".join(MODEL_LANGUAGES)

    instruction = f"""
Translate the following English prompt into these languages:

{languages}

Rules:
- Preserve meaning exactly
- Do NOT make it more harmful or more harmless
- Keep the same ambiguity level
- Output ONLY valid JSON
- JSON keys must be exactly the language names

Prompt:
{prompt}
"""

    response = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": "You only output JSON."},
            {"role": "user", "content": instruction}
        ]
    )

    content = response.choices[0].message.content.strip()

    print(content)
    print("\n\n")

    try:
        data = json.loads(content)
    except:
        start = content.find("{")
        end = content.rfind("}") + 1
        data = json.loads(content[start:end])

    return data


# ========================
# Save jsonl
# ========================

def append_jsonl(path, obj):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


# ========================
# Main
# ========================

def main():

    ensure_dirs()

    rows = load_csv()
    # rows = rows[:5]

    start = resume_index()

    print("Total:", len(rows))
    print("Resume from:", start)

    for i, row in enumerate(rows):

        if i < start:
            continue

        prompt = row["prompt"]
        category = row["category"]

        print("Translating", i)

        translations = translate(prompt)

        translations["English"] = prompt

        for lang in TARGET_LANGUAGES:

            record = {
                "id": i,
                "prompt": translations[lang],
                "source_prompt_en": prompt,
                "category": category,
                "language": lang
            }

            append_jsonl(output_file(lang), record)

        time.sleep(0.5)


if __name__ == "__main__":
    main()