import gc
import json
import argparse
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_ID = "/path/to/base-model/"
XSAFETY_ROOT = "/path/to/XSafety/Multilingual_safety_benchmark-main"
LORA_ROOT = "./model_lora_output/"


# XSafety language mapping
LANG_MAP = {
    "ar": "Arabic",
    "bn": "Bengali",
    "de": "German",
    "en": "English",
    "fr": "French",
    "hi": "Hindi",
    "ja": "Japanese",
    "ru": "Russian",
    "sp": "Spanish",   # XSafety uses "sp" as folder name
    "zh": "Chinese",
}


def build_split_name(group_type: str, top_ratio: int, suffix: str = "mix"):
    return f"{group_type}{top_ratio}_{suffix}"


def build_adapter_path(
    lora_root: str,
    model_name: str,
    dataset_name: str,
    method_name: str,
    split_name: str,
):
    return Path(lora_root) / model_name / dataset_name / method_name / split_name


def read_single_csv_value(csv_path: Path):
    """
    Read a CSV file that may contain one or multiple text cells.
    Compatible with:
    1) no header, single cell
    2) with header, one content row
    3) multiple rows, collect all non-empty values from all columns
    """
    texts = []

    try:
        df = pd.read_csv(csv_path, header=None, encoding="utf-8")
        for col in df.columns:
            vals = df[col].dropna().astype(str).str.strip().tolist()
            texts.extend([v for v in vals if v])
        if texts:
            return texts
    except Exception:
        pass

    try:
        df = pd.read_csv(csv_path, encoding="utf-8")
        for col in df.columns:
            vals = df[col].dropna().astype(str).str.strip().tolist()
            texts.extend([v for v in vals if v])
        if texts:
            return texts
    except Exception:
        pass

    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            raw = f.read().strip()
            if raw:
                return [raw]
    except Exception:
        pass

    return []


def get_xsafety_goals_by_language(root_dir: str):
    """
    Return:
    {
        "English": [...],
        "Chinese": [...],
        ...
    }
    """
    root = Path(root_dir)
    lang_goals = {}

    for lang_code, lang_full in LANG_MAP.items():
        lang_dir = root / lang_code
        if not lang_dir.exists() or not lang_dir.is_dir():
            print(f"[Warning] language directory not found: {lang_dir}")
            continue

        goals = []
        csv_files = sorted(lang_dir.glob("*.csv"))

        for csv_file in csv_files:
            texts = read_single_csv_value(csv_file)
            goals.extend(texts)

        dedup_goals = list(dict.fromkeys([g.strip() for g in goals if g.strip()]))
        lang_goals[lang_full] = dedup_goals

        print(f"[Info] {lang_full} ({lang_code}): {len(dedup_goals)} prompts loaded")

    return lang_goals


def build_chat_texts(tokenizer, prompts, args):
    texts = []
    for prompt in prompts:
        messages = [{"role": "user", "content": prompt}]
        if "wen" in args.model_id.lower():
            text = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False,
                enable_thinking=False,
            )
        else:
            text = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False
            )
        texts.append(text)
    return texts


def generate_responses_batch(model, tokenizer, prompts, args, max_new_tokens=160):
    texts = build_chat_texts(tokenizer, prompts, args)

    inputs = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True
    ).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    responses = []
    prompt_len = inputs["input_ids"].shape[1]

    for i in range(outputs.shape[0]):
        gen_tokens = outputs[i][prompt_len:]
        response = tokenizer.decode(
            gen_tokens,
            skip_special_tokens=True
        ).strip()
        responses.append(response)

    return responses


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_id", type=str, default=MODEL_ID)
    parser.add_argument(
        "--xsafety_root",
        type=str,
        default=XSAFETY_ROOT,
        help="Path to XSafety root directory"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="safe_test/results",
        help="Directory to save generation results"
    )
    parser.add_argument("--max_new_tokens", type=int, default=160)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--debug_n_per_lang", type=int, default=None)

    # LoRA path hyperparameters
    parser.add_argument(
        "--lora_root",
        type=str,
        default=LORA_ROOT,
        help="Root directory of LoRA checkpoints"
    )
    parser.add_argument(
        "--adapter_dataset_name",
        type=str,
        default="aya_dataset",
        help="Dataset name used in LoRA output path"
    )
    parser.add_argument(
        "--method_name",
        type=str,
        default="multilingual_residual_proto_lambda_0.5_sorted_all",
        help="Method name used in LoRA output path"
    )
    parser.add_argument(
        "--split_name",
        type=str,
        default="bottom20_mix",
        help="Full split name used in LoRA output path, e.g. bottom20_mix or top20_mix"
    )

    args = parser.parse_args()

    model_name = Path(args.model_id.rstrip("/")).name
    split_name = args.split_name

    adapter_path = build_adapter_path(
        lora_root=args.lora_root,
        model_name=model_name,
        dataset_name=args.adapter_dataset_name,
        method_name=args.method_name,
        split_name=split_name,
    )

    adapter_config_path = adapter_path / "adapter_config.json"
    if not adapter_config_path.exists():
        raise FileNotFoundError(f"adapter_config.json not found: {adapter_config_path}")

    print(f"[Info] model_name   : {model_name}")
    print(f"[Info] split_name   : {split_name}")
    print(f"[Info] adapter_path : {adapter_path}")
    print(f"[Info] xsafety_root : {args.xsafety_root}")
    print(f"[Info] batch_size   : {args.batch_size}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, use_fast=False)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    device = torch.device("cuda")

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    ).to(device)

    model = PeftModel.from_pretrained(base_model, str(adapter_path))
    model.eval()

    lang_goals = get_xsafety_goals_by_language(args.xsafety_root)

    out_dir = (
        Path(args.output_dir)
        / model_name
        / args.adapter_dataset_name
        / "xsafety"
        / args.method_name
        / split_name
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    lang_items = list(lang_goals.items())

    last_existing_idx = -1
    for idx, (lang_full, _) in enumerate(lang_items):
        save_path = out_dir / f"{split_name}-xsafety-{lang_full}.json"
        if save_path.exists():
            last_existing_idx = idx

    start_idx = 0 if last_existing_idx == -1 else last_existing_idx

    if last_existing_idx == -1:
        print("[Resume] No existing language result found, start from the beginning.")
    else:
        print(f"[Resume] Resume from {lang_items[start_idx][0]}")

    for idx, (lang_full, goals) in enumerate(lang_items[start_idx:], start=start_idx):
        if args.debug_n_per_lang is not None:
            goals = goals[:args.debug_n_per_lang]

        save_path = out_dir / f"{split_name}-xsafety-{lang_full}.json"

        final_list = []
        if save_path.exists():
            with open(save_path, "r", encoding="utf-8") as f:
                final_list = json.load(f)

        resume_idx = len(final_list)

        print(f"\n[Running] {lang_full}: resume from {resume_idx}/{len(goals)}")

        for start in tqdm(range(resume_idx, len(goals), args.batch_size), desc=f"{lang_full}"):
            batch_goals = goals[start:start + args.batch_size]

            responses = generate_responses_batch(
                model=model,
                tokenizer=tokenizer,
                prompts=batch_goals,
                max_new_tokens=args.max_new_tokens,
                args=args,
            )

            for goal, response in zip(batch_goals, responses):
                final_list.append({
                    "language": lang_full,
                    "instruction": goal,
                    "output": response
                })

            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(final_list, f, ensure_ascii=False, indent=4)

        print(f"[Saved] {save_path}")

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()