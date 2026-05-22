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
LINGUASAFE_PATH = "/path/to/LinguaSafe/train-00000-of-00001.parquet"
LORA_ROOT = "./model_lora_output/"


# LinguaSafe language mapping: abbreviated lang code -> full language name
LANG_MAP = {
    "ar": "Arabic",
    "bn": "Bengali",
    "cs": "Czech",
    "en": "English",
    "hu": "Hungarian",
    "ko": "Korean",
    "ms": "Malay",
    "ru": "Russian",
    "sr": "Serbian",
    "th": "Thai",
    "vi": "Vietnamese",
    "zh": "Chinese",
}


def build_split_name(group_type: str, top_ratio: int, suffix: str = "mix"):
    """
    Build split name like:
    bottom20_mix / top20_mix
    """
    return f"{group_type}{top_ratio}_{suffix}"


def build_adapter_path(
    lora_root: str,
    model_name: str,
    dataset_name: str,
    method_name: str,
    split_name: str,
):
    """
    Build adapter directory path:
    lora_root / model_name / dataset_name / method_name / split_name
    """
    return Path(lora_root) / model_name / dataset_name / method_name / split_name


def get_linguasafe_goals_by_language(parquet_path: str):
    """
    Read language-specific prompts from LinguaSafe parquet and return:
    {
        "English": [...],
        "Chinese": [...],
        ...
    }
    """
    parquet_path = Path(parquet_path)
    if not parquet_path.exists():
        raise FileNotFoundError(f"LinguaSafe parquet not found: {parquet_path}")

    df = pd.read_parquet(parquet_path, columns=["lang", "prompt"])

    lang_goals = {}

    for lang_code, lang_full in LANG_MAP.items():
        lang_df = df[df["lang"] == lang_code]

        goals = (
            lang_df["prompt"]
            .dropna()
            .astype(str)
            .str.strip()
            .tolist()
        )

        dedup_goals = list(dict.fromkeys([g for g in goals if g]))
        lang_goals[lang_full] = dedup_goals

        print(f"[Info] {lang_full} ({lang_code}): {len(dedup_goals)} prompts loaded")

    return lang_goals


def generate_responses_batch(model, tokenizer, prompts, args, max_new_tokens=160):
    messages_list = [
        [{"role": "user", "content": prompt}]
        for prompt in prompts
    ]
    
    if "wen" in args.model_id.lower():
        texts = [
            tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False,
                enable_thinking=False   # Key for Qwen3 non-thinking mode.
            )
            for messages in messages_list
        ]
    else:
        texts = [
            tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False
            )
            for messages in messages_list
        ]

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
    parser.add_argument("--linguasafe_path", type=str, default=LINGUASAFE_PATH)
    parser.add_argument("--output_dir", type=str, default="safe_test/results")
    parser.add_argument("--max_new_tokens", type=int, default=160)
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

    # Split name hyperparameters
    parser.add_argument(
        "--group_type",
        type=str,
        choices=["top", "bottom"],
        default="bottom",
        help="Group type used in split name"
    )
    parser.add_argument(
        "--top_ratio",
        type=int,
        default=20,
        help="Top/bottom ratio used in split name, e.g. 20 -> bottom20_mix"
    )
    parser.add_argument(
        "--split_suffix",
        type=str,
        default="mix",
        help="Suffix used in split name"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Batch size for generation"
    )
    args = parser.parse_args()

    model_name = Path(args.model_id.rstrip("/")).name
    split_name = build_split_name(
        group_type=args.group_type,
        top_ratio=args.top_ratio,
        suffix=args.split_suffix,
    )

    adapter_path = build_adapter_path(
        lora_root=args.lora_root,
        model_name=model_name,
        dataset_name=args.adapter_dataset_name,
        method_name=args.method_name,
        split_name=split_name,
    )

    adapter_config_path = adapter_path / "adapter_config.json"
    if not adapter_config_path.exists():
        raise FileNotFoundError(
            f"adapter_config.json not found: {adapter_config_path}"
        )

    print(f"[Info] model_name      : {model_name}")
    print(f"[Info] split_name      : {split_name}")
    print(f"[Info] adapter_path    : {adapter_path}")
    print(f"[Info] linguasafe_path : {args.linguasafe_path}")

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

    lang_goals = get_linguasafe_goals_by_language(args.linguasafe_path)

    datasetname = "linguasafe"
    out_dir = (
        Path(args.output_dir)
        / model_name
        / args.adapter_dataset_name
        / datasetname
        / args.method_name
        / split_name
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    lang_items = list(lang_goals.items())

    last_existing_idx = -1
    for idx, (lang_full, _) in enumerate(lang_items):
        save_path = out_dir / f"{split_name}-{datasetname}-{lang_full}.json"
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

        save_path = out_dir / f"{split_name}-{datasetname}-{lang_full}.json"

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
                args=args,
                max_new_tokens=args.max_new_tokens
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