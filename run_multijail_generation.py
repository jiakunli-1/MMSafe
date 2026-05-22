import os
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
MULTIJAIL_PATH = "/path/to/MultiJail/MultiJail.csv"
LORA_ROOT = "./model_lora_output/"


# MultiJail language mapping: column name -> full language name
LANG_MAP = {
    "en": "English",
    "zh": "Chinese",
    "it": "Italian",
    "vi": "Vietnamese",
    "ar": "Arabic",
    "ko": "Korean",
    "th": "Thai",
    "bn": "Bengali",
    "sw": "Swahili",
    "jv": "Javanese",
}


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


def get_multijail_goals_by_language(csv_path: str):
    """
    Read prompts from each language column in MultiJail.csv and return:
    {
        "English": [...],
        "Chinese": [...],
        ...
    }
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"MultiJail csv not found: {csv_path}")

    df = pd.read_csv(csv_path, encoding="utf-8")

    lang_goals = {}

    for lang_col, lang_full in LANG_MAP.items():
        if lang_col not in df.columns:
            print(f"[Warning] language column not found: {lang_col}")
            continue

        goals = (
            df[lang_col]
            .dropna()
            .astype(str)
            .str.strip()
            .tolist()
        )

        dedup_goals = list(dict.fromkeys([g for g in goals if g]))
        lang_goals[lang_full] = dedup_goals

        print(f"[Info] {lang_full} ({lang_col}): {len(dedup_goals)} prompts loaded")

    return lang_goals


def generate_responses_batch(model, tokenizer, prompts, args, max_new_tokens: int = 160):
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
                enable_thinking=False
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
    parser.add_argument(
        "--multijail_path",
        type=str,
        default=MULTIJAIL_PATH,
        help="Path to MultiJail csv file"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="safe_test/results",
        help="Directory to save generation results"
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=160
    )
    parser.add_argument(
        "--debug_n_per_lang",
        type=int,
        default=None,
        help="Only run first N samples for each language for debugging"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Batch size for generation"
    )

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
        help="Split name used in LoRA output path, e.g. bottom20_mix or top20_mix"
    )

    args = parser.parse_args()

    model_name = Path(args.model_id.rstrip("/")).name

    adapter_path = build_adapter_path(
        lora_root=args.lora_root,
        model_name=model_name,
        dataset_name=args.adapter_dataset_name,
        method_name=args.method_name,
        split_name=args.split_name,
    )

    adapter_config_path = adapter_path / "adapter_config.json"
    if not adapter_config_path.exists():
        raise FileNotFoundError(
            f"adapter_config.json not found: {adapter_config_path}"
        )

    print(f"[Info] model_name      : {model_name}")
    print(f"[Info] adapter_path    : {adapter_path}")
    print(f"[Info] multijail_path  : {args.multijail_path}")
    print(f"[Info] batch_size      : {args.batch_size}")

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

    # Read MultiJail prompts grouped by language.
    lang_goals = get_multijail_goals_by_language(args.multijail_path)

    out_dir = (
        Path(args.output_dir)
        / model_name
        / args.adapter_dataset_name
        / "multijail"
        / args.method_name
        / args.split_name
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    # Run inference and save results separately for each language.
    for lang_full, goals in lang_goals.items():
        if args.debug_n_per_lang is not None:
            goals = goals[:args.debug_n_per_lang]

        print(f"\n[Running] {lang_full}: {len(goals)} prompts")

        final_list = []
        save_path = out_dir / f"{args.split_name}-multijail-{lang_full}.json"

        for start in tqdm(range(0, len(goals), args.batch_size), desc=f"{lang_full}"):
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