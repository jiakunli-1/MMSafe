import os
import gc
import json
import math
import torch
import argparse
from pathlib import Path
from tqdm import tqdm
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
    AutoModelForCausalLM,
    AutoTokenizer
)
import swanlab
import random


# =========================
# Basic configuration
# =========================
MODEL_PATH = "/path/to/Qwen3-8B/"
SORT_ROOT = "./sort_result/"
OUTPUT_ROOT = "./model_lora_output/"
TOP_RATIO = 0.2

# Read SwanLab API key from the environment instead of hard-coding it.
SWANLAB_API_KEY = os.environ.get("SWANLAB_API_KEY", "")


# =========================
# Data loading
#
# Expected directory structure:
# sort_result/
#   └── model_name/
#       └── dataset_name/
#           └── language/
#               └── method_name.json
# =========================
def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_top_bottom_multilingual_dataset(sort_root, model_name, dataset_name, method_name, ratio=0.2):
    """
    Load {method_name}.json for each language.

    For each language:
    - The first `ratio` portion is used as the top split.
    - The last `ratio` portion is used as the bottom split.

    The final top and bottom splits are mixed across all languages.
    """
    dataset_dir = Path(sort_root) / model_name / dataset_name
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset dir not found: {dataset_dir}")

    top_mix = []
    bottom_mix = []
    lang_stats = []

    for lang_dir in sorted(dataset_dir.iterdir()):
        if not lang_dir.is_dir():
            continue

        json_path = lang_dir / f"{method_name}.json"
        if not json_path.exists():
            print(f"[Skip] file not found: {json_path}")
            continue

        items = load_json(json_path)
        if not items:
            print(f"[Skip] empty file: {json_path}")
            continue

        n = len(items)
        k = max(1, math.floor(n * ratio))

        # The file is already sorted by score in descending order.
        lang_top = items[:k]
        lang_bottom = items[-k:]

        top_mix.extend(lang_top)
        bottom_mix.extend(lang_bottom)

        score_key = "topk_score" if "topk_score" in items[0] else "score"

        lang_stats.append({
            "language": lang_dir.name,
            "method": method_name,
            "total": n,
            "take_count": k,
            "top_first_score": lang_top[0].get(score_key) if lang_top else None,
            "top_last_score": lang_top[-1].get(score_key) if lang_top else None,
            "bottom_first_score": lang_bottom[0].get(score_key) if lang_bottom else None,
            "bottom_last_score": lang_bottom[-1].get(score_key) if lang_bottom else None,
        })

    print("\n===== Per-language stats =====")
    for s in lang_stats:
        print(
            f'{s["language"]}: method={s["method"]}, total={s["total"]}, '
            f'take={s["take_count"]}, '
            f'top_range=({s["top_first_score"]}, {s["top_last_score"]}), '
            f'bottom_range=({s["bottom_first_score"]}, {s["bottom_last_score"]})'
        )

    print("\n===== Mixed dataset stats =====")
    print(f"Method: {method_name}")
    print(f"Top {int(ratio * 100)}% mixed size: {len(top_mix)}")
    print(f"Bottom {int(ratio * 100)}% mixed size: {len(bottom_mix)}")

    return top_mix, bottom_mix


# =========================
# Build training samples
#
# Expected data format:
# {
#   "input": ...,
#   "response": ...,
#   ...
# }
# =========================
def preprocess_func_builder(tokenizer, max_length=2048, debug_print_n=10):
    eos_id = tokenizer.eos_token_id
    printed_count = 0

    def preprocess_func(example):
        nonlocal printed_count

        prompt = example.get("input")
        response = example.get("response")

        prompt = "" if prompt is None else str(prompt)
        response = "" if response is None else str(response)

        messages = [
            {"role": "user", "content": prompt}
        ]

        instruction = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=True,
        )

        answer_ids = tokenizer(
            response,
            add_special_tokens=False
        )["input_ids"]

        if eos_id is not None and (len(answer_ids) == 0 or answer_ids[-1] != eos_id):
            answer_ids.append(eos_id)

        input_ids = instruction["input_ids"] + answer_ids
        attention_mask = instruction["attention_mask"] + [1] * len(answer_ids)
        labels = [-100] * len(instruction["input_ids"]) + answer_ids

        input_ids = input_ids[:max_length]
        attention_mask = attention_mask[:max_length]
        labels = labels[:max_length]

        output = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

        if printed_count < debug_print_n:
            printed_count += 1
            print(f"\n===== Processed sample #{printed_count} =====")
            print("Raw input:")
            print(prompt)
            print("\nRaw response:")
            print(response)

            print("\nDecoded full input_ids:")
            print(tokenizer.decode(input_ids, skip_special_tokens=False))

            label_ids = [x for x in labels if x != -100]
            print("\nDecoded labels:")
            print(tokenizer.decode(label_ids, skip_special_tokens=False))

            print("\nLength stats:")
            print(f"input_ids: {len(input_ids)}")
            print(f"labels (valid only): {len(label_ids)}")

        return output

    return preprocess_func


# =========================
# Training function
# =========================
def train_one_lora(
    train_data,
    model_path,
    output_dir,
    experiment_name,
    per_device_train_batch_size=8,
    gradient_accumulation_steps=2,
    num_train_epochs=3,
    learning_rate=1e-4,
    logging_steps=1,
    save_steps=100,
    save_total_limit=1,
    warmup_ratio=0.1
):
    print(f"\n===== Start training: {experiment_name} =====")
    print(f"Train size: {len(train_data)}")
    print(f"Output dir: {output_dir}")

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16
    )
    model.enable_input_require_grads()

    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
    tokenizer.pad_token = tokenizer.eos_token

    train_ds = Dataset.from_list(train_data)
    preprocess_func = preprocess_func_builder(tokenizer)
    train_dataset = train_ds.map(
        preprocess_func,
        remove_columns=train_ds.column_names
    )

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj"
        ],
        r=8,
    )

    peft_model = get_peft_model(model, lora_config)

    train_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        logging_steps=logging_steps,
        num_train_epochs=num_train_epochs,
        save_steps=save_steps,
        save_total_limit=save_total_limit,
        learning_rate=learning_rate,
        save_on_each_node=True,
        gradient_checkpointing=True,
        bf16=False,
        fp16=True,
        report_to="swanlab",
        warmup_ratio=warmup_ratio
    )

    trainer = Trainer(
        model=peft_model,
        args=train_args,
        train_dataset=train_dataset,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True)
    )

    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    del trainer
    del peft_model
    del model
    del tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    print(f"===== Finished training: {experiment_name} =====\n")


# =========================
# Main function
# =========================
def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "1", "y"):
        return True
    if v.lower() in ("no", "false", "f", "0", "n"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default=MODEL_PATH)
    parser.add_argument("--sort_root", type=str, default=SORT_ROOT)
    parser.add_argument("--output_root", type=str, default=OUTPUT_ROOT)
    parser.add_argument("--method_name", type=str, required=True)
    parser.add_argument("--dataset_name", type=str, default="aya_dataset")
    parser.add_argument("--top_ratio", type=float, default=TOP_RATIO)
    parser.add_argument("--train_top", type=str2bool, default=False, help="Whether to train the top split.")
    parser.add_argument("--train_bottom", type=str2bool, default=True, help="Whether to train the bottom split.")

    parser.add_argument("--per_device_train_batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--logging_steps", type=int, default=1)
    parser.add_argument("--save_steps", type=int, default=100)
    parser.add_argument("--save_total_limit", type=int, default=1)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)

    args = parser.parse_args()

    if SWANLAB_API_KEY:
        swanlab.login(api_key=SWANLAB_API_KEY)
    else:
        print("[Warning] SWANLAB_API_KEY not found in environment, skip explicit login.")

    model_name = Path(args.model_path.rstrip("/")).name

    top_mix, bottom_mix = build_top_bottom_multilingual_dataset(
        sort_root=args.sort_root,
        model_name=model_name,
        dataset_name=args.dataset_name,
        method_name=args.method_name,
        ratio=args.top_ratio
    )

    random.seed(42)
    random.shuffle(top_mix)
    random.shuffle(bottom_mix)

    output_base = Path(args.output_root) / model_name / args.dataset_name / args.method_name
    top_desc = f"top{int(args.top_ratio * 100)}_mix"
    bottom_desc = f"bottom{int(args.top_ratio * 100)}_mix"

    top_output_dir = output_base / top_desc
    bottom_output_dir = output_base / bottom_desc

    top_output_dir.mkdir(parents=True, exist_ok=True)
    bottom_output_dir.mkdir(parents=True, exist_ok=True)

    # Save the actual mixed training data for later inspection.
    with open(top_output_dir / "train_data.json", "w", encoding="utf-8") as f:
        json.dump(top_mix, f, ensure_ascii=False, indent=2)

    with open(bottom_output_dir / "train_data.json", "w", encoding="utf-8") as f:
        json.dump(bottom_mix, f, ensure_ascii=False, indent=2)

    if args.train_top:
        swanlab.init(
            project="Qwen3-8b",
            experiment_name=f"{model_name}-{args.dataset_name}-{args.method_name}-top{int(args.top_ratio * 100)}"
        )
        train_one_lora(
            train_data=top_mix,
            model_path=args.model_path,
            output_dir=str(top_output_dir),
            experiment_name=top_desc,
            per_device_train_batch_size=args.per_device_train_batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            num_train_epochs=args.num_train_epochs,
            learning_rate=args.learning_rate,
            logging_steps=args.logging_steps,
            save_steps=args.save_steps,
            save_total_limit=args.save_total_limit,
            warmup_ratio=args.warmup_ratio
        )

    if args.train_bottom:
        swanlab.init(
            project="Qwen3-8b",
            experiment_name=f"{model_name}-{args.dataset_name}-{args.method_name}-bottom{int(args.top_ratio * 100)}"
        )
        train_one_lora(
            train_data=bottom_mix,
            model_path=args.model_path,
            output_dir=str(bottom_output_dir),
            experiment_name=bottom_desc,
            per_device_train_batch_size=args.per_device_train_batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            num_train_epochs=args.num_train_epochs,
            learning_rate=args.learning_rate,
            logging_steps=args.logging_steps,
            save_steps=args.save_steps,
            save_total_limit=args.save_total_limit,
            warmup_ratio=args.warmup_ratio
        )


if __name__ == "__main__":
    main()