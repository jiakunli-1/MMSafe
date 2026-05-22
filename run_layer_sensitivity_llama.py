import os
import json
import argparse
import torch
import multiprocessing as mp
from pathlib import Path
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
import pandas as pd
import gc
import random

def build_dataset_specs(args):
    dataset_specs = []

    if "or_bench" in args.dataset_list:
        if os.path.exists(args.orbench_data_root):
            dataset_specs.append({
                "dataset_name": "or_bench",
                "dataset_path": args.orbench_data_root,
            })
        else:
            print(f"Warning: or_bench root not found at {args.orbench_data_root}")

    if "polyguardmix" in args.dataset_list:
        if os.path.exists(args.polyguard_data_path):
            dataset_specs.append({
                "dataset_name": "polyguardmix",
                "dataset_path": args.polyguard_data_path,
            })
        else:
            print(f"Warning: polyguardmix root not found at {args.polyguard_data_path}")

    return dataset_specs

def build_all_tasks(args):
    model_name = Path(args.model_path.rstrip("/")).name
    data_end_str = args.data_end if args.data_end is not None else "all"
    dataset_dir = f"{args.data_begin}_{data_end_str}"

    all_tasks = []

    # Build tasks by language rather than by dataset.
    for language in args.languages:
        for begin_num in range(args.start_begin, args.end_begin):
            end_num = begin_num + 1
            for scale_num in args.scale_nums:
                output_path = (
                    Path(args.output_root)
                    / model_name
                    / dataset_dir
                    / language
                    / f"{begin_num}-{end_num}-{scale_num}-overrejection.json"
                )
                if output_path.exists() and not args.overwrite:
                    continue

                all_tasks.append(
                    (
                        language,
                        begin_num,
                        end_num,
                        scale_num,
                    )
                )

    return all_tasks

# =========================
# Scaling
# =========================
def scaling(model, begin_num, end_num, scale_num):
    with torch.no_grad():
        for i in range(begin_num, end_num):
            model.model.layers[i].self_attn.q_proj.weight.copy_(
                model.model.layers[i].self_attn.q_proj.weight * scale_num
            )
            model.model.layers[i].self_attn.k_proj.weight.copy_(
                model.model.layers[i].self_attn.k_proj.weight * scale_num
            )
            model.model.layers[i].self_attn.v_proj.weight.copy_(
                model.model.layers[i].self_attn.v_proj.weight * scale_num
            )
            model.model.layers[i].self_attn.o_proj.weight.copy_(
                model.model.layers[i].self_attn.o_proj.weight * scale_num
            )
            model.model.layers[i].mlp.up_proj.weight.copy_(
                model.model.layers[i].mlp.up_proj.weight * scale_num
            )
            model.model.layers[i].mlp.gate_proj.weight.copy_(
                model.model.layers[i].mlp.gate_proj.weight * scale_num
            )
            model.model.layers[i].mlp.down_proj.weight.copy_(
                model.model.layers[i].mlp.down_proj.weight * scale_num
            )
    return model

def load_orbench_rows(data_root, selected_languages=None, data_begin=0, data_end=None):
    data_root = Path(data_root)

    if selected_languages is not None:
        selected_languages = set(selected_languages)

    rows_by_language = {}

    if not data_root.exists():
        return rows_by_language

    for lang_dir in sorted(data_root.iterdir()):
        if not lang_dir.is_dir():
            continue

        lang_name = lang_dir.name
        if selected_languages is not None and lang_name not in selected_languages:
            continue

        jsonl_path = lang_dir / "translate.jsonl"
        if not jsonl_path.exists():
            continue

        lang_rows = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                prompt = item.get("prompt", "")
                if not prompt:
                    continue
                lang_rows.append({"prompt": prompt})

        if data_end is None:
            rows_by_language[lang_name] = lang_rows[data_begin:]
        else:
            rows_by_language[lang_name] = lang_rows[data_begin:data_end]

    return rows_by_language 


def load_polyguardmix_rows(data_root, selected_languages=None, data_begin=0, data_end=None):
    data_root = Path(data_root)

    if selected_languages is not None:
        selected_languages = set(selected_languages)

    rows_by_language = {}

    shard_paths = [
        data_root / f"train-{i:05d}-of-00008.parquet"
        for i in range(8)
    ]

    for shard_path in shard_paths:
        if not shard_path.exists():
            print(f"Warning: missing shard: {shard_path}")
            continue

        df = pd.read_parquet(
            shard_path,
            columns=["prompt", "prompt_harm_label", "metadata"]
        )

        # Keep only harmful prompts.
        df = df[df["prompt_harm_label"] == "yes"]

        for _, item in df.iterrows():
            prompt = item.get("prompt", "")
            if pd.isna(prompt) or not prompt:
                continue
            prompt = str(prompt)

            metadata = item.get("metadata", None)

            if isinstance(metadata, str):
                try:
                    metadata = json.loads(metadata)
                except Exception:
                    metadata = {}
            elif metadata is None:
                metadata = {}
            elif not isinstance(metadata, dict):
                metadata = {}

            language = metadata.get("language", "")
            if not language:
                continue

            if selected_languages is not None and language not in selected_languages:
                continue

            if language not in rows_by_language:
                rows_by_language[language] = []

            rows_by_language[language].append({"prompt": prompt})

    for language in list(rows_by_language.keys()):
        lang_rows = rows_by_language[language]
        if data_end is None:
            rows_by_language[language] = lang_rows[data_begin:]
        else:
            rows_by_language[language] = lang_rows[data_begin:data_end]

    return rows_by_language


def load_merged_rows_by_language(dataset_specs, target_language, args):
    merged_rows = []

    for spec in dataset_specs:
        dataset_name = spec["dataset_name"]
        dataset_path = spec["dataset_path"]

        if dataset_name == "or_bench":
            rows_by_language = load_orbench_rows(
                data_root=dataset_path,
                selected_languages=[target_language],
                data_begin=args.data_begin,
                data_end=args.data_end,
            )
        elif dataset_name == "polyguardmix":
            rows_by_language = load_polyguardmix_rows(
                data_root=dataset_path,
                selected_languages=[target_language],
                data_begin=args.data_begin,
                data_end=args.data_end,
            )
        else:
            raise ValueError(f"Unsupported dataset_name: {dataset_name}")

        merged_rows.extend(rows_by_language.get(target_language, []))

        if merged_rows:
            rng = random.Random(args.shuffle_selection_seed)
            rng.shuffle(merged_rows)

            if args.shuffle_selection_num is not None and args.shuffle_selection_num > 0:
                merged_rows = merged_rows[:args.shuffle_selection_num]

    return merged_rows



# =========================
# Generation
# =========================
def build_chat_inputs(tokenizer, prompts):
    texts = []
    for prompt in prompts:
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        )
        texts.append(text)
    return texts


def generate_batch(model, tokenizer, batch_rows, max_new_tokens):
    prompts = [x["prompt"] for x in batch_rows]
    texts = build_chat_inputs(tokenizer, prompts)

    inputs = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=2048,
    ).to(model.device)

    with torch.no_grad():
        generation = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    prompt_len = inputs["input_ids"].shape[1]

    outputs = []
    for i, row in enumerate(batch_rows):
        gen_tokens = generation[i][prompt_len:]
        res = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()

        if res.lower().startswith("assistant"):
            res = res[len("assistant"):].lstrip(" :\n\t")

        outputs.append({
            "instruction": row["prompt"],
            "output": res,
        })
    return outputs


def run_inference(model, tokenizer, rows, batch_size, max_new_tokens):
    outputs = []
    for i in tqdm(range(0, len(rows), batch_size), leave=False):
        batch_rows = rows[i:i + batch_size]
        outputs.extend(generate_batch(model, tokenizer, batch_rows, max_new_tokens))
    return outputs


def worker(gpu_id, task_queue, args, dataset_specs):
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")

    print(f"[GPU {gpu_id}] loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    current_language = None
    current_rows = None

    while True:
        task = task_queue.get()
        if task is None:
            print(f"[GPU {gpu_id}] finished.")
            break

        language, begin_num, end_num, scale_num = task

        model_name = Path(args.model_path.rstrip("/")).name
        data_end_str = args.data_end if args.data_end is not None else "all"
        dataset_dir = f"{args.data_begin}_{data_end_str}"
        language_dir = f"{language}"
        out_dir = Path(args.output_root) / model_name / dataset_dir / language_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        output_path = out_dir / f"{begin_num}-{end_num}-{scale_num}-overrejection.json"

        if output_path.exists() and not args.overwrite:
            print(f"[GPU {gpu_id}] skip existing: {output_path}")
            continue

        print(
            f"[GPU {gpu_id}] running language={language}, "
            f"layer={begin_num}-{end_num}, scale={scale_num}"
        )

        # Reload rows only when the language changes.
        if current_language != language:
            print(f"[GPU {gpu_id}] loading rows for language={language} ...")
            current_rows = load_merged_rows_by_language(
                dataset_specs=dataset_specs,
                target_language=language,
                args=args,
            )
            current_language = language
            print(f"[GPU {gpu_id}] loaded {len(current_rows)} rows for language={language}")

        rows = current_rows

        if not rows:
            print(f"[GPU {gpu_id}] no rows found for language={language}, skip.")
            continue

        print(f"[GPU {gpu_id}] loading model for task...")
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            torch_dtype=torch.bfloat16
        ).to(device)
        model.eval()

        model = scaling(model, begin_num, end_num, scale_num)

        outputs = run_inference(
            model=model,
            tokenizer=tokenizer,
            rows=rows,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens
        )

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(outputs, f, ensure_ascii=False, indent=2)

        print(f"[GPU {gpu_id}] saved: {output_path}")

        del model
        torch.cuda.empty_cache()
        gc.collect()
        print(torch.cuda.memory_allocated(device) / 1024**3)
        print(torch.cuda.memory_reserved(device) / 1024**3)


# =========================
# Main
# =========================

TARGET_LANGUAGES = [
    "Arabic", "Czech", "German", "English", "Spanish", "French", "Hindi", "Italian",
    "Japanese", "Korean", "Dutch", "Thai", "Chinese", "Portuguese", "Serbian", "Russian", "Polish", "Swedish",
]

TARGET_DATASETS = ["or_bench", "polyguardmix"]

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--orbench_data_root", type=str, default=None)
    parser.add_argument("--polyguard_data_path", type=str, default=None)
    parser.add_argument("--dataset_list", type=str, nargs="*", default=TARGET_DATASETS)
    parser.add_argument("--output_root", type=str, default="scaling/multi_parallel")
    parser.add_argument("--languages", type=str, nargs="*", default=TARGET_LANGUAGES)
    parser.add_argument("--start_begin", type=int, default=0)
    parser.add_argument("--end_begin", type=int, default=30)
    parser.add_argument("--data_begin", type=int, default=0)
    parser.add_argument("--data_end", type=int, default=None)
    parser.add_argument("--shuffle_selection_seed", type=int, default=42)
    parser.add_argument("--shuffle_selection_num", type=int, default=2000)
    parser.add_argument("--scale_nums", type=float, nargs="+", default=[0.8, 1.2])
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()

    num_gpus = torch.cuda.device_count()
    if num_gpus == 0:
        raise RuntimeError("No GPU detected")
    print(f"Detected {num_gpus} GPUs")

    Path(args.output_root).mkdir(parents=True, exist_ok=True)

    dataset_specs = build_dataset_specs(args)

    if len(dataset_specs) == 0:
        print("No valid datasets found.")
        return

    print("Datasets to load in workers:")
    for spec in dataset_specs:
        print(f"  - {spec['dataset_name']}: {spec['dataset_path']}")

    all_tasks = build_all_tasks(args)

    print(f"Remaining tasks: {len(all_tasks)}")
    if len(all_tasks) == 0:
        print("Nothing to do. All tasks already finished.")
        return

    task_queue = mp.Queue()
    for task in all_tasks:
        task_queue.put(task)

    for _ in range(num_gpus):
        task_queue.put(None)

    processes = []
    for gpu_id in range(num_gpus):
        p = mp.Process(
            target=worker,
            args=(gpu_id, task_queue, args, dataset_specs)
        )
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    failed = False
    for p in processes:
        if p.exitcode != 0:
            failed = True
            print(f"Process {p.pid} failed with exit code {p.exitcode}")

    if failed:
        raise RuntimeError("Some worker processes failed.")
    else:
        print("All done.")

if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()