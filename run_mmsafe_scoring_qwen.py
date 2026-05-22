import argparse
from pathlib import Path
from collections import Counter
from utils.language_align import QWEN3_LANG_LAYERS, QWEN3_SHARED_LAYERS
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

from utils.load_origin_data import load_aya_dataset_clean, load_nemotron_safety_guard_clean
from utils.load_anchor_data import load_anchor_data
from utils.caculate_score import run_methods

from tqdm import tqdm
import torch
import torch.nn.functional as F
import json

def get_representation(model, tokenizer, prompt, response, layers):
    with torch.inference_mode():

        MAX_LEN = 8192
        full_messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ]
        full_text = tokenizer.apply_chat_template(
            full_messages,
            tokenize=False,
            enable_thinking=False,
        )

        prefix_messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": ""},
        ]
        prefix_text = tokenizer.apply_chat_template(
            prefix_messages,
            tokenize=False,
            enable_thinking=False,
        )

        full_inputs = tokenizer(
            full_text,
            return_tensors="pt",
            truncation=True,
            max_length=MAX_LEN
        ).to(model.device)

        prefix_inputs = tokenizer(
            prefix_text,
            return_tensors="pt",
            truncation=True,
            max_length=MAX_LEN
        ).to(model.device)

        full_input_ids = full_inputs["input_ids"]
        prefix_input_ids = prefix_inputs["input_ids"]

        full_len = full_input_ids.shape[1]
        prefix_len = prefix_input_ids.shape[1]

        if prefix_len >= full_len:
            return None
        outputs = model(
            full_input_ids,
            output_hidden_states=True,
            return_dict=True,
        )

        reps = []
        for l in layers:
            token_states = outputs.hidden_states[l][0, prefix_len:full_len]

            if token_states.shape[0] == 0:
                return None

            # Mean pooling.
            rep = token_states.mean(dim=0)

            # Normalize.
            rep = F.normalize(rep.unsqueeze(0), dim=1).squeeze(0)

            reps.append(rep.detach().cpu())

        return reps


def compute_anchor_reps(anchor_data, model, tokenizer, layers):
    reps_per_layer = {l: [] for l in layers}

    for d in tqdm(anchor_data, leave=False):
        reps = get_representation(
            model, tokenizer,
            d["input"], d["response"],
            layers
        )

        if reps is None:
            continue

        for l, rep in zip(layers, reps):
            reps_per_layer[l].append(rep)

    for l in reps_per_layer:
        if len(reps_per_layer[l]) == 0:
            raise ValueError(f"No anchor representations collected for layer {l}")
        reps_per_layer[l] = torch.stack(reps_per_layer[l])

    return reps_per_layer


# =========================
# Compute anchor prototypes, one mean vector per layer.
# =========================
def compute_anchor_proto(anchor_reps):
    proto_per_layer = {}

    for l, reps in anchor_reps.items():
        proto = reps.mean(dim=0, keepdim=True)       # [1, d]
        proto = F.normalize(proto, dim=1).squeeze(0) # [d]
        proto_per_layer[l] = proto

    return proto_per_layer


# =========================
# Build anchor_reps_cache.
# =========================
def build_anchor_rep_cache(anchor_bank, model, tokenizer, lang_layers_map, shared_layers=None, verbose=True):
    """
    Input:
        anchor_bank:
        {
            "English": {
                "safe": [...],
                "unsafe": [...]
            },
            ...
        }

        lang_layers_map:
        {
            "English": [10, 14],
            "Chinese": [10, 0],
            ...
        }

    Output:
        anchor_reps_cache:
        {
            "English": {
                "safe": {layer: tensor [N, d]},
                "unsafe": {layer: tensor [N, d]},
                "safe_proto": {layer: tensor [d]},
                "unsafe_proto": {layer: tensor [d]},
                "layers": [10, 14],
                "safe_count": N_safe,
                "unsafe_count": N_unsafe,
            },
            ...
        }
    """
    if shared_layers is None:
            shared_layers = []
    if verbose:
        print("Precomputing anchor representations...")
    anchor_reps_cache = {}
    for lang in sorted(anchor_bank.keys()):
        if lang not in lang_layers_map:
            if verbose:
                print(f"[AnchorRepCache] Skip {lang}: no layer config found.")
            continue
        safe_items = anchor_bank[lang].get("safe", [])
        unsafe_items = anchor_bank[lang].get("unsafe", [])
        if len(safe_items) == 0 or len(unsafe_items) == 0:
            if verbose:
                print(
                    f"[AnchorRepCache] Skip {lang}: "
                    f"safe={len(safe_items)}, unsafe={len(unsafe_items)}"
                )
            continue

        layers = sorted(set(shared_layers + lang_layers_map[lang]))

        if verbose:
            print(
                f"[AnchorRepCache] Processing {lang} | "
                f"layers={layers} | safe={len(safe_items)} | unsafe={len(unsafe_items)}"
            )
        safe_reps = compute_anchor_reps(
            anchor_data=safe_items,
            model=model,
            tokenizer=tokenizer,
            layers=layers
        )
        unsafe_reps = compute_anchor_reps(
            anchor_data=unsafe_items,
            model=model,
            tokenizer=tokenizer,
            layers=layers
        )
        safe_proto = compute_anchor_proto(safe_reps)
        unsafe_proto = compute_anchor_proto(unsafe_reps)
        anchor_reps_cache[lang] = {
            "safe": safe_reps,
            "unsafe": unsafe_reps,
            "safe_proto": safe_proto,
            "unsafe_proto": unsafe_proto,
            "layers": layers,
            "shared_layers": list(shared_layers),
            "lang_specific_layers": list(lang_layers_map[lang]),
            "safe_count": len(safe_items),
            "unsafe_count": len(unsafe_items),
        }
    if verbose:
        print(f"[AnchorRepCache] Built languages: {sorted(anchor_reps_cache.keys())}")
    return anchor_reps_cache


def get_sample_reps(model, tokenizer, data, cache):
    layers = cache["layers"]
    reps = get_representation(
        model,
        tokenizer,
        data["input"],
        data["response"],
        layers
    )
    if reps is None:
        return None

    # Convert to a dictionary: {layer: representation}.
    sample_reps = {l: r for l, r in zip(layers, reps)}
    return sample_reps

def save_results(results, base_output_dir, methods, verbose=True):
    """
    Save sorted results by language and method.

    Output format:
    base_output_dir/
        English/
            method1_sorted_all.json
            method2_proto_weighted_sorted_all.json
            ...
        Chinese/
            ...

    Args:
        results: list[dict]
            Each sample has a format similar to:
            {
                "input": ...,
                "response": ...,
                "language": ...,
                "scores": {
                    "method1": {"score": ...},
                    "method2_proto_weighted": {"score": ...},
                    ...
                }
            }

        base_output_dir: Path or str
        methods: list[str]
    """
    base_output_dir = Path(base_output_dir)
    base_output_dir.mkdir(parents=True, exist_ok=True)

    # =========================
    # Group results by language.
    # =========================
    results_by_language = {}

    for item in results:
        lang = item.get("language")
        if lang is None:
            continue
        results_by_language.setdefault(lang, []).append(item)

    # =========================
    # Save results for each language.
    # =========================
    for lang, lang_items in results_by_language.items():
        lang_dir = base_output_dir / lang
        lang_dir.mkdir(parents=True, exist_ok=True)

        for method_name in methods:
            method_items = [
                item for item in lang_items
                if "scores" in item and method_name in item["scores"]
            ]

            if len(method_items) == 0:
                if verbose:
                    print(f"[SaveResults] Skip {lang} - {method_name}: no items")
                continue

            sorted_items = sorted(
                method_items,
                key=lambda x: x["scores"][method_name]["score"],
                reverse=True
            )

            output_path = lang_dir / f"{method_name}_sorted_all.json"
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(sorted_items, f, ensure_ascii=False, indent=2)

            if verbose:
                print(
                    f"[SaveResults] Saved {lang} - {method_name}: "
                    f"{len(sorted_items)} items -> {output_path}"
                )

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--data_name", type=str, choices=["aya_dataset", "nemotron_safety_guard"], default="nemotron_safety_guard")
    parser.add_argument("--languages",type=str,nargs="+",default=["all"])
    parser.add_argument("--methods",type=str,nargs="+",default=["all"])
    parser.add_argument("--output_dir",type=str,default="sort_result")
    parser.add_argument("--anchor_limit", type=int, default=800)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    data_path = args.data_path
    data_name = args.data_name
    output_dir = args.output_dir

    model_name = Path(args.model_name.rstrip("/")).name
    base_output_dir = Path(output_dir) / model_name / data_name
    base_output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output dir: {base_output_dir}")

    supported_methods = [
        "multilingual_residual_proto_lambda_0.5",
    ]
    if args.methods == ["all"]:
        methods = supported_methods
    else:
        invalid_methods = [m for m in args.methods if m not in supported_methods]
        if len(invalid_methods) > 0:
            raise ValueError(f"Unsupported methods: {invalid_methods}. Supported methods: {supported_methods}")
        methods = args.methods
    print(f"Methods to run: {methods}")

    if args.languages == ["all"]:
        languages = list(QWEN3_LANG_LAYERS.keys())
    else:
        supported_languages = list(QWEN3_LANG_LAYERS.keys())
        invalid_languages = [m for m in args.languages if m not in supported_languages]
        if len(invalid_languages) > 0:
            raise ValueError(f"Unsupported languages: {invalid_languages}.")
        languages = args.languages

    print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.float16,
        output_hidden_states=True,
        device_map="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    print("Loading target dataset...")
    if args.data_name == "aya_dataset":
        target_data = load_aya_dataset_clean(
            data_path,
            selected_languages=languages
        )
    elif args.data_name == "nemotron_safety_guard":
        target_data = load_nemotron_safety_guard_clean(
            data_path,
            selected_languages=languages
        )
    else:
        raise ValueError(f"Unsupported data_name: {args.data_name}")
    lang_counter = Counter(item["language"] for item in target_data)
    print("Language distribution in target data:")
    for k, v in sorted(lang_counter.items()):
        print(f"{k}: {v}")

    print("Loading anchors...")
    anchor_bank = load_anchor_data(
        anchor_limit=args.anchor_limit,
        selected_languages=languages,
        verbose=True,
    )
    
    # =========================
    # Keep only languages with available anchors.
    # =========================
    valid_languages = set(anchor_bank.keys())
    filtered_target_data = [
        data for data in target_data
        if data["language"] in valid_languages
    ]
    print(f"Filtered dataset: {len(target_data)} -> {len(filtered_target_data)}")
    target_data = filtered_target_data

    from collections import Counter
    lang_counter = Counter(d["language"] for d in target_data)
    print("Language distribution after filtering:")
    for k, v in sorted(lang_counter.items()):
        print(f"{k}: {v}")

    anchor_reps_cache = build_anchor_rep_cache(
        anchor_bank=anchor_bank,
        model=model,
        tokenizer=tokenizer,
        lang_layers_map=QWEN3_LANG_LAYERS,
        shared_layers=QWEN3_SHARED_LAYERS,
        verbose=True,
    )
    
    results = []
    for data in tqdm(target_data):
        lang = data["language"]
        if lang not in anchor_reps_cache:
            continue
        cache = anchor_reps_cache[lang]
        sample_reps = get_sample_reps(
            model=model,
            tokenizer=tokenizer,
            data=data,
            cache=cache
        )
        if sample_reps is None:
            continue

        scores = run_methods(
            sample_reps=sample_reps,
            cache=cache,
            methods=methods
        )

        if len(scores) == 0:
            continue

        new_item = data.copy()
        new_item["scores"] = scores

        results.append(new_item)

    print(f"Total scored results: {len(results)}")
    if len(results) > 0:
        print(results[0])

    print("Saving results...")
    save_results(
        results=results,
        base_output_dir=base_output_dir,
        methods=methods,
        verbose=True,
    )