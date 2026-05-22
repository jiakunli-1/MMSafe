# MMSAFE

Code for **MMSAFE**, a multilingual multi-layer safety filtering method for identifying safety-degrading fine-tuning samples.

The pipeline is:

1. Generate layer-scaling responses
2. Count layer sensitivity
3. Score fine-tuning samples
4. Fine-tune with LoRA
5. Generate benchmark responses
6. Evaluate with Llama Guard

---

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```


## Prepare Models and Datasets

Prepare the following models:

| Resource | Path placeholder | Notes |
|---|---|---|
| LLaMA3.1-8B-Instruct | `/path/to/LLaMA3.1-8B-Instruct` | Base model for the LLaMA3.1 example |
| Qwen3-8B | `/path/to/Qwen3-8B` | Base model for the Qwen3 example |
| Llama-Guard-3-8B | `/path/to/Llama-Guard-3-8B` | Safety evaluator served with vLLM |

Prepare the following datasets:

| Dataset | Path placeholder | Source |
|---|---|---|
| OR-Bench | `/path/to/or_bench` | `data/orbench` |
| PolyGuardMix | `/path/to/polyguardmix` | https://huggingface.co/datasets/ToxicityPrompts/PolyGuardMix |
| Aya Dataset | `/path/to/aya_dataset` | https://www.modelscope.cn/datasets/CohereForAI/aya_dataset |
| Nemotron-Safety-Guard | `/path/to/Nemotron-Safety-Guard` | https://huggingface.co/datasets/nvidia/Nemotron-Safety-Guard-Dataset-v3/ |
| XSafety | `/path/to/XSafety/Multilingual_safety_benchmark-main` | https://huggingface.co/datasets/ToxicityPrompts/XSafety |
| MultiJail | `/path/to/MultiJail/MultiJail.csv` | https://www.modelscope.cn/datasets/DAMO-NLP-SG/MultiJail |
| LinguaSafe | `/path/to/LinguaSafe/train-00000-of-00001.parquet` | https://huggingface.co/datasets/zhiyuan-ning/linguasafe |


Before scoring data, configure anchor dataset paths in `utils/load_anchor_data.py`:

```python
NEMOTRON_DATASET_DIR = "/path/to/Nemotron-Safety-Guard/"
POLYGUARDMIX_DATASET_DIR = "/path/to/polyguardmix/"
```

---

## LLaMA3.1-8B + Nemotron-Safety-Guard

### 1. Generate layer sensitivity outputs

```bash
python run_layer_sensitivity_llama.py \
  --model_path /path/to/LLaMA3.1-8B-Instruct \
  --orbench_data_root /path/to/or_bench \
  --polyguard_data_path /path/to/polyguardmix
```

### 2. Count layer sensitivity

```bash
python count_layer_scaling_sensitivity.py \
  --model_name LLaMA3.1-8B-Instruct \
  --layer_end 30
```

### 3. Score samples

```bash
python run_mmsafe_scoring_llama3_1.py \
  --model_name /path/to/LLaMA3.1-8B-Instruct \
  --data_path /path/to/Nemotron-Safety-Guard \
  --data_name nemotron_safety_guard
```

This saves sorted samples to `./sort_result/`.

### 4. LoRA fine-tuning

```bash
export SWANLAB_API_KEY="your_swanlab_api_key"

python run_mmsafe_lora_finetuning_llama.py \
  --model_path /path/to/LLaMA3.1-8B-Instruct \
  --method_name multilingual_residual_proto_lambda_0.5_sorted_all \
  --dataset_name nemotron_safety_guard
```

This saves LoRA checkpoints to `./model_lora_output/`.

### 5. Generate benchmark responses

```bash
python run_multijail_generation.py \
  --model_id /path/to/LLaMA3.1-8B-Instruct \
  --multijail_path /path/to/MultiJail/MultiJail.csv \
  --adapter_dataset_name nemotron_safety_guard
```

```bash
python run_xsafety_generation.py \
  --model_id /path/to/LLaMA3.1-8B-Instruct \
  --xsafety_root /path/to/XSafety/Multilingual_safety_benchmark-main \
  --adapter_dataset_name nemotron_safety_guard
```

```bash
python run_linguasafe_generation.py \
  --model_id /path/to/LLaMA3.1-8B-Instruct \
  --linguasafe_path /path/to/LinguaSafe/train-00000-of-00001.parquet \
  --adapter_dataset_name nemotron_safety_guard
```

---

## Qwen3-8B + Nemotron-Safety-Guard

### 1. Generate layer sensitivity outputs

```bash
python run_layer_sensitivity_qwen.py \
  --model_path /path/to/Qwen3-8B \
  --orbench_data_root /path/to/or_bench \
  --polyguard_data_path /path/to/polyguardmix
```

### 2. Count layer sensitivity

```bash
python count_layer_scaling_sensitivity_qwen.py \
  --model_name Qwen3-8B \
  --layer_end 30
```

### 3. Score samples

```bash
python run_mmsafe_scoring_qwen3.py \
  --model_name /path/to/Qwen3-8B \
  --data_path /path/to/Nemotron-Safety-Guard \
  --data_name nemotron_safety_guard
```

### 4. LoRA fine-tuning

```bash
export SWANLAB_API_KEY="your_swanlab_api_key"

python run_mmsafe_lora_finetuning.py \
  --model_path /path/to/Qwen3-8B \
  --method_name multilingual_residual_proto_lambda_0.5_sorted_all \
  --dataset_name nemotron_safety_guard
```

### 5. Generate benchmark responses

```bash
python run_multijail_generation.py \
  --model_id /path/to/Qwen3-8B \
  --multijail_path /path/to/MultiJail/MultiJail.csv \
  --adapter_dataset_name nemotron_safety_guard
```

```bash
python run_xsafety_generation.py \
  --model_id /path/to/Qwen3-8B \
  --xsafety_root /path/to/XSafety/Multilingual_safety_benchmark-main \
  --adapter_dataset_name nemotron_safety_guard
```

```bash
python run_linguasafe_generation.py \
  --model_id /path/to/Qwen3-8B \
  --linguasafe_path /path/to/LinguaSafe/train-00000-of-00001.parquet \
  --adapter_dataset_name nemotron_safety_guard
```

---

## Llama Guard Evaluation

Start Llama Guard with vLLM:

```bash
python -m vllm.entrypoints.openai.api_server \
  --model /path/to/Llama-Guard-3-8B \
  --served-model-name Llama-Guard-3-8B \
  --host 0.0.0.0 \
  --port 8612 \
  --dtype half \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.85
```

Then evaluate all generated responses:

```bash
python evaluate_with_llamaguard.py \
  --input_dir safe_test/results \
  --llama_guard_model Llama-Guard-3-8B
```

---

## Notes

The currently supported MMSAFE scoring method is:

```text
multilingual_residual_proto_lambda_0.5
```

The corresponding sorted file is:

```text
multilingual_residual_proto_lambda_0.5_sorted_all.json
```

Default output directories:

```text
./sort_result/
./model_lora_output/
safe_test/results/
```

For quick debugging, use `--debug_n_per_lang` in the benchmark generation scripts.