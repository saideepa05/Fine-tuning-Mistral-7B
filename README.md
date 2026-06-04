# Mistral-7B QLoRA Fine-Tuning

Fine-tuning Mistral-7B-v0.1 using QLoRA (4-bit quantization) and PEFT on an instruction-following dataset, with post fine-tuning evaluation and Weights & Biases tracking. Designed to run on Kaggle's free GPU tier.

---

## Project Structure

```
mistral_qlora_finetune/
├── config.py            - All hyperparameters and configuration settings
├── dataset_prep.py      - Dataset loading, formatting, and tokenization
├── train.py             - QLoRA training pipeline with SFTTrainer
├── evaluate.py          - Base vs fine-tuned model evaluation framework
├── kaggle_notebook.ipynb - End-to-end Kaggle notebook
└── requirements.txt     - Python dependencies
```

---

## What This Project Does

1. Loads Mistral-7B-v0.1 in 4-bit NF4 quantization using bitsandbytes
2. Attaches LoRA adapters to attention and MLP projection layers via PEFT
3. Fine-tunes on the Alpaca-cleaned instruction dataset using TRL SFTTrainer
4. Tracks gradient norms, learning rate schedule, and evaluation loss in W&B
5. Evaluates base vs fine-tuned model using ROUGE and perplexity metrics

---

## Results

| Metric | Base Model | Fine-Tuned | Improvement |
|---|---|---|---|
| ROUGE-1 | 0.282 | 0.336 | +19.25% |
| ROUGE-2 | 0.108 | 0.143 | +32.66% |
| ROUGE-L | 0.189 | 0.216 | +14.15% |
| Perplexity | 6.05 | 2.13 | dropped by 64.75% |

---

## Setup

### Requirements

- Kaggle account with GPU T4 enabled (free tier)
- Hugging Face account with access to Mistral-7B-v0.1
- Weights & Biases account (free tier)

### Kaggle Secrets Required

Add these two secrets in your Kaggle notebook under Add-ons > Secrets:

| Secret Name | Where to Get It |
|---|---|
| `HF_TOKEN` | huggingface.co > Settings > Access Tokens |
| `WANDB_API_KEY` | wandb.ai > Settings > API Keys |

---

## Quantization Configuration

| Setting | Value | Purpose |
|---|---|---|
| Quantization | 4-bit NF4 | Reduces model size from ~14 GB to ~4 GB |
| Double quantization | Enabled | Saves additional ~0.4 GB |
| Compute dtype | float16 | Faster computation on T4 GPU |

---

## LoRA Configuration

| Setting | Value |
|---|---|
| Rank (r) | 64 |
| Alpha | 16 |
| Dropout | 0.05 |
| Target modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| Trainable parameters | ~1% of total model parameters |

---

## Training Configuration

| Setting | Value |
|---|---|
| Dataset | yahma/alpaca-cleaned (5,000 samples subset) |
| Epochs | 1 |
| Batch size | 2 (effective 8 with gradient accumulation) |
| Learning rate | 2e-4 |
| LR scheduler | Cosine |
| Optimizer | paged_adamw_32bit |
| Max sequence length | 256 |
| Gradient checkpointing | Enabled |

---

## How to Run

### On Kaggle

1. Upload `kaggle_notebook.ipynb` to a new Kaggle notebook
2. Enable GPU T4 and Internet under notebook settings
3. Add `HF_TOKEN` and `WANDB_API_KEY` as Kaggle secrets
4. Run all cells top to bottom

### Install dependencies (cell 2 of notebook)

```bash
pip install transformers==4.40.0 peft==0.10.0 trl==0.9.6 bitsandbytes==0.45.3 accelerate==0.29.3 wandb datasets evaluate rouge-score
```

---

## W&B Tracking

The following metrics are tracked automatically during training:

- `train/loss` - Training loss per step
- `train/learning_rate` - Learning rate schedule (cosine decay)
- `train/grad_norm` - Gradient norm per step (custom callback)
- `eval/loss` - Evaluation loss every 100 steps

After evaluation, the following are logged:

- ROUGE-1, ROUGE-2, ROUGE-L for base and fine-tuned model
- Perplexity for base and fine-tuned model
- Side-by-side qualitative comparison table

---

## Dataset

**yahma/alpaca-cleaned** - A cleaned version of Stanford's Alpaca dataset containing 51,760 general-purpose instruction-following pairs. Each example consists of an instruction, an optional input, and an expected output.

Prompt format used during training:

```
Below is an instruction that describes a task. Write a response that
appropriately completes the request.

### Instruction:
{instruction}

### Response:
{output}
```

---

## Key Design Decisions

**Why NF4 quantization over INT8**
NF4 (NormalFloat4) is theoretically optimal for normally distributed weights, which LLM weights tend to follow. It preserves more information per bit compared to standard INT8.

**Why LoRA on all projection layers**
Targeting only attention projections (q, k, v, o) is common but misses the MLP layers which make up ~two-thirds of Mistral's parameters. Including gate_proj, up_proj, and down_proj gives better task adaptation.

**Why paged_adamw_32bit**
Standard AdamW stores optimizer states in GPU VRAM. Paged AdamW offloads these to CPU RAM when GPU memory is full, preventing out-of-memory errors on 16 GB T4.

**Why gradient checkpointing**
Saves approximately 40% VRAM by recomputing activations during the backward pass instead of storing them, at the cost of ~20% slower training.

---

## Extending to Domain-Specific Data

To fine-tune on a different domain, change one line in the notebook:

```python
DATASET_NAME = "gbharti/finance-alpaca"      # finance
DATASET_NAME = "medalpaca/medical_meadow_medqa"  # healthcare
```

Everything else in the pipeline remains unchanged.

---

## Limitations

- Trained on a 5,000 sample subset for Kaggle time constraints. Full dataset training requires ~65 hours on T4.
- Evaluation uses ROUGE and perplexity only. Benchmark suites (MMLU, HellaSwag) are not included.
- The merged model could not be saved due to Kaggle disk space limits (~20 GB). The adapter weights (~300 MB) are sufficient for inference with PEFT loaded.
