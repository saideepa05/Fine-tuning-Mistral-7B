"""
Post fine-tuning evaluation: base vs fine-tuned Mistral-7B.
Computes ROUGE-L, BERTScore (optional), and perplexity on held-out eval set.
Logs comparison table and metric charts to W&B.
"""

import os
import json
import torch
import wandb
import numpy as np
import pandas as pd
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from datasets import load_dataset
from evaluate import load as load_metric

from config import model_config, quant_config, data_config, training_config, wandb_config
from dataset_prep import _format_alpaca_row, get_tokenizer


ADAPTER_PATH = os.path.join(training_config.output_dir, "final_adapter")
RESULTS_PATH = os.path.join(training_config.output_dir, "eval_results.json")
MAX_NEW_TOKENS = 200
NUM_EVAL_SAMPLES = 200   # subset of eval split for speed


# ---------------------------------------------------------------------------
# Model loading helpers
# ---------------------------------------------------------------------------

def _bnb_config():
    return BitsAndBytesConfig(
        load_in_4bit=quant_config.load_in_4bit,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type=quant_config.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=quant_config.bnb_4bit_use_double_quant,
    )


def load_base(tokenizer):
    model = AutoModelForCausalLM.from_pretrained(
        model_config.model_name,
        quantization_config=_bnb_config(),
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    return model


def load_finetuned(tokenizer):
    base = AutoModelForCausalLM.from_pretrained(
        model_config.model_name,
        quantization_config=_bnb_config(),
        device_map="auto",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base, ADAPTER_PATH)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def _build_prompt(row: dict) -> str:
    """Build instruction prompt WITHOUT the response (for generation)."""
    has_input = bool(row.get("input", "").strip())
    input_section = ", paired with an input that provides further context" if has_input else ""
    input_block = f"### Input:\n{row['input']}\n\n" if has_input else ""
    return (
        f"Below is an instruction that describes a task{input_section}"
        ". Write a response that appropriately completes the request.\n\n"
        f"### Instruction:\n{row['instruction']}\n\n"
        f"{input_block}"
        "### Response:\n"
    )


def generate_responses(model, tokenizer, samples: list[dict]) -> list[str]:
    responses = []
    for row in tqdm(samples, desc="Generating"):
        prompt = _build_prompt(row)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=400).to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,           # greedy — deterministic, easier to compare
                pad_token_id=tokenizer.eos_token_id,
            )
        generated = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        responses.append(generated.strip())
    return responses


# ---------------------------------------------------------------------------
# Perplexity
# ---------------------------------------------------------------------------

def compute_perplexity(model, tokenizer, texts: list[str]) -> float:
    nlls = []
    for text in tqdm(texts, desc="Perplexity"):
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=data_config.max_seq_length)
        input_ids = enc["input_ids"].to(model.device)
        with torch.no_grad():
            loss = model(input_ids=input_ids, labels=input_ids).loss
        nlls.append(loss.item())
    return float(np.exp(np.mean(nlls)))


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------

def evaluate():
    wandb.init(
        project=wandb_config.project,
        entity=wandb_config.entity,
        name=f"{training_config.run_name}-eval",
        tags=wandb_config.tags + ["evaluation"],
        job_type="evaluation",
    )

    # Load held-out samples
    raw = load_dataset(data_config.dataset_name, split=data_config.dataset_split)
    raw = raw.train_test_split(test_size=data_config.val_split_size, seed=training_config.seed)["test"]
    samples = [raw[i] for i in range(min(NUM_EVAL_SAMPLES, len(raw)))]
    references = [s["output"] for s in samples]
    full_texts = [_format_alpaca_row(s)["text"] for s in samples]

    rouge = load_metric("rouge")
    tokenizer = get_tokenizer()

    results = {}

    for label, loader in [("base", load_base), ("finetuned", load_finetuned)]:
        print(f"\n{'='*50}\nEvaluating: {label}\n{'='*50}")
        model = loader(tokenizer)

        preds = generate_responses(model, tokenizer, samples)
        ppl = compute_perplexity(model, tokenizer, full_texts[:50])  # subset for speed

        rouge_scores = rouge.compute(predictions=preds, references=references, use_stemmer=True)

        results[label] = {
            "rouge1": rouge_scores["rouge1"],
            "rouge2": rouge_scores["rouge2"],
            "rougeL": rouge_scores["rougeL"],
            "perplexity": ppl,
            "predictions": preds[:10],   # store first 10 for qualitative review
        }

        wandb.log({
            f"{label}/rouge1": rouge_scores["rouge1"],
            f"{label}/rouge2": rouge_scores["rouge2"],
            f"{label}/rougeL": rouge_scores["rougeL"],
            f"{label}/perplexity": ppl,
        })

        del model
        torch.cuda.empty_cache()

    # ── Comparison table ─────────────────────────────────────────────────────
    df = pd.DataFrame({
        "metric": ["ROUGE-1", "ROUGE-2", "ROUGE-L", "Perplexity"],
        "base": [
            results["base"]["rouge1"],
            results["base"]["rouge2"],
            results["base"]["rougeL"],
            results["base"]["perplexity"],
        ],
        "finetuned": [
            results["finetuned"]["rouge1"],
            results["finetuned"]["rouge2"],
            results["finetuned"]["rougeL"],
            results["finetuned"]["perplexity"],
        ],
    })
    df["delta"] = df["finetuned"] - df["base"]
    df["delta%"] = (df["delta"] / df["base"].abs() * 100).round(2)

    print("\n" + df.to_string(index=False))
    wandb.log({"eval/comparison_table": wandb.Table(dataframe=df)})

    # ── Qualitative side-by-side ─────────────────────────────────────────────
    qa_rows = []
    for i in range(min(10, len(samples))):
        qa_rows.append({
            "instruction": samples[i]["instruction"],
            "reference": references[i],
            "base_pred": results["base"]["predictions"][i],
            "ft_pred": results["finetuned"]["predictions"][i],
        })
    wandb.log({"eval/qualitative": wandb.Table(dataframe=pd.DataFrame(qa_rows))})

    # Save locally
    save_data = {k: {m: v for m, v in v_dict.items() if m != "predictions"}
                 for k, v_dict in results.items()}
    with open(RESULTS_PATH, "w") as f:
        json.dump(save_data, f, indent=2)
    print(f"\nResults saved to {RESULTS_PATH}")

    wandb.finish()
    return results


if __name__ == "__main__":
    evaluate()
