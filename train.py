"""
QLoRA fine-tuning of Mistral-7B using PEFT + TRL SFTTrainer.
Tracks gradient norms, LR schedule, and eval loss in Weights & Biases.
Run on Kaggle with a T4/P100 GPU (16 GB VRAM).
"""

import os

# pyrefly: ignore [missing-import]
import torch

# pyrefly: ignore [missing-import]
import wandb

# pyrefly: ignore [missing-import]
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainerCallback,
)

# pyrefly: ignore [missing-import]
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType

# pyrefly: ignore [missing-import]
from trl import SFTTrainer, SFTConfig

# pyrefly: ignore [missing-import]
from config import (
    model_config, quant_config, lora_config,
    data_config, training_config, wandb_config,
)
# pyrefly: ignore [missing-import]
from dataset_prep import load_and_prepare_dataset, get_tokenizer


# ---------------------------------------------------------------------------
# W&B gradient-norm callback
# Logs per-step gradient norms so we can detect instability early.
# ---------------------------------------------------------------------------
class GradNormCallback(TrainerCallback):
    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step % args.logging_steps == 0 and model is not None:
            total_norm = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    total_norm += p.grad.data.norm(2).item() ** 2
            total_norm = total_norm ** 0.5
            wandb.log({"train/grad_norm": total_norm}, step=state.global_step)


def build_bnb_config() -> BitsAndBytesConfig:
    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    return BitsAndBytesConfig(
        load_in_4bit=quant_config.load_in_4bit,
        bnb_4bit_compute_dtype=dtype_map[quant_config.bnb_4bit_compute_dtype],
        bnb_4bit_quant_type=quant_config.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=quant_config.bnb_4bit_use_double_quant,
    )


def load_base_model(bnb_cfg: BitsAndBytesConfig):
    print(f"Loading base model: {model_config.model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        model_config.model_name,
        quantization_config=bnb_cfg,
        device_map="auto",                     # spreads across available GPU(s)
        trust_remote_code=True,
        use_auth_token=model_config.use_auth_token,
    )
    model.config.use_cache = False             # incompatible with gradient checkpointing
    model.config.pretraining_tp = 1           # disables tensor parallelism (single GPU)
    return model


def attach_lora(model):
    model = prepare_model_for_kbit_training(model)  # freezes base, casts norms to fp32

    peft_cfg = LoraConfig(
        r=lora_config.r,
        lora_alpha=lora_config.lora_alpha,
        target_modules=lora_config.target_modules,
        lora_dropout=lora_config.lora_dropout,
        bias=lora_config.bias,
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()
    return model


def build_sft_config() -> SFTConfig:
    return SFTConfig(
        output_dir=training_config.output_dir,
        num_train_epochs=training_config.num_train_epochs,
        per_device_train_batch_size=training_config.per_device_train_batch_size,
        per_device_eval_batch_size=training_config.per_device_eval_batch_size,
        gradient_accumulation_steps=training_config.gradient_accumulation_steps,
        gradient_checkpointing=training_config.gradient_checkpointing,
        optim=training_config.optim,
        learning_rate=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
        lr_scheduler_type=training_config.lr_scheduler_type,
        warmup_ratio=training_config.warmup_ratio,
        max_grad_norm=training_config.max_grad_norm,
        fp16=training_config.fp16,
        bf16=training_config.bf16,
        logging_steps=training_config.logging_steps,
        eval_strategy=training_config.evaluation_strategy,
        eval_steps=training_config.eval_steps,
        save_strategy=training_config.evaluation_strategy,
        save_steps=training_config.save_steps,
        save_total_limit=training_config.save_total_limit,
        load_best_model_at_end=training_config.load_best_model_at_end,
        report_to=training_config.report_to,
        run_name=training_config.run_name,
        seed=training_config.seed,
        max_seq_length=data_config.max_seq_length,
        dataset_text_field=data_config.dataset_text_field,
        packing=False,                         # cleaner loss curves without sequence packing
    )


def train():
    # ── W&B init ────────────────────────────────────────────────────────────
    wandb.init(
        project=wandb_config.project,
        entity=wandb_config.entity,
        name=training_config.run_name,
        tags=wandb_config.tags,
        notes=wandb_config.notes,
        config={
            "model": model_config.model_name,
            "dataset": data_config.dataset_name,
            "lora_r": lora_config.r,
            "lora_alpha": lora_config.lora_alpha,
            "quant": "4bit-nf4-double",
            "lr": training_config.learning_rate,
            "epochs": training_config.num_train_epochs,
            "batch_size": training_config.per_device_train_batch_size,
            "grad_accum": training_config.gradient_accumulation_steps,
            "max_seq_len": data_config.max_seq_length,
        },
    )

    # ── Data ─────────────────────────────────────────────────────────────────
    dataset = load_and_prepare_dataset()
    tokenizer = get_tokenizer()

    # ── Model ────────────────────────────────────────────────────────────────
    bnb_cfg = build_bnb_config()
    model = load_base_model(bnb_cfg)
    model = attach_lora(model)

    # ── Trainer ──────────────────────────────────────────────────────────────
    sft_cfg = build_sft_config()
    trainer = SFTTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=dataset["train"],
        eval_dataset=dataset["eval"],
        tokenizer=tokenizer,
        callbacks=[GradNormCallback()],
    )

    print("\nStarting training...")
    trainer.train()

    # ── Save adapter weights ──────────────────────────────────────────────────
    adapter_path = os.path.join(training_config.output_dir, "final_adapter")
    trainer.model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)
    print(f"\nAdapter saved to: {adapter_path}")

    wandb.finish()
    return trainer


if __name__ == "__main__":
    train()
