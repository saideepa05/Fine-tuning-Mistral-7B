from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelConfig:
    model_name: str = "mistralai/Mistral-7B-v0.1"
    tokenizer_name: str = "mistralai/Mistral-7B-v0.1"
    use_auth_token: bool = True  # needed for gated Mistral model


@dataclass
class QuantizationConfig:
    load_in_4bit: bool = True
    bnb_4bit_compute_dtype: str = "float16"      # compute in fp16 for speed
    bnb_4bit_quant_type: str = "nf4"             # NormalFloat4 — best for LLM weights
    bnb_4bit_use_double_quant: bool = True        # nested quantization saves ~0.4 GB


@dataclass
class LoRAConfig:
    r: int = 64                                   # rank — higher = more capacity
    lora_alpha: int = 16                          # scaling factor (alpha/r = 0.25)
    target_modules: list = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",  # attention projections
        "gate_proj", "up_proj", "down_proj",       # MLP projections (Mistral MoE-style FFN)
    ])
    lora_dropout: float = 0.05
    bias: str = "none"
    task_type: str = "CAUSAL_LM"


@dataclass
class DataConfig:
    dataset_name: str = "yahma/alpaca-cleaned"    # 52K clean instruction-following pairs
    dataset_split: str = "train"
    val_split_size: float = 0.05                  # 5% held out for eval
    max_seq_length: int = 512
    dataset_text_field: str = "text"              # field SFTTrainer packs from


@dataclass
class TrainingConfig:
    output_dir: str = "./outputs"
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 4          # effective batch = 16
    gradient_checkpointing: bool = True           # saves ~40% VRAM
    optim: str = "paged_adamw_32bit"              # paged optimizer — fits on 16 GB GPU
    learning_rate: float = 2e-4
    weight_decay: float = 0.001
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.03
    max_grad_norm: float = 0.3
    fp16: bool = True
    bf16: bool = False                            # Kaggle T4 doesn't support bf16
    logging_steps: int = 10
    eval_steps: int = 100
    save_steps: int = 100
    save_total_limit: int = 3
    evaluation_strategy: str = "steps"
    load_best_model_at_end: bool = True
    report_to: str = "wandb"
    run_name: str = "mistral-7b-qlora-alpaca"
    seed: int = 42


@dataclass
class WandBConfig:
    project: str = "mistral-qlora-finetune"
    entity: Optional[str] = None                  # set to your W&B username/team
    tags: list = field(default_factory=lambda: ["mistral", "qlora", "peft", "sft"])
    notes: str = "Mistral-7B QLoRA fine-tune on Alpaca-cleaned with 4-bit NF4 quantization"


# Single entry point used by all scripts
model_config = ModelConfig()
quant_config = QuantizationConfig()
lora_config = LoRAConfig()
data_config = DataConfig()
training_config = TrainingConfig()
wandb_config = WandBConfig()
