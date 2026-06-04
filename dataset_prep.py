"""
Dataset preparation for Mistral-7B QLoRA fine-tuning.
Loads yahma/alpaca-cleaned, formats into instruction-following prompts,
tokenizes with packing disabled (cleaner for SFTTrainer), and returns
train/eval splits ready for training.
"""

# pyrefly: ignore [missing-import]
from datasets import load_dataset, DatasetDict
# pyrefly: ignore [missing-import]
from transformers import AutoTokenizer
# pyrefly: ignore [missing-import]
from config import data_config, model_config, training_config


ALPACA_PROMPT_TEMPLATE = (
    "Below is an instruction that describes a task"
    "{input_section}"
    ". Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n"
    "{input_block}"
    "### Response:\n{output}"
)


def _format_alpaca_row(row: dict) -> dict:
    has_input = bool(row.get("input", "").strip())
    input_section = ", paired with an input that provides further context" if has_input else ""
    input_block = f"### Input:\n{row['input']}\n\n" if has_input else ""

    text = ALPACA_PROMPT_TEMPLATE.format(
        input_section=input_section,
        instruction=row["instruction"],
        input_block=input_block,
        output=row["output"],
    )
    return {"text": text}


def load_and_prepare_dataset(tokenizer_name: str = model_config.tokenizer_name) -> DatasetDict:
    print(f"Loading dataset: {data_config.dataset_name}")
    raw = load_dataset(data_config.dataset_name, split=data_config.dataset_split)

    # Format into instruction-following text
    formatted = raw.map(
        _format_alpaca_row,
        remove_columns=raw.column_names,
        desc="Formatting prompts",
    )

    # Train / eval split
    split = formatted.train_test_split(
        test_size=data_config.val_split_size,
        seed=training_config.seed,
    )

    print(f"Train samples : {len(split['train']):,}")
    print(f"Eval  samples : {len(split['test']):,}")
    print("\nSample prompt (truncated to 400 chars):")
    print(split["train"][0]["text"][:400])
    print("...")

    return DatasetDict({"train": split["train"], "eval": split["test"]})


def get_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(
        model_config.tokenizer_name,
        trust_remote_code=True,
    )
    # Mistral tokenizer has no pad token by default — use eos as pad
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"   # prevents VRAM spikes on left-pad with causal LMs
    return tokenizer


if __name__ == "__main__":
    tokenizer = get_tokenizer()
    dataset = load_and_prepare_dataset()
    print("\nDataset ready.")
    print(f"Features: {dataset['train'].features}")
