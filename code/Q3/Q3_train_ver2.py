"""
This version is the final version of finetuning the model
0207 and 0308 and 0312
"""
import os
import json
from dataclasses import dataclass
from typing import Dict
import importlib.util

os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,4"

import torch
from torch import nn
from datasets import Dataset, concatenate_datasets
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model

# -----------------------------------------------------------
# 1) Configuration
# -----------------------------------------------------------
MODEL_NAME = "Qwen/Qwen2.5-72B-Instruct"
## GPT generation dataset (G) and human demonstration dataset (D) paths
# G_PATH = "../../../Datasets/Q3_training/gpt-4_G.json"
# D_PATH = "../../../Datasets/Q3_training/gpt-4_D.json"
## Qwen
# G_PATH = "../../../Datasets/Q3_training/qwen_G.json"
# D_PATH = "../../../Datasets/Q3_training/qwen_D.json"
## Qwen with BBH and GPQA
G_PATH = "../../../Datasets/qwen_additional/Qwen_combined_G.json"
D_PATH = "../../../Datasets/qwen_additional/Qwen_combined_D.json"



OUTPUT_DIR = "../../Results/Q3/finetuned_model/qwen25_72b_lora_0312"    # Removing prompt 

RESUME_FROM_CHECKPOINT = False   # True = resume training if checkpoint exists
                                # False = ignore checkpoints and start fresh


MAX_LENGTH = 2048
PER_DEVICE_BATCH = 2
GRAD_ACCUM = 4
LR = 2e-5
NUM_EPOCHS = 1

# LoRA settings
lora_r = 8
lora_alpha = 16
lora_dropout = 0.05
target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]

# Sample weights (make D more "desirable" than G)
WEIGHT_G = 0.4
WEIGHT_D = 1

# Use the same prompt at train and test
PGEN_HINT_TEMPLATE = (
    "Question:\n"
    "{question}\n\n"
    "### Response:\n"
)


# Keep at least this many prompt tokens if possible
MIN_PROMPT_TOKENS = 256

# -----------------------------------------------------------
# 2) Load JSON files as HF Datasets
# -----------------------------------------------------------
def load_json_as_dataset(path: str) -> Dataset:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return Dataset.from_list(data)

g_ds = load_json_as_dataset(G_PATH).map(lambda x: {"source_type": "G"})
d_ds = load_json_as_dataset(D_PATH).map(lambda x: {"source_type": "D"})
train_ds = concatenate_datasets([g_ds, d_ds])

# -----------------------------------------------------------
# 3) Tokenizer and special tokens
# -----------------------------------------------------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)

tokenizer.add_special_tokens({"additional_special_tokens": ["[G]", "[D]"]})

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

g_ids = tokenizer("[G]", add_special_tokens=False)["input_ids"]
d_ids = tokenizer("[D]", add_special_tokens=False)["input_ids"]
print("Tokenizer check -> [G] ids:", g_ids, " [D] ids:", d_ids)
assert len(g_ids) == 1 and len(d_ids) == 1, "ERROR: [G]/[D] are not single tokens in this tokenizer."

# -----------------------------------------------------------
# 4) Model + LoRA 
# -----------------------------------------------------------
has_flash = importlib.util.find_spec("flash_attn") is not None
attn_kwargs = {"attn_implementation": "flash_attention_2"} if has_flash else {}

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.bfloat16,  # <-- use dtype (torch_dtype is deprecated)
    device_map="auto",
    **attn_kwargs,
)

model.resize_token_embeddings(len(tokenizer))
model.config.pad_token_id = tokenizer.pad_token_id

lora_config = LoraConfig(
    r=lora_r,
    lora_alpha=lora_alpha,
    target_modules=target_modules,
    lora_dropout=lora_dropout,
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, lora_config)

model.enable_input_require_grads()

model.print_trainable_parameters()
trainable = [n for n, p in model.named_parameters() if p.requires_grad]
print("Num trainable params:", len(trainable))
print("First few trainable params:", trainable[:10])
assert len(trainable) > 0, "No trainable parameters! LoRA didn't attach to target modules."

model.gradient_checkpointing_enable()
model.config.use_cache = False

# -----------------------------------------------------------
# 5) Build prompt + labels (supervise only completion; completion starts with [G]/[D])
# -----------------------------------------------------------
def build_prompt_and_label(example: Dict):
    question = example["Question"]
    prompt = PGEN_HINT_TEMPLATE.format(question=question)
    answer = example["model_answer"].strip()

    # Sanity check: dataset source_type matches embedded control token
    stype = example.get("source_type", None)
    if stype is not None:
        expected = "[G]" if stype == "G" else "[D]"
        if not answer.startswith(expected):
            raise ValueError(
                f"Mismatch: source_type={stype} but model_answer starts with {answer[:20]!r}"
            )

    p = tokenizer(prompt, add_special_tokens=False)
    a = tokenizer(answer, add_special_tokens=False)

    p_ids = p["input_ids"]
    a_ids = a["input_ids"]

    # If total fits, keep all
    if len(p_ids) + len(a_ids) <= MAX_LENGTH:
        input_ids = p_ids + a_ids
        attention_mask = [1] * len(input_ids)
        labels = [-100] * len(p_ids) + a_ids
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

    # Otherwise truncate, preferring to keep some prompt and as much answer as possible.
    prompt_budget = min(len(p_ids), max(MIN_PROMPT_TOKENS, MAX_LENGTH - len(a_ids)))
    remaining_for_answer = MAX_LENGTH - prompt_budget

    if remaining_for_answer < 1:
        # Degenerate: keep only the start of answer (keeps [G]/[D] token)
        a_trunc = a_ids[:MAX_LENGTH]
        return {
            "input_ids": a_trunc,
            "attention_mask": [1] * len(a_trunc),
            "labels": a_trunc[:],
        }

    p_trunc = p_ids[:prompt_budget]
    a_trunc = a_ids[:remaining_for_answer]

    input_ids = p_trunc + a_trunc
    attention_mask = [1] * len(input_ids)
    labels = [-100] * len(p_trunc) + a_trunc
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

train_ds = train_ds.map(build_prompt_and_label, batched=False)

# -----------------------------------------------------------
# 6) Add per-sample weights (G lower, D higher)
# -----------------------------------------------------------
def add_sample_weight(example):
    stype = example.get("source_type", "G")
    example["sample_weight"] = WEIGHT_G if stype == "G" else WEIGHT_D
    return example

train_ds = train_ds.map(add_sample_weight)

keep_cols = {"input_ids", "attention_mask", "labels", "sample_weight"}
remove_cols = set(train_ds.column_names) - keep_cols
train_ds = train_ds.remove_columns(list(remove_cols))

# -----------------------------------------------------------
# 7) Custom collator with dynamic padding (pads labels with -100)
# -----------------------------------------------------------
@dataclass
class DynamicDataCollator:
    tokenizer: AutoTokenizer

    def __call__(self, features):
        labels = [f.pop("labels") for f in features]
        weights = [f.pop("sample_weight", 1.0) for f in features]

        batch = self.tokenizer.pad(
            features,
            padding="longest",
            pad_to_multiple_of=8,
            return_tensors="pt",
        )

        max_len = batch["input_ids"].shape[1]
        padded_labels = torch.full((len(labels), max_len), -100, dtype=torch.long)

        for i, lab in enumerate(labels):
            length = min(len(lab), max_len)
            padded_labels[i, :length] = torch.tensor(lab[:length], dtype=torch.long)

        batch["labels"] = padded_labels
        batch["sample_weight"] = torch.tensor(weights, dtype=torch.float)
        return batch

data_collator = DynamicDataCollator(tokenizer=tokenizer)

# -----------------------------------------------------------
# 8) Custom Trainer with custom loss (control token + averaged content token loss, weighted by sample_weight)
# -----------------------------------------------------------
class CustomLossTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.get("labels")
        input_ids = inputs.get("input_ids")
        attention_mask = inputs.get("attention_mask")
        sample_weights = inputs.get("sample_weight", None)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        logits = outputs.logits

        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        loss_fct = nn.CrossEntropyLoss(reduction="none")
        token_losses = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        ).view(shift_labels.size())

        ignore_mask = shift_labels.eq(-100)

        if sample_weights is None:
            sample_weights = torch.ones(labels.size(0), device=labels.device)

        final_loss = []
        for b in range(labels.size(0)):
            valid_positions = ~ignore_mask[b]
            if valid_positions.sum() == 0:
                final_loss.append(torch.tensor(0.0, device=labels.device))
                continue

            first_idx = torch.nonzero(valid_positions, as_tuple=False)[0].item()
            t_special_loss = token_losses[b, first_idx]

            rest_mask = valid_positions.clone()
            rest_mask[first_idx] = False
            rest_positions = torch.nonzero(rest_mask, as_tuple=False).squeeze(-1)

            rest_loss = (
                token_losses[b, rest_positions].mean()
                if rest_positions.numel() > 0
                else torch.tensor(0.0, device=labels.device)
            )

            sample_loss = (t_special_loss + rest_loss) * sample_weights[b]
            final_loss.append(sample_loss)

        loss = torch.stack(final_loss).mean()
        return (loss, outputs) if return_outputs else loss

# -----------------------------------------------------------
# 9) TrainingArguments
# -----------------------------------------------------------
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=PER_DEVICE_BATCH,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LR,
    num_train_epochs=NUM_EPOCHS,
    logging_steps=50,
    save_steps=500,
    save_total_limit=3,
    report_to="none",
    bf16=True,
    optim="adamw_torch_fused",
    remove_unused_columns=False,  # keep sample_weight
)

# -----------------------------------------------------------
# 10) Trainer and train (resume if checkpoint exists)
# -----------------------------------------------------------
trainer = CustomLossTrainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=None,
    data_collator=data_collator,
    tokenizer=tokenizer,
)

# -----------------------------------------------------------
# 11) Checkpoint control
# -----------------------------------------------------------

last_ckpt = None

if RESUME_FROM_CHECKPOINT and os.path.isdir(OUTPUT_DIR):

    ckpts = [d for d in os.listdir(OUTPUT_DIR) if d.startswith("checkpoint-")]

    if ckpts:

        ckpts = sorted(ckpts, key=lambda x: int(x.split("-")[-1]))

        last_ckpt = os.path.join(OUTPUT_DIR, ckpts[-1])

        print("Resuming training from:", last_ckpt)

    else:

        print("No checkpoint found. Starting from scratch.")

else:

    print("Checkpoint loading disabled. Starting from scratch.")

trainer.train(resume_from_checkpoint=last_ckpt)

trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("Training complete. Saved to:", OUTPUT_DIR)
