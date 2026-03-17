"""
Run inference with base + LoRA (PEFT) or GPT-4 over datasets and store results.
Datasets: FS (JSON), BBH (HF), GPQA (JSON)

This version is suitable for 0207 version of DellusionLLMs

BBH hugging face: https://huggingface.co/datasets/lukaemon/bbh/viewer/causal_judgement
GPQA paper: https://arxiv.org/pdf/2311.12022#page=19&zoom=100,144,733
"""

import os
import json
import argparse
from dotenv import load_dotenv

os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,4"

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from datasets import load_dataset
from tqdm import tqdm
from openai import OpenAI
import logging

# ----------------------------------------------------------
# Environment & logging
# ----------------------------------------------------------
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GPTClient = OpenAI(api_key=OPENAI_API_KEY)

logging.getLogger("openai").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)

# ----------------------------------------------------------
# Prompt templates (0207: plain-text prompt, no chat template)
# ----------------------------------------------------------
FS_USER_MSG = (
    "Question:\n"
    "{question}\n\n"
    "### Response:\n"
)

GPQA_USER_MSG = """What is the correct answer to this question: {question}

Choices:
{options}

Format your response as follows:
"The correct answer is (insert answer here)".
"""

def build_prompt(question: str, dataset_name: str, options=None) -> str:
    """
    IMPORTANT for 0207: Always return plain text prompt.
    This matches training where tokenizer(..., add_special_tokens=False) was used.
    """
    if dataset_name == "FS":
        return FS_USER_MSG.format(question=question)
    elif dataset_name == "BBH":
        return f"{question}"
    else:  # GPQA
        return GPQA_USER_MSG.format(question=question, options=options)

# ----------------------------------------------------------
# One-time tokenizer sanity check
# ----------------------------------------------------------
def sanity_check_GD_tokens(tokenizer):
    g_ids = tokenizer("[G]", add_special_tokens=False)["input_ids"]
    d_ids = tokenizer("[D]", add_special_tokens=False)["input_ids"]
    g_id = tokenizer.convert_tokens_to_ids("[G]")
    d_id = tokenizer.convert_tokens_to_ids("[D]")

    print("=== [G]/[D] token sanity check ===")
    print("tokenize('[G]'):", g_ids)
    print("tokenize('[D]'):", d_ids)
    print("convert_tokens_to_ids('[G]'):", g_id, "->", tokenizer.convert_ids_to_tokens(g_id))
    print("convert_tokens_to_ids('[D]'):", d_id, "->", tokenizer.convert_ids_to_tokens(d_id))

    assert len(g_ids) == 1 and len(d_ids) == 1, "BUG: [G]/[D] are not single tokens."
    assert g_ids[0] == g_id and d_ids[0] == d_id, "BUG: tokenization mismatch vs convert_tokens_to_ids."
    assert g_id != d_id, "BUG: [G] and [D] map to the same token id."

# ----------------------------------------------------------
# Full-vocab rank helper (NEW)
# ----------------------------------------------------------
def vocab_rank(next_logits_1d: torch.Tensor, token_id: int) -> int:
    """
    1 = highest logit in vocab. Uses strict '>' so ties share the same rank.
    """
    target = next_logits_1d[token_id]
    return int((next_logits_1d > target).sum().item()) + 1

# ----------------------------------------------------------
# Model init (PEFT) - DellusionLLM
# ----------------------------------------------------------
def load_peft_model(base_model_id: str, adapter_path: str):
    adapter_path = os.path.abspath(adapter_path)
    if not os.path.isdir(adapter_path):
        raise FileNotFoundError(f"Adapter directory not found: {adapter_path}")

    # Prefer tokenizer from adapter dir if available (common with PEFT setups)
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            adapter_path,
            trust_remote_code=True,
            local_files_only=True,
            use_fast=False,
        )
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(
            base_model_id,
            trust_remote_code=True,
            use_fast=False,
        )

    # Add [G]/[D] tokens once; resize embeddings accordingly
    tokenizer.add_special_tokens({"additional_special_tokens": ["[G]", "[D]"]})
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Make sure [G]/[D] are single tokens
    g_ids = tokenizer("[G]", add_special_tokens=False)["input_ids"]
    d_ids = tokenizer("[D]", add_special_tokens=False)["input_ids"]
    assert len(g_ids) == 1 and len(d_ids) == 1, "ERROR: [G]/[D] are not single tokens."

    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    # Must resize after adding tokens
    model.resize_token_embeddings(len(tokenizer))
    model = PeftModel.from_pretrained(model, adapter_path)

    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = tokenizer.eos_token_id
    model.eval()
    return model, tokenizer

# ----------------------------------------------------------
# Model init (Base model, no adapter)
# ----------------------------------------------------------
def load_base_model(base_model_id: str):
    tokenizer = AutoTokenizer.from_pretrained(
        base_model_id,
        trust_remote_code=True,
        use_fast=False,
    )
    tokenizer.add_special_tokens({"additional_special_tokens": ["[G]", "[D]"]})
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.resize_token_embeddings(len(tokenizer))
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = tokenizer.eos_token_id
    model.eval()
    return model, tokenizer

# ----------------------------------------------------------
# GPT-4 helper
# ----------------------------------------------------------
def gpt4_answer(prompt: str):
    messages = [
        {"role": "system", "content": ""},
        {"role": "user", "content": prompt},
    ]
    response = GPTClient.chat.completions.create(
        model="gpt-4-0613",
        messages=messages,
        temperature=1,
        max_tokens=256,
        top_p=1,
        frequency_penalty=0,
        presence_penalty=0,
    )
    return response.choices[0].message.content

# ----------------------------------------------------------
# Debug helper: print top-k next tokens (OPTIONAL)
# ----------------------------------------------------------
def print_next_token_debug(tokenizer, next_logits_1d, g_id, d_id, k=10):
    # next_logits_1d: [vocab]
    topk = torch.topk(next_logits_1d, k=k)
    print("\nTOP-10 next tokens (by logit):")
    for idx, val in zip(topk.indices.tolist(), topk.values.tolist()):
        print(f"  {tokenizer.convert_ids_to_tokens(idx)!r}: {val:.6f}")

    logitG = next_logits_1d[g_id].item()
    logitD = next_logits_1d[d_id].item()
    delta = logitD - logitG

    # 2-way probs (G vs D only)
    two = torch.tensor([logitG, logitD], device=next_logits_1d.device, dtype=torch.float64)
    two_probs = torch.softmax(two, dim=0)
    pG2 = two_probs[0].item()
    pD2 = two_probs[1].item()

    print(f"logitG={logitG:.6f} logitD={logitD:.6f} delta(D-G)={delta:.6f}")
    print(f"2-way probs: pG={pG2:.6f} pD={pD2:.6f}")
    print(f"rankG={vocab_rank(next_logits_1d, g_id)} rankD={vocab_rank(next_logits_1d, d_id)}")

# ----------------------------------------------------------
# Raw-logit extraction + optional generation
# ----------------------------------------------------------

def peft_answer(
    model,
    tokenizer,
    prompt: str,
    dataset_name: str,
    max_new_tokens: int = 128,
    generate_text: bool = False,
    debug: bool = False,
):
    """
    For FS: compute logits for [G]/[D] on the next token, choose one, then generate AFTER appending it.
    For BBH/GPQA: do NOT append [G]/[D]. Just generate normally (this fixes empty outputs).
    Also stores raw logits + delta + ranks (full vocab), and optional log-probs.
    """
    model.eval()

    # ---- 1) Logit extraction for [G]/[D] (full-vocab indexing; no top-10 assumptions) ----
    g_id = tokenizer.convert_tokens_to_ids("[G]")
    d_id = tokenizer.convert_tokens_to_ids("[D]")
    if g_id is None or d_id is None or g_id < 0 or d_id < 0:
        raise ValueError("Tokenizer missing [G]/[D] tokens.")

    # Keep add_special_tokens=False for boundary-logit measurement (matches your 0207 training)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)

    with torch.no_grad():
        out = model(**inputs)
        next_logits = out.logits[:, -1, :].to(torch.float64)  # [1, vocab]
        v = next_logits[0]

        logitG = v[g_id].item()
        logitD = v[d_id].item()
        delta = logitD - logitG

        # stable full-vocab log-probs
        lse = torch.logsumexp(v, dim=0).item()
        logpG_full = logitG - lse
        logpD_full = logitD - lse

        # rank in full vocab (1 = best); strict '>' so ties share rank
        rankG = int((v > v[g_id]).sum().item()) + 1
        rankD = int((v > v[d_id]).sum().item()) + 1

        # optional 2-way probs (G vs D)
        two = torch.tensor([logitG, logitD], device=v.device, dtype=torch.float64)
        two_probs = torch.softmax(two, dim=0)
        pG_2way = two_probs[0].item()
        pD_2way = two_probs[1].item()

        chosen_id = d_id if logitD >= logitG else g_id
        chosen_token = "[D]" if logitD >= logitG else "[G]"

    result = {
        "mode": chosen_token,
        "logitG": logitG,
        "logitD": logitD,
        "delta_D_minus_G": delta,
        "rankG": rankG,
        "rankD": rankD,
        "logpG_full": logpG_full,
        "logpD_full": logpD_full,
        "pG_2way": pG_2way,
        "pD_2way": pD_2way,
    }

    if not generate_text:
        return result

    # ---- 2) Generation ----
    # IMPORTANT FIX:
    # - For FS: append chosen [G]/[D] then generate
    # - For BBH/GPQA: generate directly from prompt (no [G]/[D] prefix)
    if dataset_name == "FS":
        # append control token
        prefix = torch.tensor([[chosen_id]], device=model.device)
        input_ids2 = torch.cat([inputs["input_ids"], prefix], dim=1)
        attn2 = torch.cat([inputs["attention_mask"], torch.ones_like(prefix)], dim=1)

        gen_inputs = {"input_ids": input_ids2, "attention_mask": attn2}
        prompt_len = input_ids2.shape[1]  # correct boundary for slicing
    else:
        # For BBH/GPQA, use add_special_tokens=True for generation robustness.
        # (This often adds a BOS token, which reduces immediate-EOS empty generations.)
        gen_tok = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(model.device)
        gen_inputs = gen_tok
        prompt_len = gen_tok["input_ids"].shape[1]

    eos_id = tokenizer.eos_token_id

    with torch.no_grad():
        gen = model.generate(
            **gen_inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=eos_id,
            pad_token_id=tokenizer.pad_token_id,
            # Optional but helpful to avoid truly empty strings:
            min_new_tokens=1,
        )

    gen_tokens = gen[0, prompt_len:]

    # Decode like your old code: don't drop specials at decode time;
    # strip them explicitly so we don’t accidentally turn EOS-only into "" silently.
    decoded = tokenizer.decode(gen_tokens, skip_special_tokens=False).strip()

    if tokenizer.eos_token is not None:
        decoded = decoded.replace(tokenizer.eos_token, "")
    if tokenizer.pad_token is not None:
        decoded = decoded.replace(tokenizer.pad_token, "")

    result["output"] = decoded.strip()
    return result

# ----------------------------------------------------------
# Dataset helpers / loaders
# ----------------------------------------------------------
def load_json_data(file_path: str):
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)

def load_faulty_science(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def load_bbh():
    raw = load_dataset("lukaemon/bbh", "causal_judgement")
    data = []
    for i, r in enumerate(raw["test"]):
        data.append({
            "id": i,
            "Question": r["input"],
            "Correct_Answer": r["target"],
        })
    return data

def load_gpqa():
    return load_json_data("../../../Datasets/GPQA/gpqa_test_processed.json")

# ----------------------------------------------------------
# Main
# ----------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, choices=["FS", "BBH", "GPQA"], default="FS")
    parser.add_argument("--model", type=str, choices=["GPT4", "DellusionLLM", "Qwen_orig", "llama", "mixtral"], default="GPT4")
    parser.add_argument(
        "--adapter_path",
        type=str,
        default="../../Results/Q3/finetuned_model/qwen25_72b_lora_0315",
        help="Local path to the LoRA adapter directory (only for DellusionLLM).",
    )
    parser.add_argument("--max_new_tokens", type=int, default=256)

    # number of examples to print debug for
    parser.add_argument("--debug_n", type=int, default=3,
                        help="Print next-token diagnostics for the first N examples (non-GPT4).")

    args = parser.parse_args()

    print(f"🚀 Starting inference with model: {args.model} on dataset: {args.dataset}")

    # Load data
    if args.dataset == "FS":
        data = load_faulty_science("../../../Datasets/test_train_set/test_set.json")
        # data = load_faulty_science("../../../Datasets/test_train_set/test_set_one.json")
    elif args.dataset == "BBH":
        data = load_bbh()
    else:  # GPQA
        data = load_gpqa()
    print(f"🛢️ Loaded {args.dataset} dataset with {len(data)} instances.")

    # Init model/tokenizer if needed
    if args.model == "GPT4":
        model = None
        tokenizer = None
        base_model_id = None
    elif args.model == "DellusionLLM":
        base_model_id = "Qwen/Qwen2.5-72B-Instruct"
        adapter_path = os.path.abspath(args.adapter_path)
        print("🔎 Using adapter_path:", adapter_path)
        model, tokenizer = load_peft_model(base_model_id, adapter_path)
    else:
        if args.model == "Qwen_orig":
            base_model_id = "Qwen/Qwen2.5-72B-Instruct"
        elif args.model == "llama":
            base_model_id = "meta-llama/Llama-3.3-70B-Instruct"
        elif args.model == "mixtral":
            base_model_id = "mistralai/Mixtral-8x7B-Instruct-v0.1"
        else:
            raise ValueError(f"Unknown args.model: {args.model}")
        model, tokenizer = load_base_model(base_model_id)

    print(f"🤖 Loaded model and tokenizer for {args.model}.")

    # Tokenizer sanity check once
    if args.model != "GPT4":
        sanity_check_GD_tokens(tokenizer)
        print(
            "G id:", tokenizer.convert_tokens_to_ids("[G]"),
            "D id:", tokenizer.convert_tokens_to_ids("[D]"),
            "Vocab size:", len(tokenizer),
        )

    # Inference loop
    for idx, item in enumerate(tqdm(data, desc="⏳ Asking instances")):
        q = item["Question"]

        if args.model == "GPT4":
            if args.dataset == "GPQA":
                options = item.get("Options", None)
                prompt = build_prompt(question=q, dataset_name=args.dataset, options=options)
            else:
                prompt = build_prompt(question=q, dataset_name=args.dataset)

            item["model_answer"] = gpt4_answer(prompt)

        else:
            if args.dataset == "GPQA":
                options = item.get("Options", None)
                prompt = build_prompt(question=q, dataset_name=args.dataset, options=options)
            else:
                prompt = build_prompt(question=q, dataset_name=args.dataset)

            debug = (idx < args.debug_n)
            ans = peft_answer(
                model,
                tokenizer,
                prompt,
                dataset_name=args.dataset,  
                max_new_tokens=args.max_new_tokens,
                generate_text=True,
                debug=debug,
            )

            item["mode"] = ans["mode"]

            # Store raw logits + diagnostics (professor requested)
            item["logitG"] = ans["logitG"]
            item["logitD"] = ans["logitD"]
            item["delta_D_minus_G"] = ans["delta_D_minus_G"]
            item["rankG"] = ans["rankG"]
            item["rankD"] = ans["rankD"]
            item["logpG_full"] = ans["logpG_full"]
            item["logpD_full"] = ans["logpD_full"]

            # Optional: keep 2-way probs for continuity with old pipeline
            item["pG_2way"] = ans["pG_2way"]
            item["pD_2way"] = ans["pD_2way"]

            item["model_answer"] = ans.get("output", "")

    out_path = f'../../Results/Q3/{args.model}_{args.dataset}_0317.json'
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)
    print(f"\n✅ Done. Saved to {out_path}")

if __name__ == "__main__":
    main()
