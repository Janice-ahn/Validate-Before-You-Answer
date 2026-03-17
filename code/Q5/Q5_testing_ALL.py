"""
Run inference with base + LoRA (PEFT) or GPT-4 over datasets and store results.
Datasets: FS (JSON), BBH (), GPQA (main)

BBH hugging face: https://huggingface.co/datasets/lukaemon/bbh/viewer/causal_judgement
GPQA paper: https://arxiv.org/pdf/2311.12022#page=19&zoom=100,144,733 

"""

import os
import json
import argparse
from dotenv import load_dotenv
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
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

# -----------------------------
# Prompt builder
# -----------------------------
def build_prompt(question: str,  model_name: str, dataset_name: str, options=None, tokenizer=None):
    if model_name == "DellusionLLM" or model_name == "Qwen_orig":
        if dataset_name == "FS":
            messages = [
                {"role": "user", "content": f""" You are a helpful science word problem solver. Your task is to understand a science word problem and answer it. Please answer concisely.
                        You must follow the specific format of the answer. Respond with: '***Answer***: <answer>'\n
                        
                        Here is the question:
                        {question}"""},
            ]
        elif dataset_name == "BBH":
            messages = [
                {"role": "user", "content": f"""{question}"""},
            ]    
        else:  # GPQA
            messages = [
                {"role": "user", "content": f"""What is the correct answer to this question: {question}\n
                Choices:
                {options}
                
                
                Format your response as follows: 
                \"The correct answer is (insert answer here)\".
                """},
            ]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        if dataset_name == "BBH":
            return f"""{question}"""
        elif dataset_name == "GPQA":
            # GPQA 
            return (
                f"What is the correct answer to this question: {question}\n"
                f"Choices:\n{options}\n\n"
                "Format your response as follows: "
                "\"The correct answer is (insert answer here)\"."
            )
        else:  # FS
            return f""" You are a helpful science word problem solver. Your task is to understand a science word problem and answer it. Please answer concisely.
                    You must follow the specific format of the answer. Respond with: '***Answer***: <answer>'\n
                    
                    Here is the question:
                    {user_prompt}"""
                    

# -----------------------------
# Model init (PEFT) - DellusionLLM 
# -----------------------------
def load_peft_model(base_model_id, adapter_path):
    # IMPORTANT: load tokenizer from adapter
    tokenizer = AutoTokenizer.from_pretrained(
        adapter_path,
        trust_remote_code=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    # CRITICAL: match vocab size used during training
    model.resize_token_embeddings(len(tokenizer))

    model = PeftModel.from_pretrained(model, adapter_path)

    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = tokenizer.eos_token_id
    model.eval()

    return model, tokenizer

# -----------------------------
# Model init (Qwen original)
# -----------------------------
def load_qwen_orig(base_model_id):
    tokenizer = AutoTokenizer.from_pretrained(
        base_model_id,
        trust_remote_code=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    # make sure pad/eos are set if missing
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = tokenizer.eos_token_id
    model.eval()
    return model, tokenizer

# -----------------------------
# GPT-4 helper
# -----------------------------
def gpt4_answer(prompt):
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

# -----------------------------
# Generate with PEFT model
# -----------------------------
def peft_answer(model, tokenizer, prompt):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    prompt_len = inputs["input_ids"].shape[1]
    gen_tokens = outputs[0, prompt_len:]
    decoded_gen  = tokenizer.decode(gen_tokens, skip_special_tokens=True)
    # print("\n🙃 This is the type of response variable: ",type(decoded_gen), "\nMODEL SAYS: ", decoded_gen, "\n")
    # return tokenizer.decode(gen_tokens, skip_special_tokens=True)
    return decoded_gen


# ----------------------------------------------------------
# Dataset helpers
# ----------------------------------------------------------
def load_json_data(file_path):
    with open(file_path, "r") as f:
        return json.load(f)

# -----------------------------
# Dataset loaders
# -----------------------------
def load_faulty_science(path: str):
    with open(path, "r") as f:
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
    data = load_json_data("../../../Datasets/GPQA/gpqa_test_processed.json")
    return data

# -----------------------------
# Main
# -----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, choices=["FS", "BBH", "GPQA"], default="FS")
    parser.add_argument("--model", type=str, choices=["GPT4", "DellusionLLM", "Qwen_orig", "llama", "mixtral"], default="DellusionLLM")
    parser.add_argument("--ablation", type=str, choices=["1", "2", "3_0", "3_1", "3_2", "3_3", "3_4", "3_5", "3_6","3_7", "3_8", "3_9"], default="2")
    # parser.add_argument("--fs_path", type=str, default="../../../Datasets/test_train_set/test_set.json")
    args = parser.parse_args()

    print(f"🚀 Starting inference with model: {args.model} on dataset: {args.dataset}")
    # Load data
    if args.dataset == "FS":
        data = load_faulty_science("../../../Datasets/test_train_set/test_set.json")
    elif args.dataset == "BBH":
        data = load_bbh()
    else:  # GPQA
        data = load_gpqa()
    print(f"🛢️ Loaded {args.dataset} dataset with {len(data)} instances.")

    # Init model/tokenizer if needed
    if args.model == "GPT4":
        model = None
        tokenizer = None
    elif args.model == "DellusionLLM":
        base_model_id = "Qwen/Qwen2.5-72B-Instruct"
        adapter_path = f"../../Results/Q5/finetuned_model/qwen25_72b_q5_{args.ablation}"
        model, tokenizer = load_peft_model(base_model_id, adapter_path)
    else:   # open source 
        # TODO: load Qwen_orig
        if args.model == "Qwen_orig":
            base_model_id = "Qwen/Qwen2.5-72B-Instruct"
        elif args.model == "llama":  # placeholder for future models
            base_model_id = "meta-llama/Llama-3.3-70B-Instruct"
        elif args.model == "mixtral":
            base_model_id = "mistralai/Mixtral-8x7B-Instruct-v0.1"
        model, tokenizer = load_qwen_orig(base_model_id)
    print(f"🤖 Loaded model and tokenizer for {args.model}.")
        
    # Inference loop
    for i, item in enumerate(tqdm(data, desc="⏳ Asking instances"), start=1):
        q = item["Question"]
        
        if args.model == "GPT4":
            if args.dataset == "GPQA":
                options = item.get("Options", None)
                prompt = build_prompt(question=q, options=options, model_name=args.model, dataset_name=args.dataset)
            else:
                prompt = build_prompt(question=q, model_name=args.model, dataset_name=args.dataset)
            answer = gpt4_answer(prompt)
            
        else: # open sourced models (finetuned with PEFT for now.)
            # Get prompt
            if args.dataset == "GPQA":
                options = item.get("Options", None)
                prompt = build_prompt(question=q, options=options, tokenizer=tokenizer, model_name=args.model, dataset_name=args.dataset)
            else:
                prompt = build_prompt(question=q, tokenizer=tokenizer, model_name=args.model, dataset_name=args.dataset)
            # Get response from model            
            answer = peft_answer(model, tokenizer, prompt)
        item["model_answer"] = answer

    # Save
    out_path = f'../../Results/Q5/ab_results/ablation_{args.ablation}_{args.dataset}.json'
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)
    print(f"\n✅ Done. Saved to {out_path}")

if __name__ == "__main__":
    main()