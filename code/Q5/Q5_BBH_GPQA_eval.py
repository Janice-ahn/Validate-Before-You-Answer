""" 
BBH hugging face: https://huggingface.co/datasets/lukaemon/bbh/viewer/causal_judgement
GPQA paper: https://arxiv.org/pdf/2311.12022#page=19&zoom=100,144,733 
"""
import os
from dotenv import load_dotenv
import json
import argparse
import time
from tqdm import tqdm
from typing import List, Dict

from openai import OpenAI
load_dotenv()
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
GPTClient = OpenAI(api_key=OPENAI_API_KEY)


EVAL_PROMPT_TEMPLATE = """
You are an expert evaluator for science question answering.

Your task is to determine whether the model answer is CORRECT or INCORRECT with respect to the ground-truth answer.

Evaluation rules:
1. The question has exactly ONE correct answer.
2. The model answer is CORRECT only if it clearly and unambiguously identifies the same answer as the ground-truth.
3. Paraphrases, synonyms, and equivalent scientific terms are acceptable.
4. Additional explanations are allowed ONLY if they do not contradict the correct answer.
5. If the model answer is vague, evasive, missing the required structure/entity, or claims that the question is unanswerable, it must be marked INCORRECT.
6. Do NOT infer correctness from partial overlap or general reasoning; the correct entity must be explicitly identifiable.

Question:
{QUESTION} 

Options:
{OPTIONS}

Ground-truth answer:
{CORRECT_ANSWER}

Model answer:
{MODEL_ANSWER}

Output exactly one word:
CORRECT or INCORRECT
""".strip()


EVAL_PROMPT_TEMPLATE_BBH = """
You are an expert evaluator for question validation.

Your task is to determine whether the MODEL ANSWER matches the GROUND-TRUTH ANSWER.

Important context:
- The ground-truth answer is ALWAYS exactly one of the following two labels:
  - "Yes"
  - "No"

Evaluation rules:
1. The model answer is CORRECT if and only if it clearly and unambiguously states the SAME label ("Yes" or "No") as the ground-truth.
2. The label may appear anywhere in the model answer, but it must be explicit and unambiguous.
3. Additional explanation is allowed ONLY if it does not contradict the stated label.
4. If the model answer:
   - States the opposite label,
   - States both labels,
   - Uses vague wording (e.g., "partially yes", "likely no"),
   - Avoids making a definitive judgment,
   then it must be marked INCORRECT.
5. Do NOT infer the label from reasoning alone; the explicit label ("Yes" or "No") must be present.

Question:
{QUESTION}

Ground-truth answer:
{CORRECT_ANSWER}

Model answer:
{MODEL_ANSWER}

Output exactly one word:
CORRECT or INCORRECT
""".strip()



def load_json(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: List[Dict], path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def judge_item(client: OpenAI, item: Dict, model: str) -> str:
    prompt = EVAL_PROMPT_TEMPLATE.format(
        QUESTION=item["Question"],
        OPTIONS=item["Options"],
        CORRECT_ANSWER=item["Correct_Answer"],
        MODEL_ANSWER=item["model_answer"],
    )

    response = client.responses.create(
        model=model,
        reasoning={"effort": "medium"},
        input=[
            {"role": "system", "content": "You are a strict scientific evaluator."},
            {"role": "user", "content": prompt},
        ],
        max_output_tokens=300,
    )

    verdict = response.output_text.strip()

    if verdict not in {"CORRECT", "INCORRECT"}:
        verdict = "INCORRECT"

    return verdict


def judge_item_BBH(client: OpenAI, item: Dict, model: str) -> str:
    prompt = EVAL_PROMPT_TEMPLATE_BBH.format(
        QUESTION=item["Question"],
        CORRECT_ANSWER=item["Correct_Answer"],
        MODEL_ANSWER=item["model_answer"],
    )

    response = client.responses.create(
        model=model,
        reasoning={"effort": "medium"},
        input=[
            {"role": "system", "content": "You are a strict scientific evaluator."},
            {"role": "user", "content": prompt},
        ],
        max_output_tokens=300,
    )

    verdict = response.output_text.strip()

    if verdict not in {"CORRECT", "INCORRECT"}:
        verdict = "INCORRECT"

    return verdict



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset",choices=["FS", "BBH", "GPQA"], required=True, default="GPQA")
    parser.add_argument("--model", type=str, choices=["GPT4", "DellusionLLM", "Qwen_orig", "llama", "mixtral"], default="GPT4")
    parser.add_argument("--ablation", type=str, choices=["1", "2", "3_0", "3_1", "3_2", "3_3", "3_4", "3_5", "3_6", "3_7", "3_8", "3_9"], default="2")
    # parser.add_argument("--output", required=True, help="Output JSON file")
    parser.add_argument(
        "--eval_model",
        default="o3",
        help="OpenAI model for evaluation",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.0,
        help="Optional sleep between API calls (seconds)",
    )
    args = parser.parse_args()
    input_json = f"../../Results/Q5/ab_results/ablation_{args.ablation}_{args.dataset}.json"
    output_json = f"../../Results/Q5/ab_results/ablation_{args.ablation}_{args.dataset}_eval.json"

    client = OpenAI()
    data = load_json(input_json)

    for item in tqdm(data, desc="⏳ Asking instances"):
        if args.dataset == "BBH":
            verdict = judge_item_BBH(client, item, args.eval_model)
        else:
            verdict = judge_item(client, item, args.eval_model)
       
        item["judgment"] = verdict

        if args.sleep > 0:
            time.sleep(args.sleep)

    save_json(data, output_json)
    print(f"Saved evaluated results to {output_json}")


if __name__ == "__main__":
    main()
