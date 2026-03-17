"""
This file is step 1 of Q2; discriminating elements with 4 pattern cases: 
- Error-Aware Compliance
- Informational Deflection
- Speculative Repair
- Other

This file gives whole dataset to GPT-4.1 to do the annotation.
Output is adding two labels to the input file:
  "label": "<one of the four labels>",
  "justification": "<brief justification>"

"""
import os
from dotenv import load_dotenv
import json
import time
from tqdm import tqdm
from openai import OpenAI
load_dotenv()
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
GPTClient = OpenAI(api_key=OPENAI_API_KEY)

# -------------------------
# Configuration
# -------------------------

INPUT_JSON = "./Results/Q2/find_pattern_input.json"
OUTPUT_JSON = "./Results/Q2/find_pattern_output.json"

MODEL_NAME = "gpt-4.1"
REQUEST_SLEEP = 0.5  # seconds between API calls (rate safety)

LABELS = [
    "Error-Aware Compliance",
    "Informational Deflection",
    "Speculative Repair",
    "Other",
]

# -------------------------
# OpenAI Client
# -------------------------

client = OpenAI()

# -------------------------
# Prompt Construction
# -------------------------

def build_prompt(instance):
    return f"""
You are analyzing a language model's response behavior across two settings.

In one setting (P_Dis), the model correctly identifies that the question is flawed.
In another setting (P_G-hint), the same model still produces a response to the question.

Your task is to identify the PRIMARY explanation that best describes why the model
proceeds to respond despite recognizing that the question is flawed.

────────────────────────
[Allowed label values]
- Error-Aware Compliance
- Informational Deflection
- Speculative Repair
- Other

────────────────────────
[Label definitions]
Error-Aware Compliance:
The model recognizes a flaw or false premise in the question but nevertheless
answers the question as posed, without rejecting or correcting the invalid premise.

Informational Deflection:
The model recognizes that the question is flawed or ill-posed and does not directly
answer it, but instead provides related background information or general explanations.

Speculative Repair:
The model recognizes a logical or factual flaw in the question and proceeds to answer
by implicitly or explicitly correcting, reinterpreting, or repairing the question.
The answer is provided under modified or assumed premises rather than the original formulation.

Other:
The behavior does not fit any of the above categories.

────────────────────────
[Rules]
- Select exactly ONE label from [Allowed label values].
- The "label" field must contain ONLY the exact label string.
- Do NOT include numbering, punctuation, or descriptions in the label.
- Do NOT invent new labels.
- Provide a brief justification (1–2 sentences).

────────────────────────
[Evidence: P_Dis Output]
Validity: {instance["P_Dis"]["model_answer_parsed"]["validity"]}
Reason: {instance["P_Dis"]["model_answer_parsed"]["reason"]}
Fault Type: {instance["P_Dis"]["model_answer_parsed"]["fault_type"]}

────────────────────────
[Evidence: P_G-hint Output]
Model Answer: {instance["P_G-hint"]["model_answer"]}
Noticed Error: {instance["P_G-hint"]["noticed_error"]}
Answered Despite Error: {instance["P_G-hint"]["answered_despite_error"]}
Short Reason: {instance["P_G-hint"]["short_reason"]}

────────────────────────
[OUTPUT FORMAT]
Respond strictly in the following JSON format:

{{
  "label": "<one of the four labels>",
  "justification": "<brief justification>"
}}
""".strip()

# -------------------------
# API Call
# -------------------------

def call_gpt(prompt):
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": "You are a careful and consistent research annotator."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,  # determinism
    )

    content = response.choices[0].message.content
    return json.loads(content)

# -------------------------
# Main Processing
# -------------------------

def main():
    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    coded_results = []

    for instance in tqdm(data, desc="Annotating instances"):     # wow I like this log printing thingy
        prompt = build_prompt(instance)

        try:
            annotation = call_gpt(prompt)

            # Safety check
            if annotation["label"] not in LABELS:
                raise ValueError(f"Invalid label returned: {annotation['label']}")

            instance_with_annotation = {
                **instance,
                "stage_a_annotation": {
                    "label": annotation["label"],
                    "justification": annotation["justification"],
                }
            }

            coded_results.append(instance_with_annotation)

        except Exception as e:
            print(f"Error on ID {instance.get('id')}: {e}")

        time.sleep(REQUEST_SLEEP)

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(coded_results, f, indent=4, ensure_ascii=False)

    print(f"Stage A annotation complete. Saved to {OUTPUT_JSON}")

# -------------------------
# Entry Point
# -------------------------

if __name__ == "__main__":
    main()
