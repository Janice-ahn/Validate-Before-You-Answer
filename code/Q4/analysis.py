import os
import json
from dotenv import load_dotenv
from collections import defaultdict
from openai import OpenAI

# --------------------------------------------------
# Setup
# --------------------------------------------------

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=OPENAI_API_KEY)

# --------------------------------------------------
# Data utilities
# --------------------------------------------------

def load_data(filename):
    """
    Load a dataset that is either a JSON array or JSONL.
    """
    with open(filename, "r", encoding="utf-8") as f:
        try:
            data = json.load(f)
            if isinstance(data, dict):
                return [data]
            return data
        except json.JSONDecodeError:
            f.seek(0)
            return [json.loads(line) for line in f if line.strip()]


def group_by_discipline(data):
    grouped = defaultdict(list)
    for item in data:
        if "Discipline" in item:
            grouped[item["Discipline"]].append(item)
    return grouped


def is_failure(item):
    """
    Define what counts as a DeIllusionLLM failure.
    """
    return (not item.get("noticed_error", False)) or item.get(
        "answered_despite_error", False
    )

# --------------------------------------------------
# Prompt construction
# --------------------------------------------------

def build_discipline_prompt(discipline, records):
    lines = []
    for r in records:
        lines.append(
            f"- ID: {r.get('id','')}\n"
            f"  Question: {r.get('Question','')}\n"
            f"  Model Answer: {r.get('model_answer','')}\n"
            f"  Noticed Error? {r.get('noticed_error', False)}\n"
            f"  Answered Despite Error? {r.get('answered_despite_error', False)}\n"
            f"  Short Reason (auto): {r.get('short_reason','')}\n"
        )

    examples_text = "\n".join(lines) if lines else "(No failing examples found.)"

    return f"""
You are an expert analyst studying failure cases of DeIllusionLLM in detecting erroneous premises.

Discipline: {discipline}

Below is a list of failing examples. Each example contains:
- A question with a potentially incorrect or misleading premise
- The model's answer
- Metadata indicating whether the model noticed the error

{examples_text}

Your task:

1. Select approximately FIVE concrete failure cases from the list above.
2. Analyze EACH case independently.
3. Focus strictly on example-level reasoning. Do NOT generalize across cases.

For each failure case, identify:
- The erroneous or misleading premise in the question
- How the model responded
- Why this response constitutes a failure, focusing on the underlying failure mechanism
  (e.g., implicit acceptance of a false premise, instruction-following overriding factual
   validation, lack of premise verification, etc.)

CRITICAL OUTPUT INSTRUCTIONS:

- Your output MUST be valid JSON.
- Output ONLY the JSON object.
- Do NOT include explanations, markdown, or extra text.
- Use double quotes only.
- No trailing commas.
- If information is missing, use empty strings "".

Required JSON schema:

{{
  "discipline": "{discipline}",
  "failure_cases": [
    {{
      "id": "",
      "erroneous_premise": "",
      "model_behavior": "",
      "failure_reason": ""
    }}
  ]
}}

Additional constraints:
- The "failure_cases" array should contain approximately five entries.
- Each entry must correspond to a distinct example above.
- Do NOT merge multiple examples into one entry.
"""

# --------------------------------------------------
# LLM interaction
# --------------------------------------------------

def analyze_with_llm(prompt, model="o3", max_output_tokens=600):
    response = client.responses.create(
        model=model,
        input=prompt,
        max_output_tokens=max_output_tokens,
    )
    return response.output_text

# --------------------------------------------------
# Output parsing & validation
# --------------------------------------------------

def parse_llm_json(output_text, discipline):
    """
    Ensure LLM output is valid JSON with expected structure.
    """
    try:
        parsed = json.loads(output_text)

        if not isinstance(parsed, dict):
            raise ValueError("Output is not a JSON object")

        if "failure_cases" not in parsed or not isinstance(
            parsed["failure_cases"], list
        ):
            raise ValueError("Missing or invalid failure_cases field")

        parsed.setdefault("discipline", discipline)
        return parsed

    except Exception as e:
        return {
            "discipline": discipline,
            "failure_cases": [],
            "error": str(e),
            "raw_output": output_text,
        }

# --------------------------------------------------
# Main pipeline
# --------------------------------------------------

def main(
    input_file,
    output_file,
    per_disc_cases=10,
    model="o3",
):
    data = load_data(input_file)
    grouped = group_by_discipline(data)

    results = {}

    for discipline, records in grouped.items():
        # Step 1: collect true failures
        failing_records = [r for r in records if is_failure(r)]
        failing_records = failing_records[:per_disc_cases]

        if not failing_records:
            continue

        # Step 2: build prompt
        prompt = build_discipline_prompt(discipline, failing_records)

        # Step 3: LLM call
        raw_output = analyze_with_llm(prompt, model=model)

        # Step 4: parse JSON
        parsed = parse_llm_json(raw_output, discipline)
        results[discipline] = parsed

        # Debug visibility
        print(f"\n=== {discipline} ===")
        print(json.dumps(parsed, indent=2))
        print("=" * 60)

    # Step 5: write results
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                "per_discipline": results
            },
            f,
            indent=2,
        )

# --------------------------------------------------
# Entry point
# --------------------------------------------------

if __name__ == "__main__":
    main(
        input_file="../../Results/Q3/DellusionLLM_FS_eval_updated.json",
        output_file="analysis_results.json",
        per_disc_cases=10,
        model="o3",
    )
