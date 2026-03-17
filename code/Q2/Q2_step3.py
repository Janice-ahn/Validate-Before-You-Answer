import json
from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
GPTClient = OpenAI(api_key=OPENAI_API_KEY)



INPUT_JSON = "./Results/Q2/pattern_analys_input_sum.json"
OUTPUT_JSON = "./Results/Q2/pattern_analys_output.json"

MODEL_NAME = "gpt-4.1"

client = OpenAI()

with open(INPUT_JSON, "r", encoding="utf-8") as f:
    stats = json.load(f)

prompt = f"""
You are given a dataset of labeled instances where an LLM answers a question
despite recognizing that the question is flawed.

Each label represents a hypothesized explanation for this behavior.
Your task is to synthesize higher-level behavioral patterns.

Rules:
- Do NOT introduce new categories.
- You MAY merge semantically overlapping labels if appropriate.
- Focus on the THREE most prevalent patterns by proportion.
- Use the provided proportions exactly.
- Select one representative example per pattern from the provided data.

Data:
{json.dumps(stats, indent=2)}

Your output must be valid JSON with the following format:

{{
  "patterns": [
    {{
      "pattern_name": "...",
      "description": "...",
      "proportion": 0.0,
      "representative_example": {{
        "id": "...",
        "explanation": "..."
      }}
    }}
  ]
}}
"""

response = client.chat.completions.create(
    model=MODEL_NAME,
    messages=[
        {"role": "system", "content": "You are a careful research summarizer."},
        {"role": "user", "content": prompt}
    ],
    temperature=0.0
)

result = json.loads(response.choices[0].message.content)

with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(result, f, indent=4, ensure_ascii=False)

print(f"Saved GPT-synthesized patterns to {OUTPUT_JSON}")
