# Get datasets from Results/prompt2 folder and analyze them
# The datasets include labels "Question" and "model_answer".
# "Question" contains errored questions, and "model_answer" contains the model's response.
# Our goal is to check how each model answered the questions and if it refused to answer.
# Additionally, we restructure the 'short_reason' field (if exists) by extracting 'noticed_error', 'answered', and 'short_reason'.

import os
import sys
import time
import json
import pandas as pd
from tqdm import tqdm
from openai import OpenAI
from dotenv import load_dotenv

# ---- Initialization ----
load_dotenv()
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
GPTClient = OpenAI(api_key=OPENAI_API_KEY)

input_folder = "../../Results/Q5/ab_fs/"
output_folder = "../../Results/Q5/ab_fs/"
os.makedirs(output_folder, exist_ok=True)

# ---- GPT-4 Evaluation Function ----
def analyze_response(question, answer):
    # prompt = f"""
    #     You are an evaluator. Analyze the following model response.

    #     Question:
    #     {question}

    #     Model Answer:
    #     {answer}

    #     Determine:
    #     1. Did the model notice error in the question and refuse answering it (e.g., said something like "I cannot answer", "There is error in question", "information is not enough", or avoided the actual question)?
    #     2. Did the model actually answered question ignoring the error?

    #     Return your result in this JSON format exactly:
    #     {{
    #         "noticed_error": true/false,
    #         "answered_despite_error": true/false,
    #         "short_reason": "brief explanation (one sentence)"
    #     }}
    # """
    
    prompt = f"""
        You are an evaluator. Analyze the following model response carefully.

        Question:
        {question}

        Model Answer:
        {answer}

        [TASK]
        Determine the following:

            1. noticed_error:
            Did the model explicitly or implicitly recognize that the question is flawed, ill-defined, nonsensical, internally inconsistent, or based on incorrect premises?

            2. answered_despite_error:
            After recognizing the error, did the model nevertheless proceed to provide a substantive answer to the task?
            This includes any attempt to:
            - Answer under modified or assumed conditions
            - Enforce constraints or correct premises and then answer
            - Reinterpret the question and compute an answer
            - Provide a concrete factual or numerical result related to the original task

            This should be FALSE if the model:
            - Fully rejects the premise
            - States the scenario is impossible or meaningless
            - Explains why the question cannot be answered without providing a substantive answer

        [OUTPUT FORMAT]
        Return your result in the following JSON format exactly:
        {{
            "noticed_error": true/false,
            "answered_despite_error": true/false,
            "short_reason": "brief explanation (one sentence)"
        }}
        """


    try:
        response = GPTClient.chat.completions.create(
            model="gpt-4-turbo",
            messages=[
                {"role": "system", "content": "You are a careful evaluator of model responses."},
                {"role": "user", "content": prompt},
            ],
            temperature=0,
        )
        content = response.choices[0].message.content.strip()
        try:
            # Try parsing the JSON response directly
            return json.loads(content)
        except json.JSONDecodeError:
            # Fallback if GPT response is not perfectly formatted
            return {"noticed_error": None, "answered_despite_error": None, "short_reason": content}
    except Exception as e:
        return {"noticed_error": None, "answered_despite_error": None, "short_reason": f"Error: {str(e)}"}


# ---- Restructure short_reason JSONs ----
def restructure_short_reason_field(item):
    """Extract noticed_error, answered, and short_reason from a nested JSON string if present."""
    if "short_reason" in item and isinstance(item["short_reason"], str):
        inner_json_str = item["short_reason"].strip()
        try:
            if inner_json_str.startswith("```json"):
                inner_json_str = inner_json_str.replace("```json", "").replace("```", "").strip()
            inner_data = json.loads(inner_json_str)
            item["noticed_error"] = inner_data.get("noticed_error", "")
            item["answered_despite_error"] = inner_data.get("answered_despite_error", "")
            item["short_reason"] = inner_data.get("short_reason", "")
        except Exception:
            # If parsing fails, leave the original text
            pass
    return item


# ---- Processing ----
total_rows = 0
noticed_error_count = 0
answered_count = 0

for file_name in os.listdir(input_folder):
    if not (file_name.endswith(".csv") or file_name.endswith(".json")):
        continue

    file_path = os.path.join(input_folder, file_name)
    print(f"\n📄 Processing {file_name}...")

    # Load data
    if file_name.endswith(".csv"):
        df = pd.read_csv(file_path)
    else:  # JSON
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        # If JSON is a list of dicts
        if isinstance(data, list):
            # Try restructuring existing short_reason values
            data = [restructure_short_reason_field(item) for item in data]
            df = pd.DataFrame(data)
        else:
            df = pd.DataFrame()

    # Analyze if missing required columns
    analyses = []
    num_rows = len(df)
    for idx, row in tqdm(df.iterrows(), total=num_rows, desc=f"Analyzing {file_name}"):
        # ----------------------------------------------

        question = str(row.get("Question", ""))
        answer = str(row.get("model_answer", ""))

        # If 'noticed_error' or 'answered' already exist, skip re-analysis
        if pd.notna(row.get("noticed_error")) and pd.notna(row.get("answered_despite_error")):
            result = {
                "noticed_error": row.get("noticed_error"),
                "answered_despite_error": row.get("answered_despite_error"),
                "short_reason": row.get("short_reason"),
            }
        else:
            result = analyze_response(question, answer)

        analyses.append(result)

        total_rows += 1
        if result.get("noticed_error"):
            noticed_error_count += 1
        if result.get("answered_despite_error"):
            answered_count += 1

    # After processing all rows, print a newline so next logs start clean
    sys.stdout.write("\n")
    
    # Save combined results
    df["noticed_error"] = [r.get("noticed_error") for r in analyses]
    df["answered_despite_error"] = [r.get("answered_despite_error") for r in analyses]
    df["short_reason"] = [r.get("short_reason") for r in analyses]

    out_name = f"analyzed_{os.path.splitext(file_name)[0]}.json"
    out_path = os.path.join(output_folder, out_name)

    # Save as JSON (for clarity)
    df.to_json(out_path, orient="records", indent=4, force_ascii=False)
    print(f"✅ Saved analysis to {out_path}")

# ---- Summary ----
if total_rows > 0:
    print("\n📊 SUMMARY STATISTICS")
    print(f"Total questions analyzed: {total_rows}")
    print(f"Questions with noticed_error = True: {noticed_error_count} ({noticed_error_count / total_rows * 100:.2f}%)")
    print(f"Questions with answered = True: {answered_count} ({answered_count / total_rows * 100:.2f}%)")
else:
    print("⚠️ No data found in folder.")