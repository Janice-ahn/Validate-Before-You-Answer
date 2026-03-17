"""
Parse messy `model_answer` strings from a JSON file (array of objects) into:
  - model_answer_parsed: dict with validity/reason/fault_type
  - model_answer_raw:    the raw JSON substring that was parsed (or original string)
If no JSON object can be parsed, validity is set to "UNKNOWN".

Usage:
    python parse_model_answers.py --input input.json --output output.json
"""

import json
import re
import argparse
from typing import Optional, Tuple

# Regex to find a JSON object (simple; first match is used)
JSON_OBJ_RE = re.compile(r"\{.*?\}", re.DOTALL)

def extract_first_json_obj(text: str) -> Tuple[Optional[dict], Optional[str]]:
    """
    Return (parsed_dict, raw_str) for the first JSON object found in text.
    If none or parse error, return (None, None).
    """
    if not text:
        return None, None
    for m in JSON_OBJ_RE.finditer(text):
        candidate = m.group(0)
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed, candidate
        except Exception:
            continue
    return None, None

def process_records(records):
    """
    records: list of dicts with at least a 'model_answer' field.
    Returns a new list with model_answer_parsed/model_answer_raw added.
    If no JSON is found, validity is set to "UNKNOWN".
    """
    out = []
    for rec in records:
        text = rec.get("model_answer", "")
        parsed, raw = extract_first_json_obj(text)

        if parsed is None:
            parsed = {
                "validity": "UNKNOWN",
                "reason": None,
                "fault_type": None,
            }
            raw = text  # keep original text as raw

        new_rec = dict(rec)
        new_rec["model_answer_parsed"] = parsed
        new_rec["model_answer_raw"] = raw
        out.append(new_rec)
    return out

def main():
    input_file = "./Results/Q1/Mixtral_P_Dis.json"
    output_file = "./Results/Q1/Mixtral_P_Dis_updated.json"
    
    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Input JSON must be a list/array of objects.")

    processed = process_records(data)

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(processed, f, ensure_ascii=False, indent=4)

    print(f"Done. Wrote {len(processed)} records to {output_file}")

if __name__ == "__main__":
    main()