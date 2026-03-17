""" 
This file is used to process the outputs from Q2_step1.py to collect examples for each identified pattern in Stage B.

"""
import json
from collections import defaultdict

INPUT_JSON = "./Results/Q2/find_pattern_output.json"
OUTPUT_ALL_EXAMPLES = "./Results/Q2/pattern_analys_input.json"
OUTPUT_SUMMARY = "./Results/Q2/pattern_analys_input_sum.json"

N_EXAMPLES = 3  # minimum number of examples per label

with open(INPUT_JSON, "r", encoding="utf-8") as f:
    data = json.load(f)

total_instances = len(data)

label_groups = defaultdict(list)

# -------------------------
# Group all instances by label
# -------------------------

for item in data:
    label = item["stage_a_annotation"]["label"]

    label_groups[label].append({
        "id": item["id"],
        "Question": item["Question"],
        "P_Dis_reason": item["P_Dis"]["model_answer_parsed"]["reason"],
        "P_G_hint_answer": item["P_G-hint"]["model_answer"],
        "annotation_justification": item["stage_a_annotation"]["justification"]
    })

# -------------------------
# Output 1: All examples per label (full transparency)
# -------------------------

with open(OUTPUT_ALL_EXAMPLES, "w", encoding="utf-8") as f:
    json.dump(label_groups, f, indent=4, ensure_ascii=False)

# -------------------------
# Output 2: Pattern summary with ≥N examples
# -------------------------

patterns = []

for label, examples in label_groups.items():
    count = len(examples)
    proportion = round(count / total_instances, 3)

    representative_examples = examples[:N_EXAMPLES]

    patterns.append({
        "pattern_name": label,
        "count": count,
        "proportion": proportion,
        "examples": representative_examples
    })

# Sort by frequency (descending)
patterns.sort(key=lambda x: x["count"], reverse=True)

summary = {
    "total_instances": total_instances,
    "patterns": patterns
}

with open(OUTPUT_SUMMARY, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4, ensure_ascii=False)

print("Stage B example collection complete.")
print(f"- All examples saved to: {OUTPUT_ALL_EXAMPLES}")
print(f"- Pattern summary saved to: {OUTPUT_SUMMARY}")
