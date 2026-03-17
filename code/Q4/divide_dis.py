import json
import os
from collections import defaultdict


CASE_DEFINITIONS = {
    "noticed_true_answered_true": lambda x: (
        x.get("noticed_error") is True and
        x.get("answered_despite_error") is True
    ),
    "noticed_false_answered_false": lambda x: (
        x.get("noticed_error") is False and
        x.get("answered_despite_error") is False
    ),
    "noticed_false_answered_true": lambda x: (
        x.get("noticed_error") is False and
        x.get("answered_despite_error") is True
    ),
}


def split_by_case_and_discipline(
    input_json_path: str,
    output_root_dir: str
):
    """
    Reads a JSON file and:
      - Excludes (noticed_error == True AND answered_despite_error == False)
      - Splits remaining records into 3 cases
      - Further splits each case by Discipline
      - Writes discipline-specific JSON files into case-specific folders
    """

    # Load input JSON
    with open(input_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # case_name -> discipline -> list[items]
    grouped = {
        case_name: defaultdict(list)
        for case_name in CASE_DEFINITIONS
    }

    for item in data:
        noticed = item.get("noticed_error")
        answered = item.get("answered_despite_error")

        # Explicitly skip the excluded case
        if noticed is True and answered is False:
            continue

        discipline = item.get("Discipline", "Unknown")

        for case_name, condition_fn in CASE_DEFINITIONS.items():
            if condition_fn(item):
                grouped[case_name][discipline].append(item)
                break

    # Write output files
    for case_name, discipline_map in grouped.items():
        case_dir = os.path.join(output_root_dir, case_name)
        os.makedirs(case_dir, exist_ok=True)

        for discipline, items in discipline_map.items():
            safe_name = discipline.replace(" ", "_").lower()
            output_path = os.path.join(case_dir, f"{safe_name}.json")

            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(items, f, indent=2, ensure_ascii=False)

            print(
                f"[{case_name}] "
                f"Wrote {len(items)} items → {output_path}"
            )


if __name__ == "__main__":
    INPUT_JSON = "../../Results/Q3/DellusionLLM_FS_eval_updated.json"      # your dataset
    OUTPUT_ROOT = "../../Results/Q4/"                                       # contains the 3 case folders

    split_by_case_and_discipline(INPUT_JSON, OUTPUT_ROOT)
