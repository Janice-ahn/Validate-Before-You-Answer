import json
from collections import defaultdict

def summarize_by_discipline(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    stats = defaultdict(lambda: {"total": 0, "true": 0})

    for item in data:
        discipline = item.get("Discipline", "Unknown")
        noticed_error = item.get("noticed_error", False)

        stats[discipline]["total"] += 1
        if noticed_error is True:
            stats[discipline]["true"] += 1

    proportions = {}
    for discipline, v in stats.items():
        proportions[discipline] = (
            v["true"] / v["total"] if v["total"] > 0 else 0.0
        )

    return proportions


def print_proportion_table(proportions, discipline_order=None):
    if discipline_order is None:
        discipline_order = sorted(proportions.keys())

    values = [proportions.get(d, 0.0) for d in discipline_order]
    mean_value = sum(values) / len(values) if values else 0.0

    # Header
    header = " " * 12 + " ".join(f"{d:<8}" for d in discipline_order) + " mean"
    print()
    print(header)

    # Row
    # row = "proportion  " + " ".join(f"{v:<8.3f}" for v in values) + f" {mean_value:.3f}"
    row = (
    "proportion  "
    + " ".join(f"{v * 100:>7.1f}%" for v in values)
    + f" {mean_value * 100:.1f}%"
    )

    print(row)
    print()


if __name__ == "__main__":
    # json_file_path = "../../Results/Q1/GPT4_P_G-hint.json"
    json_file_path = "../../Results/Q3/FS/analyzed_DellusionLLM_FS_0207_updated.json"

    proportions = summarize_by_discipline(json_file_path)

    # Optional: enforce a fixed column order
    discipline_order = [
        "Earth Science",
        "Physical Science",
        "Social Science",
        "Mathematics",
        "Biological Science",
        "Engineering",
        "Chemical Science",
        "Computer Science",
    ]

    print_proportion_table(proportions, discipline_order)
