import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

path = (
    ROOT / "evaluation/detailed_answer_results.json"
)

with path.open(encoding="utf-8") as file:
    results = json.load(file)


def inspect_structure(value, indent=0):

    prefix = " " * indent

    if isinstance(value, dict):

        for key, item in value.items():

            if isinstance(item, (dict, list)):

                print(
                    f"{prefix}{key}: "
                    f"{type(item).__name__}"
                )

                inspect_structure(item, indent + 4)

            else:

                preview = str(item)[:100]

                print(f"{prefix}{key}: {preview}")

    elif isinstance(value, list):

        print(f"{prefix}Count: {len(value)}")

        if value:
            inspect_structure(value[0], indent + 4)


print("Total investigations:", len(results))

# Select a multi-document question.
example = next(
    item for item in results
    if item["ground_truth"]["query_id"] == "Q031"
)

print("\n========== PIPELINE STRUCTURE ==========\n")

inspect_structure(example["pipeline_result"])