import random
from pathlib import Path
from itertools import product

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = ROOT / "data" / "intent"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

random.seed(42)


DRUGS = [
    "metformin",
    "semaglutide",
    "empagliflozin",
    "dapagliflozin",
    "liraglutide",
    "canagliflozin",
    "tirzepatide",
    "sitagliptin"
]

OUTCOMES = [
    "blood sugar",
    "body weight",
    "kidney function",
    "heart health",
    "blood pressure",
    "digestive problems"
]

TERMS = [
    "HbA1c",
    "eGFR",
    "UACR",
    "BMI",
    "MACE",
    "SGLT2"
]

YEARS = list(range(2015, 2027))


TEMPLATES = {
    "train": {
        "exact": [
            "{drug} {term} reduction",
            "{drug} {term} clinical outcomes",
            "{term} measurements in {drug} therapy",
            'Find "{term}" in {drug} studies'
        ],
        "semantic": [
            "How does {drug} affect {outcome}?",
            "Can {drug} improve {outcome}?",
            "What happens to {outcome} with {drug}?",
            "Explain how {drug} influences {outcome}"
        ],
        "temporal": [
            "{drug} studies published after {year}",
            "{drug} research before {year}",
            "Clinical evidence on {drug} since {year}",
            "{drug} publications in {year}"
        ],
        "relationship": [
            "Compare {drug} and {other_drug}",
            "{drug} versus {other_drug}",
            "Relationship between {drug} and {outcome}",
            "Difference between {drug} and {other_drug}"
        ],
        "general": [
            "{drug} research overview",
            "{drug} clinical literature",
            "{drug} treatment studies",
            "{drug} research findings",
            "{drug} scientific evidence",
            "{drug} therapeutic applications",
            "{drug} clinical investigations",
            "{drug} treatment background",
            "{drug} medical research",
            "{drug} literature overview"
        ]
    },

    "validation": {
        "exact": [
            "{term} levels following {drug} administration",
            "{drug} {term} endpoint data"
        ],
        "semantic": [
            "Does taking {drug} change {outcome}?",
            "Could {drug} help patients with {outcome}?"
        ],
        "temporal": [
            "Find {drug} articles dating from {year}",
            "Evidence about {drug} published until {year}"
        ],
        "relationship": [
            "How does {drug} differ from {other_drug}?",
            "Association between {drug} and {outcome}"
        ],
        "general": [
            "{drug} background information",
            "{drug} research summary",
            "{drug} treatment literature"
        ]
    },

    "test": {
        "exact": [
            "Reported {term} values for {drug}",
            "{drug} quantitative {term} assessment"
        ],
        "semantic": [
            "In what ways might {drug} influence {outcome}?",
            "Tell me whether {drug} helps with {outcome}"
        ],
        "temporal": [
            "Retrieve publications on {drug} from {year} onwards",
            "Historical {drug} evidence predating {year}"
        ],
        "relationship": [
            "Contrast the effects of {drug} and {other_drug}",
            "How are {drug} and {outcome} connected?"
        ],
        "general": [
            "{drug} scientific literature overview",
            "{drug} medical background",
            "{drug} research landscape"
        ]
    }
}


SPLIT_SIZES = {
    "train": 80,
    "validation": 20,
    "test": 20
}


def generate_examples(templates):

    examples = set()

    for template in templates:

        for drug, other_drug, outcome, term, year in product(
            DRUGS,
            DRUGS,
            OUTCOMES,
            TERMS,
            YEARS
        ):

            if drug == other_drug:
                continue

            query = template.format(
                drug=drug,
                other_drug=other_drug,
                outcome=outcome,
                term=term,
                year=year
            )

            examples.add(query)

    return sorted(examples)


def build_dataset():

    all_queries = set()

    for split, categories in TEMPLATES.items():

        rows = []

        for label, templates in categories.items():

            candidates = generate_examples(templates)

            candidates = [
                query
                for query in candidates
                if query.lower() not in all_queries
            ]

            sample_size = SPLIT_SIZES[split]

            if len(candidates) < sample_size:
                raise ValueError(
                    f"Insufficient examples for {split}: {label}"
                )

            selected = random.sample(
                candidates,
                sample_size
            )

            for query in selected:

                rows.append({
                    "query": query,
                    "label": label,
                    "split": split
                })

                all_queries.add(query.lower())

        df = pd.DataFrame(rows)

        df = df.sample(
            frac=1,
            random_state=42
        ).reset_index(drop=True)

        output_path = OUTPUT_DIR / f"{split}.csv"

        df.to_csv(output_path, index=False)

        print(f"\n{split.upper()} DATASET")
        print("Rows:", len(df))
        print(df["label"].value_counts().to_string())
        print("Saved to:", output_path)

    print("\nTotal unique queries:", len(all_queries))


if __name__ == "__main__":
    build_dataset()