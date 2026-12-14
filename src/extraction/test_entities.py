
from .entity_extractor import MedicalEntityExtractor


extractor = MedicalEntityExtractor()


samples = [
    (
        "Patients with type 2 diabetes received "
        "500 mg of metformin for 24 weeks."
    ),

    (
        "Semaglutide reduced HbA1c and body "
        "weight, but nausea was reported."
    ),

    (
        "Empagliflozin improved eGFR in patients "
        "with chronic kidney disease (p < 0.05)."
    ),

    (
        "Older adults receiving metformin "
        "experienced hypoglycaemia."
    )
]


for text in samples:

    print("\n" + "=" * 60)

    print("Text:", text)

    entities = extractor.extract(text)

    for entity in entities:

        print(
            f"{entity['text']:30} "
            f"{entity['label']}"
        )

        assert text[
            entity["start"]:entity["end"]
        ] == entity["text"]


labels = {
    entity["label"]
    for text in samples
    for entity in extractor.extract(text)
}


expected_labels = {
    "DRUG",
    "DISEASE",
    "OUTCOME",
    "ADVERSE_EVENT",
    "DOSAGE",
    "DURATION",
    "POPULATION",
    "STATISTIC"
}


assert expected_labels.issubset(labels)

print("\nAll entity extraction assertions passed.")
