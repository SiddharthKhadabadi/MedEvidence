
from .hybrid_ner import HybridEntityExtractor


extractor = HybridEntityExtractor()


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
        "with chronic kidney disease."
    ),

    (
        "Patients experienced gastrointestinal "
        "discomfort, dizziness and acute "
        "kidney injury."
    ),

    (
        "Treatment with dulaglutide improved "
        "glycaemic control in adults."
    )
]


results = extractor.extract_batch(samples)


for text, entities in zip(samples, results):

    print("\n" + "=" * 70)

    print("Text:", text)

    for entity in entities:

        print(
            f"{entity['text']:30} "
            f"{entity['label']:25} "
            f"{entity['method']}"
        )

        assert text[
            entity["start"]:entity["end"]
        ] == entity["text"]


assert any(
    entity["text"].lower() == "dulaglutide"
    and entity["label"] == "DRUG"
    for entity in results[4]
)


assert any(
    entity["text"].lower() == "dizziness"
    and entity["label"] == "SYMPTOM"
    for entity in results[3]
)


assert any(
    entity["text"] == "24 weeks"
    and entity["label"] == "DURATION"
    for entity in results[0]
)


assert not any(
    entity["text"].lower() == "improved"
    for entities in results
    for entity in entities
)


print("\nAll hybrid NER assertions passed.")
