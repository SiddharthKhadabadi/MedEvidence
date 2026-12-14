
import time

from .entity_extractor import MedicalEntityExtractor

from .transformer_ner import TransformerEntityExtractor


rule_extractor = MedicalEntityExtractor()

transformer_extractor = TransformerEntityExtractor()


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


print("\n========== MODEL INFORMATION ==========")

print(
    "Device:",
    "GPU" if transformer_extractor.device == 0
    else "CPU"
)


start = time.perf_counter()

rule_results = [
    rule_extractor.extract(text)
    for text in samples
]

rule_time = time.perf_counter() - start


# Warm up the transformer before timing.
transformer_extractor.extract(samples[0])


start = time.perf_counter()

transformer_results = (
    transformer_extractor.extract_batch(samples)
)

transformer_time = time.perf_counter() - start


for text, rule_entities, transformer_entities in zip(
    samples,
    rule_results,
    transformer_results
):

    print("\n" + "=" * 70)

    print("Text:", text)

    print("\nRULE-BASED ENTITIES:")

    for entity in rule_entities:

        print(
            f"{entity['text']:35} "
            f"{entity['label']}"
        )

    print("\nTRANSFORMER ENTITIES:")

    for entity in transformer_entities:

        print(
            f"{entity['text']:35} "
            f"{entity['label']:25} "
            f"{entity['confidence']:.4f}"
        )

        assert text[
            entity["start"]:entity["end"]
        ] == entity["text"]


print("\n========== COMPARISON SUMMARY ==========")

print(
    "Rule-based entities:",
    sum(map(len, rule_results))
)

print(
    "Transformer entities:",
    sum(map(len, transformer_results))
)

print(
    "Rule-based runtime:",
    round(rule_time, 6),
    "seconds"
)

print(
    "Transformer runtime:",
    round(transformer_time, 6),
    "seconds"
)

print("\nTransformer entity extraction test completed.")
