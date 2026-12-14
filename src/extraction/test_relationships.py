
from .relationship_extractor import RelationshipExtractor


extractor = RelationshipExtractor()


samples = [
    (
        "Semaglutide reduced HbA1c and body weight."
    ),

    (
        "Metformin did not significantly reduce HbA1c."
    ),

    (
        "Empagliflozin improved eGFR in patients "
        "with chronic kidney disease."
    ),

    (
        "Patients received 500 mg of metformin "
        "for 24 weeks."
    ),

    (
        "Semaglutide treatment was associated "
        "with nausea."
    ),

    (
        "Metformin and semaglutide reduced HbA1c."
    ),

    (
        "Metformin may reduce HbA1c."
    )
]


for text in samples:

    print("\n" + "=" * 60)

    print("Text:", text)

    relationships = extractor.extract(text)

    if not relationships:
        print("No relationships extracted.")

    for relation in relationships:

        print(
            f"{relation['subject']} "
            f"--[{relation['relation']}]--> "
            f"{relation['object']}"
        )


positive = extractor.extract(samples[0])

assert any(
    relation["relation"] == "REDUCES"
    and relation["object"] == "HbA1c"
    for relation in positive
)

assert any(
    relation["relation"] == "REDUCES"
    and relation["object"] == "body weight"
    for relation in positive
)


negative = extractor.extract(samples[1])

assert any(
    relation["relation"] == "NO_SIGNIFICANT_EFFECT"
    for relation in negative
)

assert not any(
    relation["relation"] == "REDUCES"
    for relation in negative
)


assert extractor.extract(samples[5]) == []

assert extractor.extract(samples[6]) == []


print("\nAll relationship extraction assertions passed.")
