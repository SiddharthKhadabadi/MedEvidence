from .pipeline import MedEvidencePipeline


def main():

    print("Initialising MedEvidence...")

    pipeline = MedEvidencePipeline()

    print("\nCorpus statistics:")

    for key, value in (
        pipeline.corpus_statistics().items()
    ):
        print(f"{key}: {value}")

    queries = [
        "metformin HbA1c reduction",

        "Compare metformin and empagliflozin "
        "in terms of HbA1c and kidney function",

        "metformin studies published after 2099"
    ]

    for query in queries:

        print("\n" + "=" * 70)

        result = pipeline.investigate(query)

        print("Query:", query)

        print(
            "Intent:",
            result["classification"]["label"]
        )

        print(
            "Total latency:",
            round(result["latency_ms"], 3),
            "ms"
        )

        print(
            "Answer summary:",
            result["answer"]["summary"]
        )

        print(result["answer"]["answer"])

        assert result["query"] == query

        assert result["latency_ms"] >= 0

        if "2099" in query:

            assert not result["answer"]["findings"]

    print("\n========== RETRIEVAL COMPARISON ==========")

    comparison = pipeline.compare_retrieval(
        "semaglutide body weight",
        top_k=5
    )

    for method, result in comparison.items():

        print(
            method,
            "| Results:", result["result_count"],
            "| Documents:", result["document_count"],
            "| Latency:",
            round(result["latency_ms"], 3),
            "ms"
        )

        assert 0 < result["result_count"] <= 5

    assert len(comparison) == 5

    try:

        pipeline.investigate("")

    except ValueError:

        print("\nEmpty query validation passed.")

    else:

        raise AssertionError(
            "Empty query should be rejected."
        )

    print("\nAll unified pipeline assertions passed.")


if __name__ == "__main__":
    main()
