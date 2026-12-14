from .query_decomposer import QueryDecomposer


def main():

    decomposer = QueryDecomposer()

    test_cases = [
        (
            "metformin HbA1c reduction",
            1
        ),
        (
            "Compare metformin and semaglutide",
            2
        ),
        (
            "Compare metformin and empagliflozin "
            "in terms of HbA1c and kidney function",
            4
        ),
        (
            "Semaglutide effects on HbA1c "
            "and body weight",
            2
        ),
        (
            "Compare metformin and semaglutide "
            "after 2022",
            2
        ),
        (
            "Compare metformin and empagliflozin "
            "for HbA1c in older adults",
            2
        ),
        (
            "type 2 diabetes research",
            1
        ),
        (
            "",
            0
        )
    ]

    for query, expected_steps in test_cases:

        result = decomposer.decompose(query)

        print("\n" + "=" * 70)

        print("QUERY:", query)

        print("Drugs:", result["drugs"])

        print("Topics:", result["topics"])

        print(
            "Multi-step:",
            result["requires_multiple_steps"]
        )

        print(
            "Comparison:",
            result.get("comparison", False)
        )

        print(
            "Temporal constraint:",
            result.get(
                "temporal_constraint",
                False
            )
        )

        print(
            "Number of subqueries:",
            len(result["subqueries"])
        )

        for step in result["subqueries"]:

            print("\nStep:", step["step_id"])

            print("Subquery:", step["query"])

            print(
                "Target drug:",
                step["target_drug"]
            )

            print(
                "Target topic:",
                step["target_topic"]
            )

            print(
                "Population:",
                step["populations"]
            )

        assert len(
            result["subqueries"]
        ) == expected_steps, (
            f"Unexpected number of steps for: {query}"
        )

        assert result["requires_multiple_steps"] == (
            expected_steps > 1
        )

        assert len({
            step["query"]
            for step in result["subqueries"]
        }) == expected_steps

        if "after 2022" in query:

            assert all(
                "after 2022" in step["query"]
                for step in result["subqueries"]
            )

        if "older adults" in query:

            assert all(
                "older adults" in step["query"]
                for step in result["subqueries"]
            )

    print("\n========== SUMMARY ==========")

    print("Test cases:", len(test_cases))

    print("All query decomposition assertions passed.")


if __name__ == "__main__":
    main()