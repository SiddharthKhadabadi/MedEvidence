import pytest

from .query_decomposer import QueryDecomposer


@pytest.fixture
def decomposer():
    return QueryDecomposer()


@pytest.mark.parametrize(
    "query, expected_steps",
    [
        ("metformin HbA1c reduction", 1),
        ("Compare metformin and semaglutide", 2),
        (
            "Compare metformin and empagliflozin "
            "in terms of HbA1c and kidney function",
            4,
        ),
        (
            "Semaglutide effects on HbA1c "
            "and body weight",
            2,
        ),
        (
            "Compare metformin and semaglutide "
            "after 2022",
            2,
        ),
        (
            "Compare metformin and empagliflozin "
            "for HbA1c in older adults",
            2,
        ),
        ("type 2 diabetes research", 1),
        ("", 0),
    ],
)
def test_query_decomposition(
    decomposer,
    query,
    expected_steps,
):
    result = decomposer.decompose(query)

    subqueries = result["subqueries"]

    assert len(subqueries) == expected_steps

    assert result["requires_multiple_steps"] == (
        expected_steps > 1
    )

    assert len({
        step["query"]
        for step in subqueries
    }) == expected_steps

    if "after 2022" in query:
        assert all(
            "after 2022" in step["query"]
            for step in subqueries
        )

    if "older adults" in query:
        assert all(
            "older adults" in step["query"]
            for step in subqueries
        )