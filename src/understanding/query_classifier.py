import re


class QueryClassifier:

    def classify(self, query):

        query = query.lower().strip()

        # Temporal queries
        if re.search(r"\b(?:19|20)\d{2}\b", query):
            return "temporal"

        # Relationship and comparison queries
        relationship_terms = [
            "compare",
            "comparison",
            "versus",
            "relationship",
            "association between",
            "difference between",
            "interaction between",
            "combined with",
            "combination of",
            "better than"
        ]

        if any(term in query for term in relationship_terms):
            return "relationship"

        if re.search(r"\bvs\b", query):
            return "relationship"

        # Exact medical terminology
        if re.search(
            r"\b(hba1c|egfr|uacr|bmi|sglt2|glp-1|mace)\b",
            query
        ):
            return "exact"

        if re.search(r"\b(?:pmc|nct)\d+\b", query):
            return "exact"

        if '"' in query:
            return "exact"

        # Natural-language questions
        if re.match(
            r"^(what|how|why|which|can|does|do|is|are|"
            r"could|would|explain|describe)\b",
            query
        ):
            return "semantic"

        if query.endswith("?"):
            return "semantic"

        return "general"