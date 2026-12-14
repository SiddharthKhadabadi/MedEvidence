import re


class EvidenceSelector:

    ALIASES = {
        "hba1c": [
            "hba1c",
            "glycated hemoglobin",
            "glycated haemoglobin"
        ],

        "kidney function": [
            "kidney function",
            "renal function",
            "egfr",
            "glomerular filtration rate"
        ],

        "renal function": [
            "kidney function",
            "renal function",
            "egfr",
            "glomerular filtration rate"
        ],

        "body weight": [
            "body weight",
            "weight loss",
            "body mass",
            "weight reduction"
        ],

        "weight loss": [
            "weight loss",
            "body weight",
            "weight reduction"
        ],

        "blood sugar": [
            "blood sugar",
            "blood glucose",
            "glycemia",
            "glycaemia"
        ],

        "older adults": [
            "older adults",
            "elderly",
            "older patients",
            "older people"
        ],

        "type 2 diabetes": [
            "type 2 diabetes",
            "t2d",
            "t2dm"
        ]
    }

    def contains_term(self, text, term):

        if not term:
            return True

        text = text.lower()

        term = term.lower()

        alternatives = self.ALIASES.get(
            term,
            [term]
        )

        return any(
            re.search(
                r"\b" + re.escape(value) + r"\b",
                text
            )
            for value in alternatives
        )

    def is_reference_section(self, heading):

        heading = (heading or "").lower()

        return any(
            term in heading
            for term in [
                "references",
                "bibliography",
                "acknowledgement",
                "author contributions"
            ]
        )

    def select(
        self,
        step,
        candidates,
        top_k=3,
        max_per_document=1
    ):

        if top_k <= 0:
            return []

        selected = []

        document_counts = {}

        for candidate in candidates:

            text = candidate["text"]

            drug = step["target_drug"]

            topic = step["target_topic"]

            populations = step.get(
                "populations",
                []
            )

            if self.is_reference_section(
                candidate.get("section_heading")
            ):
                continue

            drug_match = self.contains_term(
                text,
                drug
            )

            topic_match = (
                True
                if topic in [None, "research"]
                else self.contains_term(text, topic)
            )

            population_match = all(
                self.contains_term(text, population)
                for population in populations
            )

            # Require all requested entities.
            if not (
                drug_match
                and topic_match
                and population_match
            ):
                continue

            document_id = candidate["document_id"]

            count = document_counts.get(
                document_id,
                0
            )

            if count >= max_per_document:
                continue

            selected.append({
                **candidate,

                "step_id": step["step_id"],

                "target_drug": drug,

                "target_topic": topic,

                "drug_match": drug_match,

                "topic_match": topic_match,

                "population_match": population_match,

                "evidence_status": "candidate"
            })

            document_counts[document_id] = count + 1

            if len(selected) >= top_k:
                break

        return selected