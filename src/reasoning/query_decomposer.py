import re

from itertools import product

from src.extraction.entity_extractor import (
    MedicalEntityExtractor
)


class QueryDecomposer:

    def __init__(self):

        self.entity_extractor = MedicalEntityExtractor()

        self.topic_labels = {
            "OUTCOME",
            "DISEASE",
            "ADVERSE_EVENT"
        }

    def unique_entities(self, entities, labels):

        values = []

        seen = set()

        for entity in entities:

            if entity["label"] not in labels:
                continue

            value = entity["text"].lower().strip()

            if value not in seen:

                values.append(value)

                seen.add(value)

        return values

    def decompose(self, query):

        query = query.strip()

        if not query:

            return {
                "original_query": query,
                "requires_multiple_steps": False,
                "drugs": [],
                "topics": [],
                "subqueries": []
            }

        entities = self.entity_extractor.extract(query)

        drugs = self.unique_entities(
            entities,
            {"DRUG"}
        )

        topics = self.unique_entities(
            entities,
            self.topic_labels
        )

        populations = self.unique_entities(
            entities,
            {"POPULATION"}
        )

        # Remove topics contained in longer topics
        topics = [
            topic
            for topic in topics
            if not any(
                topic != other
                and topic in other
                for other in topics
            )
        ]

        comparison = bool(
            re.search(
                r"\b(compare|contrast|versus|vs|"
                r"difference|differ|better|"
                r"more effective)\b",
                query,
                flags=re.IGNORECASE
            )
        )

        temporal_constraint = bool(
            re.search(
                r"\b(?:19|20)\d{2}\b",
                query
            )
        )

        multiple_steps = (
            len(drugs) > 1
            or len(topics) > 1
        )

        subqueries = []

        if multiple_steps and drugs:

            target_topics = topics or ["research"]

            for drug, topic in product(
                drugs,
                target_topics
            ):

                focused_query = f"{drug} {topic}"

                if populations:

                    focused_query += (
                        " " + " ".join(populations)
                    )

                # Preserve the original date wording
                # for the existing temporal filter.
                if temporal_constraint:

                    focused_query += (
                        f". Date constraint: {query}"
                    )

                subqueries.append({
                    "step_id": len(subqueries) + 1,
                    "query": focused_query,
                    "target_drug": drug,
                    "target_topic": topic,
                    "populations": populations
                })

        elif multiple_steps and topics:

            for topic in topics:

                subqueries.append({
                    "step_id": len(subqueries) + 1,
                    "query": f"{topic}. Context: {query}",
                    "target_drug": None,
                    "target_topic": topic,
                    "populations": populations
                })

        else:

            subqueries.append({
                "step_id": 1,
                "query": query,
                "target_drug": (
                    drugs[0] if drugs else None
                ),
                "target_topic": (
                    topics[0] if topics else None
                ),
                "populations": populations
            })

        return {
            "original_query": query,

            "requires_multiple_steps":
                len(subqueries) > 1,

            "comparison": comparison,

            "temporal_constraint":
                temporal_constraint,

            "drugs": drugs,

            "topics": topics,

            "populations": populations,

            "subqueries": subqueries
        }