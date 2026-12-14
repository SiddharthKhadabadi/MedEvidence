from collections import defaultdict

from src.extraction.entity_extractor import MedicalEntityExtractor


class EvidenceReranker:

    def __init__(self):
        self.entity_extractor = MedicalEntityExtractor()

    def get_query_entities(self, query):

        entities = self.entity_extractor.extract(query)

        return {
            entity["text"].lower()
            for entity in entities
            if entity["label"] in {
                "DRUG", "DISEASE", "OUTCOME",
                "ADVERSE_EVENT", "POPULATION"
            }
        }

    def get_section_weight(self, heading):

        heading = heading.lower()

        if any(term in heading for term in [
            "references", "bibliography",
            "acknowledgement", "author contributions"
        ]):
            return 0.30

        if any(term in heading for term in [
            "results", "conclusion", "findings"
        ]):
            return 1.15

        if "discussion" in heading:
            return 1.10

        return 1.0

    def rerank(
        self,
        query,
        results,
        top_k=5,
        max_per_document=2
    ):

        if not query.strip() or top_k <= 0:
            return []

        query_entities = self.get_query_entities(query)

        reranked = []

        for result in results:

            chunk_entities = {
                entity["text"].lower()
                for entity in result.get("entities", [])
            }

            matched_entities = query_entities & chunk_entities

            if query_entities:
                entity_coverage = (
                    len(matched_entities) / len(query_entities)
                )
            else:
                entity_coverage = 0.0

            entity_weight = 1.0 + 0.30 * entity_coverage

            section_weight = self.get_section_weight(
                result.get("section_heading") or ""
            )

            original_score = result["score"]

            reranking_score = (
                original_score
                * entity_weight
                * section_weight
            )

            reranked.append({
                **result,
                "original_score": original_score,
                "original_rank": result["rank"],
                "score": reranking_score,
                "entity_coverage": entity_coverage,
                "matched_entities": sorted(matched_entities),
                "section_weight": section_weight,
                "retrieval_method": "hybrid_reranked"
            })

        reranked.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        final_results = []
        document_counts = defaultdict(int)

        for result in reranked:

            document_id = result["document_id"]

            if (
                max_per_document is not None
                and document_counts[document_id]
                >= max_per_document
            ):
                continue

            result["rank"] = len(final_results) + 1

            final_results.append(result)

            document_counts[document_id] += 1

            if len(final_results) >= top_k:
                break

        return final_results
