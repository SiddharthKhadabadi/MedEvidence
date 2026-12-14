from time import perf_counter

from .query_decomposer import QueryDecomposer

from .evidence_selector import EvidenceSelector


class ReasoningEngine:

    def __init__(self, adaptive_retriever):

        self.retriever = adaptive_retriever

        self.decomposer = QueryDecomposer()

        self.selector = EvidenceSelector()

    def investigate(
        self,
        query,
        evidence_per_step=3,
        candidate_k=20
    ):

        start = perf_counter()

        plan = self.decomposer.decompose(query)

        findings = []

        evidence_registry = {}

        missing_information = []

        for step in plan["subqueries"]:

            step_start = perf_counter()

            response = self.retriever.search(
                step["query"],
                top_k=candidate_k
            )

            candidates = response["results"]

            selected = self.selector.select(
                step,
                candidates,
                top_k=evidence_per_step
            )

            evidence_ids = []

            for evidence in selected:

                chunk_id = evidence["chunk_id"]

                if chunk_id not in evidence_registry:

                    evidence_id = (
                        f"E{len(evidence_registry) + 1}"
                    )

                    evidence_registry[chunk_id] = {
                        **evidence,

                        "evidence_id": evidence_id,

                        "supporting_steps": []
                    }

                registered = evidence_registry[
                    chunk_id
                ]

                registered["supporting_steps"].append(
                    step["step_id"]
                )

                evidence_ids.append(
                    registered["evidence_id"]
                )

            if not selected:

                missing_information.append({
                    "step_id": step["step_id"],

                    "query": step["query"],

                    "reason": (
                        "No candidate passage satisfied "
                        "the evidence selection criteria."
                    )
                })

            document_ids = sorted({
                evidence["document_id"]
                for evidence in selected
            })

            findings.append({
                "step_id": step["step_id"],

                "query": step["query"],

                "target_drug": step["target_drug"],

                "target_topic": step["target_topic"],

                "intent": response["intent"],

                "year_range": response["year_range"],

                "candidate_count": len(candidates),

                "evidence_count": len(selected),

                "evidence_ids": evidence_ids,

                "document_ids": document_ids,

                "status": (
                    "candidate_evidence_found"
                    if selected
                    else "missing_evidence"
                ),

                "latency_ms": (
                    perf_counter() - step_start
                ) * 1000
            })

        evidence = list(
            evidence_registry.values()
        )

        unique_documents = sorted({
            item["document_id"]
            for item in evidence
        })

        total_steps = len(
            plan["subqueries"]
        )

        covered_steps = sum(
            finding["evidence_count"] > 0
            for finding in findings
        )

        coverage = (
            covered_steps / total_steps
            if total_steps
            else 0.0
        )

        # Determine whether any single document
        # contains selected evidence for every step.

        document_sets = [
            set(finding["document_ids"])
            for finding in findings
        ]

        common_documents = (
            set.intersection(*document_sets)
            if document_sets
            else set()
        )

        multi_document_dependency = (
            total_steps > 1
            and covered_steps == total_steps
            and len(unique_documents) > 1
            and not common_documents
        )

        return {
            "query": query,

            "plan": plan,

            "findings": findings,

            "evidence": evidence,

            "missing_information":
                missing_information,

            "summary": {
                "total_steps": total_steps,

                "retrieval_operations": total_steps,

                "covered_steps": covered_steps,

                "evidence_coverage": coverage,

                "unique_evidence_count": len(evidence),

                "unique_document_count":
                    len(unique_documents),

                "document_ids": unique_documents,

                "common_documents":
                    sorted(common_documents),

                "multi_document_dependency":
                    multi_document_dependency,

                "latency_ms": (
                    perf_counter() - start
                ) * 1000
            }
        }