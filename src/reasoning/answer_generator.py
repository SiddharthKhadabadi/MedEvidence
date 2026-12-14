class AnswerGenerator:

    WARNING_LABELS = {
        "possible_combination_therapy":
            "Possible combination treatment",

        "animal_study":
            "Animal research; human applicability "
            "is not established",

        "uncertain_claim":
            "Explicit uncertainty in the source",

        "association_not_proven_causation":
            "Association does not establish causation",

        "treatment_discontinuation_context":
            "Concerns treatment discontinuation, "
            "not necessarily treatment efficacy",

        "possible_secondary_evidence":
            "May describe previously published research"
    }

    def generate(
        self,
        investigation,
        analysis,
        verification
    ):

        lines = [
            "# Research investigation",
            "",
            f"**Question:** {investigation['query']}",
            "",
            "## Source-supported findings",
            ""
        ]

        findings = [
            claim
            for claim in verification["findings"]
            if claim["source_valid"]
        ]

        references = {}

        if not findings:

            lines.append(
                "No sufficiently relevant "
                "source-supported findings were "
                "identified in the available evidence."
            )

        for step in investigation["plan"]["subqueries"]:

            step_findings = [
                claim
                for claim in findings
                if step["step_id"]
                in claim["matched_steps"]
            ]

            lines.extend([
                "",
                f"### {step['query']}",
                ""
            ])

            if not step_findings:

                lines.append(
                    "Insufficient evidence was "
                    "identified for this research step."
                )

                continue

            for claim in step_findings:

                reference_id = claim["evidence_id"]

                references[reference_id] = claim

                lines.append(
                    f"- {claim['statement']} "
                    f"[{reference_id}]"
                )

                lines.append(
                    "  - Verification: "
                    + claim["verification_status"]
                    .replace("_", " ")
                )

                for warning in claim["warnings"]:

                    description = (
                        self.WARNING_LABELS.get(
                            warning,
                            warning
                        )
                    )

                    lines.append(
                        f"  - Limitation: {description}"
                    )

                for support in claim[
                    "additional_support"
                ]:

                    support_id = support["evidence_id"]

                    references[support_id] = support

                    lines.append(
                        "  - Additional support: "
                        f"{support['statement']} "
                        f"[{support_id}]"
                    )

        lines.extend([
            "",
            "## Potentially conflicting evidence",
            ""
        ])

        conflict_count = 0

        for claim in findings:

            for conflict in claim["potential_conflicts"]:

                conflict_count += 1

                conflict_id = conflict["evidence_id"]

                references[conflict_id] = conflict

                lines.extend([
                    f"- Original finding: "
                    f"{claim['statement']} "
                    f"[{claim['evidence_id']}]",

                    f"  - Potentially conflicting finding: "
                    f"{conflict['statement']} "
                    f"[{conflict_id}]"
                ])

        if conflict_count == 0:

            lines.append(
                "No potential contradictions were "
                "identified among the independently "
                "checked findings. This does not "
                "establish scientific consensus."
            )

        lines.extend([
            "",
            "## Inferred conclusions",
            ""
        ])

        document_ids = {
            claim["document_id"]
            for claim in findings
        }

        if findings:

            lines.append(
                f"The investigation identified "
                f"source-supported findings from "
                f"{len(document_ids)} distinct "
                f"documents."
            )

            if len(document_ids) > 1:

                lines.append(
                    "The findings should be interpreted "
                    "together with their study-specific "
                    "conditions and limitations."
                )

        else:

            lines.append(
                "No research conclusion can be "
                "established from the selected evidence."
            )

        if investigation["plan"].get(
            "comparison",
            False
        ):

            lines.append(
                "Separate findings do not establish "
                "comparative treatment superiority. "
                "A valid direct comparison requires "
                "appropriate comparable evidence."
            )

        lines.extend([
            "",
            "## Missing information and uncertainty",
            ""
        ])

        missing_steps = verification["missing_steps"]

        if missing_steps:

            for step in missing_steps:

                lines.append(
                    f"- Insufficient evidence for: "
                    f"{step['query']}"
                )

        else:

            lines.append(
                "Every planned research step has "
                "at least one source-supported finding."
            )

        lines.append(
            "Coverage does not establish completeness, "
            "clinical validity or treatment effectiveness."
        )

        lines.extend([
            "",
            "## References",
            ""
        ])

        for reference_id, claim in references.items():

            title = (
                claim.get("title")
                or claim["document_id"]
            )

            year = (
                claim.get("year")
                or "Year unavailable"
            )

            url = claim.get("source_url")

            lines.append(
                f"- [{reference_id}] "
                f"{title} ({year}). "
                f"Document: {claim['document_id']}. "
                f"Chunk: {claim['chunk_id']}. "
                f"Source: {url or 'Unavailable'}"
            )

        lines.extend([
            "",
            "---",
            "Research evidence exploration only. "
            "Not a clinical treatment recommendation."
        ])

        return {
            "query": investigation["query"],

            "answer": "\n".join(lines),

            "findings": findings,

            "references": references,

            "summary": {
                "finding_count": len(findings),

                "reference_count": len(references),

                "document_count": len(document_ids),

                "missing_steps": len(missing_steps),

                "potential_conflicts": conflict_count
            }
        }