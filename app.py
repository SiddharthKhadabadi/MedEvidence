from src.ingestion.incremental_ingestion import (
    IncrementalIngestion
)

import json

import pandas as pd
import streamlit as st

from src.pipeline import MedEvidencePipeline


st.set_page_config(
    page_title="MedEvidence",
    page_icon="📚",
    layout="wide"
)


@st.cache_resource
def load_pipeline():

    return MedEvidencePipeline()


st.title("📚 MedEvidence")

st.caption(
    "Intelligent Multi-Document Healthcare "
    "Research Investigation System"
)

with st.spinner("Initialising NLP models and indexes..."):

    pipeline = load_pipeline()


stats = pipeline.corpus_statistics()


# Sidebar

with st.sidebar:

    st.header("MedEvidence")

    st.subheader("Corpus information")

    st.metric(
        "Research documents",
        stats["documents"]
    )

    st.metric(
        "Indexed passages",
        stats["chunks"]
    )

    st.write(
        "Document formats:",
        ", ".join(stats["formats"]).upper()
    )

    st.metric(
        "Retrieval strategies",
        stats["retrieval_methods"]
    )

    st.caption(
        "Initialisation: "
        f"{stats['initialisation_seconds']:.2f} seconds"
    )

    st.divider()

    st.subheader("NLP components")

    st.write("✓ Document classification")
    st.write("✓ Named entity recognition")
    st.write("✓ TF-IDF and BM25")
    st.write("✓ Semantic retrieval")
    st.write("✓ Transformer intent classification")
    st.write("✓ Multi-step reasoning")
    st.write("✓ Context-aware NLI")
    st.write("✓ Evidence verification")

    st.divider()

    st.info(
        "Research exploration only. "
        "Not a clinical decision-support system."
    )


# Application navigation

page = st.radio(
    "Application mode",

    [
        "Research investigation",
        "Retrieval comparison",
        "Document explorer",
        "Upload document"
    ],

    horizontal=True
)


# Research investigation

if page == "Research investigation":

    st.header("Research investigation")

    examples = [
        "Custom question",

        "metformin HbA1c reduction",

        "semaglutide body weight",

        "empagliflozin kidney function",

        "Compare metformin and empagliflozin "
        "in terms of HbA1c and kidney function",

        "Semaglutide effects on HbA1c "
        "and body weight",

        "semaglutide studies published after 2022"
    ]

    example = st.selectbox(
        "Example research questions",
        examples
    )

    query = st.text_area(
        "Enter your research question",

        value=(
            ""
            if example == "Custom question"
            else example
        ),

        height=100,

        key=f"query_{example}"
    )

    if st.button(
        "Investigate",
        type="primary"
    ):

        if not query.strip():

            st.warning(
                "Please enter a research question."
            )

        else:

            with st.spinner(
                "Retrieving and verifying evidence..."
            ):

                try:

                    st.session_state[
                        "research_result"
                    ] = pipeline.investigate(query)

                except Exception as error:

                    st.session_state.pop(
                        "research_result",
                        None
                    )

                    st.exception(error)

    result = st.session_state.get(
        "research_result"
    )

    if result is not None:

        st.caption(
            f"Results for: {result['query']}"
        )

        investigation = result["investigation"]
        analysis = result["analysis"]
        quality = result["quality"]
        verification = result["verification"]
        answer = result["answer"]

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Query intent",
            result["classification"]["label"]
        )

        col2.metric(
            "Findings",
            answer["summary"]["finding_count"]
        )

        col3.metric(
            "Source documents",
            answer["summary"]["document_count"]
        )

        col4.metric(
            "Total runtime",
            f"{result['latency_ms']:.1f} ms"
        )

        tabs = st.tabs([
            "Research answer",
            "Reasoning",
            "Retrieved evidence",
            "Contradiction analysis",
            "Verification"
        ])

        # Tab 1: Research answer

        with tabs[0]:

            st.markdown(answer["answer"])

            st.download_button(
                "Download research answer",

                data=answer["answer"],

                file_name="medevidence_answer.md",

                mime="text/markdown"
            )

        # Tab 2: Reasoning

        with tabs[1]:

            st.subheader("Query classification")

            st.json(result["classification"])

            st.subheader("Query decomposition")

            for step in investigation[
                "plan"
            ]["subqueries"]:

                with st.expander(
                    f"Step {step['step_id']}: "
                    f"{step['query']}",

                    expanded=True
                ):

                    st.write(
                        "Target drug:",
                        step["target_drug"]
                    )

                    st.write(
                        "Target topic:",
                        step["target_topic"]
                    )

                    st.write(
                        "Population:",
                        step.get("populations", [])
                    )

            st.subheader("Reasoning summary")

            st.json(investigation["summary"])

        # Tab 3: Retrieved evidence

        with tabs[2]:

            st.subheader("Original retrieved evidence")

            all_evidence = (
                investigation["evidence"]
                + verification["additional_evidence"]
            )

            for evidence in all_evidence:

                label = (
                    f"{evidence['evidence_id']} | "
                    f"{evidence['document_id']} | "
                    f"{evidence.get('year', 'Unknown')}"
                )

                with st.expander(label):

                    st.write(
                        evidence.get("title", "")
                    )

                    st.caption(
                        f"Chunk: {evidence['chunk_id']}"
                    )

                    st.caption(
                        "Section: "
                        + str(
                            evidence.get(
                                "section_heading",
                                "Unknown"
                            )
                        )
                    )

                    st.write(evidence["text"])

                    st.write(
                        "Supporting steps:",
                        evidence["supporting_steps"]
                    )

                    if evidence.get("source_url"):

                        st.markdown(
                            "[Open original source]"
                            f"({evidence['source_url']})"
                        )

        # Tab 4: Contradiction analysis

        with tabs[3]:

            st.subheader(
                "Context-aware contradiction analysis"
            )

            st.json(analysis["summary"])

            if not analysis["comparisons"]:

                st.info(
                    "No eligible cross-document "
                    "claim comparisons were identified."
                )

            for comparison in analysis[
                "comparisons"
            ]:

                with st.expander(
                    f"{comparison['comparison_id']} | "
                    f"{comparison['label']}"
                ):

                    st.markdown("**Statement A**")

                    st.write(
                        comparison["claim_a"]["statement"]
                    )

                    st.caption(
                        comparison["document_a"]
                    )

                    st.markdown("**Statement B**")

                    st.write(
                        comparison["claim_b"]["statement"]
                    )

                    st.caption(
                        comparison["document_b"]
                    )

                    st.write(
                        "Interpretation:",
                        comparison["reason"]
                    )

                    st.json(
                        comparison["context_differences"]
                    )

                    st.caption(
                        "Candidate comparison, "
                        "not a confirmed scientific conflict."
                    )

        # Tab 5: Verification

        with tabs[4]:

            st.subheader("Claim quality filtering")

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Candidate claims",
                quality["summary"]["total_claims"]
            )

            c2.metric(
                "Accepted",
                quality["summary"]["accepted_claims"]
            )

            c3.metric(
                "Rejected",
                quality["summary"]["rejected_claims"]
            )

            st.subheader("Independent verification")

            st.json(verification["summary"])

            for claim in verification["findings"]:

                with st.expander(
                    f"{claim['claim_id']} | "
                    f"{claim['verification_status']}"
                ):

                    st.write(claim["statement"])

                    st.write(
                        "Source matched:",
                        claim["source_valid"]
                    )

                    st.write(
                        "Evidence:",
                        claim["evidence_id"]
                    )

                    st.write(
                        "Warnings:",
                        claim["warnings"]
                    )

                    st.write(
                        "Additional supporting claims:",
                        len(claim["additional_support"])
                    )

                    st.write(
                        "Potential conflicts:",
                        len(claim["potential_conflicts"])
                    )

            st.subheader("Rejected candidate claims")

            for claim in quality["rejected"]:

                with st.expander(
                    claim["claim_id"]
                ):

                    st.write(claim["statement"])

                    st.write(
                        "Rejection reasons:",
                        claim["rejection_reasons"]
                    )

            st.download_button(
                "Download investigation data",

                data=json.dumps(
                    result,
                    indent=4,
                    ensure_ascii=False
                ),

                file_name="medevidence_investigation.json",

                mime="application/json"
            )


# Retrieval comparison

elif page == "Retrieval comparison":

    st.header("Retrieval strategy comparison")

    st.write(
        "Compare lexical, semantic, hybrid "
        "and adaptive retrieval on the same query."
    )

    query = st.text_input(
        "Search query",
        value="semaglutide body weight"
    )

    top_k = st.slider(
        "Number of retrieved passages",
        min_value=1,
        max_value=20,
        value=5
    )

    if st.button(
        "Compare retrieval strategies",
        type="primary"
    ):

        if not query.strip():

            st.warning("Please enter a query.")

        else:

            with st.spinner(
                "Executing retrieval strategies..."
            ):

                st.session_state[
                    "retrieval_comparison"
                ] = pipeline.compare_retrieval(
                    query,
                    top_k=top_k
                )

                st.session_state[
                    "comparison_query"
                ] = query

    comparison = st.session_state.get(
        "retrieval_comparison"
    )

    if comparison:

        st.caption(
            "Results for: "
            + st.session_state["comparison_query"]
        )

        rows = []

        for method, result in comparison.items():

            rows.append({
                "Method": method,

                "Latency (ms)": round(
                    result["latency_ms"], 3
                ),

                "Retrieved passages":
                    result["result_count"],

                "Distinct documents":
                    result["document_count"]
            })

        dataframe = pd.DataFrame(rows)

        st.dataframe(
            dataframe,
            hide_index=True
        )

        st.bar_chart(
            dataframe.set_index("Method")[
                "Latency (ms)"
            ]
        )

        st.caption(
            "Retrieval scores from different methods "
            "are not directly comparable."
        )

        for method, result in comparison.items():

            st.subheader(method)

            for rank, passage in enumerate(
                result["results"],
                start=1
            ):

                with st.expander(
                    f"{rank}. "
                    f"{passage['document_id']}"
                ):

                    st.write(
                        passage.get("title", "")
                    )

                    st.caption(
                        f"Year: {passage.get('year')}"
                    )

                    st.write(passage["text"])

                    if "score" in passage:

                        st.write(
                            "Retrieval score:",
                            passage["score"]
                        )

                    if passage.get("source_url"):

                        st.markdown(
                            "[Original source]"
                            f"({passage['source_url']})"
                        )


# Document explorer

elif page == "Document explorer":

    st.header("Research document explorer")

    documents = {}

    for chunk in pipeline.chunks:

        document_id = chunk["document_id"]

        if document_id not in documents:

            documents[document_id] = {
                "Document ID": document_id,

                "Title": chunk.get("title"),

                "Year": chunk.get("year"),

                "Format": chunk.get("file_format"),

                "Category": chunk.get(
                    "research_category",
                    "Unknown"
                ),

                "Chunks": 0
            }

        documents[document_id]["Chunks"] += 1

    dataframe = pd.DataFrame(
        documents.values()
    )

    selected_format = st.selectbox(
        "Filter by document format",
        ["All"] + stats["formats"]
    )

    if selected_format != "All":

        dataframe = dataframe[
            dataframe["Format"] == selected_format
        ]

    st.dataframe(
        dataframe,
        hide_index=True
    )

    if not dataframe.empty:

        selected_document = st.selectbox(
            "Inspect document",

            dataframe["Document ID"].tolist()
        )

        selected_chunks = [
            chunk
            for chunk in pipeline.chunks
            if chunk["document_id"]
            == selected_document
        ]

        st.subheader(
            selected_chunks[0].get("title")
            or selected_document
        )

        if selected_chunks[0].get("source_url"):

            st.markdown(
                "[Open original document]"
                f"({selected_chunks[0]['source_url']})"
            )

        st.write(
            "Indexed passages:",
            len(selected_chunks)
        )

        selected_index = st.number_input(
            "Passage number",

            min_value=1,

            max_value=len(selected_chunks),

            value=1
        )

        chunk = selected_chunks[
            selected_index - 1
        ]

        st.subheader("Passage text")

        st.write(chunk["text"])

        st.subheader("Extracted entities")

        if chunk.get("entities"):

            st.dataframe(
                pd.DataFrame(chunk["entities"]),
                hide_index=True
            )

        else:

            st.info("No extracted entities.")

        st.subheader("Extracted relationships")

        if chunk.get("relationships"):

            st.dataframe(
                pd.DataFrame(chunk["relationships"]),
                hide_index=True
            )

        else:

            st.info("No extracted relationships.")

# Incremental document ingestion

if page == "Upload document":

    st.header("Incremental document ingestion")

    st.write(
        "Add a new research document to the existing "
        "corpus without regenerating existing embeddings."
    )

    uploaded_file = st.file_uploader(
        "Upload a research document",

        type=["pdf", "xml", "json"]
    )

    st.caption(
        "Supported formats: text-based PDF, "
        "JATS XML and ClinicalTrials.gov JSON. "
        "Maximum file size: 25 MB."
    )

    st.subheader("Document metadata")

    title = st.text_input(
        "Document title (optional)"
    )

    year = st.number_input(
        "Publication year (0 if unknown)",

        min_value=0,
        max_value=2100,
        value=0
    )

    doi = st.text_input(
        "DOI (optional)"
    )

    source_url = st.text_input(
        "Original source URL (optional)"
    )

    license_name = st.text_input(
        "Document license (optional)"
    )

    drug = st.selectbox(
        "Primary drug",

        [
            "Unknown",
            "metformin",
            "semaglutide",
            "empagliflozin",
            "Other"
        ]
    )

    permission = st.checkbox(
        "I have permission to process this document "
        "and it does not contain confidential "
        "or identifiable patient information."
    )

    if st.button(
        "Process and index document",

        type="primary",

        disabled=(
            uploaded_file is None
            or not permission
        )
    ):

        metadata = {
            "title": title.strip(),

            "year": int(year) if year else None,

            "doi": doi.strip() or None,

            "source_url": source_url.strip(),

            "license": license_name.strip() or None,

            "drug": (
                drug
                if drug not in {"Unknown", "Other"}
                else None
            )
        }

        try:

            with st.spinner(
                "Processing document and "
                "generating new embeddings..."
            ):

                ingestion = IncrementalIngestion(
                    pipeline
                )

                report = ingestion.add_document(
                    uploaded_file.name,

                    uploaded_file.getvalue(),

                    metadata
                )

            st.session_state[
                "upload_report"
            ] = report

            # Remove results from the previous corpus.

            for key in [
                "research_result",
                "retrieval_comparison",
                "comparison_query"
            ]:

                st.session_state.pop(key, None)

            # Reload retrieval indexes from updated files.

            load_pipeline.clear()

            st.rerun()

        except Exception as error:

            st.error(str(error))

    report = st.session_state.get(
        "upload_report"
    )

    if report:

        st.success(
            "Document successfully added to the corpus."
        )

        st.subheader(report["title"])

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "New passages",
            report["new_chunks"]
        )

        c2.metric(
            "Reused embeddings",
            report["reused_embeddings"]
        )

        c3.metric(
            "New embeddings",
            report["new_embeddings"]
        )

        st.metric(
            "Total indexed passages",
            report["total_chunks"]
        )

        st.metric(
            "Ingestion runtime",
            f"{report['total_seconds']:.2f} s"
        )

        st.subheader("Ingestion report")

        st.json(report)

        st.info(
            "The uploaded document is now available "
            "through all retrieval strategies."
        )