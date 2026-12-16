
import json
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone

import streamlit as st


ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    ROOT / "evaluation/ground_truth_review_pending.jsonl"
)

OUTPUT_PATH = (
    ROOT / "evaluation/ground_truth_human_review.jsonl"
)

STATUSES = [
    "pending",
    "verified",
    "correction_required",
    "insufficient_evidence",
    "ambiguous_question",
]


def load_records(path):
    with path.open(encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def save_records(records):
    temporary = OUTPUT_PATH.with_suffix(".tmp")

    with temporary.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    temporary.replace(OUTPUT_PATH)


st.set_page_config(
    page_title="MedEvidence Ground Truth Review",
    page_icon="📋",
    layout="wide",
)

if "records" not in st.session_state:
    source = (
        OUTPUT_PATH
        if OUTPUT_PATH.exists()
        else INPUT_PATH
    )

    st.session_state.records = load_records(source)

records = st.session_state.records

if "index" not in st.session_state:
    st.session_state.index = next(
        (
            i for i, record in enumerate(records)
            if record.get("human_review_status", "pending")
            == "pending"
        ),
        0,
    )

st.title("MedEvidence — Ground Truth Review")

counts = Counter(
    record.get("human_review_status", "pending")
    for record in records
)

total = len(records)
reviewed = total - counts["pending"]

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total questions", total)
col2.metric("Reviewed", reviewed)
col3.metric("Verified", counts["verified"])
col4.metric("Pending", counts["pending"])

st.progress(reviewed / total)

with st.sidebar:
    st.header("Review navigation")

    reviewer = st.text_input("Reviewer name")

    for status in STATUSES:
        st.write(
            f"{status.replace('_', ' ').title()}: "
            f"{counts[status]}"
        )

    selected = st.selectbox(
        "Select question",
        options=range(total),
        index=st.session_state.index,
        format_func=lambda i: (
            f"{records[i]['query_id']} — "
            f"{records[i]['category']} — "
            f"{records[i].get('human_review_status', 'pending')}"
        ),
        key=f"navigation_{st.session_state.index}",
    )

    if selected != st.session_state.index:
        st.session_state.index = selected
        st.rerun()

    if st.button("Go to next pending question"):
        pending = [
            i for i, record in enumerate(records)
            if record.get("human_review_status", "pending")
            == "pending"
        ]

        if pending:
            st.session_state.index = pending[0]
            st.rerun()
        else:
            st.success("All questions reviewed.")

index = st.session_state.index
record = records[index]
query_id = record["query_id"]

st.header(f"{query_id} — {record['category'].title()}")

st.caption(
    f"Question {index + 1} of {total}"
)

st.write(
    "**Answerable:**",
    "Yes" if record["answerable"] else "No",
)

st.subheader("Question")
st.write(record["query"])

st.subheader("Original reference answer")
st.info(record["reference_answer"])

st.subheader("Supporting evidence")

if not record["supporting_evidence"]:
    st.warning(
        "No annotated supporting passages. "
        "Check whether the question is genuinely "
        "unanswerable from the corpus."
    )

for number, evidence in enumerate(
    record["supporting_evidence"], 1
):
    with st.expander(
        f"Evidence {number} — "
        f"{evidence['document_id']}",
        expanded=True,
    ):
        st.write(
            "**Chunk ID:**",
            evidence["chunk_id"],
        )

        st.text(evidence["text"])

        if evidence.get("source_url"):
            st.link_button(
                "Open original source",
                evidence["source_url"],
            )

st.divider()
st.subheader("Human review")

st.markdown(
    """
    Before approving a reference answer, check:

    - Factual and numerical accuracy.
    - Correct population, treatment and study period.
    - Completeness of the reference answer.
    - Whether the evidence supports the entire answer.
    - Whether the question is genuinely answerable.
    """
)

current_status = record.get(
    "human_review_status", "pending"
)

if current_status not in STATUSES:
    current_status = "pending"

status = st.radio(
    "Review decision",
    STATUSES,
    index=STATUSES.index(current_status),
    format_func=lambda value: (
        value.replace("_", " ").title()
    ),
    key=f"status_{query_id}",
)

corrected_answer = st.text_area(
    "Corrected reference answer (if required)",
    value=record.get("corrected_reference_answer", ""),
    key=f"correction_{query_id}",
)

notes = st.text_area(
    "Reviewer notes",
    value=record.get("human_review_notes", ""),
    key=f"notes_{query_id}",
)

col1, col2, col3 = st.columns(3)

with col1:
    if st.button(
        "Previous",
        disabled=index == 0,
        use_container_width=True,
    ):
        st.session_state.index -= 1
        st.rerun()

with col2:
    if st.button(
        "Save review",
        type="primary",
        use_container_width=True,
    ):
        if not reviewer.strip():
            st.error("Enter your reviewer name.")

        elif status == "pending":
            st.error("Select a review decision.")

        elif (
            status == "correction_required"
            and not corrected_answer.strip()
        ):
            st.error("Provide the corrected answer.")

        elif (
            status != "verified"
            and not notes.strip()
        ):
            st.error("Explain the review decision.")

        else:
            record["human_review_status"] = status

            record["human_reviewer"] = reviewer.strip()

            record["human_review_notes"] = notes.strip()

            record["corrected_reference_answer"] = (
                corrected_answer.strip()
                if status == "correction_required"
                else ""
            )

            record["human_reviewed_at"] = (
                datetime.now(timezone.utc).isoformat()
            )

            save_records(records)

            st.session_state.index = min(
                index + 1, total - 1
            )

            st.rerun()

with col3:
    if st.button(
        "Next",
        disabled=index == total - 1,
        use_container_width=True,
    ):
        st.session_state.index += 1
        st.rerun()

st.caption(f"Review output: {OUTPUT_PATH.name}")

if reviewed == total:
    st.success("All 50 questions have review decisions.")
