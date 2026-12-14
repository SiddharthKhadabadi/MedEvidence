import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parents[1]

EVALUATION = ROOT / "evaluation"
PROCESSED = ROOT / "data" / "processed"
FIGURES = EVALUATION / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)


# Consistent report styling.

plt.rcParams.update({
    "figure.figsize": (10, 6),
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.labelsize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.alpha": 0.2,
    "legend.frameon": False
})

COLORS = [
    "#2563EB",
    "#0D9488",
    "#D97706",
    "#7C3AED",
    "#64748B"
]

GENERATED = []
FAILED = []


def read_csv(filename):

    return pd.read_csv(
        EVALUATION / filename,
        encoding="utf-8-sig"
    )


def read_jsonl(path):

    with path.open(encoding="utf-8-sig") as file:

        return pd.DataFrame([
            json.loads(line)
            for line in file
            if line.strip()
        ])


def find_column(df, *candidates):

    lookup = {
        str(column).strip().lower(): column
        for column in df.columns
    }

    for candidate in candidates:

        if candidate.lower() in lookup:

            return lookup[candidate.lower()]

    raise ValueError(
        f"Expected one of {candidates}. "
        f"Available columns: {list(df.columns)}"
    )


def save_figure(fig, name):

    fig.tight_layout()

    for extension in ["png", "pdf"]:

        fig.savefig(
            FIGURES / f"{name}.{extension}",
            bbox_inches="tight"
        )

    plt.close(fig)

    GENERATED.append(name)

    print(f"[OK] {name}")


def annotate_bars(ax, bars, decimals=2):

    for bar in bars:

        height = bar.get_height()

        if np.isfinite(height):

            ax.annotate(
                f"{height:.{decimals}f}",
                (
                    bar.get_x()
                    + bar.get_width() / 2,
                    height
                ),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9
            )


def percentage_axis(ax):

    ax.yaxis.set_major_formatter(
        PercentFormatter(xmax=100)
    )

    ax.set_ylim(0, 112)


def grouped_bars(
    df,
    label_column,
    metrics,
    metric_labels,
    title,
    ylabel,
    filename,
    percentage=False
):

    fig, ax = plt.subplots(figsize=(11, 6))

    x = np.arange(len(df))

    width = 0.8 / len(metrics)

    for i, (metric, label) in enumerate(
        zip(metrics, metric_labels)
    ):

        values = pd.to_numeric(
            df[metric],
            errors="raise"
        )

        if percentage:

            values = values * 100

        offset = (
            i - (len(metrics) - 1) / 2
        ) * width

        bars = ax.bar(
            x + offset,
            values,
            width,
            label=label,
            color=COLORS[i % len(COLORS)]
        )

        annotate_bars(ax, bars, 1)

    ax.set_xticks(x)

    ax.set_xticklabels(
        df[label_column],
        rotation=15,
        ha="right"
    )

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.legend()

    if percentage:

        percentage_axis(ax)

    else:

        ax.margins(y=0.15)

    save_figure(fig, filename)


# --------------------------------------------------
# FIGURE 1: Document formats
# --------------------------------------------------

def document_formats():

    documents = read_jsonl(
        PROCESSED / "documents.jsonl"
    )

    column = find_column(
        documents,
        "file_format",
        "format"
    )

    counts = documents[column].value_counts()

    fig, ax = plt.subplots()

    bars = ax.bar(
        counts.index.str.upper(),
        counts.values,
        color=COLORS[:len(counts)]
    )

    annotate_bars(ax, bars, 0)

    ax.set_title(
        f"Corpus Distribution by Format "
        f"(N = {len(documents)})"
    )

    ax.set_ylabel("Number of documents")
    ax.margins(y=0.15)

    save_figure(fig, "01_document_formats")


# --------------------------------------------------
# FIGURE 2: Research document categories
# --------------------------------------------------

def document_categories():

    chunks = read_jsonl(
        PROCESSED / "enriched_chunks.jsonl"
    )

    documents = chunks.drop_duplicates(
        subset="document_id"
    )

    column = find_column(
        documents,
        "research_category"
    )

    counts = documents[column].value_counts()

    labels = [
        str(label).replace("_", " ").title()
        for label in counts.index
    ]

    fig, ax = plt.subplots(figsize=(11, 6))

    bars = ax.barh(
        labels,
        counts.values,
        color=COLORS[0]
    )

    ax.invert_yaxis()

    ax.bar_label(
        bars,
        padding=4
    )

    ax.set_title(
        "Automatic Research Document Classification"
    )

    ax.set_xlabel("Number of documents")
    ax.margins(x=0.15)

    save_figure(fig, "02_document_categories")


# --------------------------------------------------
# FIGURE 3: Intent classifier comparison
# --------------------------------------------------

def classifier_comparison():

    df = read_csv(
        "intent_final_comparison.csv"
    )

    model = find_column(
        df,
        "model",
        "classifier",
        "method",
        "configuration"
    )

    accuracy = find_column(
        df,
        "accuracy",
        "test_accuracy"
    )

    f1 = find_column(
        df,
        "macro_f1",
        "f1_macro",
        "macro_f1_score",
        "test_macro_f1"
    )

    grouped_bars(
        df,
        model,
        [accuracy, f1],
        ["Accuracy", "Macro F1"],
        "Query Intent Classification Performance",
        "Score (%)",
        "03_classifier_comparison",
        percentage=True
    )


# --------------------------------------------------
# FIGURE 4: Intent confusion matrices
# --------------------------------------------------

def classifier_confusion_matrices():

    files = [
        (
            "intent_baseline_confusion_matrix.csv",
            "Rule-based"
        ),
        (
            "intent_transformer_confusion_matrix.csv",
            "BERT-tiny"
        ),
        (
            "intent_hybrid_test_confusion_matrix.csv",
            "Hybrid"
        )
    ]

    fig, axes = plt.subplots(
        1, 3,
        figsize=(17, 5.5)
    )

    for ax, (filename, title) in zip(
        axes,
        files
    ):

        df = pd.read_csv(
            EVALUATION / filename,
            index_col=0
        )

        matrix = df.to_numpy(dtype=float)

        image = ax.imshow(
            matrix,
            cmap="Blues",
            vmin=0,
            vmax=20
        )

        for i in range(matrix.shape[0]):

            for j in range(matrix.shape[1]):

                ax.text(
                    j,
                    i,
                    f"{matrix[i, j]:.0f}",
                    ha="center",
                    va="center",
                    color=(
                        "white"
                        if matrix[i, j] > 10
                        else "black"
                    )
                )

        ax.set_xticks(
            range(len(df.columns))
        )

        ax.set_xticklabels(
            df.columns,
            rotation=45,
            ha="right"
        )

        ax.set_yticks(
            range(len(df.index))
        )

        ax.set_yticklabels(df.index)

        ax.set_title(title)
        ax.set_xlabel("Predicted intent")
        ax.set_ylabel("Actual intent")
        ax.grid(False)

    fig.suptitle(
        "Intent Classification Confusion Matrices",
        fontsize=16
    )

    save_figure(
        fig,
        "04_classifier_confusion_matrices"
    )


# --------------------------------------------------
# FIGURE 5: Retrieval performance
# --------------------------------------------------

def retrieval_performance():

    df = read_csv("retrieval_summary.csv")

    method = find_column(
        df,
        "method",
        "retrieval_method"
    )

    depth = find_column(
        df,
        "top_k",
        "k"
    )

    passage = find_column(
        df,
        "passage_recall",
        "chunk_recall",
        "recall"
    )

    document = find_column(
        df,
        "document_recall"
    )

    df = df[df[depth] == 5].copy()

    grouped_bars(
        df,
        method,
        [passage, document],
        ["Passage recall", "Document recall"],
        "Retrieval Method Comparison at K = 5",
        "Recall (%)",
        "05_retrieval_performance",
        percentage=True
    )


# --------------------------------------------------
# FIGURE 6: Retrieval depth
# --------------------------------------------------

def retrieval_depth():

    df = read_csv("retrieval_summary.csv")

    method = find_column(
        df,
        "method",
        "retrieval_method"
    )

    depth = find_column(
        df,
        "top_k",
        "k"
    )

    passage = find_column(
        df,
        "passage_recall",
        "chunk_recall",
        "recall"
    )

    fig, ax = plt.subplots()

    for i, (name, group) in enumerate(
        df.groupby(method)
    ):

        group = group.sort_values(depth)

        ax.plot(
            group[depth],
            group[passage] * 100,
            marker="o",
            linewidth=2,
            label=name,
            color=COLORS[i % len(COLORS)]
        )

    ax.set_title(
        "Effect of Retrieval Depth on Passage Recall"
    )

    ax.set_xlabel("Retrieval depth (K)")
    ax.set_ylabel("Passage recall")
    ax.set_xticks(sorted(df[depth].unique()))
    ax.set_ylim(0, 100)

    ax.yaxis.set_major_formatter(
        PercentFormatter(xmax=100)
    )

    ax.legend()

    save_figure(fig, "06_retrieval_depth")


# --------------------------------------------------
# FIGURE 7: Retrieval latency
# --------------------------------------------------

def retrieval_latency():

    df = read_csv("retrieval_summary.csv")

    method = find_column(
        df,
        "method",
        "retrieval_method"
    )

    depth = find_column(
        df,
        "top_k",
        "k"
    )

    latency = find_column(
        df,
        "mean_latency_ms",
        "avg_latency_ms",
        "mean_retrieval_latency_ms",
        "mean_search_latency_ms"
    )

    df = df[df[depth] == 5].copy()

    df = df.sort_values(latency)

    fig, ax = plt.subplots()

    bars = ax.bar(
        df[method],
        df[latency],
        color=COLORS[:len(df)]
    )

    annotate_bars(ax, bars, 2)

    ax.set_title(
        "Retrieval Latency Comparison at K = 5"
    )

    ax.set_ylabel("Mean latency (ms)")
    ax.tick_params(axis="x", rotation=15)
    ax.margins(y=0.15)

    save_figure(fig, "07_retrieval_latency")


# --------------------------------------------------
# FIGURE 8: Evidence loss across pipeline stages
# --------------------------------------------------

def pipeline_evidence_loss():

    df = read_csv(
        "pipeline_stage_summary.csv"
    )

    stage = find_column(
        df,
        "stage",
        "pipeline_stage"
    )

    df[stage] = (
        df[stage]
        .str.replace("_", " ")
        .str.title()
    )

    grouped_bars(
        df,
        stage,
        ["document_recall", "passage_recall"],
        ["Document recall", "Passage recall"],
        "Evidence Coverage Across Pipeline Stages",
        "Recall (%)",
        "08_pipeline_evidence_loss",
        percentage=True
    )


# --------------------------------------------------
# FIGURE 9: Verification ablation
# --------------------------------------------------

def verification_ablation():

    df = read_csv(
        "controlled_ablation_summary.csv"
    )

    df["configuration"] = (
        df["configuration"]
        .str.replace("_", " ")
        .str.title()
    )

    grouped_bars(
        df,
        "configuration",
        [
            "answerability_accuracy",
            "document_recall",
            "passage_recall",
            "negative_abstention_rate"
        ],
        [
            "Answerability accuracy",
            "Document recall",
            "Passage recall",
            "Negative abstention"
        ],
        "Controlled Verification Ablation",
        "Score (%)",
        "09_verification_ablation",
        percentage=True
    )


# --------------------------------------------------
# FIGURE 10: Answerability confusion matrices
# --------------------------------------------------

def answerability_confusion():

    df = read_csv(
        "controlled_ablation_results.csv"
    )

    actual_column = find_column(
        df,
        "answerable",
        "expected_answerable"
    )

    finding_column = find_column(
        df,
        "finding_count",
        "findings_count",
        "total_findings",
        "generated_finding_count"
    )

    actual = (
        df[actual_column]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "1.0", "yes"])
    )

    df["actual"] = actual

    df["predicted"] = (
        pd.to_numeric(df[finding_column]) > 0
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(11, 5)
    )

    configurations = [
        "without_verification",
        "with_verification"
    ]

    for ax, configuration in zip(
        axes,
        configurations
    ):

        group = df[
            df["configuration"] == configuration
        ]

        actual = group["actual"]
        predicted = group["predicted"]

        matrix = np.array([
            [
                (actual & predicted).sum(),
                (actual & ~predicted).sum()
            ],
            [
                (~actual & predicted).sum(),
                (~actual & ~predicted).sum()
            ]
        ])

        assert matrix.sum() == 50

        ax.imshow(
            matrix,
            cmap="Blues",
            vmin=0,
            vmax=40
        )

        for i in range(2):

            for j in range(2):

                ax.text(
                    j,
                    i,
                    str(matrix[i, j]),
                    ha="center",
                    va="center",
                    fontsize=18,
                    color=(
                        "white"
                        if matrix[i, j] > 20
                        else "black"
                    )
                )

        ax.set_xticks([0, 1])

        ax.set_xticklabels([
            "Response",
            "Abstention"
        ])

        ax.set_yticks([0, 1])

        ax.set_yticklabels([
            "Answerable",
            "Unanswerable"
        ])

        ax.set_title(
            configuration
            .replace("_", " ")
            .title()
        )

        ax.set_xlabel("System behaviour")
        ax.set_ylabel("Expected behaviour")
        ax.grid(False)

    fig.suptitle(
        "Answerability Confusion Matrices"
    )

    save_figure(
        fig,
        "10_answerability_confusion"
    )


# --------------------------------------------------
# FIGURE 11: Preliminary factual correctness
# --------------------------------------------------

def factual_correctness():

    df = read_csv(
        "controlled_ablation_scored_draft.csv"
    )

    score = find_column(
        df,
        "correctness_score"
    )

    df[score] = pd.to_numeric(
        df[score],
        errors="raise"
    )

    assert df[score].isin([0, 1, 2]).all()

    counts = pd.crosstab(
        df["configuration"],
        df[score]
    ).reindex(
        columns=[0, 1, 2],
        fill_value=0
    )

    counts.columns = [
        "Incorrect or missing",
        "Partially correct",
        "Fully correct"
    ]

    counts.index = [
        label.replace("_", " ").title()
        for label in counts.index
    ]

    fig, ax = plt.subplots()

    counts.plot(
        kind="bar",
        stacked=True,
        color=[
            "#DC2626",
            "#D97706",
            "#0D9488"
        ],
        ax=ax
    )

    for container in ax.containers:

        ax.bar_label(
            container,
            label_type="center",
            color="white"
        )

    ax.set_title(
        "Preliminary Factual Correctness\n"
        "AI-assisted assessment; human review pending"
    )

    ax.set_xlabel("")
    ax.set_ylabel("Number of evaluation queries")

    ax.tick_params(
        axis="x",
        rotation=0
    )

    ax.legend(loc="upper right")
    ax.set_ylim(0, 65)

    save_figure(
        fig,
        "11_preliminary_factual_correctness"
    )


# --------------------------------------------------
# FIGURE 12: Vector search performance
# --------------------------------------------------

def vector_search():

    df = read_csv(
        "vector_search_summary.csv"
    )

    df = df[df["top_k"] == 5].copy()

    df = df.sort_values(
        "mean_search_latency_ms",
        ascending=False
    )

    fig, ax = plt.subplots()

    bars = ax.bar(
        df["method"],
        df["mean_search_latency_ms"],
        color=COLORS[:len(df)]
    )

    ax.set_yscale("log")

    annotate_bars(ax, bars, 4)

    ax.set_title(
        "Exact vs Approximate Vector Search at K = 5"
    )

    ax.set_ylabel(
        "Mean search latency (ms, log scale)"
    )

    ax.tick_params(
        axis="x",
        rotation=15
    )

    ax.margins(y=0.2)

    save_figure(fig, "12_vector_search")


# --------------------------------------------------
# FIGURE 13: Vector index cost
# --------------------------------------------------

def vector_index_cost():

    df = read_csv(
        "vector_index_statistics.csv"
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 6)
    )

    bars = axes[0].bar(
        df["method"],
        df["build_time_ms"],
        color=COLORS[:len(df)]
    )

    annotate_bars(
        axes[0],
        bars,
        2
    )

    axes[0].set_title("Index construction")
    axes[0].set_ylabel("Construction time (ms)")

    bars = axes[1].bar(
        df["method"],
        df["storage_mb"],
        color=COLORS[:len(df)]
    )

    annotate_bars(
        axes[1],
        bars,
        3
    )

    axes[1].set_title("Index storage")
    axes[1].set_ylabel("Storage (MB)")

    for ax in axes:

        ax.tick_params(
            axis="x",
            rotation=25
        )

        ax.margins(y=0.2)

    fig.suptitle(
        "Computational Cost of Vector Indexes"
    )

    save_figure(fig, "13_vector_index_cost")


# --------------------------------------------------
# FIGURE 14: Verification latency
# --------------------------------------------------

def verification_latency():

    df = read_csv(
        "verification_latency_summary.csv"
    )

    df["configuration"] = (
        df["configuration"]
        .str.replace("_", " ")
        .str.title()
    )

    fig, ax = plt.subplots()

    upstream = df["mean_upstream_ms"]
    downstream = df["mean_downstream_ms"]

    ax.bar(
        df["configuration"],
        upstream,
        label="Upstream processing",
        color=COLORS[0]
    )

    bars = ax.bar(
        df["configuration"],
        downstream,
        bottom=upstream,
        label="Downstream processing",
        color=COLORS[1]
    )

    for i, bar in enumerate(bars):

        total = (
            upstream.iloc[i]
            + downstream.iloc[i]
        )

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            total + 1,
            f"{total:.2f} ms",
            ha="center"
        )

    ax.set_title(
        "Computational Cost of Independent Verification"
    )

    ax.set_ylabel(
        "Estimated pipeline latency (ms)"
    )

    ax.legend()
    ax.margins(y=0.2)

    save_figure(fig, "14_verification_latency")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    functions = [
        document_formats,
        document_categories,
        classifier_comparison,
        classifier_confusion_matrices,
        retrieval_performance,
        retrieval_depth,
        retrieval_latency,
        pipeline_evidence_loss,
        verification_ablation,
        answerability_confusion,
        factual_correctness,
        vector_search,
        vector_index_cost,
        verification_latency
    ]

    print("Generating MedEvidence figures...\n")

    for function in functions:

        try:

            function()

        except Exception as error:

            FAILED.append({
                "figure": function.__name__,
                "error": str(error)
            })

            plt.close("all")

            print(
                f"[FAILED] {function.__name__}: "
                f"{error}"
            )

    report = {
        "planned_figures": len(functions),
        "generated_figures": len(GENERATED),
        "generated_files": GENERATED,
        "failed_figures": FAILED,
        "formats": ["png", "pdf"],
        "png_dpi": 300
    }

    with (
        FIGURES / "figure_generation_report.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("\n========== FIGURE GENERATION ==========")

    print("Planned figures:", len(functions))
    print("Generated figures:", len(GENERATED))
    print("Failed figures:", len(FAILED))
    print("Output directory:", FIGURES)

    if FAILED:

        print(
            "\nSome figures require correction."
        )

    else:

        print(
            "\nAll figures generated successfully."
        )


if __name__ == "__main__":
    main()