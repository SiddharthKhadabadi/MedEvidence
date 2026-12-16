
import csv
from pathlib import Path
from collections import Counter


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUTPUT = ROOT / "DATA_LICENSES.md"


def read_manifest(filename):
    with (DATA / filename).open(
        encoding="utf-8-sig", newline=""
    ) as file:
        return list(csv.DictReader(file))


def clean(value):
    return str(value or "").replace(
        "\n", " "
    ).replace("|", r"\|").strip()


def main():
    xml = read_manifest("article_manifest.csv")
    pdf = read_manifest("pdf_manifest.csv")
    trials = read_manifest("trial_manifest.csv")

    articles = xml + pdf

    lines = [
        "# Dataset Licences and Source Attribution",
        "",
        "## 1. Dataset overview",
        "",
        "MedEvidence uses a research corpus focused on "
        "metformin, semaglutide and empagliflozin.",
        "",
        "| Source format | Documents |",
        "|---|---:|",
        f"| Research articles (XML) | {len(xml)} |",
        f"| Research articles (PDF) | {len(pdf)} |",
        f"| Clinical trial records (JSON) | {len(trials)} |",
        f"| Total | {len(articles) + len(trials)} |",
        "",
        "## 2. Research article licences",
        "",
        "Research articles were obtained through "
        "Europe PMC and PubMed Central.",
        "",
        "Article-level licence notices were inspected "
        "during the dataset audit on December 15, 2026.",
        "",
        "The original source files were checked against "
        "their recorded SHA-256 fingerprints.",
        "",
        "### Licence distribution",
        "",
        "| Licence | Articles |",
        "|---|---:|",
    ]

    counts = Counter()

    for article in articles:
        license_url = article.get("license", "")

        if "/by/4.0" in license_url:
            counts["CC BY 4.0"] += 1
        elif "/by/3.0" in license_url:
            counts["CC BY 3.0"] += 1
        else:
            counts["Unverified"] += 1

    for license_name, count in sorted(counts.items()):
        lines.append(f"| {license_name} | {count} |")

    lines.extend([
        "",
        "Licence texts:",
        "",
        "- CC BY 4.0: https://creativecommons.org/licenses/by/4.0/",
        "- CC BY 3.0: https://creativecommons.org/licenses/by/3.0/",
        "",
        "Reuse requires compliance with the applicable "
        "licence, including appropriate attribution "
        "and identification of modifications.",
        "",
        "Third-party material may be subject to separate "
        "rights and is not automatically cleared by "
        "the article-level licence.",
        "",
        "## 3. Research article attribution",
        "",
    ])

    for index, article in enumerate(articles, 1):
        document_id = clean(article["document_id"])
        title = clean(article.get("title"))
        authors = clean(article.get("authors"))
        doi = clean(article.get("doi"))
        year = clean(article.get("year"))
        license_url = clean(article.get("license"))
        source_url = clean(article.get("source_url"))

        lines.extend([
            f"### 3.{index} {document_id}",
            "",
            f"- **Title:** {title}",
            f"- **Authors:** {authors or 'See original publication'}",
            f"- **Publication year:** {year}",
            f"- **DOI:** {doi or 'Not recorded'}",
            f"- **Source:** {source_url}",
            f"- **Licence:** {license_url or 'Unverified'}",
            "",
        ])

    lines.extend([
        "## 4. ClinicalTrials.gov records",
        "",
        "Clinical trial records were obtained from "
        "ClinicalTrials.gov.",
        "",
        "These records are subject to the applicable "
        "ClinicalTrials.gov terms and conditions, "
        "rather than the research article licences.",
        "",
        "Terms: https://clinicaltrials.gov/terms-conditions",
        "",
        "The records represent downloaded snapshots "
        "and may not reflect subsequent updates.",
        "",
    ])

    for trial in trials:
        document_id = clean(trial["document_id"])
        title = clean(
            trial.get("title") or trial.get("brief_title")
        )
        source_url = (
            f"https://clinicaltrials.gov/study/{document_id}"
        )

        lines.extend([
            f"### {document_id}",
            "",
            f"- **Title:** {title or 'See registry record'}",
            f"- **Source:** {source_url}",
            "",
        ])

    lines.extend([
        "## 5. Modifications and derived artifacts",
        "",
        "MedEvidence performs the following transformations:",
        "",
        "- Text extraction from XML, PDF and JSON.",
        "- Unicode and whitespace normalisation.",
        "- Tokenisation and overlapping passage segmentation.",
        "- Automatic document classification.",
        "- Biomedical named entity extraction.",
        "- Candidate relationship extraction.",
        "- Semantic embedding generation.",
        "- Retrieval, reasoning and evidence verification.",
        "- Bibliographic metadata corrections.",
        "",
        "Processed datasets and generated answers are "
        "derived artifacts and may contain errors.",
        "They are not official publisher or registry outputs.",
        "",
        "## 6. Redistribution policy",
        "",
        "Third-party datasets are not covered by any "
        "licence granted for the MedEvidence source code.",
        "",
        "Redistribution remains subject to the original "
        "licences, source terms and third-party rights.",
        "",
        "Public redistribution clearance is pending "
        "completion of the repository distribution audit.",
        "",
        "## 7. Research disclaimer",
        "",
        "MedEvidence is an academic research prototype.",
        "Its outputs are not medical advice and should "
        "not replace professional clinical judgement.",
        "",
    ])

    OUTPUT.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print("========== DATA LICENCE DOCUMENTATION ==========")
    print("XML articles:", len(xml))
    print("PDF articles:", len(pdf))
    print("Clinical trial records:", len(trials))
    print("Licence distribution:", dict(counts))
    print("Documentation saved to:", OUTPUT)


if __name__ == "__main__":
    main()
