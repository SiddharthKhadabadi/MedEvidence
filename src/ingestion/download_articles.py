
import csv
import html
import re
import time
import hashlib
import requests
import xml.etree.ElementTree as ET

from pathlib import Path
from datetime import datetime, timezone

from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

BASE_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest"

ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = ROOT / "data" / "raw" / "xml"
MANIFEST_PATH = ROOT / "data" / "article_manifest.csv"

DRUGS = [
    "metformin",
    "semaglutide",
    "empagliflozin"
]

ARTICLES_PER_DRUG = 10

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()

retry_strategy = Retry(
    total=3,
    connect=3,
    read=3,
    backoff_factor=2,
    status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["GET"],
    respect_retry_after_header=True
)

adapter = HTTPAdapter(max_retries=retry_strategy)

SESSION.mount("https://", adapter)


# --------------------------------------------------
# 2. Clean article titles
# --------------------------------------------------

def clean_title(title):
    title = html.unescape(title or "")
    title = re.sub(r"<[^>]+>", "", title)
    return title.strip()


# --------------------------------------------------
# 3. Search Europe PMC
# --------------------------------------------------

def search_articles(drug):

    query = (
        'TITLE_ABS:"type 2 diabetes" '
        f'AND TITLE_ABS:{drug} '
        'AND OPEN_ACCESS:Y '
        'AND PUB_YEAR:[2015 TO 2026]'
    )

    params = {
        "query": query,
        "format": "json",
        "resultType": "core",
        "pageSize": 50
    }

    print(f"Searching Europe PMC for {drug}...", flush=True)

    response = SESSION.get(
        f"{BASE_URL}/search",
        params=params,
        timeout=(10, 120)
    )

    response.raise_for_status()

    data = response.json()

    print(f"\n{drug}: {data['hitCount']} matching articles")

    return data["resultList"]["result"]


# --------------------------------------------------
# 4. Download full-text XML
# --------------------------------------------------

def download_xml(pmcid):

    url = f"{BASE_URL}/{pmcid}/fullTextXML"

    response = SESSION.get(url, timeout=60)
    response.raise_for_status()

    return response.content


# --------------------------------------------------
# 5. Validate article licence
# --------------------------------------------------

def get_license(xml_root):

    for element in xml_root.findall(
        "./front/article-meta/permissions/license"
    ):

        for node in element.iter():

            for value in node.attrib.values():

                url = value.lower().strip()

                match = re.fullmatch(
                    r"https?://creativecommons\.org/"
                    r"(licenses/by/[1-4]\.0|publicdomain/zero/1\.0)"
                    r"/?(?:deed\.[a-z-]+)?",
                    url
                )

                if match:
                    return value

    return None


# --------------------------------------------------
# 6. Validate document content
# --------------------------------------------------

def validate_article(xml_content):

    root = ET.fromstring(xml_content)

    article_type = root.get("article-type", "")

    allowed_types = {
        "research-article",
        "review-article",
        "systematic-review"
    }

    if article_type not in allowed_types:
        return None

    body = root.find("body")

    if body is None:
        return None

    text = " ".join(body.itertext())

    if len(text.split()) < 300:
        return None

    license_url = get_license(root)

    if license_url is None:
        return None

    return {
        "article_type": article_type,
        "license": license_url,
        "word_count": len(text.split())
    }


# --------------------------------------------------
# 7. Load existing manifest
# --------------------------------------------------

def load_manifest():

    if not MANIFEST_PATH.exists():
        return []

    with MANIFEST_PATH.open(
        "r", encoding="utf-8", newline=""
    ) as file:

        return list(csv.DictReader(file))


# --------------------------------------------------
# 8. Save dataset manifest
# --------------------------------------------------

def save_manifest(records):

    fields = [
        "document_id",
        "title",
        "drug",
        "pmid",
        "pmcid",
        "doi",
        "year",
        "authors",
        "journal",
        "article_type",
        "license",
        "source",
        "source_url",
        "download_url",
        "format",
        "file_path",
        "word_count",
        "sha256",
        "downloaded_at"
    ]

    with MANIFEST_PATH.open(
        "w", encoding="utf-8", newline=""
    ) as file:

        writer = csv.DictWriter(file, fieldnames=fields)

        writer.writeheader()
        writer.writerows(records)


# --------------------------------------------------
# 9. Main acquisition pipeline
# --------------------------------------------------

def main():

    records = load_manifest()

    seen_ids = {
        record["pmcid"] for record in records
    }

    seen_dois = {
        record["doi"].lower()
        for record in records
        if record.get("doi")
    }

    for drug in DRUGS:

        count = sum(
            record["drug"] == drug
            for record in records
        )

        if count >= ARTICLES_PER_DRUG:
            print(f"{drug}: target already reached")
            continue

        articles = search_articles(drug)

        for article in articles:

            if count >= ARTICLES_PER_DRUG:
                break

            pmcid = article.get("pmcid")
            doi = article.get("doi") or ""
            title = clean_title(article.get("title"))

            if not pmcid or pmcid in seen_ids:
                continue

            if doi and doi.lower() in seen_dois:
                continue

            if title.lower().startswith(
                ("correction", "erratum", "retraction")
            ):
                continue

            if article.get("isOpenAccess") != "Y":
                continue

            try:

                time.sleep(0.5)

                xml_content = download_xml(pmcid)

                validation = validate_article(xml_content)

                if validation is None:
                    print(f"Skipped {pmcid}: validation failed")
                    continue

                file_path = OUTPUT_DIR / f"{pmcid}.xml"

                file_path.write_bytes(xml_content)

                record = {
                    "document_id": pmcid,
                    "title": title,
                    "drug": drug,
                    "pmid": article.get("pmid") or "",
                    "pmcid": pmcid,
                    "doi": doi,
                    "year": article.get("pubYear") or "",
                    "authors": article.get("authorString") or "",
                    "journal": article.get(
                        "journalInfo", {}
                    ).get("journal", {}).get("title", ""),
                    "article_type": validation["article_type"],
                    "license": validation["license"],
                    "source": "Europe PMC",
                    "source_url": (
                        f"https://europepmc.org/articles/{pmcid}"
                    ),
                    "download_url": (
                        f"{BASE_URL}/{pmcid}/fullTextXML"
                    ),
                    "format": "xml",
                    "file_path": file_path.relative_to(
                        ROOT
                    ).as_posix(),
                    "word_count": validation["word_count"],
                    "sha256": hashlib.sha256(
                        xml_content
                    ).hexdigest(),
                    "downloaded_at": datetime.now(
                        timezone.utc
                    ).isoformat()
                }

                records.append(record)

                seen_ids.add(pmcid)

                if doi:
                    seen_dois.add(doi.lower())

                count += 1

                save_manifest(records)

                print(
                    f"[{count}/{ARTICLES_PER_DRUG}] "
                    f"{drug}: {pmcid} downloaded"
                )

            except (
                requests.RequestException,
                ET.ParseError,
                OSError
            ) as error:

                print(f"Error processing {pmcid}: {error}")

        print(f"Completed {drug}: {count} articles")

    print("\n" + "=" * 60)
    print("DATASET ACQUISITION SUMMARY")
    print("=" * 60)

    for drug in DRUGS:

        count = sum(
            record["drug"] == drug
            for record in records
        )

        print(f"{drug}: {count}")

    print(f"Total articles: {len(records)}")
    print(f"Manifest: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
