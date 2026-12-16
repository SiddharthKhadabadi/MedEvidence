import csv
from pathlib import Path

import pytest
from src.ingestion.json_loader import load_json

ROOT = Path(__file__).resolve().parents[2]

@pytest.fixture(scope="module")
def records():
    with (ROOT / "data" / "trial_manifest.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 5
    assert len({row["document_id"] for row in rows}) == 5
    return rows

@pytest.mark.parametrize("index", range(5))
def test_json_loader(records, index):
    record = records[index]
    path = ROOT / record["file_path"]
    assert path.is_file(), str(path)
    document = load_json(path, record)
    assert document.text.strip()
    assert document.sha256 == record["sha256"]
    assert document.document_id == record["document_id"]
