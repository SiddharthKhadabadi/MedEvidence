import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import pymupdf
from src.ingestion import incremental_ingestion as inc

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
NAMES = ("documents.jsonl", "enriched_chunks.jsonl", "embeddings.npy", "embedding_metadata.json")

def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def validate(path):
    chunks = read_rows(path / NAMES[1])
    vectors = np.load(path / NAMES[2], allow_pickle=False)
    metadata = json.loads((path / NAMES[3]).read_text(encoding="utf-8"))
    ids = [c["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids)) == len(vectors) == metadata["chunk_count"]
    assert metadata["chunk_ids"] == ids
    assert metadata["corpus_sha256"] == digest(path / NAMES[1])
    assert np.isfinite(vectors).all()
    return chunks, vectors, metadata

def test_baseline_integrity():
    chunks, vectors, _ = validate(PROCESSED)
    assert len(read_rows(PROCESSED / NAMES[0])) == 39
    assert len(chunks) == 5021
    assert vectors.shape == (5021, 384)

class RecordingEncoder:
    def __init__(self):
        self.calls = []
    def encode(self, texts, **kwargs):
        self.calls.append(list(texts))
        assert kwargs["normalize_embeddings"] is True
        result = np.zeros((len(texts), 384), dtype=np.float32)
        result[:, 0] = 1
        return result

@pytest.fixture
def isolated(tmp_path, monkeypatch):
    import shutil
    before = {name: digest(PROCESSED / name) for name in NAMES}
    target = tmp_path / "data" / "processed"
    target.mkdir(parents=True)
    for name in NAMES:
        shutil.copyfile(PROCESSED / name, target / name)
    for key, value in {"ROOT": tmp_path, "PROCESSED": target,
        "UPLOAD_DIR": tmp_path / "data" / "uploads",
        **dict(zip(("DOCUMENTS_PATH", "CORPUS_PATH", "EMBEDDINGS_PATH", "METADATA_PATH"), (target / n for n in NAMES)))}.items():
        monkeypatch.setattr(inc, key, value)
    chunks, vectors, metadata = validate(target)
    encoder = RecordingEncoder()
    pipeline = SimpleNamespace(chunks=chunks, semantic=SimpleNamespace(embeddings=vectors, metadata=metadata, model=encoder))
    manager = inc.IncrementalIngestion(pipeline)
    yield manager, target, encoder, chunks, vectors
    assert before == {name: digest(PROCESSED / name) for name in NAMES}

@pytest.fixture
def pdf_bytes():
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 72), "MEDTEST2026ALPHA synthetic indexing fixture.")
        page.insert_text((72, 95), "Astronomical telescope calibration uses a fictional violet prism.")
        return pdf.tobytes()

def test_incremental_upload(isolated, pdf_bytes):
    manager, target, encoder, old_chunks, old_vectors = isolated
    old_corpus = (target / NAMES[1]).read_bytes()
    old_docs = read_rows(target / NAMES[0])
    result = manager.add_document("fixture.pdf", pdf_bytes, {"title": "Synthetic indexing fixture"})
    chunks, vectors, metadata = validate(target)
    count = result["new_chunks"]
    assert count > 0
    assert result["new_embeddings"] == count
    assert result["reused_embeddings"] == len(old_chunks)
    assert result["total_chunks"] == len(chunks) == len(old_chunks) + count
    assert np.array_equal(vectors[:len(old_vectors)], old_vectors)
    assert chunks[:len(old_chunks)] == old_chunks
    assert (target / NAMES[1]).read_bytes().startswith(old_corpus)
    assert encoder.calls == [[c["text"] for c in chunks[len(old_chunks):]]]
    docs = read_rows(target / NAMES[0])
    assert docs[:-1] == old_docs
    assert docs[-1]["document_id"] == result["document_id"]
    assert metadata["last_incremental_update"]["new_chunks"] == count
    assert metadata["last_incremental_update"]["reused_embeddings"] == len(old_chunks)
    before = {n: digest(target / n) for n in NAMES}
    with pytest.raises(ValueError, match="Exact duplicate"):
        manager.add_document("renamed.pdf", pdf_bytes)
    assert before == {n: digest(target / n) for n in NAMES}
    assert len(encoder.calls) == 1

@pytest.mark.parametrize("filename,content,message", [("fixture.txt", b"text", "Unsupported document format"), ("fixture.pdf", b"", "Empty file")])
def test_invalid_upload(isolated, filename, content, message):
    manager, target, encoder, _, _ = isolated
    before = {n: digest(target / n) for n in NAMES}
    with pytest.raises(ValueError, match=message):
        manager.add_document(filename, content)
    assert not encoder.calls
    assert before == {n: digest(target / n) for n in NAMES}
    assert not list(inc.UPLOAD_DIR.iterdir())
