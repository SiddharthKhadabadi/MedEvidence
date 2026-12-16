# MedEvidence — Reproducibility

## Scope and validation status

The full pinned environment was reproduced on the original Windows machine using Python 3.12.10 and an NVIDIA RTX 3050 Laptop GPU. PyTorch 2.11.0+cu128 was used. The full regression suite passed 166 tests in 62.63 seconds on 16 December 2026. Streamlit startup was observed with 39 documents, 5,021 passages and five retrieval strategies; the developer reported a successful manual demo. A separate curated environment on the same machine used PyTorch 2.11.0+cpu, passed pip check and all 166 tests in 75.40 seconds on 16 December 2026. The developer reported successful CPU application operation. Independent-machine reproduction remains untested. Final post-test corpus integrity checks remain outstanding. Regression success does not establish medical accuracy.

## Setup (Windows PowerShell)

Use the development checkout locally; preserve the examination baseline and tag. Run commands from the repository root. Install Python 3.12.10 and ensure sufficient disk space for model downloads and corpus files.

```powershell
py -3.12 -m venv .venv-curated
.\.venv-curated\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Choose one PyTorch installation (both runtime configurations have passed regression tests; verify the installed build after dependency resolution):

```powershell
# CPU
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
# OR NVIDIA CUDA 12.8, with a compatible driver
python -m pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
```

Install application and development dependencies:

```powershell
python -m pip install -r requirements-dev.txt
python -m pip check
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

For application-only use, install `requirements.txt` instead. The curated files pin direct dependencies, not all transitive dependencies. For the original Windows CUDA environment, use a separate virtual environment, install the CUDA build above first, then `python -m pip install -r requirements.snapshot.txt`. The snapshot contains platform-specific packages and is not a portable CPU lockfile.

## Models and data

Expected models: sentence-transformers/all-MiniLM-L6-v2 (semantic retrieval), d4data/biomedical-ner-all (NER), cross-encoder/nli-MiniLM2-L6-H768 (NLI), and the locally trained intent classifier under `models/intent_classifier` (based on prajjwal1/bert-tiny). Ensure the local classifier files are available. First use may require network access to Hugging Face. Model revisions are not pinned here; exact model-level reproduction is not guaranteed.

The baseline consists of 30 XML articles, four PDFs and five trial JSON records. Use only lawfully obtained data; consult DATA_LICENSES.md and source terms. Distribution clearance remains pending. Keep the processed documents, enriched chunks, embeddings and embedding metadata aligned. The expected embedding shape is (5021, 384). Do not rebuild or upload documents into the baseline merely to run tests. Use an isolated copy for upload experiments. The test suite also requires the existing saved evaluation inputs used by verification tests.

## Validation and application

```powershell
python -m pytest --collect-only -q
python -m pytest -v --tb=short
python -X utf8 -m evaluation.validate_ground_truth
Get-FileHash data/processed/embeddings.npy -Algorithm SHA256
python -m streamlit run app.py
```

Expected: 166 collected and passed; 50 evaluation questions (40 answerable, 10 unanswerable), 39 documents, 5,021 passages. Expected baseline embedding SHA-256: `864ccc5aab76371f86b816092cf769665f5aecbaa2f04147687680b90ad5c4d4`. Open http://localhost:8501. Inspect research investigation, retrieval comparison, document explorer and upload modes. Use a disposable corpus for upload testing. The application exports Markdown answers and JSON investigation results.

## Limitations

The import audit is static and may miss dynamic imports or scripts outside the scanned directories. The curated dependency split passed clean-environment regression testing on the original machine; application-only installation and all optional training and benchmark workflows have not been separately validated. Preserve the original environment snapshot. Benchmark scripts are excluded from default pytest discovery and may write reports or use the network. The historical incremental experiment requires its original experimental state. Ground truth structural validation is not independent human verification. This application is for research exploration, not clinical decision support.
