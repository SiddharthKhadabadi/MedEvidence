from pathlib import Path
import pymupdf

output = Path("tests/fixtures")
output.mkdir(parents=True, exist_ok=True)

path = output / "incremental_test.pdf"

document = pymupdf.open()
page = document.new_page()

text = """
Synthetic MedEvidence Integration Test

This document is an artificial software testing fixture.
It is not a clinical research publication and contains
no actual patient data or clinical findings.

The unique retrieval identifier is MEDTEST2026ALPHA.

This fixture mentions metformin, semaglutide,
empagliflozin, HbA1c and kidney function exclusively
to test medical entity extraction and document indexing.

No conclusions about treatment effectiveness or
medical safety can be drawn from this document.
"""

page.insert_textbox(
    pymupdf.Rect(50, 50, 550, 750),
    text,
    fontsize=11
)

document.set_metadata({
    "title": "Synthetic MedEvidence Integration Test"
})

document.save(path)
document.close()

print("Test document created:", path)