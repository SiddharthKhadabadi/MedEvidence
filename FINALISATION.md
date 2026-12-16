# Finalisation checklist

Extract this package into the repository root on `development`. Existing README, requirements, data and application code are intentionally unchanged.

1. Review TECHNICAL_REPORT.md and AI_USAGE.md, especially the declaration of AI assistance. Keep the report as Markdown.
2. In the existing `.venv-curated` environment, run `python -m pip freeze | Set-Content -Encoding utf8 requirements.curated.snapshot.txt`.
3. Run `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/final_validate.ps1`. This invokes the existing metadata preview, reference validator and regression suite; it does not apply metadata changes. Tests are existing project code and their side effects must be checked. The script checks the embedding hash before and after tests. Inspect the preview for zero pending updates and the duplicate-report diff for unintended writes. Stop if anything fails; do not regenerate the corpus merely to make checks pass.
4. Review `git status --short`. Move temporary exports and downloaded ZIPs outside the repository if no longer needed. Do not delete evaluation evidence, raw sources, models or processed corpus blindly. Do not stage credentials, virtual environments, caches or backups. Review data rights before future distribution.
5. Optionally commit just these new documentation files and validation script locally: `git add TECHNICAL_REPORT.md AI_USAGE.md FINALISATION.md scripts/final_validate.ps1 requirements.curated.snapshot.txt` then `git commit -m "Document research prototype and final validation"`. Other development changes require separate review. Do not push or change main or v1.0-exam until university evaluation is complete.

## Deferred work
The 2100 temporal bug, claim extraction improvements, FAISS integration, deployment, independent human evaluation and licensing clearance are not completed by this package. The recommended stopping point is the documented existing prototype. No new experiments or untested code changes are required to reach that stopping point. This does not constitute a clinical or public-distribution release approval.
