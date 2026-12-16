$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
function Run-Python { & python @args; if ($LASTEXITCODE -ne 0) { throw "Python command failed: $args" } }
$branch = git branch --show-current
if ($branch -ne 'development') { throw 'Switch to development before validation.' }
$expected = '864CCC5AAB76371F86B816092CF769665F5AECBAA2F04147687680B90AD5C4D4'
function Check-Embeddings { if ((Get-FileHash data/processed/embeddings.npy -Algorithm SHA256).Hash -ne $expected) { throw 'Embedding hash differs from baseline. Investigate; do not overwrite.' } }
Check-Embeddings
Run-Python -m pip check
Run-Python -X utf8 -m evaluation.validate_ground_truth
Run-Python -X utf8 -m src.ingestion.propagate_metadata
Run-Python -m pytest -q --tb=short
Check-Embeddings
Write-Host 'Inspect metadata preview above: expected zero pending updates.'
git diff -- data/processed/duplicate_report.json
 git status --short
Write-Host 'Validation commands finished. Review output before committing. No push performed.'
