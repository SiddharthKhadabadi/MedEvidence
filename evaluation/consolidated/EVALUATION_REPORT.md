# MedEvidence — Consolidated evaluation

## Scope and methodology
This post-exam analysis reuses 50 saved questions (40 answerable, 10 future-year negative controls), saved pipeline outputs and existing AI-assisted draft ratings. Correctness and completeness use a 0–2 rubric, normalized by dividing the mean by two. Negative controls receive credit for appropriate abstention. The consolidation script checks record alignment and literal source matching and records input hashes. No new model inference or independent human verification was performed.

## Results
| Metric | Result |
|---|---:|
| Overall normalized correctness and completeness | 29% each |
| Answerable-only normalized correctness | 13.75% |
| Fully correct answerable questions | 1/40 |
| Answerability accuracy | 74% |
| Negative-control abstention | 90% |
| Literal source matches | 67/67 findings |

Category normalized correctness and completeness: exact 20%, semantic 10%, temporal 5%, relationship 20%, unanswerable 90%. The negative controls inflate the overall rubric score relative to answerable-only performance.

## Controlled verification ablation
Existing draft ratings give 25% normalized correctness and completeness without verification and 29% with verification (+4 percentage points, +16% relative). This is a descriptive comparison, not a significance test. The supplied full-configuration answers match the saved pipeline answers. The consolidation does not rerun either configuration.

## Failure analysis
Draft notes identify wrong outcomes (Q001), omitted numerical magnitudes (Q002, Q006), false abstention (Q011), incomplete cross-document comparison (Q031, Q032), clinical rather than economic evidence (Q035), and a future-year constraint failure (Q050). Prioritize question-specific evidence selection, numerical and contextual claim extraction, temporal constraint enforcement, and multi-document coverage. These are proposed engineering priorities, not experimentally isolated causal explanations.

## Limitations
Draft AI-assisted scores were aggregated, not independently rescored. Literal source matching establishes extractive traceability, not relevance, clinical truth, or semantic citation validity. The 10 negative controls test a narrow type of unanswerability. Independent reference verification remains incomplete. The evaluation set has already informed development decisions; future improvements should be tested on a separate held-out set. No claim of clinical readiness is made.

## Reproduction
From the repository root, place consolidate_evaluation.py in evaluation/ and run `python -X utf8 -m evaluation.consolidate_evaluation`. It requires pandas and matplotlib and the original four evaluation input files. Outputs are written to evaluation/consolidated/ by default. Existing exam files are not modified. See summary.json for input hashes and the CSV files for per-question and aggregate results.
