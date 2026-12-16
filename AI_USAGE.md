# AI usage declaration — author review required

MedEvidence was developed with assistance from ChatGPT during implementation, debugging, evaluation and documentation. This declaration is a retrospective summary, not a complete verbatim prompt log or a claim that all generated code was independently reviewed.

| Area | Assistance | Verification / limitation |
|---|---|---|
| Architecture and NLP | Design suggestions, code drafts, explanations of retrieval, extraction, reasoning and verification | Author ran the application and experiments locally |
| Debugging | Python environment, dependency and runtime troubleshooting | Local installation and execution logs |
| Testing | Conversion of exploratory scripts into pytest tests, fixture and assertion suggestions | 166 tests passed in both curated CPU and full CUDA environments |
| Evaluation | Metric scripts, draft reference assessment, answer scoring and error analysis | Structural and literal checks performed; independent human factual review outstanding |
| Documentation | README, reproducibility instructions, technical report and this declaration | Author must review before publication |

Representative prompt topics included implementing BM25, comparing retrieval methods, training intent classification, preserving corpus embeddings during uploads, testing reproducibility and summarizing evaluation results. These are paraphrased topics, not invented verbatim prompts. Retain the original conversation records for any required exact prompt appendix.

AI-assisted scores are explicitly preliminary. No fabricated human-review results are represented as completed. Software tests do not establish clinical validity. Known errors and limitations are retained in the report. The author is responsible for reviewing generated code, citations, attribution, dataset permissions and the accuracy of this declaration. The post-examination documentation does not modify the submitted examination baseline.
