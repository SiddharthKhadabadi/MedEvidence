# MedEvidence — Technical report

**Siddharth Khadabadi | MSc Applied Data Science and Analytics | December 2026**

Post-examination documentation of the existing research prototype. Results below describe the recorded baseline, not a newly improved system.

## Abstract
MedEvidence investigates biomedical research questions across a curated corpus of 39 documents and 5,021 passages concerning metformin, semaglutide and empagliflozin. It combines lexical and dense retrieval, a fine-tuned intent classifier, query decomposition, biomedical information extraction, contextual contradiction analysis and a separate evidence verification stage. Answers are extractive and source-linked. Adaptive retrieval achieved 96.25% reference-document recall at depth five, but end-to-end answerability accuracy was 74% and preliminary AI-assisted correctness/completeness was only 29%. These results identify claim extraction and evidence synthesis as the main improvement opportunities. The application is a research prototype, not a clinical decision system.

## 1. Objectives and architecture
The objectives are to ingest heterogeneous research sources, select retrieval methods according to question intent, aggregate evidence across documents, distinguish contextual differences from potential contradictions, and provide traceable findings with explicit missing evidence. The system uses custom Python orchestration, not a generative language model or autonomous agent.

```mermaid
flowchart TD
 A[XML PDF JSON] --> B[Ingestion and classification]
 B --> C[Cleaning and chunking]
 C --> D[Entity and relationship extraction]
 D --> E[Corpus and embeddings]
 Q[Research question] --> F[Decomposition and intent classification]
 E --> G[Lexical and semantic retrieval]
 F --> G
 G --> H[Rank fusion and evidence selection]
 H --> I[Claims and contradiction analysis]
 I --> J[Quality filtering]
 J --> K[Verification and additional retrieval]
 K --> L[Extractive answer and citations]
```

## 2. Dataset and preprocessing
The corpus contains 30 Europe PMC JATS XML articles, four PDF publications and five ClinicalTrials.gov JSON records. Acquisition uses drug-specific search criteria, full-text availability and article eligibility; registry records are completed interventional studies with posted results. This is a selective corpus, not a systematic literature review. A unified document schema preserves source identifiers, sections, dates, URLs, licensing metadata and SHA-256 fingerprints. Exact duplicate checks use hashes, identifiers and normalized DOIs; near duplicates use unigram/bigram TF-IDF cosine similarity at threshold 0.85. Among 741 document pairs no near duplicates were detected. Classification is hierarchical and rule-based: 18 clinical, eight review, five registry, three preclinical, three other and two economics documents. These counts do not measure classification accuracy.

Unicode NFC normalization and whitespace cleanup preserve medical terms, numerical values, negation and percentages. Lexical tokenization lowercases text; stemming is optional and disabled by default. Section-local windows use 220 tokens with overlap 40 and stride 180, based on the all-MiniLM-L6-v2 tokenizer. The maximum permitted chunk length is 254 tokens, allowing special tokens within the model limit. The resulting 5,021 passages have 384-dimensional embeddings.

## 3. Biomedical NLP
Dictionary and regular-expression extraction recognizes drugs, diseases, outcomes, populations, dosage and duration. The pretrained `d4data/biomedical-ner-all` model extends coverage. Hybrid extraction prioritizes rule spans, excludes overlapping transformer spans and uses a 0.55 transformer confidence threshold. Batch size is eight. Recorded corpus extraction produced 37,065 mentions (15,854 rule and 21,211 transformer) and 968 candidate relationships. Relationship patterns identify directional associations and suppress selected negated or uncertain patterns. Candidate relationships are not established clinical facts. No independently annotated NER or relationship accuracy benchmark exists; observed false positives include ordinary words labelled as symptoms.

## 4. Retrieval mathematics
Each passage is an indexed retrieval unit. TF-IDF uses unigram/bigram features, sublinear term frequency `1 + ln(f)` for positive counts, smoothed IDF `ln((1+N)/(1+df))+1` and L2 normalization. Cosine similarity ranks vectors by their dot product divided by their norms.

Custom BM25 uses unique query terms, an inverted index, k1=1.5 and b=0.75. Its score sums `IDF(t) * f*(k1+1)/(f+k1*(1-b+b*dl/avgdl))`, with default positive IDF `ln(1+(N-df+0.5)/(df+0.5))`. Term saturation and passage length normalization distinguish it from TF-IDF.

Semantic retrieval uses normalized all-MiniLM-L6-v2 embeddings and exact cosine search. The stored corpus fingerprint, ordered chunk identifiers and dimensions are checked before use. No minimum semantic relevance threshold is imposed.

Hybrid retrieval combines ranks using weighted reciprocal rank fusion, `sum(w_m/(60+rank_m))`. Adaptive weights (TF-IDF, BM25, semantic) are exact (1.5,2,0.5), semantic/relationship (0.5,1,2), temporal/general (1,1,1). The ordinary candidate depth is max(30,3K); temporal filtering expands the requested pool, subject to document caps. Reranking multiplies the fusion score by `(1+0.30*entity_coverage)*section_weight`; results/conclusions receive 1.15, discussion 1.10, references and similar sections 0.30, others 1.0. Default final cap is two passages per source document. These heuristics trade passage precision for document diversity.

## 5. Query understanding
The intent dataset contains 600 synthetic queries, split into 400 training, 100 validation and 100 test examples across five labels. BERT-tiny (`prajjwal1/bert-tiny`) was fine-tuned with seed 42, max length 128, batch size 16, ten epochs, AdamW, learning rate 5e-5, weight decay 0.01, warmup ratio 0.10 and dynamic padding. FP16 was enabled on CUDA; validation macro F1 selected the checkpoint. The hybrid classifier prioritizes explicit exact, temporal and relationship rules, delegating remaining nonempty queries to the transformer. No confidence fallback is implemented. Hybrid adjustments informed by observed test errors mean the final test comparison is not an untouched independent estimate.

## 6. Reasoning, contradiction and verification
The decomposer forms focused drug/topic combinations while retaining recognized population and date constraints. A two-drug, two-outcome comparison yields four steps. Each step requests up to 20 candidates and selects up to three passages; a shared evidence registry deduplicates passages and tracks supporting steps. Coverage is the fraction of steps with selected evidence. Multi-document dependency uses the absence of a common selected document across covered steps, not proof of logical necessity. This is parallel evidence decomposition rather than sequential multi-hop inference.

Claim extraction identifies drug, outcome, direction and contextual attributes. Contradiction analysis checks explicit differences in drug, outcome, species, population, treatment and duration before using bidirectional NLI (`cross-encoder/nli-MiniLM2-L6-H768`). The minimum directional contradiction or entailment probability must reach 0.70 for potential contradiction or consistency respectively; uncertainty and context differences take precedence. Raw NLI achieved 8/12 on a small synthetic test; the context-aware detector passed 13 development examples. These are not clinical validation results.

Quality filtering removes irrelevant or incomplete claims and records warnings. The verifier performs additional BM25 retrieval (depth 15, cap three per document), source identity and normalized literal substring validation, and attempts recovery of uncovered steps. Additional retrieval is disabled for temporal queries. Findings may be unsupported, source-supported only, additionally supported or potentially conflicting. The answer generator excludes invalid sources and reports citations, missing steps and uncertainty. Literal source matching is not proof of truth, relevance or independent corroboration. All stages operate on the same corpus.

## 7. Application and incremental ingestion
Streamlit exposes research investigation, retrieval comparison, document exploration and upload. PDF, JATS XML and registry JSON uploads are validated (25 MiB limit), checked for duplicates, classified, chunked and enriched. Only new passages are embedded (batch size 32), then appended to the existing matrix. Unique IDs, finite vectors, counts and corpus fingerprints are checked. Temporary files and exception rollback protect against selected failures, but there is no concurrent-write lock or crash-atomic multi-file transaction. Combined files are rewritten and indexes reloaded. A synthetic PDF experiment added one passage while preserving the original 5,021 vectors; this is not comprehensive upload-format validation.

## 8. Evaluation methodology and results
The reference set comprises 50 questions: ten each exact, semantic, temporal, relationship and unanswerable controls. Forty are answerable within the annotated corpus; ten require multi-document evidence. Structural validation checks identifiers and literal evidence. Independent human verification remains outstanding. Reference annotations are not exhaustive. Retrieval recall measures annotated passages/documents recovered divided by annotated targets; hit rate measures at least one match; MRR measures reciprocal rank of the first match. Answerability measures response versus abstention, not factual accuracy. Latencies exclude startup and UI unless explicitly stated.

### Intent classification
| Model | Accuracy | Macro F1 | Mean ms |
|---|---:|---:|---:|
| Rules | 71% | 64.27% | 0.015 |
| BERT-tiny | 75% | 72.28% | 3.256 |
| Hybrid | 88% | 86.81% | 1.413 |

### Retrieval (K=5)
| Method | Passage recall | Document recall | Complete multi-doc coverage | Mean ms |
|---|---:|---:|---:|---:|
| TF-IDF | 37.5% | 82.5% | 40% | 12.69 |
| BM25 | 40% | 91.25% | 50% | 4.59 |
| Semantic | 23.75% | 87.5% | 40% | 17.05 |
| Hybrid | 27.5% | 96.25% | 70% | 34.35 |
| Adaptive | 17.5% | 96.25% | 90% | 38.15 |

The 750 retrieval runs span five methods, 50 queries and three depths (3,5,10). At K=10 BM25 passage recall reaches 63.75%; adaptive document recall reaches 98.75%. Adaptive retrieval is useful for breadth, but BM25 is stronger on annotated passage recall.

### End-to-end answers
28/40 answerable queries received findings; 9/10 negative controls correctly abstained. Overall answerability accuracy is 74%. Document recall is 33.75%, passage recall 6.25%, complete multi-document coverage 10%. Mean investigation latency is 67.72 ms, median 53.41 ms, p95 154.81 ms. All 67 findings passed literal source matching. Preliminary AI-assisted normalized correctness/completeness is 29% overall and 13.75% on answerable questions; only one answerable question received full credit. These are draft scores, not independent human assessments.

### Bottleneck and ablation
Reference-document recall falls from 80% in selected evidence to 18.75% in extracted claims and remains there after quality filtering. Additional evidence reaches 70%, but verified findings and final answers reach only 33.75%. The largest observed loss is claim extraction (61.25 percentage points).

| Metric | Without verification | With verification |
|---|---:|---:|
| Findings | 48 | 67 |
| Answerability | 58% | 74% |
| Answerable response rate | 50% | 70% |
| Negative abstention | 90% | 90% |
| Document recall | 18.75% | 33.75% |
| Draft correctness | 25% | 29% |
| Estimated pipeline ms | 62.95 | 74.77 |

The controlled answer ablation replays saved upstream outputs and compares bypass generation against stored verified outputs. A separate repeated latency experiment executes verification versus bypass with shared upstream work. The estimated mean overhead is 11.82 ms. Neither establishes independent factual validity.

### Vector search experiment
Normalized vectors were compared using exact sklearn cosine, NumPy dot product, FAISS FlatIP and approximate HNSW, with precomputed query embeddings, single-thread CPU search and repeated timings. At K=5 mean search times were 7.222, 0.430, 0.331 and 0.047 ms respectively. HNSW achieved 99.6% agreement with exact search and approximately 154x search-only speedup; storage increased from 7.712 MB to 9.075 MB and index construction took 576 ms. Aggregate annotated retrieval metrics matched at tested depths. Production remains exact sklearn search; the speedup is not an application-wide measurement.

## 9. Failure analysis and limitations
Q001 returned an incorrect outcome; Q002 and Q006 omitted numerical evidence; Q011 falsely abstained; Q031 and Q032 lacked complete comparative evidence; Q035 selected clinical rather than economic evidence. Q050 exposed a future-year parsing limitation around 2100. Combination-treatment findings must not be interpreted as monotherapy effects. Observational associations must not be treated as causal effects. NLI can confuse contextual differences with contradiction. The small selective corpus, synthetic intent dataset, incomplete annotations and AI-assisted scoring limit generalization. Source licences and redistribution rights require final review. The system is not suitable for diagnosis, prescribing or patient-specific decisions.

## 10. Software testing and reproducibility
The full CUDA environment passed 166 tests in 62.63 seconds; the curated CPU environment passed 166 in 75.40 seconds. Both were tested on the same Windows machine with Python 3.12.10; application operation was manually confirmed by the author. This is not a controlled hardware benchmark or independent-machine reproduction. Regression tests establish tested software behavior, not medical correctness. See `REPRODUCIBILITY.md` for setup. Final corpus integrity checks must be run before declaring the working tree validated.

## 11. Conclusion and future work
MedEvidence demonstrates a functioning heterogeneous biomedical retrieval and extractive investigation pipeline. Broad document retrieval and traceable evidence are strengths; claim completeness and correctness remain substantial weaknesses. Future work should prioritize temporal parsing, numerical and contextual claim extraction, independent annotation, calibrated relevance thresholds and multi-document synthesis before deployment or optimization. FAISS integration, biomedical embeddings, CI and containerization are optional extensions, not completed features.

## References and evidence trail
- Robertson and Zaragoza (2009), *The Probabilistic Relevance Framework: BM25 and Beyond*.
- Cormack, Clarke and Büttcher (2009), *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods*.
- Reimers and Gurevych (2019), *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*.
- Devlin et al. (2019), *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*.
- Johnson, Douze and Jégou (2019), *Billion-scale similarity search with GPUs*.
- Model documentation: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 ; https://huggingface.co/prajjwal1/bert-tiny ; https://huggingface.co/d4data/biomedical-ner-all ; https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768
- Data provenance: `data/article_manifest.csv`, `data/pdf_manifest.csv`, `DATA_LICENSES.md`, registry manifest under `data/`.
- Recorded experiments: `evaluation/intent_final_comparison.csv`, `retrieval_summary.csv`, `multi_document_retrieval.csv`, `answer_summary.json`, `pipeline_stage_summary.csv`, `controlled_ablation_summary.csv`, `vector_search_summary.csv`, `vector_index_statistics.csv`, `verification_latency_summary.csv`, and `evaluation/consolidated/EVALUATION_REPORT.md` (all evaluation paths relative to `evaluation/` unless already prefixed).
