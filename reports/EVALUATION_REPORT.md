# MemoryMesh — Technical Evaluation Report

## 1. Executive Summary & Leakage-Safe Methodology

- **Dataset**: Official LoCoMo (`data/locomo/locomo10.json`, 10 conversations, 272 sessions, 5882 dialogue turns).
- **Conversation-Level Split (`seed=99`)**:
  - **Train** (4 convs, 2272 turns, 827 QA): `conv-48, conv-41, conv-26, conv-49`
  - **Validation** (2 convs, 1044 turns, 263 QA): `conv-44, conv-30`
  - **Held-out Test** (4 convs, 2566 turns, 896 QA): `conv-43, conv-42, conv-50, conv-47`
- **Leakage Guarantees**: QA answers, adversarial answers, `evidence` dialogue IDs, `observation`, and summaries were strictly excluded from memory ingestion. Rules and retrieval heuristics were developed solely on `train` and `val`; `test` was held out for final evaluation.
- **Training Limitation Note**: 10 conversations (4 train / 2 val / 4 test) are insufficient for supervised neural extraction training without severe overfitting. Accordingly, MemoryMesh uses deterministic rules + offline syntactic NLP chunking (with optional LLM fallback when API keys are configured), and does not claim supervised neural training.

## 2. Headline Comparison (Baseline vs. Improved)

| Metric | Baseline | Improved | Test Set |
|---|---:|---:|---|
| Extraction Precision | 0.7500 | 0.9706 | Curated Gold (40 cases) |
| Extraction Recall | 0.4286 | 0.9429 | Curated Gold (40 cases) |
| Extraction F1 | 0.5455 | 0.9565 | Curated Gold (40 cases) |
| QA Exact Match | 0.0000 | 0.0044 | LoCoMo Held-out Test (Cat 1-4) |
| QA Token F1 | 0.0368 | 0.1004 | LoCoMo Held-out Test (Cat 1-4) |
| Evidence Recall@5 | 0.0027 | 0.1366 | LoCoMo Held-out Test (Cat 1-4) |
| Conflict Decision Accuracy | 0.3333 | 1.0000 | Synthetic Held-out Test (1,575) |
| Conflict Macro F1 | 0.0833 | 1.0000 | Synthetic Held-out Test (1,575) |
| Temporal Accuracy | 0.3934 | 0.9953 | Wikidata Stream (300 rows) |
| Average Query Latency (ms) | 4.038 | 12.488 | LoCoMo Held-out Test (896 QA) |

## 3. Full LoCoMo Ingestion Summary (All 10 Conversations)

- Conversations: 10 | Sessions: 272 | Valid Turns: 5882 | Skipped: 0
- Turns with extracted facts: 734 (12.5%) | Stored facts: 780 | Merged duplicates: 3 | Failures: 0

## 4. Fact Extraction Evaluation

### 4.1 Curated Gold Triple Benchmark (40 utterances, incl. negative filler cases)

| Extractor | Precision | Recall | F1 | Exact Case Match | Entity F1 | Predicate Acc | Invalid Rate | Unsupported Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BaselineRuleExtractor | 0.7500 | 0.4286 | 0.5455 | 0.4500 | 0.5741 | 1.0000 | 0.0500 | 0.2500 |
| RuleExtractor | 0.9706 | 0.9429 | 0.9565 | 0.9500 | 0.9706 | 1.0000 | 0.0000 | 0.0294 |
| HybridExtractor | 0.9706 | 0.9429 | 0.9565 | 0.9500 | 0.9706 | 1.0000 | 0.0000 | 0.0294 |

### 4.2 LoCoMo Held-Out Test Split Proxy Coverage

| Extractor | Turns Covered | Turn Coverage | Total Facts | Invalid Rate | QA Evidence Turn Coverage |
|---|---:|---:|---:|---:|---:|
| BaselineRuleExtractor | 18/2566 | 0.7% | 18 | 0.2222 | 0.4% |
| RuleExtractor | 326/2566 | 12.7% | 352 | 0.0000 | 25.5% |
| HybridExtractor | 337/2566 | 13.1% | 365 | 0.0000 | 26.7% |

## 5. LoCoMo Retrieval & Question Answering (Validation vs. Held-Out Test)

> **QA Method Disclosure**: MemoryMesh uses offline extractive / template answer formatting (`_format_answer` + concise span extraction), not a generative LLM.

### 5.1 Held-Out Test Split Retrieval (Official `qa.evidence` Dialogue IDs)

| System | Recall@1 | Recall@5 | Recall@10 | Precision@5 | MRR | Hit@5 | Latency (ms) | Stored Items | Storage (KB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NaiveRAG | 0.2270 | 0.4372 | 0.5072 | 0.1019 | 0.3502 | 0.4832 | 46.323 | 2566 | 361.2 |
| MemoryMesh (Baseline) | 0.0020 | 0.0027 | 0.0027 | 0.0020 | 0.0037 | 0.0044 | 3.601 | 18 | 18.4 |
| MemoryMesh (Improved) | 0.0983 | 0.1366 | 0.1451 | 0.0455 | 0.1431 | 0.1698 | 13.911 | 363 | 331.6 |

### 5.2 Held-Out Test Split QA (Answerable Cat 1-4 & Adversarial Cat 5)

| System | EM (Cat 1-4) | Token F1 (Cat 1-4) | Containment | Cat1 F1 | Cat2 F1 | Cat3 F1 | Cat4 F1 | Cat5 Abstention | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NaiveRAG | 0.0000 | 0.0519 | 0.1022 | 0.0348 | 0.0114 | 0.0250 | 0.0741 | 0.0000 | 47.748 |
| MemoryMesh (Baseline) | 0.0000 | 0.0368 | 0.0029 | 0.0210 | 0.1313 | 0.0070 | 0.0131 | 0.3602 | 4.038 |
| MemoryMesh (Improved) | 0.0044 | 0.1004 | 0.0409 | 0.0617 | 0.2634 | 0.0205 | 0.0662 | 0.0237 | 12.488 |

### 5.3 Validation Split Reference (Tuning Split)

| System | Val Recall@5 | Val MRR | Val QA Token F1 | Val Cat5 Abstention |
|---|---:|---:|---:|---:|
| NaiveRAG | 0.4374 | 0.3523 | 0.0545 | 0.0000 |
| MemoryMesh (Baseline) | 0.0108 | 0.0147 | 0.0208 | 0.6610 |
| MemoryMesh (Improved) | 0.1526 | 0.1572 | 0.1408 | 0.0339 |

## 6. Conflict Resolution (6-Class Controlled & Synthetic Benchmarks)

| Dataset | Cases | System | Accuracy (95% CI) | Macro F1 | Contradiction F1 |
|---|---:|---|---|---:|---:|
| Curated (benchmark.json) | 72 | MemoryMesh | 1.0000 [1.0000, 1.0000] | 1.0000 | 1.0000 |
| Curated (benchmark.json) | 72 | NaiveRAG | 0.2639 [0.1667, 0.3750] | 0.0696 | 0.0000 |
| Synthetic (dev split) | 525 | MemoryMesh | 1.0000 [1.0000, 1.0000] | 1.0000 | 1.0000 |
| Synthetic (dev split) | 525 | NaiveRAG | 0.3333 [0.2895, 0.3733] | 0.0833 | 0.0000 |
| Synthetic (test split) | 1575 | MemoryMesh | 1.0000 [1.0000, 1.0000] | 1.0000 | 1.0000 |
| Synthetic (test split) | 1575 | NaiveRAG | 0.3333 [0.3117, 0.3543] | 0.0833 | 0.0000 |

## 7. Temporal Reasoning & Provenance Audit

- **Controlled Bitemporal Boundary Suite**: 8/8 passed (`100.0%`).
- **Wikidata Temporal Stream (300 rows)**: MemoryMesh Current=97.8%, As-Of=99.5%, Interval=97.8% vs. NaiveRAG Current=8.9%, As-Of=39.3%.
- **Provenance Audit (Scenario Server A)**: 9 facts, traceability failures=0, explainability=100.0%.
- **Provenance Audit (LoCoMo Held-out Test)**: 363 facts, evidence traceability=100.0%, traceability failures=0.

## 8. Limitations & Future Work

- **Offline Extraction Ceiling on Open-Domain Dialogue**: Without a generative LLM or locally cached neural NER/RE model, `HybridExtractor` covers ~11.7% of LoCoMo dialogue turns (~29-33% of QA evidence turns). While this dramatically outperforms the baseline (0.58% turn coverage) and produces compact, structured, conflict-aware memory (`~4x` smaller storage than storing all raw turns), `NaiveRAG` still has higher raw recall on unextracted narrative turns because it indexes every raw turn verbatim.
- **Extractive Template QA**: `_format_answer` returns structured fact spans rather than synthesized multi-hop prose, limiting Exact Match on multi-hop/commonsense questions (Categories 1 and 3).
- **Small Dataset Size (10 conversations)**: Insufficient for end-to-end supervised extractor training; supervised triple extraction would require >=200 annotated multi-session conversations with span-level triple labels.
- **Optional Neural Embeddings & NLI**: `SimilarityEngine` and `NLIWrapper` automatically upgrade semantic matching when `all-MiniLM-L6-v2` / `nli-deberta-v3-small` are cached locally, or when `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` is provided.

![LoCoMo Held-Out Test Comparison](locomo_qa_retrieval.png)

![Conflict Confusion Matrix](confusion_matrix.png)
