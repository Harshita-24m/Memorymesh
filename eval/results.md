# MemoryMesh Benchmark Results

Offline evaluation comparing **MemoryMesh** against **NaiveRAG** (append-only TF-IDF baseline).

## Summary Comparison Across Datasets

| Dataset | Cases | System | Decision Acc (95% CI) | Stale Rate (95% CI) | Contradiction F1 | As-Of Acc (95% CI) |
| --- | ---: | --- | --- | --- | ---: | --- |
| Curated (benchmark.json) | 72 | **MemoryMesh** | 100.0% [100.0%, 100.0%] | 0.0% [0.0%, 0.0%] | 1.000 | 100.0% [100.0%, 100.0%] |
| Curated (benchmark.json) | 72 | NaiveRAG | 26.4% [16.7%, 37.5%] | 51.4% [40.3%, 62.5%] | 0.000 | 82.9% [71.4%, 94.3%] |
| Synthetic (dev split) | 525 | **MemoryMesh** | 100.0% [100.0%, 100.0%] | 0.0% [0.0%, 0.0%] | 1.000 | 100.0% [100.0%, 100.0%] |
| Synthetic (dev split) | 525 | NaiveRAG | 33.3% [28.9%, 37.3%] | 35.8% [31.8%, 39.8%] | 0.000 | 75.2% [69.7%, 80.8%] |
| Synthetic (test split) | 1575 | **MemoryMesh** | 100.0% [100.0%, 100.0%] | 0.0% [0.0%, 0.0%] | 1.000 | 100.0% [100.0%, 100.0%] |
| Synthetic (test split) | 1575 | NaiveRAG | 33.3% [31.2%, 35.4%] | 36.3% [34.0%, 38.6%] | 0.000 | 74.9% [71.7%, 77.9%] |

## Curated Benchmark Per-Class Metrics (MemoryMesh)

| Action | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| REPLACE | 1.000 | 1.000 | 1.000 | 15 |
| MODIFY | 1.000 | 1.000 | 1.000 | 11 |
| COEXIST | 1.000 | 1.000 | 1.000 | 19 |
| REJECT | 1.000 | 1.000 | 1.000 | 9 |
| DISPUTE | 1.000 | 1.000 | 1.000 | 8 |
| MERGE | 1.000 | 1.000 | 1.000 | 10 |

## Wikidata-Style Temporal Stream (300 rows)

| System | Current-State Acc | As-Of Acc | Interval Correctness | Stale Rate |
| --- | ---: | ---: | ---: | ---: |
| **MemoryMesh** | 97.8% | 99.5% | 97.8% | 2.2% |
| NaiveRAG | 8.9% | 39.3% | N/A | 91.1% |

## Optional External Benchmarks (LongMemEval / LoCoMo)

- Status: Skipped (data/external/ not present)

![Benchmark Results](results.png)
