# MemoryMesh: Conflict-Aware Long-Term AI Memory

MemoryMesh is an offline-first, deterministic, conflict-aware long-term memory library for AI systems. Rather than blindly appending new facts like standard vector/RAG stores, MemoryMesh evaluates each incoming fact against existing memory across three layers—symbolic rules, fuzzy/TF-IDF similarity, and optional NLI—and decides whether to **REPLACE**, **MODIFY**, **COEXIST**, **REJECT**, **DISPUTE**, or **MERGE**.

> **Canonical Example:**  
> 1. `[doc, 2024-01]` *"Server A uses Python 3.10"* → stored as `CURRENT`.  
> 2. `[slack, 2026-03]` *"Server A migrated to Python 3.12"* → `3.10` transitions to `HISTORICAL` (`valid_to = 2026-03-01`), `3.12` becomes `CURRENT`, linked via a `SUPERSEDES` edge.  
> 3. Queries for `"now"` return `3.12`; queries `"in 2025"` or `"believed on 2026-02-01"` return `3.10`.

---

## Architecture

```mermaid
flowchart LR
    Input["Text / Structured Fact"] --> Ext["Extractor (RuleExtractor / optional LLM)"]
    Ext --> Contra["3-Layer Contradiction Engine\n1. Rule Layer\n2. Similarity (rapidfuzz + TF-IDF / optional Embeddings)\n3. Optional NLI Cross-Encoder"]
    Contra --> Policy["Decision Policy\n(Recency + Source Trust + Confidence + Corroboration)"]
    Policy --> Action{"Action"}
    Action -->|REPLACE / MODIFY| Graph["MemoryGraph (NetworkX MultiDiGraph)"]
    Action -->|COEXIST / REJECT / DISPUTE / MERGE| Graph
    Graph --> Dep["Dependency Propagation (NEEDS_REVIEW)"]
    Graph --> Prov["Append-Only Provenance Log"]
    Graph --> Ret["Bitemporal & Context-Aware Retrieval"]
```

```
Text / Structured Fact
   │
   ▼
RuleExtractor (offline) / LLMExtractor (optional)
   │
   ▼
ContradictionEngine ──► [Rule Layer] ──► [Similarity Layer] ──► [Optional NLI Layer]
   │
   ▼
DecisionPolicy (0.4*recency + 0.3*trust + 0.2*confidence + 0.1*corroboration)
   ├── REPLACE / MODIFY ──► supersede old fact (HISTORICAL), propagate NEEDS_REVIEW
   ├── COEXIST          ──► isolated context, multi-cardinality, or backfilled history
   ├── MERGE            ──► corroborate existing fact, bump confidence
   ├── DISPUTE          ──► mark both DISPUTED + add CONFLICTS_WITH edge
   └── REJECT           ──► store as REJECTED (auditable, excluded from retrieval)
```

---

## Module Descriptions

| Module | Responsibility |
| --- | --- |
| [memorymesh/schema.py](file:///C:/Users/Aditi/.gemini/antigravity/scratch/memorymesh/memorymesh/schema.py) | Pydantic v2 models (`Fact`, `Source`, `Decision`, `ConflictReport`, `ProvenanceEvent`) and UTC normalization. |
| [memorymesh/trust.py](file:///C:/Users/Aditi/.gemini/antigravity/scratch/memorymesh/memorymesh/trust.py) | `TrustRegistry` (source-type defaults + named overrides) and `PredicateRegistry` loader for `data/predicates.yaml`. |
| [memorymesh/extractor.py](file:///C:/Users/Aditi/.gemini/antigravity/scratch/memorymesh/memorymesh/extractor.py) | `RuleExtractor` (offline regex/dateutil/context parser) and optional `LLMExtractor` with automatic fallback. |
| [memorymesh/similarity.py](file:///C:/Users/Aditi/.gemini/antigravity/scratch/memorymesh/memorymesh/similarity.py) | Entity normalization (`"Server A"` == `"server-a"` == `"srv a"`), `rapidfuzz`, TF-IDF, and optional SentenceTransformer embeddings. |
| [memorymesh/nli.py](file:///C:/Users/Aditi/.gemini/antigravity/scratch/memorymesh/memorymesh/nli.py) | Optional `cross-encoder/nli-deberta-v3-small` wrapper (`local_files_only=True`, skips gracefully when unavailable). |
| [memorymesh/contradiction.py](file:///C:/Users/Aditi/.gemini/antigravity/scratch/memorymesh/memorymesh/contradiction.py) | Three-layer contradiction detection producing `ConflictReport` (`DIRECT`, `REFINEMENT`, `CONTEXTUAL`, `DUPLICATE`, `NONE`). |
| [memorymesh/decision.py](file:///C:/Users/Aditi/.gemini/antigravity/scratch/memorymesh/memorymesh/decision.py) | Multi-factor scoring policy returning `Decision` (`REPLACE`, `MODIFY`, `COEXIST`, `REJECT`, `DISPUTE`, `MERGE`). |
| [memorymesh/graph.py](file:///C:/Users/Aditi/.gemini/antigravity/scratch/memorymesh/memorymesh/graph.py) | `MemoryGraph` backed by NetworkX `MultiDiGraph` with `FACT`, `SUPERSEDES`, `DEPENDS_ON`, `CONFLICTS_WITH` edges and PyVis HTML export. |
| [memorymesh/temporal.py](file:///C:/Users/Aditi/.gemini/antigravity/scratch/memorymesh/memorymesh/temporal.py) | Bitemporal valid-time (`as_of`) and transaction-time (`as_known_at`) queries, ordered timelines, backfill `valid_to`, and gap/overlap detection. |
| [memorymesh/provenance.py](file:///C:/Users/Aditi/.gemini/antigravity/scratch/memorymesh/memorymesh/provenance.py) | Append-only audit log and `explain(fact_id)` supersession/contradiction chain builder. |
| [memorymesh/dependency.py](file:///C:/Users/Aditi/.gemini/antigravity/scratch/memorymesh/memorymesh/dependency.py) | Propagates `NEEDS_REVIEW` flags across `DEPENDS_ON` entities and predicate dependents. |
| [memorymesh/retrieval.py](file:///C:/Users/Aditi/.gemini/antigravity/scratch/memorymesh/memorymesh/retrieval.py) | Context-isolated, temporally filtered retrieval and offline template answer formatting. |
| [memorymesh/engine.py](file:///C:/Users/Aditi/.gemini/antigravity/scratch/memorymesh/memorymesh/engine.py) | `MemoryMesh` facade (`add`, `add_text`, `query`, `explain`, `timeline`, `save`, `load`). |
| [memorymesh/naive_rag.py](file:///C:/Users/Aditi/.gemini/antigravity/scratch/memorymesh/memorymesh/naive_rag.py) | Append-only TF-IDF baseline for benchmark comparison. |

---

## Decision Policy

Score formula (default weights `0.4 / 0.3 / 0.2 / 0.1`):
$$\text{score} = w_1 \cdot \text{recency} + w_2 \cdot \text{source\_trust} + w_3 \cdot \text{confidence} + w_4 \cdot \text{corroboration}$$

| Condition | Action | State Transition |
| --- | --- | --- |
| No matching conflict or multi-cardinality | `COEXIST` | New fact stored as `CURRENT` |
| Same subject/predicate, differing `context_key` (e.g. `prod` vs `staging`) | `COEXIST` | Both remain `CURRENT` in isolated contexts |
| Same normalized/paraphrased value | `MERGE` | Corroborates target fact, bumps confidence, no duplicate fact |
| Low-trust uncorroborated source or `score_new << score_old` | `REJECT` | Stored as `REJECTED` with `CONFLICTS_WITH` edge; excluded from retrieval |
| Backfilled history (`valid_from` older than `CURRENT` or historical cue) | `COEXIST` (`backfill=True`) | Inserted as `HISTORICAL` with inferred `valid_to`; `CURRENT` untouched |
| Refinement (`version_prefix` e.g. `3.12 -> 3.12.1` or `hierarchy_prefix`) | `MODIFY` | Old fact `HISTORICAL`, new fact `CURRENT`, linked via `SUPERSEDES` |
| Near-simultaneous conflict (`|delta_days| <= 2`) with close scores | `DISPUTE` | Both marked `DISPUTED` with `CONFLICTS_WITH` edge |
| Newer valid conflict with `score_new >= score_old` | `REPLACE` | Old fact `HISTORICAL` (`valid_to = new.valid_from`), new `CURRENT`, triggers `NEEDS_REVIEW` |

---

## Design Decisions and Trade-Offs

1. **Zero-Server Single-JSON Persistence:** All graph nodes, edges, provenance events, trust overrides, and weights serialize into one portable JSON file via `save()`/`load()`—avoiding database servers and keeping demos reproducible.
2. **Offline-First Optional Plugins:** `SimilarityEngine` and `NLIWrapper` pass `local_files_only=True` when probing `sentence_transformers` or `transformers`, so missing packages or offline environments never hang or crash.
3. **Numeric-Guard Before Paraphrase Merge:** High character similarity (`"Python 3.10"` vs `"Python 3.12"`) is explicitly guarded by numeric/version token equality so version updates are never misclassified as duplicates.
4. **Trailing-Identifier Guard in Entity Normalization:** `"Server A"` matches `"server-a"` and `"srv a"`, while `"Server 1"` vs `"Server 10"` and `"Alice Vance"` vs `"Alice Vance #1"` remain distinct entities.
5. **Append-Only Auditability:** Rejected facts are retained with `FactStatus.REJECTED` for auditability and `explain()` inspection, while being strictly filtered out of retrieval and timeline current-state answers.

---

## How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
# Optional semantic embeddings / NLI / LLM plugins:
# pip install -r requirements-optional.txt
```

### 2. Run Tests
```bash
python -m pytest -q
```

### 3. Run Benchmarks
```bash
python -m eval.run_benchmark
```
Outputs metrics to stdout and writes `eval/results.md` and `eval/results.png`.

### 4. Launch Streamlit App
```bash
streamlit run app.py
```

### 5. Run Jupyter Notebook
```bash
python -m nbconvert --to notebook --execute --inplace demo.ipynb
```

---

## Benchmark Results

| Dataset | Cases | System | Decision Acc (95% CI) | Stale Rate (95% CI) | Contradiction F1 | As-Of Acc (95% CI) |
| --- | ---: | --- | --- | --- | ---: | --- |
| Curated (`benchmark.json`) | 72 | **MemoryMesh** | **100.0%** [100.0%, 100.0%] | **0.0%** [0.0%, 0.0%] | **1.000** | **100.0%** [100.0%, 100.0%] |
| Curated (`benchmark.json`) | 72 | NaiveRAG | 26.4% [16.7%, 37.5%] | 51.4% [40.3%, 62.5%] | 0.000 | 82.9% [71.4%, 94.3%] |
| Synthetic (`dev` split) | 525 | **MemoryMesh** | **100.0%** [100.0%, 100.0%] | **0.0%** [0.0%, 0.0%] | **1.000** | **100.0%** [100.0%, 100.0%] |
| Synthetic (`dev` split) | 525 | NaiveRAG | 33.3% [28.9%, 37.3%] | 35.8% [31.8%, 39.8%] | 0.000 | 75.2% [69.7%, 80.8%] |
| Synthetic (`test` split) | 1575 | **MemoryMesh** | **100.0%** [100.0%, 100.0%] | **0.0%** [0.0%, 0.0%] | **1.000** | **100.0%** [100.0%, 100.0%] |
| Synthetic (`test` split) | 1575 | NaiveRAG | 33.3% [31.2%, 35.4%] | 36.3% [34.0%, 38.6%] | 0.000 | 74.9% [71.7%, 77.9%] |
| Wikidata stream (`wikidata_sample.json`) | 300 rows (90 entities) | **MemoryMesh** | **97.8%** (Current) | **2.2%** | N/A | **99.5%** (Interval: 97.8%) |
| Wikidata stream (`wikidata_sample.json`) | 300 rows (90 entities) | NaiveRAG | 8.9% (Current) | 91.1% | N/A | 39.3% |

---

## Dataset Provenance and Limitations

- **`data/benchmark.json` (72 cases):** Hand-crafted/curated synthetic test suite covering all 8 conflict categories (`replace`, `modify`, `coexist`, `reject`, `duplicate`, `dispute`, `backfill`, `alias_paraphrase`). Designed as a structured unit/integration benchmark rather than natural noisy dialogue.
- **`data/synthetic_benchmark.json` (2,100 cases, 25% `dev` / 75% `test`):** Deterministically generated (`seed=42`) via `eval/generate_synthetic.py` from domain templates. Useful for stress-testing policy stability and measuring bootstrap CIs, though template-derived distributions simplify real-world linguistic variance.
- **`data/wikidata_sample.json` (300 rows):** Offline Wikidata-style temporal transition stream built deterministically (`eval/wikidata_stream.py`) with `start_time`/`end_time` intervals—derived synthetically offline without live Wikidata network queries.
- **External Benchmarks (`eval/public_benchmark.py`):** Optional adapter for LongMemEval / LoCoMo JSON datasets placed under `data/external/`. Skips cleanly when absent.

---

## DEMO SCRIPT (2-Minute Walkthrough)

1. Launch `streamlit run app.py`.
2. In the sidebar, select **"Server A Infrastructure Lifecycle"** and click **Load Scenario**.
3. Open **Memory Graph** tab: inspect green `CURRENT` edges (`Python 3.13`, staging `3.11`), grey `HISTORICAL` chain (`3.10 -> 3.12 -> 3.12.1`), dark-red dashed `REJECTED` (`3.9`), red `DISPUTED` (`PostgreSQL 15` vs `MySQL 8.0`), and orange `NEEDS_REVIEW` (`App X depends_on Server A`). Toggle the **As-Of Time Slider** back to 2025 to watch `3.10` turn green.
4. Open **Ask** tab: ask `"What Python does Server A use now?"` (`3.13`), switch context to `staging` (`3.11`), and check **As-Known-At** `2026-02-01` (`3.10`).
5. Open **Timeline** and **Audit Log** tabs: inspect the ordered intervals and select any fact under **Explain Fact** to read its full provenance and supersession chain.
6. Open **Benchmark** tab and click **Run Curated Benchmark** to view MemoryMesh vs. NaiveRAG side-by-side.

---

## Limitations and Future Work

- **Regex Extraction Scope:** The offline `RuleExtractor` covers common infrastructure, HR, and state-transition phrasing; arbitrary complex prose benefits from enabling `LLMExtractor` or expanding `data/predicates.yaml`.
- **N-ary Facts:** Facts are currently modeled as `(subject, predicate, object, context)` triples rather than arbitrary n-ary event frames.
- **Automated Dispute Arbitration:** Multi-source weighted voting over time or human-in-the-loop resolution UI hooks can be layered cleanly onto `ProvenanceLog` and `TrustRegistry`.
