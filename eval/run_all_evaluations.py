"""Master reproducible evaluation runner for MemoryMesh."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eval.evaluate_conflicts import run_conflict_evaluation
from eval.evaluate_extraction import run_extraction_evaluation
from eval.evaluate_provenance import run_provenance_evaluation
from eval.evaluate_qa import run_qa_evaluation
from eval.evaluate_retrieval import run_retrieval_evaluation
from eval.evaluate_temporal import run_temporal_evaluation
from eval.splits import summarize_splits
from locomo_loader import format_ingestion_report, load_locomo
from memorymesh import MemoryMesh

ROOT_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT_DIR / "reports"



def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return

    path.parent.mkdir(parents=True, exist_ok=True)

    # Collect all columns from every row, preserving their order.
    fieldnames = list(dict.fromkeys(
        key for row in rows for key in row.keys()
    ))

    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)



def _plot_confusion_matrix(
    cm: list[list[int]], labels: list[str], title: str, out_path: Path
) -> None:
    arr = np.array(cm)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    im = ax.imshow(arr, cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Predicted Action")
    ax.set_ylabel("True Action")
    ax.set_title(title)

    thresh = arr.max() / 2.0 if arr.size else 0.5
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(
                j, i, str(arr[i, j]),
                ha="center", va="center",
                color="white" if arr[i, j] > thresh else "black",
                fontsize=9,
            )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_locomo_comparison(
    ret_test: list[dict[str, Any]],
    qa_test: list[dict[str, Any]],
    out_path: Path,
) -> None:
    systems = [r["system"] for r in ret_test]
    r5 = [r["recall_at_5"] * 100 for r in ret_test]
    mrr = [r["mrr"] * 100 for r in ret_test]
    qa_f1 = [q["token_f1"] * 100 for q in qa_test]
    adv_abst = [q["no_answer_abstention_rate"] * 100 for q in qa_test]

    x = np.arange(len(systems))
    w = 0.19
    fig, ax = plt.subplots(figsize=(10, 5))
    b1 = ax.bar(x - 1.5 * w, r5, w, label="Evidence Recall@5 (%)", color="#3b82f6")
    b2 = ax.bar(x - 0.5 * w, mrr, w, label="MRR (%)", color="#06b6d4")
    b3 = ax.bar(x + 0.5 * w, qa_f1, w, label="QA Token F1 (%)", color="#22c55e")
    b4 = ax.bar(x + 1.5 * w, adv_abst, w, label="Cat-5 Abstention (%)", color="#a855f7")

    ax.set_ylabel("Score (%)")
    ax.set_title("Held-Out LoCoMo Test Split: NaiveRAG vs. Baseline vs. Improved MemoryMesh")
    ax.set_xticks(x)
    ax.set_xticklabels(systems, fontsize=10)
    ax.set_ylim(0, 112)
    ax.legend(loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    for bar_group in (b1, b2, b3, b4):
        for b in bar_group:
            h = b.get_height()
            ax.annotate(
                f"{h:.1f}",
                xy=(b.get_x() + b.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def run_all_evaluations(reports_dir: Path = REPORTS_DIR) -> dict[str, Any]:
    """Execute the full evaluation suite and save JSON, CSV, and PNG outputs."""
    reports_dir.mkdir(parents=True, exist_ok=True)

    splits_summary = summarize_splits()

    # Full LoCoMo ingestion report (all 10 conversations)
    mesh_all = MemoryMesh(use_embeddings=False, use_nli=False, use_llm=False)
    ingestion_stats = load_locomo(mesh_all)
    (reports_dir / "locomo_ingestion_report.md").write_text(
        format_ingestion_report(ingestion_stats), encoding="utf-8"
    )

    # 1. Extraction
    ext_val = run_extraction_evaluation("val")
    ext_test = run_extraction_evaluation("test")

    # 2. Retrieval
    ret_val = run_retrieval_evaluation("val")
    ret_test = run_retrieval_evaluation("test")

    # 3. QA
    qa_val = run_qa_evaluation("val")
    qa_test = run_qa_evaluation("test")

    # 4. Conflicts
    conflicts = run_conflict_evaluation()

    # 5. Temporal
    temporal = run_temporal_evaluation()

    # 6. Provenance
    provenance = run_provenance_evaluation("test")

    results: dict[str, Any] = {
        "splits": splits_summary,
        "ingestion": ingestion_stats,
        "extraction": {"val": ext_val, "test": ext_test},
        "retrieval": {"val": ret_val, "test": ret_test},
        "qa": {"val": qa_val, "test": qa_test},
        "conflicts": conflicts,
        "temporal": temporal,
        "provenance": provenance,
    }

    # Save JSON
    with (reports_dir / "all_evaluations.json").open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    # Save CSVs
    _write_csv(reports_dir / "extraction_gold.csv", ext_test["gold_benchmark"])
    _write_csv(
        reports_dir / "extraction_locomo_splits.csv",
        ext_val["locomo_proxy"] + ext_test["locomo_proxy"],
    )
    _write_csv(reports_dir / "retrieval_comparison.csv", ret_val + ret_test)
    _write_csv(reports_dir / "qa_comparison.csv", qa_val + qa_test)

    conflict_rows: list[dict[str, Any]] = []
    for ds_key, ds_res in conflicts.items():
        mm = ds_res["memorymesh"]
        nv = ds_res["naive_rag"]
        conflict_rows.append({
            "dataset": ds_res["dataset"],
            "system": "MemoryMesh",
            "num_cases": ds_res["num_cases"],
            "decision_accuracy": mm["decision_accuracy"],
            "ci95_low": mm["decision_accuracy_ci95"][0],
            "ci95_high": mm["decision_accuracy_ci95"][1],
            "macro_f1": mm["macro_f1"],
            "contradiction_f1": mm["contradiction_f1"],
        })
        conflict_rows.append({
            "dataset": ds_res["dataset"],
            "system": "NaiveRAG",
            "num_cases": ds_res["num_cases"],
            "decision_accuracy": nv["decision_accuracy"],
            "ci95_low": nv["decision_accuracy_ci95"][0],
            "ci95_high": nv["decision_accuracy_ci95"][1],
            "macro_f1": nv["macro_f1"],
            "contradiction_f1": nv["contradiction_f1"],
        })
    _write_csv(reports_dir / "conflict_metrics.csv", conflict_rows)

    syn_test_cm = conflicts["synthetic_test"]
    cm_rows = []
    for i, true_lbl in enumerate(syn_test_cm["labels"]):
        row: dict[str, Any] = {"true_action": true_lbl}
        for j, pred_lbl in enumerate(syn_test_cm["labels"]):
            row[pred_lbl] = syn_test_cm["confusion_matrix"][i][j]
        cm_rows.append(row)
    _write_csv(reports_dir / "conflict_confusion_matrix.csv", cm_rows)

    _write_csv(
        reports_dir / "temporal_metrics.csv",
        [
            {
                "suite": "Controlled Bitemporal Boundaries",
                "cases": temporal["controlled_bitemporal"]["total_checks"],
                "accuracy": temporal["controlled_bitemporal"]["temporal_accuracy"],
                "details": f"{temporal['controlled_bitemporal']['passed_checks']}/{temporal['controlled_bitemporal']['total_checks']} checks",
            },
            {
                "suite": "Wikidata Stream (Current)",
                "cases": temporal["wikidata_stream"]["entities_evaluated"],
                "accuracy": temporal["wikidata_stream"]["memorymesh_current_accuracy"],
                "details": f"NaiveRAG={temporal['wikidata_stream']['naive_rag_current_accuracy']}",
            },
            {
                "suite": "Wikidata Stream (As-Of)",
                "cases": temporal["wikidata_stream"]["rows_streamed"],
                "accuracy": temporal["wikidata_stream"]["memorymesh_as_of_accuracy"],
                "details": f"NaiveRAG={temporal['wikidata_stream']['naive_rag_as_of_accuracy']}",
            },
        ],
    )

    _write_csv(
        reports_dir / "provenance_audit.csv",
        [
            {"suite": "Scenario (Server A)", **{k: v for k, v in provenance["scenario_server_a"].items() if k != "traceability_failures"}},
            {"suite": f"LoCoMo ({provenance['locomo_split']['split']})", **{k: v for k, v in provenance["locomo_split"].items() if k != "traceability_failures"}},
        ],
    )

    # Summary comparison table CSV (Section 14)
    gold_base = next(x for x in ext_test["gold_benchmark"] if x["extractor"] == "BaselineRuleExtractor")
    gold_imp = next(x for x in ext_test["gold_benchmark"] if x["extractor"] == "HybridExtractor")
    qa_base = next(x for x in qa_test if x["system"] == "MemoryMesh (Baseline)")
    qa_imp = next(x for x in qa_test if x["system"] == "MemoryMesh (Improved)")
    ret_base = next(x for x in ret_test if x["system"] == "MemoryMesh (Baseline)")
    ret_imp = next(x for x in ret_test if x["system"] == "MemoryMesh (Improved)")

    summary_rows = [
        {"Metric": "Extraction Precision", "Baseline": gold_base["precision"], "Improved": gold_imp["precision"], "Test Set": "Curated Gold (40 cases)"},
        {"Metric": "Extraction Recall", "Baseline": gold_base["recall"], "Improved": gold_imp["recall"], "Test Set": "Curated Gold (40 cases)"},
        {"Metric": "Extraction F1", "Baseline": gold_base["f1"], "Improved": gold_imp["f1"], "Test Set": "Curated Gold (40 cases)"},
        {"Metric": "QA Exact Match", "Baseline": qa_base["exact_match"], "Improved": qa_imp["exact_match"], "Test Set": "LoCoMo Held-out Test (Cat 1-4)"},
        {"Metric": "QA Token F1", "Baseline": qa_base["token_f1"], "Improved": qa_imp["token_f1"], "Test Set": "LoCoMo Held-out Test (Cat 1-4)"},
        {"Metric": "Evidence Recall@5", "Baseline": ret_base["recall_at_5"], "Improved": ret_imp["recall_at_5"], "Test Set": "LoCoMo Held-out Test (Cat 1-4)"},
        {"Metric": "Conflict Decision Accuracy", "Baseline": conflicts["synthetic_test"]["naive_rag"]["decision_accuracy"], "Improved": conflicts["synthetic_test"]["memorymesh"]["decision_accuracy"], "Test Set": "Synthetic Held-out Test (1,575)"},
        {"Metric": "Conflict Macro F1", "Baseline": conflicts["synthetic_test"]["naive_rag"]["macro_f1"], "Improved": conflicts["synthetic_test"]["memorymesh"]["macro_f1"], "Test Set": "Synthetic Held-out Test (1,575)"},
        {"Metric": "Temporal Accuracy", "Baseline": temporal["wikidata_stream"]["naive_rag_as_of_accuracy"], "Improved": temporal["wikidata_stream"]["memorymesh_as_of_accuracy"], "Test Set": "Wikidata Temporal Stream (300 rows)"},
        {"Metric": "Average Query Latency (ms)", "Baseline": qa_base["avg_latency_ms"], "Improved": qa_imp["avg_latency_ms"], "Test Set": "LoCoMo Held-out Test (896 QA)"},
    ]
    _write_csv(reports_dir / "summary_metrics.csv", summary_rows)

    # Charts
    _plot_confusion_matrix(
        syn_test_cm["confusion_matrix"],
        syn_test_cm["labels"],
        "MemoryMesh Conflict Decision Confusion Matrix (Synthetic Test, n=1,575)",
        reports_dir / "confusion_matrix.png",
    )
    _plot_locomo_comparison(
        ret_test,
        qa_test,
        reports_dir / "locomo_qa_retrieval.png",
    )

    return results


if __name__ == "__main__":
    res = run_all_evaluations()
    print("Evaluations complete. Summary saved to reports/")
    print("Ingestion facts:", res["ingestion"]["facts_added"], "Coverage:", res["ingestion"]["extraction_coverage"])
