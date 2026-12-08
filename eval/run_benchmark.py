"""End-to-end benchmark runner comparing MemoryMesh vs NaiveRAG across all datasets."""

from __future__ import annotations

import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support

from eval.public_benchmark import run_public_benchmarks
from eval.wikidata_stream import evaluate_wikidata_stream
from memorymesh import MemoryMesh, NaiveRAG, Source, SourceType
from memorymesh.schema import ConflictType, DecisionAction

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
EVAL_DIR = ROOT_DIR / "eval"

ALL_ACTIONS = ["REPLACE", "MODIFY", "COEXIST", "REJECT", "DISPUTE", "MERGE"]


def bootstrap_ci(
    outcomes: list[int | float], n_boot: int = 1000, seed: int = 42
) -> tuple[float, float, float]:
    """Compute mean and 95% bootstrap confidence interval deterministically."""
    if not outcomes:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    n = len(outcomes)
    mean_val = sum(outcomes) / n
    means: list[float] = []
    for _ in range(n_boot):
        sample = [outcomes[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    low = means[int(0.025 * n_boot)]
    high = means[int(0.975 * n_boot)]
    return round(mean_val, 4), round(low, 4), round(high, 4)


def _ingest_case_item(mesh: MemoryMesh, item: dict[str, Any]) -> Any:
    src = Source.model_validate(item["source"])
    if item.get("text"):
        decisions = mesh.add_text(
            item["text"],
            source=src,
            confidence=item.get("confidence", 0.85),
            reference_date=src.timestamp,
            context=item.get("context") or None,
        )
        if decisions:
            return decisions[0]
    return mesh.add(
        subject=item["subject"],
        predicate=item["predicate"],
        object=item["object"],
        source=src,
        valid_from=item.get("valid_from") or src.timestamp,
        confidence=item.get("confidence", 0.85),
        context=item.get("context") or {},
        raw_text=item.get("text", ""),
        intent_historical=bool(item.get("intent_historical", False)),
        intent_supersedes=bool(item.get("intent_supersedes", False)),
    )


def evaluate_conflict_cases(
    cases: list[dict[str, Any]], dataset_name: str
) -> dict[str, Any]:
    """Run MemoryMesh and NaiveRAG on a list of labeled conflict cases."""
    y_true: list[str] = []
    y_pred_mesh: list[str] = []
    y_pred_naive: list[str] = []

    contra_true: list[int] = []
    contra_mesh: list[int] = []
    contra_naive: list[int] = []

    mesh_dec_ok: list[int] = []
    naive_dec_ok: list[int] = []

    mesh_stale: list[int] = []
    naive_stale: list[int] = []

    mesh_asof_ok: list[int] = []
    naive_asof_ok: list[int] = []

    for case in cases:
        mesh = MemoryMesh(use_embeddings=False, use_nli=False, use_llm=False)
        naive = NaiveRAG()

        for ex in case["existing_facts"]:
            _ingest_case_item(mesh, ex)
            naive.add(
                subject=ex["subject"],
                predicate=ex["predicate"],
                object=ex["object"],
                text=ex.get("text", ""),
                context=ex.get("context") or {},
            )

        new_info = case["new_info"]
        decision = _ingest_case_item(mesh, new_info)
        naive_action = naive.add(
            subject=new_info["subject"],
            predicate=new_info["predicate"],
            object=new_info["object"],
            text=new_info.get("text", ""),
            context=new_info.get("context") or {},
        )

        exp_act = case["expected_action"]
        pred_act = decision.action.value
        naive_act_str = naive_action.value

        y_true.append(exp_act)
        y_pred_mesh.append(pred_act)
        y_pred_naive.append(naive_act_str)

        mesh_dec_ok.append(1 if pred_act == exp_act else 0)
        naive_dec_ok.append(1 if naive_act_str == exp_act else 0)

        exp_contra = 1 if case.get("expected_contradiction") else 0
        det_contra = 1 if (
            decision.conflict_report is not None
            and decision.conflict_report.conflict_type
            in {ConflictType.DIRECT, ConflictType.REFINEMENT}
        ) else 0
        contra_true.append(exp_contra)
        contra_mesh.append(det_contra)
        contra_naive.append(0)  # NaiveRAG never detects contradictions

        # Current answer / stale rate
        q_spec = case["query"]
        q_res = mesh.query(
            subject=q_spec["subject"],
            predicate=q_spec["predicate"],
            context=q_spec.get("context") or None,
        )
        exp_curr = case["expected_current_answer"]
        if q_res.facts:
            mesh_ans = q_res.facts[0].fact.object
            # For dispute, either disputed value is surfaced with a warning
            if exp_act == "DISPUTE":
                is_stale = 0 if any(f.fact.status.value == "DISPUTED" for f in q_res.facts) else 1
            else:
                is_stale = 0 if mesh_ans == exp_curr else 1
        else:
            is_stale = 1
        mesh_stale.append(is_stale)

        n_q = f"{q_spec['subject']} {q_spec['predicate'].replace('_', ' ')}"
        n_res = naive.query(n_q, top_k=1)
        naive_ans = n_res[0].object if n_res else ""
        naive_stale.append(0 if naive_ans == exp_curr else 1)

        # Temporal as-of query accuracy
        as_of_iso = case.get("as_of_query")
        exp_hist = case.get("expected_historical_answer")
        if as_of_iso and exp_hist:
            t_res = mesh.query(
                subject=q_spec["subject"],
                predicate=q_spec["predicate"],
                as_of=as_of_iso,
                context=q_spec.get("context") or None,
            )
            ok_t = 1 if (t_res.facts and any(it.fact.object == exp_hist for it in t_res.facts)) else 0
            mesh_asof_ok.append(ok_t)

            yr = as_of_iso[:4]
            n_t = naive.query(f"{n_q} {yr}", top_k=1)
            naive_asof_ok.append(1 if (n_t and n_t[0].object == exp_hist) else 0)

    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred_mesh, labels=ALL_ACTIONS, zero_division=0
    )
    per_class = {
        act: {
            "precision": round(float(p[i]), 4),
            "recall": round(float(r[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(sup[i]),
        }
        for i, act in enumerate(ALL_ACTIONS)
        if int(sup[i]) > 0
    }

    _, _, mesh_contra_f1, _ = precision_recall_fscore_support(
        contra_true, contra_mesh, average="binary", zero_division=0
    )
    _, _, naive_contra_f1, _ = precision_recall_fscore_support(
        contra_true, contra_naive, average="binary", zero_division=0
    )

    acc_m, acc_m_lo, acc_m_hi = bootstrap_ci(mesh_dec_ok)
    acc_n, acc_n_lo, acc_n_hi = bootstrap_ci(naive_dec_ok)
    st_m, st_m_lo, st_m_hi = bootstrap_ci(mesh_stale)
    st_n, st_n_lo, st_n_hi = bootstrap_ci(naive_stale)
    asof_m, asof_m_lo, asof_m_hi = bootstrap_ci(mesh_asof_ok)
    asof_n, asof_n_lo, asof_n_hi = bootstrap_ci(naive_asof_ok)

    return {
        "dataset": dataset_name,
        "num_cases": len(cases),
        "memorymesh": {
            "decision_accuracy": acc_m,
            "decision_accuracy_ci95": [acc_m_lo, acc_m_hi],
            "stale_answer_rate": st_m,
            "stale_answer_rate_ci95": [st_m_lo, st_m_hi],
            "contradiction_f1": round(float(mesh_contra_f1), 4),
            "temporal_as_of_accuracy": asof_m,
            "temporal_as_of_ci95": [asof_m_lo, asof_m_hi],
            "per_class": per_class,
        },
        "naive_rag": {
            "decision_accuracy": acc_n,
            "decision_accuracy_ci95": [acc_n_lo, acc_n_hi],
            "stale_answer_rate": st_n,
            "stale_answer_rate_ci95": [st_n_lo, st_n_hi],
            "contradiction_f1": round(float(naive_contra_f1), 4),
            "temporal_as_of_accuracy": asof_n,
            "temporal_as_of_ci95": [asof_n_lo, asof_n_hi],
        },
    }


def _generate_plot(
    curated_res: dict[str, Any],
    synthetic_res: dict[str, Any],
    wikidata_res: dict[str, Any],
    out_path: Path,
) -> None:
    labels = [
        "Curated\nDecision Acc",
        "Curated\nAs-Of Acc",
        "Curated\nContra F1",
        "Synthetic (test)\nDecision Acc",
        "Synthetic (test)\nAs-Of Acc",
        "Wikidata\nCurrent Acc",
        "Wikidata\nAs-Of Acc",
    ]
    mesh_vals = [
        curated_res["memorymesh"]["decision_accuracy"] * 100,
        curated_res["memorymesh"]["temporal_as_of_accuracy"] * 100,
        curated_res["memorymesh"]["contradiction_f1"] * 100,
        synthetic_res["memorymesh"]["decision_accuracy"] * 100,
        synthetic_res["memorymesh"]["temporal_as_of_accuracy"] * 100,
        wikidata_res["memorymesh_current_accuracy"] * 100,
        wikidata_res["memorymesh_as_of_accuracy"] * 100,
    ]
    naive_vals = [
        curated_res["naive_rag"]["decision_accuracy"] * 100,
        curated_res["naive_rag"]["temporal_as_of_accuracy"] * 100,
        curated_res["naive_rag"]["contradiction_f1"] * 100,
        synthetic_res["naive_rag"]["decision_accuracy"] * 100,
        synthetic_res["naive_rag"]["temporal_as_of_accuracy"] * 100,
        wikidata_res["naive_rag_current_accuracy"] * 100,
        wikidata_res["naive_rag_as_of_accuracy"] * 100,
    ]

    x = list(range(len(labels)))
    width = 0.36
    fig, ax = plt.subplots(figsize=(11, 5.2))
    bars1 = ax.bar([i - width / 2 for i in x], mesh_vals, width, label="MemoryMesh", color="#22c55e")
    bars2 = ax.bar([i + width / 2 for i in x], naive_vals, width, label="NaiveRAG (Append-Only)", color="#94a3b8")

    ax.set_ylabel("Score (%)")
    ax.set_title("MemoryMesh vs. NaiveRAG Across Curated, Synthetic, and Wikidata Benchmarks")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 112)
    ax.legend(loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    for b in list(bars1) + list(bars2):
        h = b.get_height()
        ax.annotate(
            f"{h:.1f}%",
            xy=(b.get_x() + b.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _write_results_md(
    curated_res: dict[str, Any],
    synthetic_dev_res: dict[str, Any],
    synthetic_test_res: dict[str, Any],
    wikidata_res: dict[str, Any],
    public_res: dict[str, Any],
    out_path: Path,
) -> None:
    lines = [
        "# MemoryMesh Benchmark Results",
        "",
        "Offline evaluation comparing **MemoryMesh** against **NaiveRAG** (append-only TF-IDF baseline).",
        "",
        "## Summary Comparison Across Datasets",
        "",
        "| Dataset | Cases | System | Decision Acc (95% CI) | Stale Rate (95% CI) | Contradiction F1 | As-Of Acc (95% CI) |",
        "| --- | ---: | --- | --- | --- | ---: | --- |",
    ]

    for res in (curated_res, synthetic_dev_res, synthetic_test_res):
        mm = res["memorymesh"]
        nv = res["naive_rag"]
        lines.append(
            f"| {res['dataset']} | {res['num_cases']} | **MemoryMesh** | "
            f"{mm['decision_accuracy']:.1%} [{mm['decision_accuracy_ci95'][0]:.1%}, {mm['decision_accuracy_ci95'][1]:.1%}] | "
            f"{mm['stale_answer_rate']:.1%} [{mm['stale_answer_rate_ci95'][0]:.1%}, {mm['stale_answer_rate_ci95'][1]:.1%}] | "
            f"{mm['contradiction_f1']:.3f} | "
            f"{mm['temporal_as_of_accuracy']:.1%} [{mm['temporal_as_of_ci95'][0]:.1%}, {mm['temporal_as_of_ci95'][1]:.1%}] |"
        )
        lines.append(
            f"| {res['dataset']} | {res['num_cases']} | NaiveRAG | "
            f"{nv['decision_accuracy']:.1%} [{nv['decision_accuracy_ci95'][0]:.1%}, {nv['decision_accuracy_ci95'][1]:.1%}] | "
            f"{nv['stale_answer_rate']:.1%} [{nv['stale_answer_rate_ci95'][0]:.1%}, {nv['stale_answer_rate_ci95'][1]:.1%}] | "
            f"{nv['contradiction_f1']:.3f} | "
            f"{nv['temporal_as_of_accuracy']:.1%} [{nv['temporal_as_of_ci95'][0]:.1%}, {nv['temporal_as_of_ci95'][1]:.1%}] |"
        )

    lines.extend(
        [
            "",
            "## Curated Benchmark Per-Class Metrics (MemoryMesh)",
            "",
            "| Action | Precision | Recall | F1 | Support |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for act, m in curated_res["memorymesh"]["per_class"].items():
        lines.append(
            f"| {act} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {m['support']} |"
        )

    lines.extend(
        [
            "",
            "## Wikidata-Style Temporal Stream (300 rows)",
            "",
            "| System | Current-State Acc | As-Of Acc | Interval Correctness | Stale Rate |",
            "| --- | ---: | ---: | ---: | ---: |",
            f"| **MemoryMesh** | {wikidata_res['memorymesh_current_accuracy']:.1%} | {wikidata_res['memorymesh_as_of_accuracy']:.1%} | {wikidata_res['memorymesh_interval_correctness']:.1%} | {1 - wikidata_res['memorymesh_current_accuracy']:.1%} |",
            f"| NaiveRAG | {wikidata_res['naive_rag_current_accuracy']:.1%} | {wikidata_res['naive_rag_as_of_accuracy']:.1%} | N/A | {wikidata_res['naive_rag_stale_rate']:.1%} |",
            "",
            "## Optional External Benchmarks (LongMemEval / LoCoMo)",
            "",
            f"- Status: {'Skipped (' + public_res.get('reason', '') + ')' if public_res.get('skipped') else str(public_res)}",
            "",
            "![Benchmark Results](results.png)",
        ]
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_all_benchmarks(save_outputs: bool = True) -> dict[str, Any]:
    """Run all benchmark suites and return aggregated results."""
    with (DATA_DIR / "benchmark.json").open("r", encoding="utf-8") as fh:
        curated_cases = json.load(fh)["cases"]
    curated_res = evaluate_conflict_cases(curated_cases, "Curated (benchmark.json)")

    syn_path = DATA_DIR / "synthetic_benchmark.json"
    if not syn_path.exists():
        from eval.generate_synthetic import generate_synthetic_dataset

        generate_synthetic_dataset(output_path=syn_path)
    with syn_path.open("r", encoding="utf-8") as fh:
        syn_cases = json.load(fh)["cases"]

    syn_dev = [c for c in syn_cases if c.get("split") == "dev"]
    syn_test = [c for c in syn_cases if c.get("split") == "test"]
    synthetic_dev_res = evaluate_conflict_cases(syn_dev, "Synthetic (dev split)")
    synthetic_test_res = evaluate_conflict_cases(syn_test, "Synthetic (test split)")

    wikidata_res = evaluate_wikidata_stream(DATA_DIR / "wikidata_sample.json")
    public_res = run_public_benchmarks()

    if save_outputs:
        _generate_plot(
            curated_res,
            synthetic_test_res,
            wikidata_res,
            EVAL_DIR / "results.png",
        )
        _write_results_md(
            curated_res,
            synthetic_dev_res,
            synthetic_test_res,
            wikidata_res,
            public_res,
            EVAL_DIR / "results.md",
        )

    return {
        "curated": curated_res,
        "synthetic_dev": synthetic_dev_res,
        "synthetic_test": synthetic_test_res,
        "wikidata": wikidata_res,
        "public": public_res,
    }


def _print_summary(results: dict[str, Any]) -> None:
    print("\n=== MemoryMesh vs NaiveRAG Benchmark Summary ===")
    header = f"{'Dataset':<26} {'System':<12} {'Dec Acc':>9} {'Stale':>9} {'Contra F1':>10} {'As-Of Acc':>10}"
    print(header)
    print("-" * len(header))
    for key in ("curated", "synthetic_dev", "synthetic_test"):
        r = results[key]
        for sys_key, sys_name in (("memorymesh", "MemoryMesh"), ("naive_rag", "NaiveRAG")):
            m = r[sys_key]
            print(
                f"{r['dataset']:<26} {sys_name:<12} "
                f"{m['decision_accuracy']:>8.1%} "
                f"{m['stale_answer_rate']:>8.1%} "
                f"{m['contradiction_f1']:>10.3f} "
                f"{m['temporal_as_of_accuracy']:>9.1%}"
            )
    w = results["wikidata"]
    print(
        f"{'Wikidata stream (300)':<26} {'MemoryMesh':<12} "
        f"{w['memorymesh_current_accuracy']:>8.1%} "
        f"{1 - w['memorymesh_current_accuracy']:>8.1%} "
        f"{'N/A':>10} "
        f"{w['memorymesh_as_of_accuracy']:>9.1%}"
    )
    print(
        f"{'Wikidata stream (300)':<26} {'NaiveRAG':<12} "
        f"{w['naive_rag_current_accuracy']:>8.1%} "
        f"{w['naive_rag_stale_rate']:>8.1%} "
        f"{'N/A':>10} "
        f"{w['naive_rag_as_of_accuracy']:>9.1%}"
    )
    print("\nSaved eval/results.md and eval/results.png")


if __name__ == "__main__":
    all_res = run_all_benchmarks(save_outputs=True)
    _print_summary(all_res)
