"""Conflict resolution evaluation: 6-class accuracy, macro-F1, and confusion matrix."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from eval.run_benchmark import ALL_ACTIONS, _ingest_case_item, bootstrap_ci
from memorymesh import MemoryMesh, NaiveRAG
from memorymesh.schema import ConflictType

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"


def evaluate_conflicts_detailed(
    cases: list[dict[str, Any]],
    dataset_name: str,
) -> dict[str, Any]:
    """Evaluate 6-class conflict decision policy with full confusion matrix and macro F1."""
    y_true: list[str] = []
    y_pred_mesh: list[str] = []
    y_pred_naive: list[str] = []
    mesh_ok: list[int] = []
    naive_ok: list[int] = []
    contra_true: list[int] = []
    contra_mesh: list[int] = []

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
        dec = _ingest_case_item(mesh, new_info)
        naive_act = naive.add(
            subject=new_info["subject"],
            predicate=new_info["predicate"],
            object=new_info["object"],
            text=new_info.get("text", ""),
            context=new_info.get("context") or {},
        )

        exp = case["expected_action"]
        pred = dec.action.value
        y_true.append(exp)
        y_pred_mesh.append(pred)
        y_pred_naive.append(naive_act.value)

        mesh_ok.append(1 if pred == exp else 0)
        naive_ok.append(1 if naive_act.value == exp else 0)

        contra_true.append(1 if case.get("expected_contradiction") else 0)
        contra_mesh.append(
            1
            if (
                dec.conflict_report is not None
                and dec.conflict_report.conflict_type
                in {ConflictType.DIRECT, ConflictType.REFINEMENT}
            )
            else 0
        )

    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred_mesh, labels=ALL_ACTIONS, zero_division=0
    )
    active_f1s = [float(f1[i]) for i in range(len(ALL_ACTIONS)) if int(sup[i]) > 0]
    macro_f1 = sum(active_f1s) / max(1, len(active_f1s))

    p_n, r_n, f1_n, _ = precision_recall_fscore_support(
        y_true, y_pred_naive, labels=ALL_ACTIONS, zero_division=0
    )
    naive_macro_f1 = sum(float(f1_n[i]) for i in range(len(ALL_ACTIONS)) if int(sup[i]) > 0) / max(1, len(active_f1s))

    cm = confusion_matrix(y_true, y_pred_mesh, labels=ALL_ACTIONS).tolist()
    _, _, contra_f1, _ = precision_recall_fscore_support(
        contra_true, contra_mesh, average="binary", zero_division=0
    )
    acc_m, acc_m_lo, acc_m_hi = bootstrap_ci(mesh_ok)
    acc_n, acc_n_lo, acc_n_hi = bootstrap_ci(naive_ok)

    per_class = {
        act: {
            "precision": round(float(p[i]), 4),
            "recall": round(float(r[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(sup[i]),
        }
        for i, act in enumerate(ALL_ACTIONS)
    }

    return {
        "dataset": dataset_name,
        "num_cases": len(cases),
        "labels": ALL_ACTIONS,
        "confusion_matrix": cm,
        "memorymesh": {
            "decision_accuracy": acc_m,
            "decision_accuracy_ci95": [acc_m_lo, acc_m_hi],
            "macro_f1": round(macro_f1, 4),
            "contradiction_f1": round(float(contra_f1), 4),
            "per_class": per_class,
        },
        "naive_rag": {
            "decision_accuracy": acc_n,
            "decision_accuracy_ci95": [acc_n_lo, acc_n_hi],
            "macro_f1": round(naive_macro_f1, 4),
            "contradiction_f1": 0.0,
        },
    }


def run_conflict_evaluation() -> dict[str, Any]:
    """Run conflict resolution evaluation across Curated and Synthetic dev/test splits."""
    with (DATA_DIR / "benchmark.json").open("r", encoding="utf-8") as fh:
        curated = json.load(fh)["cases"]
    with (DATA_DIR / "synthetic_benchmark.json").open("r", encoding="utf-8") as fh:
        synthetic = json.load(fh)["cases"]

    syn_dev = [c for c in synthetic if c.get("split") == "dev"]
    syn_test = [c for c in synthetic if c.get("split") == "test"]
    return {
        "curated": evaluate_conflicts_detailed(curated, "Curated (benchmark.json)"),
        "synthetic_dev": evaluate_conflicts_detailed(syn_dev, "Synthetic (dev split)"),
        "synthetic_test": evaluate_conflicts_detailed(syn_test, "Synthetic (test split)"),
    }


if __name__ == "__main__":
    print(json.dumps(run_conflict_evaluation(), indent=2))
