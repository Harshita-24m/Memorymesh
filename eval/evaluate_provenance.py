"""Provenance, explainability, and traceability audit evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from eval.splits import load_split_conversations
from locomo_loader import load_locomo
from memorymesh import MemoryMesh, Source, SourceType
from memorymesh.schema import FactStatus

ROOT_DIR = Path(__file__).resolve().parent.parent


def audit_mesh_provenance(mesh: MemoryMesh, require_dialogue_id: bool = False) -> dict[str, Any]:
    """Audit all facts in a MemoryMesh instance for provenance & explainability completeness."""
    facts = mesh.graph.all_facts()
    failures: list[dict[str, str]] = []

    source_ok = 0
    evidence_ok = 0
    recorded_ok = 0
    valid_ts_ok = 0
    confidence_ok = 0
    supersedes_ok = 0
    explain_ok = 0

    by_id = {f.id: f for f in facts}
    for f in facts:
        if f.source and f.source.name and f.source.type:
            source_ok += 1
        else:
            failures.append({"fact_id": f.id, "issue": "missing_source_attribution"})

        has_dia = bool(f.metadata.get("dialogue_id")) or (":D" in (f.source.name or ""))
        if not require_dialogue_id or has_dia:
            evidence_ok += 1
        else:
            failures.append({"fact_id": f.id, "issue": "missing_dialogue_id_traceability"})

        if f.recorded_at is not None:
            recorded_ok += 1
        else:
            failures.append({"fact_id": f.id, "issue": "missing_recorded_at"})

        if f.valid_from is not None and (f.valid_to is None or f.valid_to >= f.valid_from):
            valid_ts_ok += 1
        elif f.valid_from is None and f.intent_historical:
            valid_ts_ok += 1
        else:
            failures.append({"fact_id": f.id, "issue": "invalid_valid_time_bounds"})

        if 0.0 <= f.confidence <= 1.0:
            confidence_ok += 1
        else:
            failures.append({"fact_id": f.id, "issue": "confidence_out_of_bounds"})

        # Supersedes bidirectional integrity check
        sup_valid = True
        if f.supersedes:
            prev = by_id.get(f.supersedes)
            if prev is None or prev.status != FactStatus.HISTORICAL:
                sup_valid = False
                failures.append({"fact_id": f.id, "issue": "broken_supersedes_link"})
        if f.superseded_by:
            succ = by_id.get(f.superseded_by)
            if succ is None or f.status != FactStatus.HISTORICAL:
                sup_valid = False
                failures.append({"fact_id": f.id, "issue": "broken_superseded_by_link"})
        if sup_valid:
            supersedes_ok += 1

        exp = mesh.explain(f.id)
        if exp.get("found") and exp.get("summary") and exp.get("events"):
            explain_ok += 1
        else:
            failures.append({"fact_id": f.id, "issue": "incomplete_explanation"})

    n = max(1, len(facts))
    return {
        "total_facts": len(facts),
        "source_attribution_rate": round(source_ok / n, 4),
        "evidence_traceability_rate": round(evidence_ok / n, 4),
        "recorded_timestamp_rate": round(recorded_ok / n, 4),
        "valid_timestamp_rate": round(valid_ts_ok / n, 4),
        "confidence_valid_rate": round(confidence_ok / n, 4),
        "supersedes_integrity_rate": round(supersedes_ok / n, 4),
        "explainability_rate": round(explain_ok / n, 4),
        "traceability_failures_count": len(failures),
        "traceability_failures": failures[:25],
    }


def run_provenance_evaluation(split_name: str = "test") -> dict[str, Any]:
    """Run provenance audit on both Scenario (Server A) and LoCoMo split."""
    # 1. Server A scenario with supersession, dispute, rejection, and dependency review
    with (ROOT_DIR / "data" / "scenarios.json").open("r", encoding="utf-8") as fh:
        scenarios = {s["id"]: s for s in json.load(fh)["scenarios"]}
    mesh_sc = MemoryMesh(use_embeddings=False, use_nli=False, use_llm=False)
    for step in scenarios["server_a"]["steps"]:
        src = Source.model_validate(step["source"])
        mesh_sc.add_text(step["text"], source=src, confidence=step["confidence"])
    scenario_audit = audit_mesh_provenance(mesh_sc, require_dialogue_id=False)

    # 2. LoCoMo split audit
    convs = load_split_conversations(split_name)
    mesh_loc = MemoryMesh(use_embeddings=False, use_nli=False, use_llm=False)
    load_locomo(mesh_loc, conversation_ids=[c.conversation_id for c in convs])
    locomo_audit = audit_mesh_provenance(mesh_loc, require_dialogue_id=True)

    return {
        "scenario_server_a": scenario_audit,
        "locomo_split": {"split": split_name, **locomo_audit},
    }


if __name__ == "__main__":
    print(json.dumps(run_provenance_evaluation("val"), indent=2))
