"""Temporal reasoning evaluation: Current, Historical, As-Of, As-Known-At, Boundaries, Context Isolation."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from eval.wikidata_stream import evaluate_wikidata_stream
from memorymesh import FactStatus, MemoryMesh, Source, SourceType

ROOT_DIR = Path(__file__).resolve().parent.parent


def evaluate_bitemporal_boundaries() -> dict[str, Any]:
    """Test controlled ground-truth temporal queries across boundaries and contexts."""
    mesh = MemoryMesh(use_embeddings=False, use_nli=False, use_llm=False)

    # Setup multi-stage bitemporal history + staging context isolation
    mesh.add(
        "Server A", "uses_python_version", "3.10",
        source=Source(name="runbook", type=SourceType.DOC, timestamp="2024-01-15T00:00:00Z"),
        valid_from="2024-01-15T00:00:00Z",
        recorded_at="2024-01-15T00:00:00Z",
    )
    mesh.add(
        "Server A", "uses_python_version", "3.12",
        source=Source(name="platform_slack", type=SourceType.SLACK, timestamp="2026-03-01T00:00:00Z"),
        valid_from="2026-03-01T00:00:00Z",
        recorded_at="2026-03-05T00:00:00Z",
        intent_supersedes=True,
    )
    mesh.add(
        "Server A", "uses_python_version", "3.11",
        source=Source(name="dev_email", type=SourceType.EMAIL, timestamp="2026-03-10T00:00:00Z"),
        valid_from="2026-03-10T00:00:00Z",
        recorded_at="2026-03-10T00:00:00Z",
        context={"env": "dev"},
    )
    # Backfilled earlier history (2022-01-01 -> 2024-01-15)
    mesh.add(
        "Server A", "uses_python_version", "3.8",
        source=Source(name="legacy_archive", type=SourceType.DOC, timestamp="2022-01-01T00:00:00Z"),
        valid_from="2022-01-01T00:00:00Z",
        recorded_at="2026-04-01T00:00:00Z",
        intent_historical=True,
    )

    checks: list[dict[str, Any]] = []

    def _record(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    # 1. Current prod fact
    r_curr = mesh.query(subject="Server A", predicate="uses_python_version", context={"env": "prod"})
    _record(
        "current_prod",
        bool(r_curr.facts and r_curr.facts[0].fact.object == "3.12" and r_curr.facts[0].fact.status == FactStatus.CURRENT),
        f"got={[f.fact.object for f in r_curr.facts]}",
    )

    # 2. Historical superseded fact status
    hist_310 = [f for f in mesh.graph.all_facts() if f.object == "3.10"]
    _record(
        "superseded_historical_status",
        bool(hist_310 and hist_310[0].status == FactStatus.HISTORICAL and hist_310[0].valid_to == datetime(2026, 3, 1, tzinfo=timezone.utc)),
        f"status={hist_310[0].status.value if hist_310 else None}",
    )

    # 3. Context isolation (dev vs prod)
    r_dev = mesh.query(subject="Server A", predicate="uses_python_version", context={"env": "dev"})
    _record(
        "context_isolation_dev",
        bool(r_dev.facts and r_dev.facts[0].fact.object == "3.11"),
        f"got={[f.fact.object for f in r_dev.facts]}",
    )

    # 4. As-Of query (mid 2025 -> 3.10)
    r_asof_2025 = mesh.query(subject="Server A", predicate="uses_python_version", as_of="2025-06-01T00:00:00Z", context={"env": "prod"})
    _record(
        "as_of_2025",
        bool(r_asof_2025.facts and r_asof_2025.facts[0].fact.object == "3.10"),
        f"got={[f.fact.object for f in r_asof_2025.facts]}",
    )

    # 5. As-Of backfilled 2023 -> 3.8
    r_asof_2023 = mesh.query(subject="Server A", predicate="uses_python_version", as_of="2023-06-01T00:00:00Z", context={"env": "prod"})
    _record(
        "as_of_backfilled_2023",
        bool(r_asof_2023.facts and r_asof_2023.facts[0].fact.object == "3.8"),
        f"got={[f.fact.object for f in r_asof_2023.facts]}",
    )

    # 6. Exact valid_to boundary (half-open [valid_from, valid_to): at 2026-03-01T00:00:00Z, 3.12 is active, 3.10 is NOT)
    r_bound = mesh.query(subject="Server A", predicate="uses_python_version", as_of="2026-03-01T00:00:00Z", context={"env": "prod"})
    objs_bound = [it.fact.object for it in r_bound.facts]
    _record(
        "valid_from_to_boundary",
        objs_bound == ["3.12"],
        f"got={objs_bound}",
    )

    # 7. Before any valid_from (2020 -> empty)
    r_before = mesh.query(subject="Server A", predicate="uses_python_version", as_of="2020-01-01T00:00:00Z", context={"env": "prod"})
    _record(
        "before_valid_from_empty",
        len(r_before.facts) == 0,
        f"got={[f.fact.object for f in r_before.facts]}",
    )

    # 8. As-Known-At query (on 2026-03-02, valid_from=2026-03-01 of 3.12 had passed,
    #    but recorded_at=2026-03-05 was in the future -> system still believed 3.10!)
    r_known_mar2 = mesh.query(subject="Server A", predicate="uses_python_version", as_known_at="2026-03-02T00:00:00Z", context={"env": "prod"})
    _record(
        "as_known_at_transaction_time",
        bool(r_known_mar2.facts and r_known_mar2.facts[0].fact.object == "3.10"),
        f"got={[f.fact.object for f in r_known_mar2.facts]}",
    )

    passed_count = sum(1 for c in checks if c["passed"])
    return {
        "total_checks": len(checks),
        "passed_checks": passed_count,
        "temporal_accuracy": round(passed_count / max(1, len(checks)), 4),
        "checks": checks,
    }


def run_temporal_evaluation() -> dict[str, Any]:
    """Run controlled bitemporal boundary tests and Wikidata temporal stream benchmark."""
    controlled = evaluate_bitemporal_boundaries()
    wikidata = evaluate_wikidata_stream(ROOT_DIR / "data" / "wikidata_sample.json")
    return {
        "controlled_bitemporal": controlled,
        "wikidata_stream": wikidata,
    }


if __name__ == "__main__":
    print(json.dumps(run_temporal_evaluation(), indent=2))
