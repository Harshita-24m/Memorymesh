"""Offline Wikidata-style temporal fact stream evaluator & sample builder."""

from __future__ import annotations

import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from memorymesh import MemoryMesh, NaiveRAG, Source, SourceType

DEFAULT_WIKIDATA_PATH = Path(__file__).resolve().parent.parent / "data" / "wikidata_sample.json"


def build_offline_wikidata_sample(
    output_path: Path = DEFAULT_WIKIDATA_PATH,
    seed: int = 123,
    n_rows: int = 300,
) -> list[dict[str, Any]]:
    """Build a deterministic ~300-row Wikidata-style temporal fact stream offline."""
    rng = random.Random(seed)
    entities = [
        ("TechCorp", "owned_by", ["Founder Group", "Alpha Capital", "Global Holdings", "Public Float"]),
        ("CloudOS", "uses_python_version", ["3.8", "3.10", "3.11", "3.12"]),
        ("MetroCity", "hosted_in_region", ["region-north", "region-central", "region-metro-1"]),
        ("Alice Vance", "works_at", ["MIT", "CERN", "ETH Zurich", "Max Planck Institute"]),
        ("Bob Patel", "lives_in", ["Boston", "London", "Zurich", "Singapore"]),
        ("CoreDB", "uses_database", ["PostgreSQL 12", "PostgreSQL 14", "PostgreSQL 16"]),
        ("Gateway-1", "runs_on_os", ["Ubuntu 18.04", "Ubuntu 20.04", "Ubuntu 22.04", "Ubuntu 24.04"]),
        ("Service-Alpha", "status", ["beta", "active", "maintenance", "retired"]),
        ("Carol Kim", "works_at", ["Stanford", "Berkeley", "DeepMind", "Anthropic"]),
        ("Dan Lee", "lives_in", ["Seoul", "Tokyo", "San Francisco", "Seattle"]),
        ("EdgeNode-1", "has_port", ["8000", "8080", "8443"]),
        ("DataLake", "owned_by", ["Analytics Team", "Platform Team", "AI Infra"]),
        ("Eve Adams", "works_at", ["Oxford", "Cambridge", "Alan Turing Institute"]),
        ("Frank Moore", "lives_in", ["Chicago", "Austin", "New York"]),
        ("API-Hub", "uses_python_version", ["3.9", "3.11", "3.12"]),
        ("Storage-V1", "status", ["active", "degraded", "deprecated"]),
        ("Grace Chen", "works_at", ["CMU", "UW", "Google Research"]),
        ("Heidi Beck", "lives_in", ["Munich", "Berlin", "Vienna"]),
        ("Worker-9", "runs_on_os", ["Debian 10", "Debian 11", "Debian 12"]),
        ("BillingSvc", "owned_by", ["FinOps", "Payments", "Core Commerce"]),
        ("Ivan Novak", "works_at", ["CERN", "EPFL", "TU Munich"]),
        ("Judy Wu", "lives_in", ["Taipei", "Singapore", "Sydney"]),
        ("CacheCluster", "uses_database", ["Redis 5", "Redis 6", "Redis 7"]),
        ("IngestSvc", "has_port", ["9000", "9090", "9443"]),
        ("Mallory Fox", "works_at", ["NYU", "Columbia", "Cornell"]),
    ]

    rows: list[dict[str, Any]] = []
    # Expand across entities and secondary entities to reach ~300 rows
    idx = 0
    while len(rows) < n_rows:
        subj, pred, values = entities[idx % len(entities)]
        suffix = "" if idx < len(entities) else f" #{idx // len(entities)}"
        ent_name = f"{subj}{suffix}"
        start_year = 2016 + rng.randint(0, 3)
        cursor = datetime(start_year, rng.randint(1, 6), 1, tzinfo=timezone.utc)
        for v_i, val in enumerate(values):
            if len(rows) >= n_rows:
                break
            dur_days = rng.randint(240, 520)
            end = cursor + timedelta(days=dur_days) if v_i < len(values) - 1 else None
            rows.append(
                {
                    "row_id": f"wd_{len(rows):04d}",
                    "subject": ent_name,
                    "predicate": pred,
                    "object": val,
                    "start_time": cursor.isoformat().replace("+00:00", "Z"),
                    "end_time": end.isoformat().replace("+00:00", "Z") if end else None,
                    "source": "wikidata_snapshot",
                    "confidence": round(rng.uniform(0.86, 0.96), 2),
                }
            )
            if end is not None:
                cursor = end
        idx += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "metadata": {
                    "rows": len(rows),
                    "provenance": "Offline Wikidata-style temporal stream derived from structured entity-role/version transitions (no network fetch).",
                },
                "facts": rows,
            },
            fh,
            indent=2,
        )
    return rows


def evaluate_wikidata_stream(
    path: Path = DEFAULT_WIKIDATA_PATH, seed: int = 42
) -> dict[str, Any]:
    """Stream facts in time order into MemoryMesh and NaiveRAG; evaluate accuracy."""
    if not path.exists():
        build_offline_wikidata_sample(path)

    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    rows: list[dict[str, Any]] = sorted(
        data["facts"], key=lambda r: r["start_time"]
    )

    mesh = MemoryMesh(use_embeddings=False, use_nli=False, use_llm=False)
    naive = NaiveRAG()

    # Track ground truth timelines per (subject, predicate)
    gt_timelines: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (row["subject"], row["predicate"])
        gt_timelines.setdefault(key, []).append(row)
        src = Source(
            name=row.get("source", "wikidata_snapshot"),
            type=SourceType.DOC,
            timestamp=row["start_time"],
        )
        mesh.add(
            subject=row["subject"],
            predicate=row["predicate"],
            object=row["object"],
            source=src,
            valid_from=row["start_time"],
            confidence=row.get("confidence", 0.9),
            intent_supersedes=True,
        )
        naive.add(
            subject=row["subject"],
            predicate=row["predicate"],
            object=row["object"],
            timestamp=datetime.fromisoformat(row["start_time"].replace("Z", "+00:00")),
        )

    # 1. Current-state accuracy + NaiveRAG stale-answer rate
    mesh_curr_ok = 0
    naive_curr_ok = 0
    naive_stale = 0
    total_entities = len(gt_timelines)

    for (subj, pred), intervals in gt_timelines.items():
        latest = intervals[-1]
        res = mesh.query(subject=subj, predicate=pred)
        if res.facts and res.facts[0].fact.object == latest["object"]:
            mesh_curr_ok += 1

        n_res = naive.query(f"{subj} {pred.replace('_', ' ')}", top_k=1)
        if n_res and n_res[0].object == latest["object"]:
            naive_curr_ok += 1
        else:
            naive_stale += 1

    # 2. As-of accuracy at deterministic random dates
    rng = random.Random(seed)
    as_of_ok = 0
    naive_as_of_ok = 0
    as_of_total = 0

    for (subj, pred), intervals in gt_timelines.items():
        for iv in intervals:
            if not iv["end_time"]:
                continue
            start_dt = datetime.fromisoformat(iv["start_time"].replace("Z", "+00:00"))
            end_dt = datetime.fromisoformat(iv["end_time"].replace("Z", "+00:00"))
            mid_dt = start_dt + timedelta(seconds=int((end_dt - start_dt).total_seconds() * rng.uniform(0.2, 0.8)))
            as_of_total += 1
            res = mesh.query(subject=subj, predicate=pred, as_of=mid_dt)
            if res.facts and any(it.fact.object == iv["object"] for it in res.facts):
                as_of_ok += 1
            n_res = naive.query(f"{subj} {pred.replace('_', ' ')} {mid_dt.year}", top_k=1)
            if n_res and n_res[0].object == iv["object"]:
                naive_as_of_ok += 1

    # 3. Interval correctness (order, valid_to matching next valid_from, no stale CURRENT)
    interval_ok = 0
    for (subj, pred), intervals in gt_timelines.items():
        tl = mesh.timeline(subj, pred)
        if len(tl) == len(intervals) and all(
            tl[i].object == intervals[i]["object"] for i in range(len(intervals))
        ):
            # Check closed historical intervals and single open CURRENT interval
            closed_ok = all(tl[i].valid_to is not None for i in range(len(tl) - 1))
            if closed_ok and tl[-1].valid_to is None:
                interval_ok += 1

    return {
        "rows_streamed": len(rows),
        "entities_evaluated": total_entities,
        "memorymesh_current_accuracy": round(mesh_curr_ok / max(1, total_entities), 4),
        "memorymesh_as_of_accuracy": round(as_of_ok / max(1, as_of_total), 4),
        "memorymesh_interval_correctness": round(interval_ok / max(1, total_entities), 4),
        "naive_rag_current_accuracy": round(naive_curr_ok / max(1, total_entities), 4),
        "naive_rag_stale_rate": round(naive_stale / max(1, total_entities), 4),
        "naive_rag_as_of_accuracy": round(naive_as_of_ok / max(1, as_of_total), 4),
    }


if __name__ == "__main__":
    build_offline_wikidata_sample()
    metrics = evaluate_wikidata_stream()
    print(json.dumps(metrics, indent=2))
