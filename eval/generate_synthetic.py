"""Deterministic synthetic benchmark generator (>=2000 cases with dev/test splits).

Generates labeled conflict-resolution cases across multiple domains (software versions,
employment, location, ownership, status, databases, regions) covering:
REPLACE, MODIFY, COEXIST, REJECT, MERGE (duplicate), DISPUTE, backfill, and entity aliases.
"""

from __future__ import annotations

import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent / "data" / "synthetic_benchmark.json"


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def generate_synthetic_dataset(
    n_cases: int = 2100,
    seed: int = 42,
    output_path: Path = DEFAULT_OUTPUT,
) -> dict:
    """Deterministically generate >=2000 labeled conflict cases with dev/test split."""
    rng = random.Random(seed)
    base_date = datetime(2024, 1, 1, 10, 0, tzinfo=timezone.utc)

    servers = [f"Server-{i}" for i in range(1, 61)]
    people = [
        "Alice", "Bob", "Carol", "Dave", "Eve", "Frank", "Grace", "Heidi",
        "Ivan", "Judy", "Mallory", "Niaj", "Olivia", "Peggy", "Rupert", "Sybil",
    ]
    companies = ["Acme", "Globex", "Initech", "Umbrella", "Hooli", "Stark", "WayneCorp", "Oscorp"]
    cities = ["Berlin", "Tokyo", "London", "Toronto", "Austin", "Seattle", "Zurich", "Paris"]
    py_pairs = [("3.9", "3.10"), ("3.10", "3.12"), ("3.11", "3.13"), ("3.8", "3.11")]
    py_refinements = [("3.10", "3.10.4"), ("3.11", "3.11.9"), ("3.12", "3.12.1"), ("3.13", "3.13.2")]
    dbs = ["PostgreSQL 14", "PostgreSQL 15", "MySQL 8.0", "Redis 7", "MongoDB 6"]
    regions = ["us-east", "us-west", "eu-west", "ap-south"]
    statuses = ["healthy", "degraded", "deprecated", "active"]
    teams = ["Platform", "CoreInfra", "Payments", "Security", "DataOps"]

    categories = [
        "replace",
        "modify",
        "coexist_context",
        "coexist_multi",
        "reject",
        "duplicate",
        "dispute",
        "backfill",
        "alias_replace",
    ]

    cases: list[dict] = []
    for idx in range(n_cases):
        cat = categories[idx % len(categories)]
        t0 = base_date + timedelta(days=rng.randint(0, 180))
        split = "dev" if idx < int(n_cases * 0.25) else "test"

        srv = rng.choice(servers)
        person = rng.choice(people)

        if cat == "replace":
            domain = rng.choice(["python", "works_at", "lives_in", "owned_by", "status"])
            t1 = t0 + timedelta(days=rng.randint(30, 400))
            if domain == "python":
                v_old, v_new = rng.choice(py_pairs)
                subj, pred = srv, "uses_python_version"
            elif domain == "works_at":
                v_old, v_new = rng.sample(companies, 2)
                subj, pred = person, "works_at"
            elif domain == "lives_in":
                v_old, v_new = rng.sample(cities, 2)
                subj, pred = person, "lives_in"
            elif domain == "owned_by":
                v_old, v_new = rng.sample(teams, 2)
                subj, pred = srv, "owned_by"
            else:
                v_old, v_new = rng.sample(statuses, 2)
                subj, pred = srv, "status"

            existing = [
                {
                    "subject": subj,
                    "predicate": pred,
                    "object": v_old,
                    "source": {"name": "hr_doc" if pred in {"works_at", "lives_in"} else "infra_doc", "type": "doc", "timestamp": _iso(t0)},
                    "confidence": 0.90,
                    "context": {},
                    "valid_from": _iso(t0),
                }
            ]
            new_info = {
                "subject": subj,
                "predicate": pred,
                "object": v_new,
                "source": {"name": "ops_slack", "type": "slack", "timestamp": _iso(t1)},
                "confidence": 0.88,
                "context": {},
                "valid_from": _iso(t1),
                "intent_supersedes": True,
            }
            expected_action = "REPLACE"
            expected_current = v_new
            expected_historical = v_old
            expected_contradiction = True
            as_of_mid = _iso(t0 + timedelta(days=5))

        elif cat == "modify":
            v_old, v_new = rng.choice(py_refinements)
            t1 = t0 + timedelta(days=rng.randint(10, 120))
            if rng.random() < 0.35:
                reg = rng.choice(regions)
                subj, pred = srv, "hosted_in_region"
                v_old, v_new = reg, f"{reg}-1"
            else:
                subj, pred = srv, "uses_python_version"
            existing = [
                {
                    "subject": subj,
                    "predicate": pred,
                    "object": v_old,
                    "source": {"name": "infra_doc", "type": "doc", "timestamp": _iso(t0)},
                    "confidence": 0.88,
                    "context": {},
                    "valid_from": _iso(t0),
                }
            ]
            new_info = {
                "subject": subj,
                "predicate": pred,
                "object": v_new,
                "source": {"name": "deploy_sys", "type": "system", "timestamp": _iso(t1)},
                "confidence": 0.93,
                "context": {},
                "valid_from": _iso(t1),
            }
            expected_action = "MODIFY"
            expected_current = v_new
            expected_historical = v_old
            expected_contradiction = True
            as_of_mid = _iso(t0 + timedelta(days=3))

        elif cat == "coexist_context":
            v_prod, v_stg = rng.choice(py_pairs)
            t1 = t0 + timedelta(days=rng.randint(5, 90))
            existing = [
                {
                    "subject": srv,
                    "predicate": "uses_python_version",
                    "object": v_prod,
                    "source": {"name": "prod_doc", "type": "doc", "timestamp": _iso(t0)},
                    "confidence": 0.90,
                    "context": {"env": "prod"},
                    "valid_from": _iso(t0),
                }
            ]
            new_info = {
                "subject": srv,
                "predicate": "uses_python_version",
                "object": v_stg,
                "source": {"name": "stg_email", "type": "email", "timestamp": _iso(t1)},
                "confidence": 0.88,
                "context": {"env": "staging"},
                "valid_from": _iso(t1),
            }
            subj, pred = srv, "uses_python_version"
            expected_action = "COEXIST"
            expected_current = v_prod  # prod remains v_prod!
            expected_historical = None
            expected_contradiction = False
            as_of_mid = None

        elif cat == "coexist_multi":
            langs = rng.sample(["Python", "Rust", "Go", "TypeScript", "Java", "SQL"], 2)
            t1 = t0 + timedelta(days=rng.randint(5, 90))
            subj, pred = person, "knows_language"
            existing = [
                {
                    "subject": subj,
                    "predicate": pred,
                    "object": langs[0],
                    "source": {"name": "profile", "type": "user", "timestamp": _iso(t0)},
                    "confidence": 0.85,
                    "context": {},
                    "valid_from": _iso(t0),
                }
            ]
            new_info = {
                "subject": subj,
                "predicate": pred,
                "object": langs[1],
                "source": {"name": "profile", "type": "user", "timestamp": _iso(t1)},
                "confidence": 0.85,
                "context": {},
                "valid_from": _iso(t1),
            }
            expected_action = "COEXIST"
            expected_current = langs[0]
            expected_historical = None
            expected_contradiction = False
            as_of_mid = None

        elif cat == "reject":
            v_old, v_new = rng.choice(py_pairs)
            t1 = t0 + timedelta(days=rng.randint(5, 60))
            subj, pred = srv, "uses_python_version"
            existing = [
                {
                    "subject": subj,
                    "predicate": pred,
                    "object": v_old,
                    "source": {"name": "prod_telemetry", "type": "system", "timestamp": _iso(t0)},
                    "confidence": 0.94,
                    "context": {},
                    "valid_from": _iso(t0),
                }
            ]
            new_info = {
                "subject": subj,
                "predicate": pred,
                "object": v_new,
                "source": {"name": f"anon_forum_{idx}", "type": "forum", "timestamp": _iso(t1)},
                "confidence": 0.40,
                "context": {},
                "valid_from": _iso(t1),
            }
            expected_action = "REJECT"
            expected_current = v_old
            expected_historical = None
            expected_contradiction = True
            as_of_mid = None

        elif cat == "duplicate":
            db = rng.choice(dbs)
            t1 = t0 + timedelta(days=rng.randint(1, 30))
            subj, pred = srv, "uses_database"
            existing = [
                {
                    "subject": subj,
                    "predicate": pred,
                    "object": db,
                    "source": {"name": "arch_doc", "type": "doc", "timestamp": _iso(t0)},
                    "confidence": 0.86,
                    "context": {},
                    "valid_from": _iso(t0),
                }
            ]
            new_info = {
                "subject": subj,
                "predicate": pred,
                "object": db,
                "source": {"name": "monitor_sys", "type": "system", "timestamp": _iso(t1)},
                "confidence": 0.90,
                "context": {},
                "valid_from": _iso(t1),
            }
            expected_action = "MERGE"
            expected_current = db
            expected_historical = None
            expected_contradiction = False
            as_of_mid = None

        elif cat == "dispute":
            db1, db2 = rng.sample(dbs, 2)
            t1 = t0 + timedelta(hours=rng.randint(1, 12))
            subj, pred = srv, "uses_database"
            existing = [
                {
                    "subject": subj,
                    "predicate": pred,
                    "object": db1,
                    "source": {"name": "team_a_slack", "type": "slack", "timestamp": _iso(t0)},
                    "confidence": 0.84,
                    "context": {},
                    "valid_from": _iso(t0),
                }
            ]
            new_info = {
                "subject": subj,
                "predicate": pred,
                "object": db2,
                "source": {"name": "team_b_slack", "type": "slack", "timestamp": _iso(t1)},
                "confidence": 0.84,
                "context": {},
                "valid_from": _iso(t1),
            }
            expected_action = "DISPUTE"
            expected_current = db1  # both disputed
            expected_historical = None
            expected_contradiction = True
            as_of_mid = None

        elif cat == "backfill":
            c_old, c_new = rng.sample(companies, 2)
            t_cur = t0 + timedelta(days=120)
            t_back = t0
            subj, pred = person, "works_at"
            existing = [
                {
                    "subject": subj,
                    "predicate": pred,
                    "object": c_new,
                    "source": {"name": "hr_doc", "type": "doc", "timestamp": _iso(t_cur)},
                    "confidence": 0.92,
                    "context": {},
                    "valid_from": _iso(t_cur),
                }
            ]
            new_info = {
                "subject": subj,
                "predicate": pred,
                "object": c_old,
                "source": {"name": "legacy_archive", "type": "doc", "timestamp": _iso(t_back)},
                "confidence": 0.88,
                "context": {},
                "valid_from": _iso(t_back),
                "intent_historical": True,
            }
            expected_action = "COEXIST"
            expected_current = c_new
            expected_historical = c_old
            expected_contradiction = True
            as_of_mid = _iso(t_back + timedelta(days=10))

        else:  # alias_replace (noisy phrasing / entity alias)
            v_old, v_new = rng.choice(py_pairs)
            t1 = t0 + timedelta(days=rng.randint(25, 250))
            alias = srv.lower().replace("-", " ") if rng.random() < 0.5 else f"srv {srv.split('-')[1].lower()}"
            subj, pred = srv, "uses_python_version"
            existing = [
                {
                    "subject": srv,
                    "predicate": pred,
                    "object": v_old,
                    "source": {"name": "infra_doc", "type": "doc", "timestamp": _iso(t0)},
                    "confidence": 0.89,
                    "context": {},
                    "valid_from": _iso(t0),
                }
            ]
            new_info = {
                "subject": alias,
                "predicate": pred,
                "object": v_new,
                "source": {"name": "ops_slack", "type": "slack", "timestamp": _iso(t1)},
                "confidence": 0.89,
                "context": {},
                "valid_from": _iso(t1),
                "intent_supersedes": True,
            }
            expected_action = "REPLACE"
            expected_current = v_new
            expected_historical = v_old
            expected_contradiction = True
            as_of_mid = _iso(t0 + timedelta(days=4))

        cases.append(
            {
                "id": f"syn_{idx:04d}",
                "split": split,
                "category": cat,
                "existing_facts": existing,
                "new_info": new_info,
                "expected_action": expected_action,
                "expected_current_answer": expected_current,
                "expected_historical_answer": expected_historical,
                "expected_contradiction": expected_contradiction,
                "query": {"subject": subj, "predicate": pred, "context": existing[0]["context"]},
                "as_of_query": as_of_mid,
            }
        )

    payload = {
        "metadata": {
            "seed": seed,
            "total_cases": len(cases),
            "splits": {
                "dev": sum(1 for c in cases if c["split"] == "dev"),
                "test": sum(1 for c in cases if c["split"] == "test"),
            },
            "provenance": "Synthetic template-generated conflict benchmark (offline, deterministic).",
        },
        "cases": cases,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return payload


if __name__ == "__main__":
    result = generate_synthetic_dataset()
    print(
        f"Generated {result['metadata']['total_cases']} synthetic cases "
        f"(dev={result['metadata']['splits']['dev']}, test={result['metadata']['splits']['test']})."
    )
