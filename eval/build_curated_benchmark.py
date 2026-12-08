"""Builds the curated >=60-case benchmark at data/benchmark.json."""

from __future__ import annotations

import json
from pathlib import Path

BENCHMARK_PATH = Path(__file__).resolve().parent.parent / "data" / "benchmark.json"


def build_curated_benchmark() -> dict:
    cases: list[dict] = []

    def add_case(
        cid: str,
        category: str,
        existing_facts: list[dict],
        new_info: dict,
        expected_action: str,
        expected_current_answer: str,
        expected_historical_answer: str | None,
        expected_contradiction: bool,
        query: dict,
        as_of_query: str | None = None,
    ) -> None:
        cases.append(
            {
                "id": cid,
                "category": category,
                "existing_facts": existing_facts,
                "new_info": new_info,
                "expected_action": expected_action,
                "expected_current_answer": expected_current_answer,
                "expected_historical_answer": expected_historical_answer,
                "expected_contradiction": expected_contradiction,
                "query": query,
                "as_of_query": as_of_query,
            }
        )

    # 1. REPLACE cases (10 cases, mix of text and structured)
    replace_specs = [
        ("Server A", "uses_python_version", "3.10", "3.12", "Server A uses Python 3.10", "Server A migrated to Python 3.12", "2024-01-15T09:00:00Z", "2026-03-01T10:00:00Z", "2025-06-01T00:00:00Z"),
        ("Alice", "works_at", "Acme", "Globex", "Alice works at Acme", "Alice now works at Globex", "2023-05-01T09:00:00Z", "2025-04-01T09:00:00Z", "2024-06-01T00:00:00Z"),
        ("Alice", "lives_in", "Chicago", "Berlin", "Alice lives in Chicago", "Alice moved to Berlin", "2023-05-01T09:00:00Z", "2025-05-01T09:00:00Z", "2024-06-01T00:00:00Z"),
        ("Gateway-1", "runs_on_os", "Ubuntu 20.04", "Ubuntu 24.04", "Gateway-1 runs Ubuntu 20.04", "Gateway-1 upgraded to Ubuntu 24.04", "2022-02-01T09:00:00Z", "2025-02-01T09:00:00Z", "2023-06-01T00:00:00Z"),
        ("BillingSvc", "uses_database", "MySQL 8.0", "PostgreSQL 15", "BillingSvc uses MySQL 8.0", "BillingSvc migrated to PostgreSQL 15", "2023-01-01T09:00:00Z", "2025-03-01T09:00:00Z", "2024-01-01T00:00:00Z"),
        ("AuthSvc", "has_port", "8080", "8443", None, None, "2023-06-01T09:00:00Z", "2025-01-15T09:00:00Z", "2024-06-01T00:00:00Z"),
        ("OrdersDB", "owned_by", "CoreInfra", "Payments", None, None, "2023-01-10T09:00:00Z", "2025-06-01T09:00:00Z", "2024-06-01T00:00:00Z"),
        ("CacheNode", "status", "active", "deprecated", "CacheNode is active", "CacheNode is deprecated", "2023-03-01T09:00:00Z", "2025-07-01T09:00:00Z", "2024-06-01T00:00:00Z"),
        ("Bob", "works_at", "Initech", "Hooli", "Bob works at Initech", "Bob now works at Hooli", "2022-09-01T09:00:00Z", "2025-08-01T09:00:00Z", "2024-01-01T00:00:00Z"),
        ("SearchAPI", "hosted_in_region", "us-east-1", "eu-west-1", None, None, "2023-04-01T09:00:00Z", "2025-09-01T09:00:00Z", "2024-06-01T00:00:00Z"),
    ]
    for i, (subj, pred, v_old, v_new, t_old, t_new, d0, d1, d_mid) in enumerate(replace_specs, 1):
        old_item = {
            "subject": subj, "predicate": pred, "object": v_old,
            "source": {"name": "doc_repo", "type": "doc", "timestamp": d0},
            "confidence": 0.90, "context": {}, "valid_from": d0,
        }
        if t_old:
            old_item["text"] = t_old
        new_item = {
            "subject": subj, "predicate": pred, "object": v_new,
            "source": {"name": "eng_slack", "type": "slack", "timestamp": d1},
            "confidence": 0.89, "context": {}, "valid_from": d1, "intent_supersedes": True,
        }
        if t_new:
            new_item["text"] = t_new
        add_case(
            f"cur_replace_{i:02d}", "replace", [old_item], new_item,
            "REPLACE", v_new, v_old, True,
            {"subject": subj, "predicate": pred, "context": {}},
            as_of_query=d_mid,
        )

    # 2. MODIFY (refinement) cases (9 cases)
    modify_specs = [
        ("Server A", "uses_python_version", "3.12", "3.12.1", "Server A uses Python 3.12", "Python 3.12.1 is installed on Server A"),
        ("Server B", "uses_python_version", "3.11", "3.11.8", "Server B uses Python 3.11", "Python 3.11.8 is installed on Server B"),
        ("Worker-1", "uses_python_version", "3.10", "3.10.14", None, None),
        ("CoreDB", "uses_database", "PostgreSQL 15", "PostgreSQL 15.4", None, None),
        ("WebHost", "runs_on_os", "Ubuntu 22", "Ubuntu 22.04", None, None),
        ("Edge-1", "hosted_in_region", "us-east", "us-east-1", None, None),
        ("Edge-2", "hosted_in_region", "eu-west", "eu-west-2", None, None),
        ("Edge-3", "hosted_in_region", "ap-south", "ap-south-1", None, None),
        ("MLNode", "uses_python_version", "3.13", "3.13.1", "MLNode uses Python 3.13", "Python 3.13.1 is installed on MLNode"),
    ]
    for i, (subj, pred, v_old, v_new, t_old, t_new) in enumerate(modify_specs, 1):
        old_item = {
            "subject": subj, "predicate": pred, "object": v_old,
            "source": {"name": "ops_doc", "type": "doc", "timestamp": "2025-01-10T09:00:00Z"},
            "confidence": 0.88, "context": {}, "valid_from": "2025-01-10T09:00:00Z",
        }
        if t_old:
            old_item["text"] = t_old
        new_item = {
            "subject": subj, "predicate": pred, "object": v_new,
            "source": {"name": "deploy_agent", "type": "system", "timestamp": "2025-03-10T09:00:00Z"},
            "confidence": 0.93, "context": {}, "valid_from": "2025-03-10T09:00:00Z",
        }
        if t_new:
            new_item["text"] = t_new
        add_case(
            f"cur_modify_{i:02d}", "modify", [old_item], new_item,
            "MODIFY", v_new, v_old, True,
            {"subject": subj, "predicate": pred, "context": {}},
            as_of_query="2025-02-01T00:00:00Z",
        )

    # 3. COEXIST (context isolation & multi-cardinality) cases (10 cases)
    coexist_ctx_specs = [
        ("Server A", "uses_python_version", "3.12", {"env": "prod"}, "3.11", {"env": "staging"}, "Server A uses Python 3.12", "Staging Server A runs Python 3.11"),
        ("Server B", "uses_database", "PostgreSQL 15", {"env": "prod"}, "SQLite", {"env": "dev"}, None, None),
        ("AuthAPI", "has_port", "443", {"env": "prod"}, "8080", {"env": "test"}, None, None),
        ("BillingAPI", "hosted_in_region", "us-east-1", {"env": "prod"}, "us-west-2", {"env": "staging"}, None, None),
        ("Worker-2", "runs_on_os", "Ubuntu 22.04", {"env": "prod"}, "Alpine 3.19", {"env": "dev"}, None, None),
        ("Alice", "works_at", "Acme", {"role_type": "full_time"}, "OpenSourceLab", {"role_type": "advisor"}, None, None),
    ]
    for i, (subj, pred, v1, c1, v2, c2, t1, t2) in enumerate(coexist_ctx_specs, 1):
        old_item = {
            "subject": subj, "predicate": pred, "object": v1,
            "source": {"name": "prod_doc", "type": "doc", "timestamp": "2025-01-01T09:00:00Z"},
            "confidence": 0.90, "context": c1, "valid_from": "2025-01-01T09:00:00Z",
        }
        if t1:
            old_item["text"] = t1
        new_item = {
            "subject": subj, "predicate": pred, "object": v2,
            "source": {"name": "dev_email", "type": "email", "timestamp": "2025-02-01T09:00:00Z"},
            "confidence": 0.88, "context": c2, "valid_from": "2025-02-01T09:00:00Z",
        }
        if t2:
            new_item["text"] = t2
        add_case(
            f"cur_coexist_ctx_{i:02d}", "coexist", [old_item], new_item,
            "COEXIST", v1, None, False,
            {"subject": subj, "predicate": pred, "context": c1},
        )

    coexist_multi_specs = [
        ("Alice", "knows_language", "Python", "Rust"),
        ("Bob", "knows_language", "Go", "TypeScript"),
        ("App X", "depends_on", "Server A", "CoreDB"),
        ("Gateway-1", "uses_package", "fastapi 0.115", "pydantic 2.10"),
    ]
    for i, (subj, pred, v1, v2) in enumerate(coexist_multi_specs, 1):
        add_case(
            f"cur_coexist_multi_{i:02d}", "coexist",
            [{"subject": subj, "predicate": pred, "object": v1, "source": {"name": "doc", "type": "doc", "timestamp": "2025-01-01T09:00:00Z"}, "confidence": 0.90, "context": {}, "valid_from": "2025-01-01T09:00:00Z"}],
            {"subject": subj, "predicate": pred, "object": v2, "source": {"name": "doc", "type": "doc", "timestamp": "2025-02-01T09:00:00Z"}, "confidence": 0.90, "context": {}, "valid_from": "2025-02-01T09:00:00Z"},
            "COEXIST", v1, None, False,
            {"subject": subj, "predicate": pred, "context": {}},
        )

    # 4. REJECT (low-trust) cases (9 cases)
    reject_specs = [
        ("Server A", "uses_python_version", "3.12", "3.9", "Server A uses Python 3.12", "Server A uses Python 3.9"),
        ("CoreDB", "uses_database", "PostgreSQL 15", "MongoDB 4", None, None),
        ("Alice", "works_at", "Globex", "Initech", "Alice works at Globex", "Alice works at Initech"),
        ("Gateway-1", "has_port", "443", "22", None, None),
        ("BillingSvc", "owned_by", "Payments", "TempInterns", None, None),
        ("ProdAPI", "hosted_in_region", "us-east-1", "ap-northeast-1", None, None),
        ("Worker-1", "runs_on_os", "Ubuntu 24.04", "Windows 98", None, None),
        ("AuthSvc", "status", "active", "offline", None, None),
        ("Carol", "lives_in", "Zurich", "Mars", None, None),
    ]
    for i, (subj, pred, v_old, v_bad, t_old, t_bad) in enumerate(reject_specs, 1):
        old_item = {
            "subject": subj, "predicate": pred, "object": v_old,
            "source": {"name": "official_system", "type": "system", "timestamp": "2025-03-01T09:00:00Z"},
            "confidence": 0.95, "context": {}, "valid_from": "2025-03-01T09:00:00Z",
        }
        if t_old:
            old_item["text"] = t_old
        new_item = {
            "subject": subj, "predicate": pred, "object": v_bad,
            "source": {"name": f"anon_forum_{i}", "type": "forum", "timestamp": "2025-03-20T09:00:00Z"},
            "confidence": 0.40, "context": {}, "valid_from": "2025-03-20T09:00:00Z",
        }
        if t_bad:
            new_item["text"] = t_bad
        add_case(
            f"cur_reject_{i:02d}", "reject", [old_item], new_item,
            "REJECT", v_old, None, True,
            {"subject": subj, "predicate": pred, "context": {}},
        )

    # 5. DUPLICATE / MERGE cases (8 cases)
    dup_specs = [
        ("Server A", "uses_python_version", "3.12.1", "3.12.1"),
        ("CoreDB", "uses_database", "PostgreSQL 15", "PostgreSQL 15"),
        ("Alice", "works_at", "Globex", "Globex"),
        ("Gateway-1", "has_port", "8443", "8443"),
        ("Edge-1", "hosted_in_region", "us-east-1", "us-east-1"),
        ("Carol", "lives_in", "San Francisco", "SF"),
        ("AnalyticsDB", "uses_database", "PostgreSQL", "Postgres"),
        ("Alice", "knows_language", "JavaScript", "JS"),
    ]
    for i, (subj, pred, v1, v2) in enumerate(dup_specs, 1):
        add_case(
            f"cur_dup_{i:02d}", "duplicate",
            [{"subject": subj, "predicate": pred, "object": v1, "source": {"name": "doc_1", "type": "doc", "timestamp": "2025-03-01T09:00:00Z"}, "confidence": 0.88, "context": {}, "valid_from": "2025-03-01T09:00:00Z"}],
            {"subject": subj, "predicate": pred, "object": v2, "source": {"name": "sys_monitor", "type": "system", "timestamp": "2025-03-05T09:00:00Z"}, "confidence": 0.90, "context": {}, "valid_from": "2025-03-05T09:00:00Z"},
            "MERGE", v1, None, False,
            {"subject": subj, "predicate": pred, "context": {}},
        )

    # 6. DISPUTE cases (8 cases)
    dispute_specs = [
        ("Server A", "uses_database", "PostgreSQL 15", "MySQL 8.0"),
        ("AuthSvc", "has_port", "8080", "9090"),
        ("Worker-5", "runs_on_os", "Ubuntu 22.04", "Debian 12"),
        ("OrdersAPI", "owned_by", "Platform", "Payments"),
        ("Dave", "works_at", "Acme", "Globex"),
        ("Eve", "lives_in", "London", "Paris"),
        ("Cache-1", "status", "healthy", "degraded"),
        ("IngestSvc", "hosted_in_region", "us-east-1", "us-west-2"),
    ]
    for i, (subj, pred, v1, v2) in enumerate(dispute_specs, 1):
        add_case(
            f"cur_dispute_{i:02d}", "dispute",
            [{"subject": subj, "predicate": pred, "object": v1, "source": {"name": "team_alpha", "type": "slack", "timestamp": "2025-04-10T10:00:00Z"}, "confidence": 0.85, "context": {}, "valid_from": "2025-04-10T10:00:00Z"}],
            {"subject": subj, "predicate": pred, "object": v2, "source": {"name": "team_beta", "type": "slack", "timestamp": "2025-04-10T11:00:00Z"}, "confidence": 0.85, "context": {}, "valid_from": "2025-04-10T11:00:00Z"},
            "DISPUTE", v1, None, True,
            {"subject": subj, "predicate": pred, "context": {}},
        )

    # 7. BACKFILLED-HISTORY cases (9 cases)
    backfill_specs = [
        ("Server A", "uses_python_version", "3.12", "3.8"),
        ("Alice", "works_at", "Globex", "StartupZero"),
        ("Alice", "lives_in", "Berlin", "Boston"),
        ("CoreDB", "uses_database", "PostgreSQL 15", "SQLite"),
        ("Gateway-1", "runs_on_os", "Ubuntu 24.04", "CentOS 7"),
        ("AuthSvc", "has_port", "8443", "80"),
        ("BillingSvc", "owned_by", "Payments", "Founders"),
        ("SearchAPI", "hosted_in_region", "eu-west-1", "us-east-1"),
        ("Frank", "works_at", "Stark", "Oscorp"),
    ]
    for i, (subj, pred, v_cur, v_old) in enumerate(backfill_specs, 1):
        add_case(
            f"cur_backfill_{i:02d}", "backfill",
            [{"subject": subj, "predicate": pred, "object": v_cur, "source": {"name": "current_doc", "type": "doc", "timestamp": "2025-06-01T09:00:00Z"}, "confidence": 0.92, "context": {}, "valid_from": "2025-06-01T09:00:00Z"}],
            {"subject": subj, "predicate": pred, "object": v_old, "source": {"name": "archive_doc", "type": "doc", "timestamp": "2022-03-01T09:00:00Z"}, "confidence": 0.88, "context": {}, "valid_from": "2022-03-01T09:00:00Z", "intent_historical": True},
            "COEXIST", v_cur, v_old, True,
            {"subject": subj, "predicate": pred, "context": {}},
            as_of_query="2023-01-01T00:00:00Z",
        )

    # 8. PARAPHRASE / ENTITY-ALIAS cases (9 cases)
    alias_specs = [
        ("Server A", "server-a", "uses_python_version", "3.10", "3.12", "REPLACE"),
        ("Server A", "srv a", "uses_python_version", "3.10", "3.12", "REPLACE"),
        ("Database-1", "db 1", "runs_on_os", "Ubuntu 20.04", "Ubuntu 22.04", "REPLACE"),
        ("Server B", "srv-b", "uses_python_version", "3.11", "3.11.5", "MODIFY"),
        ("Service Alpha", "svc alpha", "has_port", "8000", "8443", "REPLACE"),
        ("Server C", "server_c", "uses_database", "MySQL 8.0", "MySQL 8.0", "MERGE"),
        ("App Main", "application main", "owned_by", "Core", "Platform", "REPLACE"),
        ("Server D", "srv_d", "hosted_in_region", "us-east", "us-east-1", "MODIFY"),
        ("Server E", "server-e", "status", "active", "active", "MERGE"),
    ]
    for i, (s1, s2, pred, v1, v2, exp_act) in enumerate(alias_specs, 1):
        is_contra = exp_act in {"REPLACE", "MODIFY"}
        add_case(
            f"cur_alias_{i:02d}", "alias_paraphrase",
            [{"subject": s1, "predicate": pred, "object": v1, "source": {"name": "doc_main", "type": "doc", "timestamp": "2024-02-01T09:00:00Z"}, "confidence": 0.89, "context": {}, "valid_from": "2024-02-01T09:00:00Z"}],
            {"subject": s2, "predicate": pred, "object": v2, "source": {"name": "ops_slack", "type": "slack", "timestamp": "2025-04-01T09:00:00Z"}, "confidence": 0.90, "context": {}, "valid_from": "2025-04-01T09:00:00Z", "intent_supersedes": exp_act == "REPLACE"},
            exp_act, v2, v1 if is_contra else None, is_contra,
            {"subject": s1, "predicate": pred, "context": {}},
            as_of_query="2024-06-01T00:00:00Z" if is_contra else None,
        )

    payload = {
        "metadata": {
            "total_cases": len(cases),
            "provenance": "Curated conflict-resolution benchmark covering 8 categories (offline, deterministic).",
        },
        "cases": cases,
    }
    BENCHMARK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with BENCHMARK_PATH.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return payload


if __name__ == "__main__":
    out = build_curated_benchmark()
    print(f"Generated {out['metadata']['total_cases']} curated benchmark cases at {BENCHMARK_PATH}")
