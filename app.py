"""Streamlit interactive UI for MemoryMesh: Conflict-Aware Long-Term AI Memory."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from eval.evaluate_conflicts import evaluate_conflicts_detailed
from eval.run_benchmark import run_all_benchmarks
from locomo_loader import load_locomo
from memorymesh import FactStatus, MemoryMesh, Source, SourceType
from memorymesh.graph import STATUS_COLORS
from memorymesh.temporal import detect_anomalies

ROOT_DIR = Path(__file__).resolve().parent
SCENARIOS_PATH = ROOT_DIR / "data" / "scenarios.json"
BENCHMARK_PATH = ROOT_DIR / "data" / "benchmark.json"
LOCOMO_PATH = ROOT_DIR / "data" / "locomo" / "locomo10.json"
REPORTS_DIR = ROOT_DIR / "reports"
DEFAULT_SAVE_PATH = ROOT_DIR / "memorymesh_snapshot.json"

ACTION_BADGE_COLORS = {
    "REPLACE": "#2563eb",
    "MODIFY": "#0891b2",
    "COEXIST": "#16a34a",
    "REJECT": "#b91c1c",
    "DISPUTE": "#ea580c",
    "MERGE": "#7c3aed",
}


def _init_state() -> None:
    if "mesh" not in st.session_state:
        st.session_state.mesh = MemoryMesh(
            use_embeddings=True, use_nli=True, use_llm=True
        )
    if "last_ingest" not in st.session_state:
        st.session_state.last_ingest = None
    if "bench_results" not in st.session_state:
        st.session_state.bench_results = None
    if "locomo_stats" not in st.session_state:
        st.session_state.locomo_stats = None


def _load_scenarios() -> list[dict]:
    if not SCENARIOS_PATH.exists():
        return []
    with SCENARIOS_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh).get("scenarios", [])


def _apply_scenario(scenario: dict) -> None:
    mesh = MemoryMesh(use_embeddings=True, use_nli=True, use_llm=True)
    for step in scenario.get("steps", []):
        src = Source.model_validate(step["source"])
        mesh.add_text(
            step["text"],
            source=src,
            confidence=float(step.get("confidence", 0.85)),
        )
    st.session_state.mesh = mesh
    st.session_state.last_ingest = None
    st.session_state.locomo_stats = None


def _load_saved_evaluations() -> dict | None:
    eval_json = REPORTS_DIR / "all_evaluations.json"
    if not eval_json.exists():
        return None
    with eval_json.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _render_matplotlib_graph(mesh: MemoryMesh, as_of: datetime | None) -> plt.Figure:
    import networkx as nx

    fig, ax = plt.subplots(figsize=(9, 5))
    g = mesh.graph.graph
    if g.number_of_nodes() == 0:
        ax.text(0.5, 0.5, "Memory graph is empty", ha="center", va="center")
        ax.axis("off")
        return fig

    pos = nx.spring_layout(g, seed=42)
    node_colors = [
        "#38bdf8" if g.nodes[n].get("kind") == "entity" else "#a78bfa"
        for n in g.nodes()
    ]
    labels = {n: g.nodes[n].get("label", n) for n in g.nodes()}
    nx.draw_networkx_nodes(g, pos, node_color=node_colors, node_size=650, ax=ax)
    nx.draw_networkx_labels(g, pos, labels=labels, font_size=8, ax=ax)

    for u, v, data in g.edges(data=True):
        if data.get("edge_type") == "FACT":
            st_val = FactStatus(data.get("status", "CURRENT"))
            color = STATUS_COLORS.get(st_val, "#64748b")
            style = "dashed" if st_val == FactStatus.REJECTED else "solid"
            ax.annotate(
                "",
                xy=pos[v],
                xytext=pos[u],
                arrowprops=dict(arrowstyle="->", color=color, linestyle=style, lw=1.6),
            )
    ax.set_title(f"Memory Graph ({'Current' if as_of is None else as_of.date().isoformat()})")
    ax.axis("off")
    fig.tight_layout()
    return fig


def main() -> None:
    st.set_page_config(
        page_title="MemoryMesh: Conflict-Aware AI Memory",
        page_icon="🧠",
        layout="wide",
    )
    _init_state()
    mesh: MemoryMesh = st.session_state.mesh

    st.title("MemoryMesh: Conflict-Aware Long-Term AI Memory")
    st.caption(
        "Offline-first bitemporal memory with conversational fact extraction, contradiction resolution, "
        "source trust, dependency propagation, and full provenance."
    )

    # --- Sidebar ---
    with st.sidebar:
        st.header("Workspace & Scenarios")
        scenarios = _load_scenarios()
        if scenarios:
            sc_map = {s["name"]: s for s in scenarios}
            chosen_sc = st.selectbox("Demo Scenario", list(sc_map.keys()))
            if st.button("Load Scenario", use_container_width=True):
                _apply_scenario(sc_map[chosen_sc])
                st.success(f"Loaded '{chosen_sc}'")
                st.rerun()

        if LOCOMO_PATH.exists():
            locomo_conv = st.selectbox(
                "LoCoMo Conversation",
                ["conv-26", "conv-30", "conv-41", "conv-42", "conv-43", "conv-44", "conv-47", "conv-48", "conv-49", "conv-50"],
            )
            if st.button("Ingest LoCoMo Conversation", use_container_width=True):
                m_loc = MemoryMesh(use_embeddings=True, use_nli=True, use_llm=True)
                stats = load_locomo(m_loc, dataset_path=LOCOMO_PATH, conversation_ids=[locomo_conv])
                st.session_state.mesh = m_loc
                st.session_state.locomo_stats = stats
                st.session_state.last_ingest = None
                st.success(f"Ingested {locomo_conv}: {stats['facts_added']} facts")
                st.rerun()

        col_r, col_s = st.columns(2)
        with col_r:
            if st.button("Reset Memory", use_container_width=True):
                st.session_state.mesh = MemoryMesh()
                st.session_state.last_ingest = None
                st.session_state.locomo_stats = None
                st.rerun()
        with col_s:
            if st.button("Save JSON", use_container_width=True):
                mesh.save(DEFAULT_SAVE_PATH)
                st.success(f"Saved {DEFAULT_SAVE_PATH.name}")

        save_path_str = st.text_input("JSON Snapshot Path", value=str(DEFAULT_SAVE_PATH))
        if st.button("Load JSON", use_container_width=True):
            p = Path(save_path_str)
            if p.exists():
                st.session_state.mesh = MemoryMesh.load(p)
                st.success("Loaded snapshot.")
                st.rerun()
            else:
                st.error(f"File not found: {p}")

        st.divider()
        st.header("Decision Policy Weights")
        w_rec = st.slider("Recency weight", 0.0, 1.0, float(mesh.weights.recency), 0.05)
        w_tru = st.slider("Source trust weight", 0.0, 1.0, float(mesh.weights.trust), 0.05)
        w_con = st.slider("Confidence weight", 0.0, 1.0, float(mesh.weights.confidence), 0.05)
        w_cor = st.slider("Corroboration weight", 0.0, 1.0, float(mesh.weights.corroboration), 0.05)
        mesh.set_weights(w_rec, w_tru, w_con, w_cor)

        st.divider()
        st.header("Trust Registry")
        for stype in SourceType:
            cur_t = mesh.trust.type_trust.get(stype, 0.5)
            new_t = st.slider(
                f"{stype.value} trust", 0.0, 1.0, float(cur_t), 0.05, key=f"trust_{stype.value}"
            )
            mesh.trust.set_type_trust(stype, new_t)

        with st.expander("Named Source Override"):
            ovr_name = st.text_input("Source name")
            ovr_score = st.slider("Override trust", 0.0, 1.0, 0.85, 0.05)
            if st.button("Apply Override") and ovr_name.strip():
                mesh.trust.set_source_trust(ovr_name.strip(), ovr_score)
                st.success(f"Set trust('{ovr_name}') = {ovr_score:.2f}")

    # --- 8 Required Tabs ---
    tabs = st.tabs(
        [
            "Dashboard",
            "Add Memory",
            "Ask Memory",
            "Memory Graph",
            "Timeline",
            "Conflict Resolution",
            "Provenance and Audit Log",
            "Benchmark and Evaluation",
        ]
    )

    # Tab 1: Dashboard
    with tabs[0]:
        st.subheader("System Overview")
        g_stats = mesh.graph.stats()
        sc = g_stats["status_counts"]
        n_conflicts = g_stats["edge_types"].get("CONFLICTS_WITH", 0)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Memories", g_stats["total_facts"])
        m2.metric("Current Memories", sc.get("CURRENT", 0))
        m3.metric("Historical Memories", sc.get("HISTORICAL", 0))
        m4.metric("Disputed Memories", sc.get("DISPUTED", 0))

        m5, m6, m7, m8 = st.columns(4)
        m5.metric("Rejected Memories", sc.get("REJECTED", 0))
        m6.metric("Needs Review", sc.get("NEEDS_REVIEW", 0))
        m7.metric("Conflicts (Edges)", n_conflicts)
        m8.metric("Entities", g_stats["entity_nodes"])

        all_facts = mesh.graph.all_facts()
        if all_facts:
            col_left, col_right = st.columns(2)
            with col_left:
                st.markdown("#### Facts by Predicate")
                pred_counts = Counter(f.predicate for f in all_facts)
                pred_df = pd.DataFrame(
                    [{"Predicate": k, "Count": v} for k, v in pred_counts.most_common(15)]
                )
                st.bar_chart(pred_df.set_index("Predicate"))

            with col_right:
                st.markdown("#### Recent Memories")
                rec_rows = [
                    {
                        "Subject": f.subject,
                        "Predicate": f.predicate,
                        "Object": f.object,
                        "Status": f.status.value,
                        "Source": f.source.name,
                        "Conf": f.confidence,
                    }
                    for f in reversed(all_facts[-10:])
                ]
                st.dataframe(pd.DataFrame(rec_rows), use_container_width=True)
        else:
            st.info(
                "Memory is currently empty. Load a demo scenario or ingest a LoCoMo conversation from the sidebar."
            )

        if st.session_state.locomo_stats:
            st.markdown("#### Last LoCoMo Ingestion Statistics")
            st.json(st.session_state.locomo_stats)

    # Tab 2: Add Memory
    with tabs[1]:
        st.subheader("Ingest New Information")
        c1, c2 = st.columns([2, 1])
        with c1:
            input_text = st.text_area(
                "Memory text (technical, HR, or conversational)",
                value="Server A migrated to Python 3.12",
                placeholder="e.g., Caroline: Last weekend I joined a mentorship program for LGBTQ youth.",
                height=100,
            )
            src_name = st.text_input("Source name", value="platform_slack")
        with c2:
            src_type = st.selectbox(
                "Source type", [t.value for t in SourceType], index=1
            )
            event_date = st.date_input("Event date", value=datetime(2026, 3, 1).date())
            recorded_date = st.date_input(
                "Recorded At",
                value=datetime.now(timezone.utc).date(),
            )
            conf_val = st.slider("Confidence", 0.0, 1.0, 0.88, 0.02)
            env_ctx = st.selectbox("Context (env)", ["auto", "prod", "staging", "dev", "test"])

        if st.button("Add to MemoryMesh", type="primary"):
            ts = datetime(event_date.year, event_date.month, event_date.day, 12, 0, tzinfo=timezone.utc)
            extra_ctx = None if env_ctx == "auto" else {"env": env_ctx}
            decs = mesh.add_text(
                input_text,
                source=src_name or "ui_user",
                source_type=src_type,
                timestamp=ts,
                recorded_at=datetime(
                    recorded_date.year,
                    recorded_date.month,
                    recorded_date.day,
                    12,
                    0,
                    tzinfo=timezone.utc,
                ),
                confidence=conf_val,
                context=extra_ctx,
            )
            st.session_state.last_ingest = (decs, input_text)

        if st.session_state.last_ingest:
            decs, orig_txt = st.session_state.last_ingest
            if not decs:
                st.warning(f"No structured facts extracted (likely greeting or filler): {orig_txt}")
            for dec in decs:
                fact = mesh.graph.get_fact(dec.fact_id)
                badge_color = ACTION_BADGE_COLORS.get(dec.action.value, "#475569")
                st.markdown(
                    f'<span style="background:{badge_color};color:white;padding:4px 10px;'
                    f'border-radius:6px;font-weight:700;">{dec.action.value}</span> '
                    f"**{dec.reason}**",
                    unsafe_allow_html=True,
                )
                col_a, col_b = st.columns(2)
                with col_a:
                    st.markdown("**Extracted / Resulting Fact**")
                    if fact:
                        st.json(
                            {
                                "id": fact.id,
                                "subject": fact.subject,
                                "predicate": fact.predicate,
                                "object": fact.object,
                                "status": fact.status.value,
                                "context": fact.context,
                                "metadata": fact.metadata,
                                "valid_from": str(fact.valid_from),
                                "valid_to": str(fact.valid_to),
                                "recorded_at": str(fact.recorded_at),
                                "source": fact.source.name,
                                "confidence": fact.confidence,
                            }
                        )
                with col_b:
                    st.markdown("**Contradiction Report & Score Breakdown**")
                    if dec.conflict_report:
                        st.json(dec.conflict_report.model_dump(mode="json"))
                    if dec.score_breakdown:
                        st.json(dec.score_breakdown.model_dump(mode="json"))

    # Tab 3: Ask Memory
    with tabs[2]:
        st.subheader("Context-Aware & Temporal Question Answering")
        q_text = st.text_input(
            "Ask a question",
            value="What Python does Server A use now?",
        )

        qc1, qc2, qc3 = st.columns([1.5, 1.5, 1])
        with qc1:
            q_ctx = st.selectbox(
                "Context filter",
                ["auto", "prod", "staging", "dev", "test"],
            )
        with qc2:
            time_mode = st.radio(
                "Temporal mode",
                ["Current", "As-Of", "As-Known-At"],
                horizontal=True,
            )
        with qc3:
            inc_hist = st.checkbox("Include historical", value=False)

        q_asof = None
        q_known = None
        if time_mode == "As-Of":
            q_asof = st.date_input("Select valid date", value=datetime(2025, 6, 1).date())
        elif time_mode == "As-Known-At":
            q_known = st.date_input("Select belief date", value=datetime(2026, 2, 1).date())

        if st.button("Query MemoryMesh", type="primary"):
            as_of_value = (
                datetime(q_asof.year, q_asof.month, q_asof.day, 23, 59, 59, tzinfo=timezone.utc)
                if time_mode == "As-Of" and q_asof
                else None
            )
            known_at_value = (
                datetime(q_known.year, q_known.month, q_known.day, 23, 59, 59, tzinfo=timezone.utc)
                if time_mode == "As-Known-At" and q_known
                else None
            )

            res = mesh.query(
                query_text=q_text,
                as_of=as_of_value,
                as_known_at=known_at_value,
                context=None if q_ctx == "auto" else {"env": q_ctx},
                include_history=inc_hist,
            )

            st.success(res.answer)

            if res.facts:
                top_item = res.facts[0]
                mc1, mc2, mc3 = st.columns(3)
                mc1.metric("Top Confidence", f"{top_item.fact.confidence:.2f}")
                mc2.metric("Temporal Mode", time_mode)
                mc3.metric("Supporting Facts", len(res.facts))

                st.markdown("### Supporting Facts & Source Attribution")
                memory_rows = []
                for item in res.facts:
                    fact = item.fact
                    memory_rows.append({
                        "Subject": fact.subject,
                        "Predicate": fact.predicate,
                        "Object": fact.object,
                        "Status": fact.status.value,
                        "Confidence": fact.confidence,
                        "Relevance": item.relevance,
                        "Rank Score": item.rank_score,
                        "Source": f"{fact.source.name} ({fact.source.type.value})",
                        "Dialogue ID": fact.metadata.get("dialogue_id", ""),
                        "Valid From": str(fact.valid_from),
                        "Valid To": str(fact.valid_to),
                    })
                st.dataframe(pd.DataFrame(memory_rows), use_container_width=True)
            else:
                st.info("No supporting memories found for this question.")

            for warning in res.warnings:
                st.warning(warning)

            if res.provenance:
                st.markdown("### Provenance Trail")
                for provenance_item in res.provenance:
                    st.write(f"- {provenance_item}")

    # Tab 4: Memory Graph
    with tabs[3]:
        st.subheader("Interactive Memory Graph")
        g_stats = mesh.graph.stats()
        st.caption(
            f"Nodes: {g_stats['total_nodes']} ({g_stats['entity_nodes']} entities, {g_stats['value_nodes']} values) | "
            f"Edges: {g_stats['total_edges']} | Orphans: {g_stats['orphan_nodes']} | "
            "Legend: Green = CURRENT | Grey = HISTORICAL | Red = DISPUTED | Dark Red Dashed = REJECTED | Orange = NEEDS_REVIEW"
        )
        facts = mesh.graph.all_facts()
        use_time_slider = st.checkbox("Enable As-Of Time Slider", value=False)
        as_of_dt = None
        if use_time_slider and facts:
            dates = sorted({(f.valid_from or f.recorded_at).date() for f in facts})
            min_d = dates[0]
            max_d = max(dates[-1], datetime.now(timezone.utc).date())
            if min_d >= max_d:
                min_d = min_d - timedelta(days=1)
                max_d = max_d + timedelta(days=1)
            chosen_d = st.slider("View graph as-of date", min_value=min_d, max_value=max_d, value=max_d)
            as_of_dt = datetime(chosen_d.year, chosen_d.month, chosen_d.day, 23, 59, tzinfo=timezone.utc)

        if not facts:
            st.info("No facts in memory yet. Load a scenario from the sidebar or add a memory.")
        elif len(facts) > 180:
            st.info(f"Large graph ({len(facts)} facts): showing Matplotlib summary view for responsiveness.")
            st.pyplot(_render_matplotlib_graph(mesh, as_of_dt))
        else:
            try:
                html_str = mesh.graph.to_pyvis_html(as_of=as_of_dt, height="520px")
                components.html(html_str, height=540, scrolling=True)
            except Exception as exc:
                st.warning(f"PyVis render fallback to Matplotlib ({exc})")
                st.pyplot(_render_matplotlib_graph(mesh, as_of_dt))

    # Tab 5: Timeline
    with tabs[4]:
        st.subheader("Bitemporal Validity Timeline")
        all_f = mesh.graph.all_facts()
        subjects = sorted({f.subject for f in all_f})
        if not subjects:
            st.info("No facts to display on timeline.")
        else:
            sel_subj = st.selectbox("Subject", subjects)
            preds = sorted({f.predicate for f in all_f if f.subject == sel_subj})
            sel_pred = st.selectbox("Predicate", ["(all)"] + preds)
            entries = mesh.timeline(
                sel_subj,
                predicate=None if sel_pred == "(all)" else sel_pred,
                include_rejected=True,
            )
            if entries:
                fig, ax = plt.subplots(figsize=(9, max(2.8, 0.65 * len(entries))))
                now_dt = datetime.now(timezone.utc)
                for idx, ent in enumerate(entries):
                    start = ent.valid_from or ent.recorded_at
                    end = ent.valid_to or now_dt
                    if end <= start:
                        end = start
                    color = STATUS_COLORS.get(ent.status, "#64748b")
                    width_days = max(1.0, (end - start).total_seconds() / 86400.0)
                    ax.barh(idx, width_days, left=mdates.date2num(start), color=color, alpha=0.88, height=0.55)
                    ax.text(
                        mdates.date2num(start),
                        idx,
                        f" {ent.object} ({ent.status.value})",
                        va="center",
                        ha="left",
                        fontsize=8,
                        color="#0f172a" if ent.status != FactStatus.REJECTED else "#ffffff",
                    )
                ax.xaxis_date()
                ax.set_yticks(range(len(entries)))
                ax.set_yticklabels([f"{e.predicate}" for e in entries], fontsize=8)
                ax.set_title(f"Timeline for {sel_subj}")
                ax.grid(axis="x", linestyle="--", alpha=0.3)
                fig.tight_layout()
                st.pyplot(fig)

                anoms = detect_anomalies(entries)
                for an in anoms:
                    st.warning(f"Timeline {an.kind}: {an.description}")

                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "fact_id": e.fact_id[:8],
                                "predicate": e.predicate,
                                "object": e.object,
                                "status": e.status.value,
                                "context": str(e.context),
                                "valid_from": e.valid_from.isoformat() if e.valid_from else None,
                                "valid_to": e.valid_to.isoformat() if e.valid_to else None,
                                "source": f"{e.source_name} ({e.source_type})",
                            }
                            for e in entries
                        ]
                    ),
                    use_container_width=True,
                )

    # Tab 6: Conflict Resolution
    with tabs[5]:
        st.subheader("Conflict Resolution & Dependency Review")
        all_f = mesh.graph.all_facts()
        disputed = [f for f in all_f if f.status == FactStatus.DISPUTED]
        rejected = [f for f in all_f if f.status == FactStatus.REJECTED]
        needs_rev = [f for f in all_f if f.status == FactStatus.NEEDS_REVIEW]
        superseded = [f for f in all_f if f.status == FactStatus.HISTORICAL and f.superseded_by]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Disputed", len(disputed))
        c2.metric("Rejected", len(rejected))
        c3.metric("Superseded (Historical)", len(superseded))
        c4.metric("Needs Review (Dependencies)", len(needs_rev))

        if disputed:
            st.markdown("#### Disputed Memories")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "ID": f.id[:8],
                            "Subject": f.subject,
                            "Predicate": f.predicate,
                            "Claim": f.object,
                            "Source": f"{f.source.name} ({f.source.type.value})",
                            "Confidence": f.confidence,
                            "Valid From": str(f.valid_from),
                        }
                        for f in disputed
                    ]
                ),
                use_container_width=True,
            )

        if rejected:
            st.markdown("#### Rejected Memories (Auditable, Excluded from Retrieval)")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "ID": f.id[:8],
                            "Subject": f.subject,
                            "Predicate": f.predicate,
                            "Rejected Value": f.object,
                            "Source": f"{f.source.name} ({f.source.type.value})",
                            "Reason": f.review_reason or "",
                        }
                        for f in rejected
                    ]
                ),
                use_container_width=True,
            )

        if needs_rev:
            st.markdown("#### Dependent Memories Flagged NEEDS_REVIEW")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "ID": f.id[:8],
                            "Subject": f.subject,
                            "Predicate": f.predicate,
                            "Object": f.object,
                            "Review Reason": f.review_reason or "",
                        }
                        for f in needs_rev
                    ]
                ),
                use_container_width=True,
            )

        if superseded:
            st.markdown("#### Supersession Chains (REPLACE / MODIFY)")
            by_id = {f.id: f for f in all_f}
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Subject": f.subject,
                            "Predicate": f.predicate,
                            "Old Value": f.object,
                            "New Value": by_id[f.superseded_by].object if f.superseded_by in by_id else "",
                            "Valid Until": str(f.valid_to),
                        }
                        for f in superseded
                    ]
                ),
                use_container_width=True,
            )

        if not (disputed or rejected or needs_rev or superseded):
            st.info("No active conflicts, rejections, or dependency reviews in current memory.")

    # Tab 7: Provenance and Audit Log
    with tabs[6]:
        st.subheader("Provenance Audit Log & Fact Explanation")
        events = mesh.provenance.all_events()
        if not events:
            st.info("Audit log is empty.")
        else:
            actions = sorted({e.action for e in events})
            sel_acts = st.multiselect("Filter by action", actions, default=actions)
            rows = [
                {
                    "timestamp": e.timestamp.isoformat(),
                    "action": e.action,
                    "fact_id": e.fact_id,
                    "target_fact_id": e.target_fact_id or "",
                    "actor": e.actor,
                    "source_type": e.source_type,
                    "reason": e.reason,
                }
                for e in events
                if e.action in sel_acts
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

            fact_opts = {
                f"{f.subject} | {f.predicate} = {f.object} [{f.status.value}] ({f.id[:8]})": f.id
                for f in mesh.graph.all_facts()
            }
            if fact_opts:
                chosen_label = st.selectbox("Explain Fact", list(fact_opts.keys()))
                exp = mesh.explain(fact_opts[chosen_label])
                st.info(exp["summary"])
                st.json(exp)

    # Tab 8: Benchmark and Evaluation
    with tabs[7]:
        st.subheader("Measured Evaluation & Baseline Comparison")
        saved_eval = _load_saved_evaluations()

        if saved_eval is not None:
            st.markdown("### Saved Held-Out Evaluation Suite (`reports/all_evaluations.json`)")
            ext_test = saved_eval["extraction"]["test"]["gold_benchmark"]
            qa_test = saved_eval["qa"]["test"]
            ret_test = saved_eval["retrieval"]["test"]
            conflicts = saved_eval["conflicts"]

            st.markdown("#### 1. Fact Extraction (Curated Gold Benchmark)")
            st.dataframe(pd.DataFrame(ext_test), use_container_width=True)

            st.markdown("#### 2. LoCoMo Held-Out Test Split — QA Performance & Category Breakdown")
            st.dataframe(pd.DataFrame(qa_test), use_container_width=True)

            st.markdown("#### 3. LoCoMo Held-Out Test Split — Retrieval Metrics")
            st.dataframe(pd.DataFrame(ret_test), use_container_width=True)

            st.markdown("#### 4. Conflict Resolution — Per-Class Precision, Recall, F1 & Confusion Matrix")
            syn_test = conflicts["synthetic_test"]
            per_cls_rows = [
                {"Action": act, **m} for act, m in syn_test["memorymesh"]["per_class"].items()
            ]
            c_left, c_right = st.columns(2)
            with c_left:
                st.dataframe(pd.DataFrame(per_cls_rows), use_container_width=True)
            with c_right:
                cm_df = pd.DataFrame(
                    syn_test["confusion_matrix"],
                    index=syn_test["labels"],
                    columns=syn_test["labels"],
                )
                st.markdown("**Confusion Matrix (Synthetic Held-out Test, n=1,575)**")
                st.dataframe(cm_df, use_container_width=True)

            # Download buttons for CSVs and Report
            st.markdown("#### Download Evaluation Artifacts")
            d1, d2, d3, d4 = st.columns(4)
            for col_btn, fname, label in (
                (d1, "summary_metrics.csv", "Download Summary CSV"),
                (d2, "qa_comparison.csv", "Download QA CSV"),
                (d3, "retrieval_comparison.csv", "Download Retrieval CSV"),
                (d4, "EVALUATION_REPORT.md", "Download Report MD"),
            ):
                fpath = REPORTS_DIR / fname
                if fpath.exists():
                    col_btn.download_button(
                        label=label,
                        data=fpath.read_bytes(),
                        file_name=fname,
                        mime="text/csv" if fname.endswith(".csv") else "text/markdown",
                    )

            img_col1, img_col2 = st.columns(2)
            if (REPORTS_DIR / "locomo_qa_retrieval.png").exists():
                img_col1.image(str(REPORTS_DIR / "locomo_qa_retrieval.png"), caption="LoCoMo Held-Out Test Comparison")
            if (REPORTS_DIR / "confusion_matrix.png").exists():
                img_col2.image(str(REPORTS_DIR / "confusion_matrix.png"), caption="Conflict Decision Confusion Matrix")
        else:
            st.info("No saved `reports/all_evaluations.json` found yet. Run `python -m eval.run_all_evaluations` or use the live buttons below.")

        st.divider()
        st.markdown("### Run Live Conflict Benchmark")
        bc1, bc2 = st.columns(2)
        with bc1:
            if st.button("Run Curated Benchmark (72 cases)", type="primary"):
                with BENCHMARK_PATH.open("r", encoding="utf-8") as fh:
                    cases = json.load(fh)["cases"]
                st.session_state.bench_results = {
                    "mode": "curated",
                    "curated": evaluate_conflicts_detailed(cases, "Curated (benchmark.json)"),
                }
        with bc2:
            if st.button("Run Full Conflict + Wikidata Suite"):
                with st.spinner("Running Curated + Synthetic + Wikidata benchmarks..."):
                    st.session_state.bench_results = {
                        "mode": "full",
                        **run_all_benchmarks(save_outputs=True),
                    }

        if st.session_state.bench_results:
            res_obj = st.session_state.bench_results
            cur = res_obj["curated"]
            df = pd.DataFrame(
                [
                    {
                        "System": "MemoryMesh",
                        "Decision Accuracy": f"{cur['memorymesh']['decision_accuracy']:.1%}",
                        "Contradiction F1": f"{cur['memorymesh']['contradiction_f1']:.3f}",
                    },
                    {
                        "System": "NaiveRAG (Append-Only)",
                        "Decision Accuracy": f"{cur['naive_rag']['decision_accuracy']:.1%}",
                        "Contradiction F1": f"{cur['naive_rag']['contradiction_f1']:.3f}",
                    },
                ]
            )
            st.table(df)


if __name__ == "__main__":
    main()
