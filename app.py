"""Streamlit interactive UI for MemoryMesh: Conflict-Aware Long-Term AI Memory."""

from __future__ import annotations

import json
from datetime import datetime, timezone, timedelta
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from eval.run_benchmark import evaluate_conflict_cases, run_all_benchmarks
from memorymesh import FactStatus, MemoryMesh, Source, SourceType
from memorymesh.graph import STATUS_COLORS
from memorymesh.temporal import detect_anomalies

ROOT_DIR = Path(__file__).resolve().parent
SCENARIOS_PATH = ROOT_DIR / "data" / "scenarios.json"
BENCHMARK_PATH = ROOT_DIR / "data" / "benchmark.json"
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
        "Offline-first bitemporal memory with contradiction detection, source trust, "
        "dependency propagation, and full provenance."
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

        col_r, col_s = st.columns(2)
        with col_r:
            if st.button("Reset Memory", use_container_width=True):
                st.session_state.mesh = MemoryMesh()
                st.session_state.last_ingest = None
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

    # --- Main 6 Tabs ---
    tabs = st.tabs(
        ["Add Memory", "Memory Graph", "Ask", "Timeline", "Audit Log", "Benchmark"]
    )

    # Tab 1: Add Memory
    with tabs[0]:
        st.subheader("Ingest New Information")
        c1, c2 = st.columns([2, 1])
        with c1:
            input_text = st.text_input(
                "Memory sentence",
                value="Server A migrated to Python 3.12",
                placeholder="e.g., Server A uses Python 3.10",
            )
            src_name = st.text_input("Source name", value="platform_slack")
        with c2:
            src_type = st.selectbox(
                "Source type", [t.value for t in SourceType], index=1
            )
            event_date = st.date_input("Event date", value=datetime(2026, 3, 1).date())
            recorded_date = st.date_input(
                "Recorded At (Testing Only)",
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
                st.warning(f"Could not extract structured fact from: {orig_txt}")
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

    # Tab 2: Memory Graph
    with tabs[1]:
        st.subheader("Interactive Memory Graph")
        st.caption(
            "Legend: Green = CURRENT | Grey = HISTORICAL | Red = DISPUTED | "
            "Dark Red Dashed = REJECTED | Orange = NEEDS_REVIEW"
        )
        facts = mesh.graph.all_facts()
        use_time_slider = st.checkbox("Enable As-Of Time Slider", value=False)
        as_of_dt = None
        if use_time_slider and facts:
            dates = sorted(
                {
                    (f.valid_from or f.recorded_at).date()
                    for f in facts
                }
            )
            min_d = dates[0]
            max_d = max(
                dates[-1],
                datetime.now(timezone.utc).date()
            )

            # Streamlit slider requires min_value < max_value
            if min_d >= max_d:
                min_d = min_d - timedelta(days=1)
                max_d = max_d + timedelta(days=1)
            chosen_d = st.slider(
                "View graph as-of date",
                min_value=min_d,
                max_value=max_d,
                value=max_d,
            )
            as_of_dt = datetime(chosen_d.year, chosen_d.month, chosen_d.day, 23, 59, tzinfo=timezone.utc)

        if not facts:
            st.info("No facts in memory yet. Load a scenario from the sidebar or add a memory.")
        else:
            try:
                html_str = mesh.graph.to_pyvis_html(as_of=as_of_dt, height="520px")
                components.html(html_str, height=540, scrolling=True)
            except Exception as exc:
                st.warning(f"PyVis render fallback to Matplotlib ({exc})")
                st.pyplot(_render_matplotlib_graph(mesh, as_of_dt))

    # Tab 3: Ask
    
    # Tab 3: Ask
    with tabs[2]:
        st.subheader("Context-Aware & Temporal Question Answering")

        q_text = st.text_input(
            "Ask a question",
            value="What Python does Server A use now?",
        )

        qc1, qc2 = st.columns([2, 1])

        with qc1:
            q_ctx = st.selectbox(
                "Context filter",
                ["auto", "prod", "staging", "dev", "test"],
            )

        with qc2:
            time_mode = st.radio(
                "Select query time",
                ["Current", "As-Of", "As-Known-At"],
                horizontal=True,
            )

        q_asof = None
        q_known = None

        if time_mode == "As-Of":
            q_asof = st.date_input(
                "Select valid date",
                value=datetime(2025, 6, 1).date(),
            )

        elif time_mode == "As-Known-At":
            q_known = st.date_input(
                "Select belief date",
                value=datetime(2026, 2, 1).date(),
            )

        if st.button("Query MemoryMesh", type="primary"):
            as_of_value = None
            known_at_value = None

            if time_mode == "As-Of":
                as_of_value = datetime(
                    q_asof.year,
                    q_asof.month,
                    q_asof.day,
                    23, 59, 59, 999999,
                    tzinfo=timezone.utc,
                )

            elif time_mode == "As-Known-At":
                known_at_value = datetime(
                    q_known.year,
                    q_known.month,
                    q_known.day,
                    23, 59, 59, 999999,
                    tzinfo=timezone.utc,
                )

            res = mesh.query(
                query_text=q_text,
                as_of=as_of_value,
                as_known_at=known_at_value,
                context=None if q_ctx == "auto" else {"env": q_ctx},
            )

            st.success(res.answer)

            if res.facts:
                st.markdown("### Retrieved Memories")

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
                        "Ranking Score": item.rank_score,
                        "Source": fact.source.name,
                        "Valid From": str(fact.valid_from),
                        "Valid To": str(fact.valid_to),
                        "Recorded At": str(fact.recorded_at),
                    })

                st.dataframe(
                    pd.DataFrame(memory_rows),
                    use_container_width=True,
                )
            else:
                st.info("No supporting memories found for this question.")

            for warning in res.warnings:
                st.warning(warning)

            if res.provenance:
                st.markdown("### Supporting Provenance")

                for provenance_item in res.provenance:
                    st.write(f"- {provenance_item}")


    # Tab 4: Timeline
    with tabs[3]:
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
                    ax.barh(
                        idx,
                        width_days,
                        left=mdates.date2num(start),
                        color=color,
                        alpha=0.88,
                        height=0.55,
                    )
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

    # Tab 5: Audit Log
    with tabs[4]:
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

    # Tab 6: Benchmark
    with tabs[5]:
        st.subheader("MemoryMesh vs. NaiveRAG Benchmark")
        bc1, bc2 = st.columns(2)
        with bc1:
            if st.button("Run Curated Benchmark (72 cases)", type="primary"):
                with BENCHMARK_PATH.open("r", encoding="utf-8") as fh:
                    cases = json.load(fh)["cases"]
                st.session_state.bench_results = {
                    "mode": "curated",
                    "curated": evaluate_conflict_cases(cases, "Curated (benchmark.json)"),
                }
        with bc2:
            if st.button("Run Full Multi-Dataset Suite"):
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
                        "Stale Answer Rate": f"{cur['memorymesh']['stale_answer_rate']:.1%}",
                        "Contradiction F1": f"{cur['memorymesh']['contradiction_f1']:.3f}",
                        "As-Of Accuracy": f"{cur['memorymesh']['temporal_as_of_accuracy']:.1%}",
                    },
                    {
                        "System": "NaiveRAG (Append-Only)",
                        "Decision Accuracy": f"{cur['naive_rag']['decision_accuracy']:.1%}",
                        "Stale Answer Rate": f"{cur['naive_rag']['stale_answer_rate']:.1%}",
                        "Contradiction F1": f"{cur['naive_rag']['contradiction_f1']:.3f}",
                        "As-Of Accuracy": f"{cur['naive_rag']['temporal_as_of_accuracy']:.1%}",
                    },
                ]
            )
            st.table(df)
            if res_obj.get("mode") == "full" and (ROOT_DIR / "eval" / "results.png").exists():
                st.image(str(ROOT_DIR / "eval" / "results.png"), caption="Multi-Dataset Benchmark Comparison")
        elif (ROOT_DIR / "eval" / "results.png").exists():
            st.image(str(ROOT_DIR / "eval" / "results.png"), caption="Latest Saved Benchmark Chart")


if __name__ == "__main__":
    main()
