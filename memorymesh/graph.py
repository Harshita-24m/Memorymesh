"""NetworkX MultiDiGraph storage and visualization for MemoryMesh."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

import networkx as nx

from memorymesh.schema import Fact, FactStatus, ensure_utc
from memorymesh.similarity import normalize_entity, normalize_value

STATUS_COLORS: dict[FactStatus, str] = {
    FactStatus.CURRENT: "#22c55e",       # green
    FactStatus.HISTORICAL: "#9ca3af",    # grey
    FactStatus.DISPUTED: "#ef4444",      # red
    FactStatus.REJECTED: "#7f1d1d",      # dark red (dashed)
    FactStatus.NEEDS_REVIEW: "#f97316",  # orange
}


class MemoryGraph:
    """Graph store backed by a NetworkX MultiDiGraph.

    Nodes represent normalized entities and values.
    Edges store Facts (with all Fact attributes) as well as structural
    SUPERSEDES, DEPENDS_ON, and CONFLICTS_WITH relationships.
    """

    def __init__(self) -> None:
        self.graph: nx.MultiDiGraph = nx.MultiDiGraph()
        self._facts: dict[str, Fact] = {}
        self._fact_edges: dict[str, tuple[str, str, str]] = {}

    @staticmethod
    def entity_node_id(name: str) -> str:
        return f"entity:{normalize_entity(name)}"

    @staticmethod
    def value_node_id(value: str, is_entity: bool = False) -> str:
        if is_entity:
            return f"entity:{normalize_entity(value)}"
        return f"value:{normalize_value(value)}"

    def _ensure_node(self, node_id: str, label: str, kind: str) -> None:
        if node_id not in self.graph:
            self.graph.add_node(node_id, label=label, kind=kind)
        elif not self.graph.nodes[node_id].get("label"):
            self.graph.nodes[node_id]["label"] = label

    def add_fact(self, fact: Fact) -> None:
        """Insert a Fact as an edge in the graph and record it in the index."""
        subj_id = self.entity_node_id(fact.subject)
        is_ent_obj = fact.predicate in {"depends_on"} or (
            self.entity_node_id(fact.object) in self.graph
        )
        obj_id = self.value_node_id(fact.object, is_entity=is_ent_obj)

        self._ensure_node(subj_id, fact.subject, "entity")
        self._ensure_node(obj_id, fact.object, "entity" if is_ent_obj else "value")

        attrs = fact.model_dump(mode="json")
        attrs["edge_type"] = "FACT"
        attrs["fact_id"] = fact.id

        # Remove old edge if updating same fact ID
        if fact.id in self._fact_edges:
            u, v, k = self._fact_edges[fact.id]
            if self.graph.has_edge(u, v, key=k):
                self.graph.remove_edge(u, v, key=k)

        self.graph.add_edge(subj_id, obj_id, key=fact.id, **attrs)
        self._facts[fact.id] = fact
        self._fact_edges[fact.id] = (subj_id, obj_id, fact.id)

        if fact.predicate == "depends_on":
            self.add_dependency_edge(fact.subject, fact.object, fact_id=fact.id)

    def update_fact(self, fact: Fact) -> None:
        """Synchronize an updated Fact back into the graph."""
        self.add_fact(fact)

    def supersede(self, old_fact_id: str, new_fact_id: str, valid_to: Optional[datetime] = None) -> None:
        """Mark old_fact as superseded by new_fact and add a SUPERSEDES edge."""
        old_fact = self._facts.get(old_fact_id)
        new_fact = self._facts.get(new_fact_id)
        if old_fact is None or new_fact is None:
            return

        old_fact.status = FactStatus.HISTORICAL
        old_fact.superseded_by = new_fact_id
        if valid_to is not None:
            old_fact.valid_to = ensure_utc(valid_to)
        elif new_fact.valid_from is not None:
            old_fact.valid_to = ensure_utc(new_fact.valid_from)

        new_fact.supersedes = old_fact_id
        new_fact.version = max(new_fact.version, old_fact.version + 1)

        self.update_fact(old_fact)
        self.update_fact(new_fact)

        _, new_obj, _ = self._fact_edges[new_fact_id]
        _, old_obj, _ = self._fact_edges[old_fact_id]
        edge_key = f"supersedes:{new_fact_id}->{old_fact_id}"
        self.graph.add_edge(
            new_obj,
            old_obj,
            key=edge_key,
            edge_type="SUPERSEDES",
            new_fact_id=new_fact_id,
            old_fact_id=old_fact_id,
        )

    def add_dependency_edge(
        self, dependent_entity: str, target_entity: str, fact_id: Optional[str] = None
    ) -> None:
        """Record a DEPENDS_ON relationship between two entity nodes."""
        u = self.entity_node_id(dependent_entity)
        v = self.entity_node_id(target_entity)
        self._ensure_node(u, dependent_entity, "entity")
        self._ensure_node(v, target_entity, "entity")
        edge_key = f"depends:{u}->{v}"
        if not self.graph.has_edge(u, v, key=edge_key):
            self.graph.add_edge(
                u, v, key=edge_key, edge_type="DEPENDS_ON", fact_id=fact_id
            )

    def add_conflict_edge(
        self, fact_a_id: str, fact_b_id: str, reason: str = ""
    ) -> None:
        """Record a CONFLICTS_WITH edge between two fact value nodes."""
        if fact_a_id not in self._fact_edges or fact_b_id not in self._fact_edges:
            return
        _, obj_a, _ = self._fact_edges[fact_a_id]
        _, obj_b, _ = self._fact_edges[fact_b_id]
        edge_key = f"conflict:{fact_a_id}<->{fact_b_id}"
        if not self.graph.has_edge(obj_a, obj_b, key=edge_key):
            self.graph.add_edge(
                obj_a,
                obj_b,
                key=edge_key,
                edge_type="CONFLICTS_WITH",
                fact_a_id=fact_a_id,
                fact_b_id=fact_b_id,
                reason=reason,
            )

    def get_fact(self, fact_id: str) -> Optional[Fact]:
        """Return a Fact by its ID, or None if not found."""
        return self._facts.get(fact_id)

    def all_facts(self) -> list[Fact]:
        """Return all stored facts in insertion order."""
        return list(self._facts.values())

    def stats(self) -> dict[str, Any]:
        """Return graph node, edge, status, and integrity statistics."""
        status_counts: dict[str, int] = {s.value: 0 for s in FactStatus}
        for f in self._facts.values():
            status_counts[f.status.value] = status_counts.get(f.status.value, 0) + 1

        entity_nodes = [
            n for n, d in self.graph.nodes(data=True) if d.get("kind") == "entity"
        ]
        value_nodes = [
            n for n, d in self.graph.nodes(data=True) if d.get("kind") != "entity"
        ]
        edge_types: dict[str, int] = {}
        for _u, _v, d in self.graph.edges(data=True):
            et = str(d.get("edge_type", "FACT"))
            edge_types[et] = edge_types.get(et, 0) + 1

        orphan_nodes = [n for n in self.graph.nodes() if self.graph.degree(n) == 0]
        return {
            "total_facts": len(self._facts),
            "status_counts": status_counts,
            "entity_nodes": len(entity_nodes),
            "value_nodes": len(value_nodes),
            "total_nodes": self.graph.number_of_nodes(),
            "total_edges": self.graph.number_of_edges(),
            "edge_types": edge_types,
            "orphan_nodes": len(orphan_nodes),
        }

    @staticmethod
    def _context_matches(
        fact_ctx: dict[str, str], query_ctx: Optional[dict[str, str]]
    ) -> bool:
        if not query_ctx:
            return True
        for k, v in query_ctx.items():
            if k in {"dataset", "session_id", "dialogue_id", "speaker", "turn_index"}:
                continue
            fv = fact_ctx.get(k)
            if fv is not None and fv.lower() != v.lower():
                return False
            if fv is None and k == "env" and v.lower() != "prod":
                return False
        return True

    def get_current(
        self,
        subject: Optional[str] = None,
        predicate: Optional[str] = None,
        context: Optional[dict[str, str]] = None,
        include_disputed: bool = True,
        include_needs_review: bool = True,
    ) -> list[Fact]:
        """Return active facts matching optional subject, predicate, and context."""
        allowed = {FactStatus.CURRENT}
        if include_disputed:
            allowed.add(FactStatus.DISPUTED)
        if include_needs_review:
            allowed.add(FactStatus.NEEDS_REVIEW)

        norm_subj = normalize_entity(subject) if subject else None
        results: list[Fact] = []
        for fact in self._facts.values():
            if fact.status not in allowed:
                continue
            if norm_subj and normalize_entity(fact.subject) != norm_subj:
                continue
            if predicate and fact.predicate != predicate:
                continue
            if not self._context_matches(fact.context, context):
                continue
            results.append(fact)
        return results

    def get_as_of(
        self,
        subject: Optional[str],
        predicate: Optional[str],
        as_of: datetime,
        context: Optional[dict[str, str]] = None,
    ) -> list[Fact]:
        """Return facts valid in the real world at the given timestamp."""
        ts = ensure_utc(as_of)
        assert ts is not None
        norm_subj = normalize_entity(subject) if subject else None
        results: list[Fact] = []
        for fact in self._facts.values():
            if fact.status == FactStatus.REJECTED:
                continue
            if norm_subj and normalize_entity(fact.subject) != norm_subj:
                continue
            if predicate and fact.predicate != predicate:
                continue
            if not self._context_matches(fact.context, context):
                continue
            if fact.valid_from is not None and fact.valid_from > ts:
                continue
            if fact.valid_to is not None and fact.valid_to <= ts:
                continue
            results.append(fact)
        return results

    def neighbors(self, entity: str) -> list[dict[str, Any]]:
        """Return outgoing and incoming graph edges connected to an entity."""
        node_id = self.entity_node_id(entity)
        if node_id not in self.graph:
            return []
        items: list[dict[str, Any]] = []
        for u, v, k, data in self.graph.out_edges(node_id, keys=True, data=True):
            items.append(
                {
                    "direction": "outgoing",
                    "from": self.graph.nodes[u].get("label", u),
                    "to": self.graph.nodes[v].get("label", v),
                    "key": k,
                    "edge_type": data.get("edge_type", "FACT"),
                    "predicate": data.get("predicate"),
                    "status": data.get("status"),
                    "fact_id": data.get("fact_id"),
                }
            )
        for u, v, k, data in self.graph.in_edges(node_id, keys=True, data=True):
            items.append(
                {
                    "direction": "incoming",
                    "from": self.graph.nodes[u].get("label", u),
                    "to": self.graph.nodes[v].get("label", v),
                    "key": k,
                    "edge_type": data.get("edge_type", "FACT"),
                    "predicate": data.get("predicate"),
                    "status": data.get("status"),
                    "fact_id": data.get("fact_id"),
                }
            )
        return items

    def dependents_of_entity(self, entity: str) -> list[str]:
        """Return entity labels that depend on the given entity via DEPENDS_ON."""
        target_id = self.entity_node_id(entity)
        if target_id not in self.graph:
            return []
        dependents: list[str] = []
        for u, _v, data in self.graph.in_edges(target_id, data=True):
            if data.get("edge_type") == "DEPENDS_ON" or (
                data.get("edge_type") == "FACT"
                and data.get("predicate") == "depends_on"
                and data.get("status") != FactStatus.REJECTED.value
            ):
                label = self.graph.nodes[u].get("label", u)
                if label not in dependents:
                    dependents.append(label)
        return dependents

    def export_json(self) -> dict[str, Any]:
        """Serialize all facts and extra graph edges to JSON-compatible dicts."""
        extra_edges = []
        for u, v, k, data in self.graph.edges(keys=True, data=True):
            if data.get("edge_type") != "FACT":
                extra_edges.append({"u": u, "v": v, "key": k, **data})
        return {
            "facts": [f.model_dump(mode="json") for f in self._facts.values()],
            "extra_edges": extra_edges,
        }

    def import_json(self, data: dict[str, Any]) -> None:
        """Restore graph state from serialized export_json() output."""
        self.graph.clear()
        self._facts.clear()
        self._fact_edges.clear()
        for raw_fact in data.get("facts", []):
            fact = Fact.model_validate(raw_fact)
            self.add_fact(fact)
        for edge in data.get("extra_edges", []):
            u = edge["u"]
            v = edge["v"]
            k = edge["key"]
            attrs = {ek: ev for ek, ev in edge.items() if ek not in {"u", "v", "key"}}
            if u in self.graph and v in self.graph and not self.graph.has_edge(u, v, key=k):
                self.graph.add_edge(u, v, key=k, **attrs)

    def _effective_status_at(self, fact: Fact, as_of: Optional[datetime]) -> FactStatus:
        if as_of is None:
            return fact.status
        ts = ensure_utc(as_of)
        assert ts is not None
        if fact.status == FactStatus.REJECTED:
            return FactStatus.REJECTED
        if fact.valid_to is not None and fact.valid_to <= ts:
            return FactStatus.HISTORICAL
        if fact.status in {FactStatus.DISPUTED, FactStatus.NEEDS_REVIEW}:
            return fact.status
        return FactStatus.CURRENT

    def to_pyvis_html(
        self, as_of: Optional[datetime] = None, height: str = "550px"
    ) -> str:
        """Render the memory graph as an interactive PyVis HTML string."""
        from pyvis.network import Network

        net = Network(
            height=height,
            width="100%",
            directed=True,
            bgcolor="#0f172a",
            font_color="#e2e8f0",
        )
        net.barnes_hut(gravity=-3500, central_gravity=0.3, spring_length=140)

        ts = ensure_utc(as_of) if as_of else None
        visible_facts: list[Fact] = []
        for fact in self._facts.values():
            if ts is not None and fact.valid_from is not None and fact.valid_from > ts:
                continue
            visible_facts.append(fact)

        added_nodes: set[str] = set()
        for fact in visible_facts:
            u, v, _ = self._fact_edges[fact.id]
            for nid in (u, v):
                if nid not in added_nodes:
                    ndata = self.graph.nodes[nid]
                    kind = ndata.get("kind", "entity")
                    net.add_node(
                        nid,
                        label=ndata.get("label", nid),
                        color="#38bdf8" if kind == "entity" else "#a78bfa",
                        shape="dot" if kind == "entity" else "box",
                        size=22 if kind == "entity" else 16,
                    )
                    added_nodes.add(nid)

            eff_status = self._effective_status_at(fact, ts)
            color = STATUS_COLORS.get(eff_status, "#94a3b8")
            dashes = eff_status == FactStatus.REJECTED
            ctx_str = f" [{fact.context}]" if fact.context else ""
            title = (
                f"{fact.subject} {fact.predicate} {fact.object}{ctx_str}\n"
                f"Status: {eff_status.value} | Conf: {fact.confidence:.2f}\n"
                f"Source: {fact.source.name} ({fact.source.type.value})\n"
                f"Valid: {fact.valid_from} -> {fact.valid_to or 'present'}"
            )
            net.add_edge(
                u,
                v,
                label=fact.predicate,
                color=color,
                dashes=dashes,
                title=title,
                width=2.5 if eff_status == FactStatus.CURRENT else 1.5,
            )

        for u, v, data in self.graph.edges(data=True):
            etype = data.get("edge_type")
            if etype in {"SUPERSEDES", "CONFLICTS_WITH", "DEPENDS_ON"} and (
                u in added_nodes and v in added_nodes
            ):
                if etype == "FACT":
                    continue
                edge_color = {
                    "SUPERSEDES": "#64748b",
                    "CONFLICTS_WITH": "#ef4444",
                    "DEPENDS_ON": "#f59e0b",
                }[etype]
                net.add_edge(
                    u,
                    v,
                    label=etype,
                    color=edge_color,
                    dashes=True,
                    width=1.2,
                )

        return net.generate_html()
