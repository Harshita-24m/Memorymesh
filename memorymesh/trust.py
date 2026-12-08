"""Source trust registry and predicate configuration loader."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import yaml

from memorymesh.schema import PredicateConfig, Source, SourceType

DEFAULT_TYPE_TRUST: dict[SourceType, float] = {
    SourceType.SYSTEM: 0.95,
    SourceType.DOC: 0.90,
    SourceType.EMAIL: 0.80,
    SourceType.SLACK: 0.75,
    SourceType.USER: 0.70,
    SourceType.FORUM: 0.25,
}


class TrustRegistry:
    """Manages source-type default trust scores and named source overrides.

    Scores are bounded in [0.0, 1.0]. Named source overrides take precedence
    over source-type defaults.
    """

    def __init__(
        self,
        type_trust: Optional[dict[SourceType, float]] = None,
        source_overrides: Optional[dict[str, float]] = None,
    ) -> None:
        self.type_trust: dict[SourceType, float] = dict(DEFAULT_TYPE_TRUST)
        if type_trust:
            for k, v in type_trust.items():
                self.type_trust[SourceType(k)] = self._clamp(v)
        self.source_overrides: dict[str, float] = {}
        if source_overrides:
            for name, score in source_overrides.items():
                self.source_overrides[name.strip().lower()] = self._clamp(score)

    @staticmethod
    def _clamp(value: float) -> float:
        return max(0.0, min(1.0, float(value)))

    def get_trust(self, source: Source) -> float:
        """Return trust score in [0.0, 1.0] for a given Source."""
        key = source.name.strip().lower()
        if key in self.source_overrides:
            return self.source_overrides[key]
        return self.type_trust.get(source.type, 0.5)

    def set_type_trust(self, source_type: SourceType | str, score: float) -> None:
        """Update the default trust score for a source type."""
        st = SourceType(source_type)
        self.type_trust[st] = self._clamp(score)

    def set_source_trust(self, source_name: str, score: float) -> None:
        """Set a trust score override for a specific named source."""
        self.source_overrides[source_name.strip().lower()] = self._clamp(score)

    def remove_source_override(self, source_name: str) -> None:
        """Remove a named source override if present."""
        self.source_overrides.pop(source_name.strip().lower(), None)

    def to_dict(self) -> dict[str, dict[str, float]]:
        """Serialize trust registry to a JSON-compatible dictionary."""
        return {
            "type_trust": {k.value: v for k, v in self.type_trust.items()},
            "source_overrides": dict(self.source_overrides),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TrustRegistry":
        """Reconstruct a TrustRegistry from serialized data."""
        type_trust = {
            SourceType(k): float(v) for k, v in data.get("type_trust", {}).items()
        }
        source_overrides = {
            str(k): float(v) for k, v in data.get("source_overrides", {}).items()
        }
        return cls(type_trust=type_trust, source_overrides=source_overrides)


_DEFAULT_PREDICATE_CACHE: Optional[dict[str, PredicateConfig]] = None


class PredicateRegistry:
    """Loads and exposes predicate configuration from predicates.yaml."""

    def __init__(self, predicates: Optional[dict[str, PredicateConfig]] = None) -> None:
        self.predicates: dict[str, PredicateConfig] = predicates or {}
        self._alias_map: dict[str, str] = {}
        self._rebuild_aliases()

    def _rebuild_aliases(self) -> None:
        self._alias_map.clear()
        for name, cfg in self.predicates.items():
            norm = self._normalize_key(name)
            self._alias_map[norm] = name
            for alias in cfg.aliases:
                self._alias_map[self._normalize_key(alias)] = name

    @staticmethod
    def _normalize_key(text: str) -> str:
        return "_".join(text.strip().lower().replace("-", " ").split())

    def canonical_predicate(self, predicate: str) -> str:
        """Map an alias or raw predicate name to its canonical predicate name."""
        norm = self._normalize_key(predicate)
        return self._alias_map.get(norm, norm)

    def get(self, predicate: str) -> PredicateConfig:
        """Return PredicateConfig for a predicate, or sensible single-cardinality default."""
        canon = self.canonical_predicate(predicate)
        if canon in self.predicates:
            return self.predicates[canon]
        return PredicateConfig(name=canon, cardinality="single", context_keys=["env"])

    def dependents_of(self, predicate: str) -> list[str]:
        """Return predicate names that depend on changes to the given predicate."""
        cfg = self.get(predicate)
        return list(cfg.dependents)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PredicateRegistry":
        """Load predicate configurations from a YAML file."""
        p = Path(path)
        with p.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        preds: dict[str, PredicateConfig] = {}
        for name, cfg in raw.get("predicates", {}).items():
            cfg_data = dict(cfg or {})
            cfg_data["name"] = name
            preds[name] = PredicateConfig(**cfg_data)
        return cls(preds)

    @classmethod
    def default(cls) -> "PredicateRegistry":
        """Load the bundled data/predicates.yaml (cached) if present, else fallback defaults."""
        global _DEFAULT_PREDICATE_CACHE
        if _DEFAULT_PREDICATE_CACHE is not None:
            return cls(dict(_DEFAULT_PREDICATE_CACHE))

        candidate = Path(__file__).resolve().parent.parent / "data" / "predicates.yaml"
        if candidate.exists():
            loaded = cls.from_yaml(candidate)
            _DEFAULT_PREDICATE_CACHE = dict(loaded.predicates)
            return loaded
        return cls(
            {
                "uses_python_version": PredicateConfig(
                    name="uses_python_version",
                    cardinality="single",
                    context_keys=["env"],
                    refinement_rule="version_prefix",
                    dependents=["uses_package", "depends_on"],
                ),
                "depends_on": PredicateConfig(
                    name="depends_on",
                    cardinality="multi",
                    context_keys=["env"],
                ),
            }
        )
