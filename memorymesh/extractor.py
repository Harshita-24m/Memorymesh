"""Rule-based (default offline) and optional LLM-based Fact extractors."""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime
from typing import Optional

from dateutil import parser as date_parser
from dateutil.relativedelta import relativedelta
from pydantic import BaseModel

from memorymesh.schema import Fact, Source, ensure_utc, utc_now

logger = logging.getLogger(__name__)

_ENV_MAP: dict[str, str] = {
    "prod": "prod",
    "production": "prod",
    "staging": "staging",
    "stg": "staging",
    "dev": "dev",
    "development": "dev",
    "test": "test",
    "testing": "test",
    "qa": "qa",
}

_SUPERCEDES_RE = re.compile(
    r"\b(?:migrated|upgraded|switched|moved|changed|updated|transitioned)\b|\bnow\b",
    re.IGNORECASE,
)
_HISTORICAL_RE = re.compile(
    r"\b(?:used to|previously|formerly)\b",
    re.IGNORECASE,
)

_ENV_PREFIX_RE = re.compile(
    r"^\s*(prod(?:uction)?|staging|stg|dev(?:elopment)?|test(?:ing)?|qa)\s+(?=[A-Za-z])",
    re.IGNORECASE,
)
_ENV_INLINE_RE = re.compile(
    r"\b(?:in|on|for)\s+(prod(?:uction)?|staging|stg|dev(?:elopment)?|test(?:ing)?|qa)\b(?:\s+env(?:ironment)?)?",
    re.IGNORECASE,
)

# Temporal expressions stripped from text after parsing
_REL_YEARS_AGO_RE = re.compile(r"\b(\d+)\s+years?\s+ago\b", re.IGNORECASE)
_REL_MONTHS_AGO_RE = re.compile(r"\b(\d+)\s+months?\s+ago\b", re.IGNORECASE)
_REL_DAYS_AGO_RE = re.compile(r"\b(\d+)\s+days?\s+ago\b", re.IGNORECASE)
_SINCE_IN_ON_DATE_RE = re.compile(
    r"\b(?P<prep>since|from|in|on|as of|until)\s+"
    r"(?P<expr>(?:\d{4}-\d{2}(?:-\d{2})?)|"
    r"(?:(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+\d{4})|"
    r"(?:\d{4}))\b",
    re.IGNORECASE,
)
_REL_NAMED_RE = re.compile(
    r"\b(last year|last month|yesterday|today)\b",
    re.IGNORECASE,
)

# Sentence splitting that preserves decimal version numbers (e.g. 3.10)
_SENTENCE_SPLIT_RE = re.compile(r"(?<!\d)\.(?!\d)\s+|\s*;\s*")


def extract_context_and_dates(
    text: str, reference_date: Optional[datetime] = None
) -> tuple[str, dict[str, str], Optional[datetime], Optional[datetime]]:
    """Extract environment context and temporal bounds from a sentence.

    Returns:
        (cleaned_text, context_dict, parsed_valid_from, parsed_valid_to)
    """
    ref = ensure_utc(reference_date) or utc_now()
    ctx: dict[str, str] = {}
    cleaned = text.strip()

    # Context extraction (prefix like "Staging Server A ..." and inline "... in prod")
    m_pref = _ENV_PREFIX_RE.match(cleaned)
    if m_pref:
        ctx["env"] = _ENV_MAP[m_pref.group(1).lower()]
        cleaned = cleaned[m_pref.end() :].strip()

    def _inline_env_sub(match: re.Match[str]) -> str:
        ctx["env"] = _ENV_MAP[match.group(1).lower()]
        return ""

    cleaned = _ENV_INLINE_RE.sub(_inline_env_sub, cleaned)

    valid_from: Optional[datetime] = None
    valid_to: Optional[datetime] = None

    # Explicit date phrases: "in March 2026", "since 2024-01", "until 2025-06"
    def _date_sub(match: re.Match[str]) -> str:
        nonlocal valid_from, valid_to
        prep = match.group("prep").lower()
        expr = match.group("expr").strip()
        try:
            default_dt = datetime(ref.year, 1, 1, tzinfo=ref.tzinfo)
            parsed = ensure_utc(date_parser.parse(expr, default=default_dt))
            if parsed is not None:
                if prep == "until":
                    valid_to = parsed
                else:
                    valid_from = parsed
                return ""
        except (ValueError, OverflowError):
            pass
        return match.group(0)

    cleaned = _SINCE_IN_ON_DATE_RE.sub(_date_sub, cleaned)

    # Relative dates: "last year", "last month", "yesterday", "N years/months ago"
    def _rel_named_sub(match: re.Match[str]) -> str:
        nonlocal valid_from
        phrase = match.group(1).lower()
        if phrase == "last year":
            valid_from = ref - relativedelta(years=1)
        elif phrase == "last month":
            valid_from = ref - relativedelta(months=1)
        elif phrase == "yesterday":
            valid_from = ref - relativedelta(days=1)
        elif phrase == "today":
            valid_from = ref
        return ""

    cleaned = _REL_NAMED_RE.sub(_rel_named_sub, cleaned)

    for pattern, unit in (
        (_REL_YEARS_AGO_RE, "years"),
        (_REL_MONTHS_AGO_RE, "months"),
        (_REL_DAYS_AGO_RE, "days"),
    ):
        m_rel = pattern.search(cleaned)
        if m_rel:
            qty = int(m_rel.group(1))
            valid_from = ref - relativedelta(**{unit: qty})
            cleaned = pattern.sub("", cleaned, count=1)

    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .,")
    return cleaned, ctx, valid_from, valid_to


class _PatternRule:
    """Internal regex extraction rule mapping a sentence match to (subject, predicate, object)."""

    def __init__(self, pattern: str, predicate: str, subj_group: int = 1, obj_group: int = 2):
        self.regex = re.compile(pattern, re.IGNORECASE)
        self.predicate = predicate
        self.subj_group = subj_group
        self.obj_group = obj_group


_RULES: list[_PatternRule] = [
    # Inverted python installation: "Python 3.12.1 is installed on Server A"
    _PatternRule(
        r"^Python\s+(?P<obj>\d+(?:\.\d+)+)\s+(?:is\s+)?installed\s+on\s+(?P<subj>.+)$",
        "uses_python_version",
        subj_group=2,
        obj_group=1,
    ),
    # Python version: "Server A uses/runs/migrated to/upgraded to Python 3.12"
    _PatternRule(
        r"^(?P<subj>.+?)\s+(?:used to\s+(?:use|run)|previously\s+(?:used|ran)|formerly\s+(?:used|ran)|"
        r"(?:now\s+)?(?:uses?|runs?|running|migrated\s+to|upgraded\s+to|switched\s+to|updated\s+to))\s+"
        r"Python\s+(?P<obj>\d+(?:\.\d+)*)$",
        "uses_python_version",
    ),
    # Package installation: "pip package requests 2.31 installed on Server A"
    _PatternRule(
        r"^(?:pip\s+)?package\s+(?P<obj>.+?)\s+(?:is\s+)?installed\s+on\s+(?P<subj>.+)$",
        "uses_package",
        subj_group=2,
        obj_group=1,
    ),
    _PatternRule(
        r"^(?P<subj>.+?)\s+(?:uses|has)\s+package\s+(?P<obj>.+)$",
        "uses_package",
    ),
    # Database: "Server A uses PostgreSQL 15" / "Server A migrated database to MySQL 8.0"
    _PatternRule(
        r"^(?P<subj>.+?)\s+(?:used to\s+use|previously\s+used|"
        r"(?:now\s+)?(?:uses?|runs?|migrated\s+(?:database\s+)?to|switched\s+(?:database\s+)?to))\s+"
        r"(?P<obj>(?:PostgreSQL|Postgres|MySQL|MongoDB|Redis|SQLite|MariaDB|DynamoDB|Oracle)(?:\s+\d+(?:\.\d+)*)?)$",
        "uses_database",
    ),
    # OS: "Server A runs Ubuntu 22.04" / "Server A runs on Debian 12"
    _PatternRule(
        r"^(?P<subj>.+?)\s+(?:used to\s+run|previously\s+ran|(?:now\s+)?(?:runs?(?:\s+on)?|upgraded\s+to|migrated\s+to))\s+"
        r"(?P<obj>(?:Ubuntu|Debian|Alpine|CentOS|RHEL|Fedora|Windows|Linux|macOS)(?:\s+[\w.]+)?)$",
        "runs_on_os",
    ),
    # Region: "Server A is hosted in us-east-1" / "Server A deployed in eu-west-1"
    _PatternRule(
        r"^(?P<subj>.+?)\s+(?:is\s+|was\s+)?(?:hosted|deployed|located)\s+in\s+(?:region\s+)?(?P<obj>[a-z0-9-]+)$",
        "hosted_in_region",
    ),
    # Port: "Server A listens on port 8080" / "Server A has port 8080"
    _PatternRule(
        r"^(?P<subj>.+?)\s+(?:listens\s+on\s+port|uses\s+port|has\s+port)\s+(?P<obj>\d{2,5})$",
        "has_port",
    ),
    # Ownership: "Server A is owned by Platform Team"
    _PatternRule(
        r"^(?P<subj>.+?)\s+(?:is\s+|was\s+)?(?:owned|managed|maintained)\s+by\s+(?P<obj>.+)$",
        "owned_by",
    ),
    # Dependency: "App X depends on Server A" / "App X requires Server A"
    _PatternRule(
        r"^(?P<subj>.+?)\s+(?:depends\s+on|requires)\s+(?P<obj>.+)$",
        "depends_on",
    ),
    # Status: "Server A status is healthy" / "Server A is deprecated"
    _PatternRule(
        r"^(?P<subj>.+?)\s+status\s+(?:is|was)\s+(?P<obj>.+)$",
        "status",
    ),
    _PatternRule(
        r"^(?P<subj>.+?)\s+(?:is|became)\s+(?P<obj>healthy|degraded|down|offline|online|deprecated|retired|active)$",
        "status",
    ),
    
    # Employment: only explicit employment relationships
    _PatternRule(
        r"^(?P<subj>.+?)\s+(?:used to\s+work|previously\s+worked|formerly\s+worked|"
        r"(?:now\s+)?works?(?:\s+at|\s+for)|employed\s+(?:at|by))\s+(?P<obj>.+)$",
        "works_at",
    ),

    
    # Conversational participation / joining
    _PatternRule(
        r"^(?P<subj>.+?)\s+(?:just\s+)?joined\s+"
        r"(?:a\s+|an\s+|the\s+)?(?P<obj>.+)$",
        "joined",
    ),

    # Location: "Alice moved to Berlin" / "Alice lives in Berlin"
    _PatternRule(
        r"^(?P<subj>.+?)\s+(?:used to\s+live|previously\s+lived|(?:now\s+)?(?:lives?|resides?|based|located)\s+in|moved\s+to|relocated\s+to)\s+(?P<obj>.+)$",
        "lives_in",
    ),
    # Language: "Alice knows Python" / "Alice speaks French"
    _PatternRule(
        r"^(?P<subj>.+?)\s+(?:knows|speaks|programs\s+in)\s+(?P<obj>.+)$",
        "knows_language",
    ),
]


class RuleExtractor:
    """Offline regex/pattern-based extractor turning natural-language sentences into Facts."""

    def extract(
        self,
        text: str,
        source: Source,
        confidence: float = 0.85,
        reference_date: Optional[datetime] = None,
        extra_context: Optional[dict[str, str]] = None,
    ) -> list[Fact]:
        """Extract one or more structured Facts from text."""
        facts: list[Fact] = []
        text = re.sub(
            r"^\s*[A-Za-z][A-Za-z0-9_-]*\s*:\s*",
            "",
            text.strip()
        )
        raw_clauses = [
            c.strip()
            for c in _SENTENCE_SPLIT_RE.split(text)
            if c.strip()
        ]
        if not raw_clauses:
            raw_clauses = [text.strip()]

        speaker = (extra_context or {}).get("speaker", "")

        cleaned_clauses = []
        for clause in raw_clauses:
            # Remove conversational greetings before factual clauses.
            clause = re.sub(
                r"^(?:Hey\s+[^,!?.]+[!,.]\s*)+",
                "",
                clause,
                flags=re.IGNORECASE,
            )
            clause = re.sub(
                r"^(?:That sounds great|A lot's happened since we last chatted)"
                r"[!,.:\s-]*",
                "",
                clause,
                flags=re.IGNORECASE,
            )

            # Resolve first-person subject using the known speaker.
            if speaker:
                clause = re.sub(
                    r"^(?:Last weekend|Yesterday|Today|Recently)\s+I\s+",
                    f"{speaker} ",
                    clause,
                    flags=re.IGNORECASE,
                )
                clause = re.sub(
                    r"^I\s+",
                    f"{speaker} ",
                    clause,
                    flags=re.IGNORECASE,
                )

            cleaned_clauses.append(clause)

        raw_clauses = cleaned_clauses

        for clause in raw_clauses:
            cleaned, ctx, parsed_vf, parsed_vt = extract_context_and_dates(
                clause, reference_date=reference_date or source.timestamp
            )
            if extra_context:
                ctx.update({k: v.lower() for k, v in extra_context.items()})

            intent_sup = bool(_SUPERCEDES_RE.search(clause))
            intent_hist = bool(_HISTORICAL_RE.search(clause)) or (parsed_vt is not None)

            matched = False
            for rule in _RULES:
                m = rule.regex.match(cleaned)
                if m:
                    subj = m.group("subj").strip()
                    obj = m.group("obj").strip()
                    vf = parsed_vf or (source.timestamp if not intent_hist else None)
                    vt = parsed_vt or (source.timestamp if intent_hist and parsed_vf is None else None)
                    facts.append(
                        Fact(
                            subject=subj,
                            predicate=rule.predicate,
                            object=obj,
                            valid_from=vf,
                            valid_to=vt,
                            recorded_at=source.timestamp,
                            confidence=confidence,
                            context=ctx,
                            source=source,
                            raw_text=clause,
                            intent_historical=intent_hist,
                            intent_supersedes=intent_sup,
                        )
                    )
                    matched = True
                    break

            
            if not matched:
                # Conservative fallback:
                # Do not convert arbitrary conversational sentences
                # into meaningless subject-attribute-object facts.
                logger.debug(
                    "RuleExtractor skipped unsupported clause: %r",
                    clause
                )


        return facts


class _LLMExtractedFact(BaseModel):
    subject: str
    predicate: str
    object: str
    context: dict[str, str] = {}
    intent_supersedes: bool = False
    intent_historical: bool = False


class _LLMExtractionPayload(BaseModel):
    facts: list[_LLMExtractedFact]


class LLMExtractor:
    """Optional LLM-backed extractor using ANTHROPIC_API_KEY or OPENAI_API_KEY.

    Automatically falls back to RuleExtractor on missing keys, missing SDKs,
    network unavailability, or schema validation failure.
    """

    def __init__(self, fallback: Optional[RuleExtractor] = None) -> None:
        self.fallback = fallback or RuleExtractor()
        self.anthropic_key = os.getenv("ANTHROPIC_API_KEY")
        self.openai_key = os.getenv("OPENAI_API_KEY")
        self.available = bool(self.anthropic_key or self.openai_key)
        if not self.available:
            logger.info(
                "No ANTHROPIC_API_KEY or OPENAI_API_KEY found; LLMExtractor using offline RuleExtractor."
            )

    def extract(
        self,
        text: str,
        source: Source,
        confidence: float = 0.85,
        reference_date: Optional[datetime] = None,
        extra_context: Optional[dict[str, str]] = None,
    ) -> list[Fact]:
        """Extract Facts via LLM JSON output if configured, else RuleExtractor."""
        if not self.available:
            return self.fallback.extract(
                text,
                source=source,
                confidence=confidence,
                reference_date=reference_date,
                extra_context=extra_context,
            )

        prompt = (
            "Extract factual triples as JSON matching "
            '{"facts":[{"subject":"...","predicate":"...","object":"...",'
            '"context":{},"intent_supersedes":false,"intent_historical":false}]}. '
            f"Text: {text}"
        )
        raw_json: Optional[str] = None
        try:
            if self.anthropic_key:
                import anthropic

                client = anthropic.Anthropic(api_key=self.anthropic_key)
                resp = client.messages.create(
                    model="claude-3-5-haiku-latest",
                    max_tokens=512,
                    messages=[{"role": "user", "content": prompt}],
                )
                raw_json = resp.content[0].text
            elif self.openai_key:
                import openai

                client = openai.OpenAI(api_key=self.openai_key)
                resp = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": prompt}],
                    response_format={"type": "json_object"},
                )
                raw_json = resp.choices[0].message.content

            if not raw_json:
                raise ValueError("Empty LLM response")
            payload = _LLMExtractionPayload.model_validate(json.loads(raw_json))
            _, _, parsed_vf, parsed_vt = extract_context_and_dates(
                text, reference_date=reference_date or source.timestamp
            )
            results: list[Fact] = []
            for item in payload.facts:
                ctx = dict(item.context)
                if extra_context:
                    ctx.update({k: v.lower() for k, v in extra_context.items()})
                results.append(
                    Fact(
                        subject=item.subject,
                        predicate=item.predicate,
                        object=item.object,
                        valid_from=parsed_vf or source.timestamp,
                        valid_to=parsed_vt,
                        recorded_at=source.timestamp,
                        confidence=confidence,
                        context=ctx,
                        source=source,
                        raw_text=text,
                        intent_supersedes=item.intent_supersedes,
                        intent_historical=item.intent_historical,
                    )
                )
            if results:
                return results
        except Exception as exc:
            logger.warning(
                "LLMExtractor failed (%s); falling back to RuleExtractor.", exc
            )

        return self.fallback.extract(
            text,
            source=source,
            confidence=confidence,
            reference_date=reference_date,
            extra_context=extra_context,
        )
