"""Rule-based, hybrid conversational NLP, and optional LLM Fact extractors."""

from __future__ import annotations

import calendar
import json
import logging
import os
import re
from datetime import datetime, timedelta
from typing import Any, Optional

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
    r"\b(?:migrated|upgraded|switched|moved|relocated|changed|updated|transitioned|"
    r"no longer|stopped|quit|gave up|lost (?:my|her|his|their) job|sold|anymore)\b|\bnow\b",
    re.IGNORECASE,
)
_HISTORICAL_RE = re.compile(
    r"\b(?:used to|previously|formerly|back then|as a kid|when i was|years ago|months ago)\b",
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
_REL_WEEKS_AGO_RE = re.compile(r"\b(\d+)\s+weeks?\s+ago\b", re.IGNORECASE)
_REL_DAYS_AGO_RE = re.compile(r"\b(\d+)\s+days?\s+ago\b", re.IGNORECASE)
_REL_FEW_AGO_RE = re.compile(r"\ba\s+few\s+(days|weeks|months|years)\s+ago\b", re.IGNORECASE)

_WEEKDAYS = {
    "monday": 0, "mon": 0,
    "tuesday": 1, "tue": 1, "tues": 1,
    "wednesday": 2, "wed": 2,
    "thursday": 3, "thu": 3, "thur": 3, "thurs": 3,
    "friday": 4, "fri": 4,
    "saturday": 5, "sat": 5,
    "sunday": 6, "sun": 6,
}

_LAST_WEEKDAY_RE = re.compile(
    r"\blast\s+(monday|mon|tuesday|tues|tue|wednesday|wed|thursday|thurs|thur|thu|"
    r"friday|fri|saturday|sat|sunday|sun)\b",
    re.IGNORECASE,
)
_NEXT_WEEKDAY_RE = re.compile(
    r"\bnext\s+(monday|mon|tuesday|tues|tue|wednesday|wed|thursday|thurs|thur|thu|"
    r"friday|fri|saturday|sat|sunday|sun)\b",
    re.IGNORECASE,
)

_SINCE_IN_ON_DATE_RE = re.compile(
    r"\b(?P<prep>since|from|in|on|as of|until)\s+"
    r"(?P<expr>(?:\d{4}-\d{2}(?:-\d{2})?)|"
    r"(?:(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"(?:\s+\d{1,2},?)?\s+\d{4})|"
    r"(?:\d{1,2}\s+(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+\d{4})|"
    r"(?:\d{4}))\b",
    re.IGNORECASE,
)
_REL_NAMED_RE = re.compile(
    r"\b(last year|last month|last weekend|last week|this month|this week|"
    r"next month|next week|yesterday|today)\b",
    re.IGNORECASE,
)

# Sentence splitting that preserves decimal version numbers (e.g. 3.10) and keeps terminal ? / !
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<!\d)(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bMrs)(?<=[.!?])\s+|\s*;\s*"
)

_KNOWN_LANGUAGES: frozenset[str] = frozenset(
    {
        "python", "rust", "go", "golang", "java", "javascript", "typescript",
        "c", "c++", "c#", "ruby", "php", "swift", "kotlin", "scala", "r",
        "sql", "bash", "perl", "haskell", "elixir", "lua", "matlab",
        "english", "spanish", "french", "german", "italian", "portuguese",
        "mandarin", "chinese", "japanese", "korean", "hindi", "arabic",
        "russian", "dutch", "swedish", "polish", "turkish", "vietnamese",
        "sign language", "asl",
    }
)

_BAD_SUBJECT_WORDS: frozenset[str] = frozenset(
    {
        "", "i", "me", "my", "we", "us", "our", "you", "your", "it", "its",
        "this", "that", "these", "those", "there", "here", "who", "what",
        "which", "when", "where", "why", "how", "hey", "hi", "hello", "yeah",
        "yes", "no", "wow", "oh", "ah", "aww", "cool", "great", "awesome",
        "nice", "good", "thanks", "thank", "sorry", "ok", "okay", "just",
        "really", "actually", "anyway", "well", "so", "and", "but", "or",
        "everyone", "everything", "something", "nothing", "someone", "anyone",
        "mine", "yours", "theirs", "their", "his", "her", "they", "them",
        "also", "still", "always", "never", "even", "only", "really",
        "family's", "your future family",
        "sounds", "looks", "feels", "seems", "the", "a", "an", "some", "many",
        "starting", "trying", "making", "being", "having", "getting", "doing", "going",
    }
)

_BAD_OBJECT_WORDS: frozenset[str] = frozenset(
    {
        "", "it", "this", "that", "these", "those", "them", "they", "me",
        "you", "us", "him", "her", "in", "out", "up", "down", "on", "off",
        "here", "there", "awesome", "great", "cool", "fun", "good", "nice",
        "tough", "hard", "easy", "amazing", "wonderful", "exciting", "excited",
        "happy", "sad", "bad", "fine", "okay", "ok", "true", "false",
        "a lot", "lots", "much", "more", "most", "something", "anything",
        "nothing", "everything", "too", "also", "very", "really", "well",
    }
)

_INANIMATE_EMPLOYER_SUBJS: frozenset[str] = frozenset(
    {
        "it", "that", "this", "which", "what", "desserts", "recipes", "plan",
        "plans", "idea", "ideas", "system", "method", "schedule", "routine",
        "everything", "nothing", "something", "anything",
    }
)

_GREETING_PREFIX_RE = re.compile(
    r"^(?:"
    r"(?:hey|hi|hello|dear)\s+[^,!?.]+[!,.]*\s*|"
    r"(?:good|great|nice|so\s+good)\s+to\s+(?:see|hear\s+from)\s+(?:you|ya)(?:\s+too)?[!,.]*\s*|"
    r"how\s+(?:have\s+you\s+been|are\s+you|is\s+it\s+going)[!?,.]*\s*|"
    r"long\s+time\s+no\s+(?:see|talk|chat)[!,.]*\s*|"
    r"what(?:'s|\s+is)\s+(?:up|new)(?:\s+with\s+you)?[!?,.]*\s*|"
    r"(?:wow|oh|aww|yeah|yep|yup|totally|definitely|glad\s+you\s+asked|btw|by\s+the\s+way)[,!.\s-]+|"
    r"(?:thanks|thank\s+you)(?:\s+[A-Z][a-z]+)?[!,.]*\s*|"
    r"sorry\s+to\s+hear\s+that[!,.]*\s*|"
    r"that\s+sounds\s+(?:great|awesome|cool|amazing|tough|hard|fun)[!,.]*\s*|"
    r"since\s+we\s+last\s+(?:chatted|talked|met|spoke)[,!.\s]+|"
    r"a\s+lot(?:'s|\s+has)\s+happened(?:\s+since\s+we\s+last\s+chatted)?[!,.:\s-]*"
    r")+",
    re.IGNORECASE,
)

_FILLER_SENTENCE_RE = re.compile(
    r"^(?:"
    r"(?:hey|hi|hello|wow|oh|aww|yeah|yep|yup|thanks|thank\s+you|sorry|ok|okay|lol|haha)[^a-z0-9]*$|"
    r"(?:it|that|this)\s+(?:was|is|sounds|looks|seems)\s+(?:so\s+)?(?:awesome|great|cool|amazing|fun|tough|hard|rewarding|exciting|nice|interesting|incredible|thought-provoking)[^a-z0-9]*$|"
    r"(?:good|great|nice)\s+to\s+(?:see|hear\s+from)\s+you.*$|"
    r"long\s+time\s+no\s+(?:see|talk).*$|"
    r"(?:how\s+(?:are|have)\s+you|what(?:'s|\s+is)\s+(?:up|new)|anything\s+(?:new|exciting|else)).*$|"
    r"(?:you(?:'re|\s+are)\s+(?:so\s+)?(?:kind|sweet|awesome|amazing|doing\s+(?:an\s+)?awesome)).*$|"
    r"(?:check\s+it\s+out|take\s+care|see\s+you\s+(?:soon|later)|talk\s+soon).*$"
    r")",
    re.IGNORECASE,
)

_POSSESSIVE_REL_MAP: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bmy\s+(brother|sister|mom|mother|dad|father|husband|wife|partner|spouse|son|daughter|kid|kids|children|family|dog|cat|pet|doctor|professor|boss|friend|neighbor|roommate|mentor|therapist)\b", re.IGNORECASE), "{speaker}'s {rel}"),
    (re.compile(r"\bmy\s+old\s+([a-zA-Z0-9_-]+)\b", re.IGNORECASE), "{speaker}'s old {rel}"),
]


def _resolve_last_weekday(ref: datetime, weekday_idx: int) -> datetime:
    days_back = (ref.weekday() - weekday_idx) % 7
    if days_back == 0:
        days_back = 7
    return ref - timedelta(days=days_back)


def _resolve_next_weekday(ref: datetime, weekday_idx: int) -> datetime:
    days_ahead = (weekday_idx - ref.weekday()) % 7
    if days_ahead == 0:
        days_ahead = 7
    return ref + timedelta(days=days_ahead)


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

    # Named weekdays: "last Saturday", "last Tues", "next Saturday"
    def _last_wd_sub(match: re.Match[str]) -> str:
        nonlocal valid_from
        wd = _WEEKDAYS.get(match.group(1).lower())
        if wd is not None:
            valid_from = _resolve_last_weekday(ref, wd)
        return ""

    def _next_wd_sub(match: re.Match[str]) -> str:
        nonlocal valid_from
        wd = _WEEKDAYS.get(match.group(1).lower())
        if wd is not None:
            valid_from = _resolve_next_weekday(ref, wd)
        return ""

    cleaned = _LAST_WEEKDAY_RE.sub(_last_wd_sub, cleaned)
    cleaned = _NEXT_WEEKDAY_RE.sub(_next_wd_sub, cleaned)

    # Relative dates: "last year", "last month", "yesterday", "N years/months ago"
    def _rel_named_sub(match: re.Match[str]) -> str:
        nonlocal valid_from
        phrase = match.group(1).lower()
        if phrase == "last year":
            valid_from = ref - relativedelta(years=1)
        elif phrase == "last month":
            valid_from = ref - relativedelta(months=1)
        elif phrase in {"last week", "last weekend"}:
            valid_from = ref - relativedelta(weeks=1)
        elif phrase == "yesterday":
            valid_from = ref - relativedelta(days=1)
        elif phrase in {"today", "this week", "this month"}:
            valid_from = ref
        elif phrase == "next week":
            valid_from = ref + relativedelta(weeks=1)
        elif phrase == "next month":
            valid_from = ref + relativedelta(months=1)
        return ""

    cleaned = _REL_NAMED_RE.sub(_rel_named_sub, cleaned)

    m_few = _REL_FEW_AGO_RE.search(cleaned)
    if m_few:
        unit = m_few.group(1).lower()
        if not unit.endswith("s"):
            unit += "s"
        valid_from = ref - relativedelta(**{unit: 3})
        cleaned = _REL_FEW_AGO_RE.sub("", cleaned, count=1)

    for pattern, unit in (
        (_REL_YEARS_AGO_RE, "years"),
        (_REL_MONTHS_AGO_RE, "months"),
        (_REL_WEEKS_AGO_RE, "weeks"),
        (_REL_DAYS_AGO_RE, "days"),
    ):
        m_rel = pattern.search(cleaned)
        if m_rel:
            qty = int(m_rel.group(1))
            valid_from = ref - relativedelta(**{unit: qty})
            cleaned = pattern.sub("", cleaned, count=1)

    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .,")
    return cleaned, ctx, valid_from, valid_to


def _clean_object_phrase(obj: str) -> str:
    """Trim trailing commentary, punctuation, and leading filler articles."""
    text = obj.strip()
    # Cut trailing commentary clauses introduced by dashes or relative/reason/reaction clauses
    text = re.split(
        r"\s+(?:—|–|-)\s+(?:it|that|which|they|and\s+it|really|so|because|took\s+a)\b|"
        r",?\s+(?:which\s+(?:is|was|are|were|has|helps|makes)|where\s+I|so\s+I|and\s+I|because\s+it|"
        r"and\s+it(?:'s|\s+is|\s+was)|it\s+(?:is|was)\s+(?:so|really|super|very|great|fun|awesome|cool|amazing)|"
        r"check\s+it\s+out)\b",
        text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    text = re.sub(r"^(?:a|an|the)\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip(" .,!?;:-'\"")
    return text


def _is_valid_triple(subj: str, pred: str, obj: str) -> bool:
    """Validate extracted triple quality and reject meaningless/incomplete facts."""
    s = subj.strip()
    p = pred.strip()
    o = obj.strip()
    if not s or not p or not o:
        return False
    if p == "has_attribute":
        return False
    if len(s) > 70 or len(o) > 120:
        return False
    s_low = s.lower()
    o_low = o.lower()
    if s_low in _BAD_SUBJECT_WORDS or o_low in _BAD_OBJECT_WORDS:
        return False
    if "?" in s or "?" in o:
        return False
    if len(o) < 2 and not o.isdigit():
        return False
    # Reject conversational pronoun/clause/question subjects
    if re.match(
        r"^(?:who|what|which|where|when|why|how|yeah|hey|wow|uh|um|"
        r"do|does|did|is|are|was|were|have|has|had|can|could|would|will|should|"
        r"any|you|your|you're|you've|it|its|it's|that|that's|there|there's|their|this|these|those)\b",
        s_low,
    ):
        return False
    if any(tok in s_low for tok in (" since ", " when ", " because ", " have ", " has ", " am ", " is ", " are ", " get ", " got ", " of ")):
        return False
    if s_low.endswith((" looks", " sounds", " feels", " seems", " of", " to", " for", " with", "'s", "s'", " have", " has", " had", " would", " could", " should", " will", " both")):
        return False
    if len(s.split()) > 4:
        return False
    if p == "does_activity" and (
        o_low.startswith(("me ", "you ", "him ", "her ", "us ", "them ", "this ", "that ", "my best", "his best", "her best", "well", "fine", "great", "good"))
        or o_low in {"this", "that", "it", "best", "my best", "well", "fine"}
        or o_low.endswith("'s best")
    ):
        return False
    if p == "plans_to" and (o_low.startswith("to ") or "lucky to" in o_low or o_low in {"pass it on to others"}):
        return False
    if p == "owns" and (
        o_low.startswith(("had ", "been ", "done ", "made ", "gone ", "seen ", "come ", "to ", "a lot ", "loads of ", "your ", "idea"))
        or o_low in {"guts", "time", "fun", "goals", "your back", "blast together", "something to remember her by", "idea"}
    ):
        return False
    if s_low in _INANIMATE_EMPLOYER_SUBJS and p in {"works_at", "lives_in", "likes", "joined"}:
        return False
    # Reject non-language objects for knows_language
    if p == "knows_language":
        if o_low.startswith(("to ", "if ", "what", "how", "that ", "when ", "where ", "why ")):
            return False
        if o_low not in _KNOWN_LANGUAGES and len(o.split()) > 2:
            return False
    return True


def _expand_contractions(text: str) -> str:
    """Normalize common English conversational contractions."""
    replacements = [
        (r"\bI'm\b", "I am"),
        (r"\bi'm\b", "I am"),
        (r"\bI've\b", "I have"),
        (r"\bi've\b", "I have"),
        (r"\bI'll\b", "I will"),
        (r"\bi'll\b", "I will"),
        (r"\bI'd\b", "I would"),
        (r"\bwe're\b", "we are"),
        (r"\bwe've\b", "we have"),
        (r"\bwe'll\b", "we will"),
        (r"\byou're\b", "you are"),
        (r"\byou've\b", "you have"),
        (r"\byou'll\b", "you will"),
        (r"\bit's\b", "it is"),
        (r"\bthat's\b", "that is"),
        (r"\bthere's\b", "there is"),
        (r"\bdon't\b", "do not"),
        (r"\bdoesn't\b", "does not"),
        (r"\bdidn't\b", "did not"),
        (r"\bcan't\b", "cannot"),
        (r"\bwon't\b", "will not"),
        (r"\bisn't\b", "is not"),
        (r"\baren't\b", "are not"),
        (r"\bwasn't\b", "was not"),
        (r"\bgonna\b", "going to"),
        (r"\bwanna\b", "want to"),
        (r"\btryna\b", "trying to"),
        (r"\bedu\b", "education"),
        (r"\bfam\b", "family"),
    ]
    out = text
    for pat, rep in replacements:
        out = re.sub(pat, rep, out, flags=re.IGNORECASE)
    return out


class _PatternRule:
    """Internal regex extraction rule mapping a sentence match to (subject, predicate, object)."""

    def __init__(
        self,
        pattern: str,
        predicate: str,
        subj_group: int = 1,
        obj_group: int = 2,
        is_historical: bool = False,
        is_supersedes: bool = False,
    ):
        self.regex = re.compile(pattern, re.IGNORECASE)
        self.predicate = predicate
        self.subj_group = subj_group
        self.obj_group = obj_group
        self.is_historical = is_historical
        self.is_supersedes = is_supersedes


# Deterministic technical/HR rules (checked first to preserve 100% compatibility)
_TECHNICAL_RULES: list[_PatternRule] = [
    _PatternRule(
        r"^Python\s+(?P<obj>\d+(?:\.\d+)+)\s+(?:is\s+)?installed\s+on\s+(?P<subj>.+)$",
        "uses_python_version",
        subj_group=2,
        obj_group=1,
    ),
    _PatternRule(
        r"^(?P<subj>.+?)\s+(?:used to\s+(?:use|run)|previously\s+(?:used|ran)|formerly\s+(?:used|ran)|"
        r"(?:now\s+)?(?:uses?|runs?|running|migrated\s+to|upgraded\s+to|switched\s+to|updated\s+to))\s+"
        r"Python\s+(?P<obj>\d+(?:\.\d+)*)$",
        "uses_python_version",
    ),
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
    _PatternRule(
        r"^(?P<subj>.+?)\s+(?:used to\s+use|previously\s+used|"
        r"(?:now\s+)?(?:uses?|runs?|migrated\s+(?:database\s+)?to|switched\s+(?:database\s+)?to))\s+"
        r"(?P<obj>(?:PostgreSQL|Postgres|MySQL|MongoDB|Redis|SQLite|MariaDB|DynamoDB|Oracle)(?:\s+\d+(?:\.\d+)*)?)$",
        "uses_database",
    ),
    _PatternRule(
        r"^(?P<subj>.+?)\s+(?:used to\s+run|previously\s+ran|(?:now\s+)?(?:runs?(?:\s+on)?|upgraded\s+to|migrated\s+to))\s+"
        r"(?P<obj>(?:Ubuntu|Debian|Alpine|CentOS|RHEL|Fedora|Windows|Linux|macOS)(?:\s+[\w.]+)?)$",
        "runs_on_os",
    ),
    _PatternRule(
        r"^(?P<subj>.+?)\s+(?:is\s+|was\s+)?(?:hosted|deployed|located)\s+in\s+(?:region\s+)?(?P<obj>[a-z0-9-]+)$",
        "hosted_in_region",
    ),
    _PatternRule(
        r"^(?P<subj>.+?)\s+(?:listens\s+on\s+port|uses\s+port|has\s+port)\s+(?P<obj>\d{2,5})$",
        "has_port",
    ),
    _PatternRule(
        r"^(?P<subj>.+?)\s+(?:is\s+|was\s+)?(?:owned|managed|maintained)\s+by\s+(?P<obj>.+)$",
        "owned_by",
    ),
    _PatternRule(
        r"^(?P<subj>.+?)\s+(?:depends\s+on|requires)\s+(?P<obj>.+)$",
        "depends_on",
    ),
    _PatternRule(
        r"^(?P<subj>.+?)\s+status\s+(?:is|was)\s+(?P<obj>.+)$",
        "status",
    ),
    _PatternRule(
        r"^(?P<subj>.+?)\s+(?:is|became)\s+(?P<obj>healthy|degraded|down|offline|online|deprecated|retired|active)$",
        "status",
    ),
]

_HR_AND_CONVERSATIONAL_RULES: list[_PatternRule] = [
    # Employment (strictly explicit employment verbs)
    _PatternRule(
        r"^(?P<subj>[A-Z][A-Za-z0-9_' -]{0,40}?)\s+(?:used to\s+work|previously\s+worked|formerly\s+worked|"
        r"(?:now\s+)?works?(?:\s+at|\s+for)|is\s+employed\s+(?:at|by)|got\s+a\s+job\s+at|started\s+working\s+at)\s+(?P<obj>.+)$",
        "works_at",
    ),
    # Occupation / job role
    _PatternRule(
        r"^(?P<subj>[A-Z][A-Za-z0-9_' -]{0,40}?)\s+(?:works?\s+as|am|is)\s+(?:a|an)\s+"
        r"(?P<obj>(?:software\s+)?engineer|developer|teacher|nurse|doctor|student|artist|designer|"
        r"banker|accountant|manager|counselor|therapist|lawyer|writer|chef|musician|dancer|"
        r"volunteer|entrepreneur|researcher|professor|analyst|consultant|photographer|architect|pilot)\b.*$",
        "occupation",
    ),
    # Cessation / job loss / quit (allow resolved possessive "<Name>'s job")
    _PatternRule(
        r"^(?P<subj>[A-Z][A-Za-z0-9_' -]{0,35}?)\s+(?:lost\s+(?:his|her|their|my|[A-Z][A-Za-z0-9_'-]+'s)\s+job\s+(?:as\s+(?:a|an)\s+|at\s+)|"
        r"quit\s+|stopped\s+(?:doing\s+|playing\s+|going\s+to\s+)?|gave\s+up\s+|no\s+longer\s+(?:work\s+at|live\s+in|do|play)\s+)(?P<obj>.+)$",
        "stopped",
        is_supersedes=True,
    ),
    # Location
    _PatternRule(
        r"^(?P<subj>[A-Z][A-Za-z0-9_' -]{0,40}?)\s+(?:used to\s+live|previously\s+lived|"
        r"(?:now\s+)?(?:lives?|resides?|based|located)\s+in|moved\s+to|relocated\s+to)\s+(?P<obj>[A-Z][A-Za-z0-9 ,.-]+)$",
        "lives_in",
    ),
    # Hometown / origin
    _PatternRule(
        r"^(?P<subj>[A-Z][A-Za-z0-9_' -]{0,40})\s+(?:am\s+from|is\s+from|was\s+born\s+in|grew\s+up\s+in)\s+(?P<obj>[A-Z][A-Za-z0-9 ,.-]+)$",
        "hometown",
    ),
    # Language
    _PatternRule(
        r"^(?P<subj>[A-Z][A-Za-z0-9_' -]{0,40})\s+(?:knows|speaks|programs\s+in)\s+(?P<obj>.+)$",
        "knows_language",
    ),
    # Preferences (prefers X over Y)
    _PatternRule(
        r"^(?P<subj>[A-Z][A-Za-z0-9_' -]{0,40})\s+(?:prefers?|would\s+rather\s+have)\s+(?P<obj>.+?)(?:\s+(?:over|to|instead\s+of)\s+.+)?$",
        "prefers",
    ),
    # Dislikes / negated likes
    _PatternRule(
        r"^(?P<subj>[A-Z][A-Za-z0-9_' -]{0,40})\s+(?:do\s+not\s+like|does\s+not\s+like|did\s+not\s+like|"
        r"dislikes?|hates?|cannot\s+stand|never\s+liked|is\s+not\s+a\s+fan\s+of|am\s+not\s+a\s+fan\s+of)\s+(?P<obj>.+)$",
        "dislikes",
        is_supersedes=True,
    ),
    # Likes / loves / hobbies (guard against "looks/sounds/feels/seems like" and "moments/things like")
    _PatternRule(
        r"^(?P<subj>[A-Z][A-Za-z0-9_' -]{0,30}?)\s+"
        r"(?:really\s+|truly\s+)?(?:loves?|likes?|enjoys?|adores?|"
        r"(?:am|is)\s+(?:passionate\s+about|really\s+into|into|fond\s+of))\s+(?P<obj>(?!that\s+are\b).+)$",
        "likes",
    ),
    # Allergies
    _PatternRule(
        r"^(?P<subj>[A-Z][A-Za-z0-9_' -]{0,40})\s+(?:am|is|are)\s+allergic\s+to\s+(?P<obj>.+)$",
        "allergic_to",
    ),
    # Joined organization / group / program
    _PatternRule(
        r"^(?P<subj>[A-Z][A-Za-z0-9_' -]{0,40})\s+(?:just\s+|recently\s+)?joined\s+(?P<obj>.+)$",
        "joined",
    ),
    # Attended / went to / visited / participated in (also "have been to <Place>")
    _PatternRule(
        r"^(?P<subj>[A-Z][A-Za-z0-9_' -]{0,35}?)\s+(?:went\s+to|attended|visited|participated\s+in|"
        r"(?:have|has)\s+been\s+(?:only\s+)?to|"
        r"took\s+(?:a\s+|his\s+|her\s+|their\s+family\s+on\s+a\s+)?(?:road\s+)?trip\s+to|"
        r"went\s+on\s+(?:a\s+)?(?:road\s+)?trip\s+to|got\s+back\s+from|ran|had\s+dinner\s+with|"
        r"had\s+(?:an\s+)?(?:interview|check-up|meeting|appointment)\s+(?:for|with)\s+)(?P<obj>.+)$",
        "attended",
    ),
    # Activities / volunteering / workouts / instruments / present-continuous actions
    _PatternRule(
        r"^(?P<subj>[A-Z][A-Za-z0-9_' -]{0,35}?)\s+(?:(?:just\s+|recently\s+)?started\s+(?:doing|playing|learning|taking|hitting|reading|writing|practicing|going\s+to)|"
        r"(?:am|is)\s+(?:currently\s+)?(?:doing|practicing|playing|volunteering\s+at|volunteering\s+for|"
        r"reading|rehearsing|hosting|expanding|offering|preparing|training\s+for|working\s+on|teaching)|"
        r"volunteers?\s+(?:at|for)|teamed\s+up\s+with|plays?|practices?)\s+(?P<obj>.+)$",
        "does_activity",
    ),
    # Education
    _PatternRule(
        r"^(?P<subj>[A-Z][A-Za-z0-9_' -]{0,40})\s+(?:(?:am|is)\s+(?:studying|majoring\s+in|taking\s+(?:a\s+)?class(?:es)?\s+in|continuing)|"
        r"graduated\s+from|studied)\s+(?P<obj>.+)$",
        "education",
    ),
    # Plans / goals / research (exclude "starting to realize", require concrete plans)
    _PatternRule(
        r"^(?P<subj>[A-Z][A-Za-z0-9_' -]{0,40}?)\s+(?:(?:am|is)\s+(?:planning\s+to|hoping\s+to|thinking\s+about|"
        r"considering|researching|looking\s+into|starting\s+(?!to\b)|going\s+to)|"
        r"plans?\s+to|wants?\s+to|hopes?\s+to)\s+(?P<obj>.+)$",
        "plans_to",
    ),
    # Ownership / adoption / purchases (explicit acquisition or concrete possession nouns)
    _PatternRule(
        r"^(?P<subj>[A-Z][A-Za-z0-9_' -]{0,30}?)\s+(?:adopted|bought|owns?|got\s+(?:a\s+|an\s+)?(?:new\s+)?)"
        r"(?P<obj>.+)$",
        "owns",
    ),
    _PatternRule(
        r"^(?P<subj>[A-Z][A-Za-z0-9_' -]{0,30}?)\s+(?:have|has)\s+(?:a\s+|an\s+|two\s+|three\s+|four\s+|some\s+)?"
        r"(?:new\s+|old\s+)?(?P<obj>(?:[a-zA-Z0-9' -]*\b)?(?:dog|cat|puppy|kitten|pet|turtle|bird|fish|"
        r"car|prius|truck|bike|bicycle|camera|guitar|violin|piano|house|apartment|home|room|bench|"
        r"kid|kids|child|children|son|daughter|brother|sister|twin|twins|family|partner|husband|wife|"
        r"pendant|necklace|ring|photo|picture|painting|garden|plant|plants|book|books|game|console|job|degree)\b.*)$",
        "owns",
    ),
    # Creative works & launched/developed/opened projects
    _PatternRule(
        r"^(?P<subj>[A-Z][A-Za-z0-9_' -]{0,35}?)\s+(?:(?:have|has)\s+)?(?:painted|wrote|baked|created|built|"
        r"launched|developed|designed|opened|took\s+(?:a\s+)?(?:photo|picture|shot)\s+of)\s+(?P<obj>.+)$",
        "created",
    ),
    # Relationship / social meetings
    _PatternRule(
        r"^(?P<subj>[A-Z][A-Za-z0-9_' -]{0,40})\s+(?:met|is\s+married\s+to|married|is\s+engaged\s+to|is\s+friends\s+with)\s+(?P<obj>.+)$",
        "relationship",
    ),
    # Notable life/technical events (require word boundary and space/end after verb)
    _PatternRule(
        r"^(?P<subj>[A-Z][A-Za-z0-9_' -]{0,40}?)\s+(?:passed\s+away|broke\s+down|(?:finished|won|failed|sold)\b\s+(?P<obj>.+))$",
        "experienced",
    ),
    _PatternRule(
        r"^(?P<subj>[A-Z][A-Za-z0-9_' -]{0,40}?)\s+(?P<obj>passed\s+away|broke\s+down)$",
        "experienced",
    ),
]

_BASELINE_RULES: list[_PatternRule] = list(_TECHNICAL_RULES) + [
    _PatternRule(
        r"^(?P<subj>.+?)\s+(?:used to\s+work|previously\s+worked|formerly\s+worked|"
        r"(?:now\s+)?works?(?:\s+at|\s+for)|employed\s+(?:at|by))\s+(?P<obj>.+)$",
        "works_at",
    ),
    _PatternRule(
        r"^(?P<subj>.+?)\s+(?:just\s+)?joined\s+(?:a\s+|an\s+|the\s+)?(?P<obj>.+)$",
        "joined",
    ),
    _PatternRule(
        r"^(?P<subj>.+?)\s+(?:used to\s+live|previously\s+lived|(?:now\s+)?(?:lives?|resides?|based|located)\s+in|moved\s+to|relocated\s+to)\s+(?P<obj>.+)$",
        "lives_in",
    ),
    _PatternRule(
        r"^(?P<subj>.+?)\s+(?:knows|speaks|programs\s+in)\s+(?P<obj>.+)$",
        "knows_language",
    ),
]


class BaselineRuleExtractor:
    """Original regex-only extractor preserved for reproducible baseline benchmarking."""

    def extract(
        self,
        text: str,
        source: Source,
        confidence: float = 0.85,
        reference_date: Optional[datetime] = None,
        extra_context: Optional[dict[str, str]] = None,
    ) -> list[Fact]:
        facts: list[Fact] = []
        cleaned_input = re.sub(r"^\s*[A-Za-z][A-Za-z0-9_-]*\s*:\s*", "", text.strip())
        raw_clauses = [c.strip() for c in re.split(r"(?<!\d)\.(?!\d)\s+|\s*;\s*", cleaned_input) if c.strip()]
        if not raw_clauses:
            raw_clauses = [cleaned_input]
        speaker = (extra_context or {}).get("speaker", "")

        for clause in raw_clauses:
            c = re.sub(r"^(?:Hey\s+[^,!?.]+[!,.]\s*)+", "", clause, flags=re.IGNORECASE)
            if speaker:
                c = re.sub(r"^I\s+", f"{speaker} ", c, flags=re.IGNORECASE)
            cleaned, ctx, parsed_vf, parsed_vt = extract_context_and_dates(
                c, reference_date=reference_date or source.timestamp
            )
            if extra_context:
                ctx.update({k: v.lower() for k, v in extra_context.items()})
            intent_sup = bool(_SUPERCEDES_RE.search(c))
            intent_hist = bool(_HISTORICAL_RE.search(c)) or (parsed_vt is not None)
            for rule in _BASELINE_RULES:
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
                    break
        return facts


class RuleExtractor:
    """Speaker-aware deterministic extractor for both structured and conversational text."""

    @staticmethod
    def _detect_speaker(text: str, extra_context: Optional[dict[str, str]]) -> tuple[str, str]:
        speaker = (extra_context or {}).get("speaker", "").strip()
        m_spk = re.match(r"^\s*([A-Z][A-Za-z0-9_ -]{0,30})\s*:\s*(.+)$", text.strip(), re.DOTALL)
        if m_spk:
            if not speaker:
                speaker = m_spk.group(1).strip()
            body = m_spk.group(2).strip()
            return speaker, body
        return speaker, text.strip()

    @staticmethod
    def _split_clauses(text: str) -> list[str]:
        # Split on sentence boundaries while keeping decimals (3.10) intact
        parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(text) if p and p.strip()]
        out: list[str] = []
        for part in parts:
            # Also split coordinate clauses like ", so I ..." or ", and I ..."
            subparts = re.split(
                r",\s*(?:so|and|but)\s+(?=(?:I|we|my|he|she|they|[A-Z][a-z]+)\b)",
                part,
                flags=re.IGNORECASE,
            )
            for sp in subparts:
                sp = sp.strip(" ,")
                if sp:
                    out.append(sp)
        return out

    @staticmethod
    def _resolve_speaker_pronouns(clause: str, speaker: str) -> str:
        c = _expand_contractions(clause.strip())
        c = _GREETING_PREFIX_RE.sub("", c).strip()
        if not c or not speaker:
            return c

        # Implicit first-person ellipsis at start of sentence
        prog_ellipsis = r"(?:researching|volunteering|studying|working|planning|looking\s+into|going\s+to|hoping\s+to|considering|doing(?!\s+well\b))"
        if re.match(rf"^{prog_ellipsis}\b", c, re.IGNORECASE):
            c = f"{speaker} is {c[0].lower()}{c[1:]}"
        else:
            ellipsis_verbs = (
                r"(?:lost\s+my\s+job|been\s+(?:busy|only\s+to|to)\s+|just\s+(?:got\s+back|launched|started|teamed\s+up)|"
                r"got\s+(?:back\s+from|the\s+tattoo|a\s+new)|"
                r"started\s+(?:doing|playing|learning|hitting|reading|writing|practicing|going)|"
                r"had\s+(?:a|an)\s+|went\s+(?:to|on)\s+|"
                r"joined\s+|adopted\s+|bought\s+|visited\s+|painted\s+|moved\s+to)"
            )
            if re.match(rf"^{ellipsis_verbs}", c, re.IGNORECASE):
                if re.match(r"^been\s+", c, re.IGNORECASE):
                    c = f"{speaker} have {c[0].lower()}{c[1:]}"
                else:
                    c = f"{speaker} {c[0].lower()}{c[1:]}" if len(c) > 1 else c

        # Strip discourse prefixes before I / we (e.g. "and btw - ", "oh, and ")
        c = re.sub(r"^(?:especially\s+after|especially|also|and\s+btw|btw|and|but|so)[\s,-]+", "", c, flags=re.IGNORECASE)

        # Leading temporal adverb + I / We (keep temporal phrase so extract_context_and_dates parses valid_from!)
        c = re.sub(
            r"^(?P<tadv>(?:last\s+\w+|yesterday|today|recently|currently|now|actually|unfortunately|luckily|hopefully)\s*,?\s*)(?:I|we)(?:\s+all)?\s+",
            lambda m: f"{m.group('tadv')}{speaker} ",
            c,
            flags=re.IGNORECASE,
        )
        # Strip non-date discourse adverbs left at start after resolving
        c = re.sub(r"^(?:recently|currently|actually|unfortunately|luckily|hopefully)\s*,?\s+", "", c, flags=re.IGNORECASE)
        # Leading I / We
        c = re.sub(r"^(?:I|we)(?:\s+all)?\s+", f"{speaker} ", c, flags=re.IGNORECASE)
        # Embedded ", I " or " that I "
        c = re.sub(r"\b(?:I|we)\s+(?=(?:am|have|had|will|would|was|were|went|joined|moved|live|work|like|love|prefer|enjoy|hate|dislike|started|got|adopted|bought|painted|visited|ran|play|volunteer|plan|want|lost|quit|stopped)\b)", f"{speaker} ", c, flags=re.IGNORECASE)

        # Possessive family / personal relations ("my brother" -> "Caroline's brother")
        for pat, tmpl in _POSSESSIVE_REL_MAP:
            c = pat.sub(
                lambda m: tmpl.format(speaker=speaker, rel=m.group(1).lower()),
                c,
            )
        # Resolve remaining possessive "my"/"our" inside clauses -> "<speaker>'s"
        c = re.sub(r"\b(?:my|our)\s+", f"{speaker}'s ", c, flags=re.IGNORECASE)
        return c

    def _extract_clause(
        self,
        raw_clause: str,
        resolved_clause: str,
        source: Source,
        confidence: float,
        reference_date: datetime,
        extra_context: Optional[dict[str, str]],
        speaker: str,
    ) -> list[Fact]:
        if not resolved_clause or resolved_clause.endswith("?") or _FILLER_SENTENCE_RE.match(resolved_clause):
            return []

        cleaned, ctx, parsed_vf, parsed_vt = extract_context_and_dates(
            resolved_clause, reference_date=reference_date
        )
        if extra_context:
            for k, v in extra_context.items():
                if k not in {"dataset", "session_id", "dialogue_id", "speaker", "turn_index"}:
                    ctx[k] = str(v).lower()

        metadata: dict[str, Any] = {}
        if extra_context:
            for mk in ("dataset", "session_id", "dialogue_id", "speaker", "turn_index"):
                if mk in extra_context:
                    metadata[mk] = extra_context[mk]
        if speaker and "speaker" not in metadata:
            metadata["speaker"] = speaker

        intent_sup = bool(_SUPERCEDES_RE.search(resolved_clause))
        intent_hist = bool(_HISTORICAL_RE.search(resolved_clause)) or (parsed_vt is not None)

        all_rules = _TECHNICAL_RULES + _HR_AND_CONVERSATIONAL_RULES
        for rule in all_rules:
            m = rule.regex.match(cleaned)
            if not m:
                continue
            subj = m.group("subj").strip(" ,:-")
            if rule not in _TECHNICAL_RULES:
                subj = re.sub(r"^(?:now|also|then|so|well|actually|recently)\s+", "", subj, flags=re.IGNORECASE).strip()
                subj = re.sub(r"\s+(?:just|also|still|already|recently|really|actually|now)$", "", subj, flags=re.IGNORECASE).strip()
            raw_obj = (m.group("obj") or "").strip() if "obj" in m.groupdict() else ""
            if rule.predicate == "experienced" and not raw_obj:
                # e.g. "My old Prius broke down" -> object = "broke down"
                raw_obj = cleaned[len(subj) :].strip()
            obj = (
                raw_obj
                if rule in _TECHNICAL_RULES
                else _clean_object_phrase(raw_obj)
            )
            if not _is_valid_triple(subj, rule.predicate, obj):
                continue

            vf = parsed_vf or (source.timestamp if not (intent_hist or rule.is_historical) else None)
            vt = parsed_vt or (source.timestamp if (intent_hist or rule.is_historical) and parsed_vf is None else None)
            return [
                Fact(
                    subject=subj,
                    predicate=rule.predicate,
                    object=obj,
                    valid_from=vf,
                    valid_to=vt,
                    recorded_at=source.timestamp,
                    confidence=confidence,
                    context=ctx,
                    metadata=metadata,
                    source=source,
                    raw_text=raw_clause,
                    intent_historical=intent_hist or rule.is_historical,
                    intent_supersedes=intent_sup or rule.is_supersedes,
                )
            ]
        return []

    def extract(
        self,
        text: str,
        source: Source,
        confidence: float = 0.85,
        reference_date: Optional[datetime] = None,
        extra_context: Optional[dict[str, str]] = None,
    ) -> list[Fact]:
        """Extract one or more validated structured Facts from text."""
        if not text or not text.strip():
            return []
        speaker, body = self._detect_speaker(text, extra_context)
        ref = ensure_utc(reference_date) or source.timestamp
        clauses = self._split_clauses(body)
        facts: list[Fact] = []
        seen: set[tuple[str, str, str]] = set()

        for clause in clauses:
            resolved = self._resolve_speaker_pronouns(clause, speaker)
            for fact in self._extract_clause(
                raw_clause=clause,
                resolved_clause=resolved,
                source=source,
                confidence=confidence,
                reference_date=ref,
                extra_context=extra_context,
                speaker=speaker,
            ):
                key = (fact.subject.lower(), fact.predicate, fact.object.lower())
                if key not in seen:
                    seen.add(key)
                    facts.append(fact)
        return facts


class HybridExtractor:
    """Hybrid extractor combining deterministic rules with offline NLP relation chunking.

    First applies RuleExtractor for high-precision technical and conversational patterns;
    for remaining declarative clauses with an identifiable named/speaker subject and
    meaningful verb-object structure, applies syntactic relation mapping without ever
    emitting generic `has_attribute` catch-all triples.
    """

    _NLP_VERB_MAP: list[tuple[re.Pattern[str], str, bool]] = [
        (re.compile(r"^(?:am|is)\s+(?:so\s+)?excited\s+about$", re.IGNORECASE), "plans_to", False),
        (re.compile(r"^(?:am|is)\s+interested\s+in$", re.IGNORECASE), "likes", False),
        (re.compile(r"^(?:am|is)\s+working\s+on$", re.IGNORECASE), "does_activity", False),
        (re.compile(r"^(?:have|has)\s+been\s+(?:doing|playing|practicing|learning|working\s+on)$", re.IGNORECASE), "does_activity", False),
        (re.compile(r"^(?:discovered|found\s+out|realized)$", re.IGNORECASE), "experienced", False),
        (re.compile(r"^(?:helped|volunteered\s+with|supported)$", re.IGNORECASE), "does_activity", False),
        (re.compile(r"^(?:celebrated|hosted|organized)$", re.IGNORECASE), "attended", False),
        (re.compile(r"^(?:collected|collects|keeps|kept)$", re.IGNORECASE), "owns", False),
        (re.compile(r"^(?:trained|exercised|worked\s+out)$", re.IGNORECASE), "does_activity", False),
        (re.compile(r"^(?:studied|learned)$", re.IGNORECASE), "education", False),
        (re.compile(r"^(?:got\s+promoted\s+to|became)$", re.IGNORECASE), "occupation", True),
        (re.compile(r"^(?:switched\s+to|changed\s+to)$", re.IGNORECASE), "prefers", True),
    ]

    _NLP_CLAUSE_RE = re.compile(
        r"^(?P<subj>(?:[A-Z][A-Za-z0-9_'-]+(?:\s+[A-Z][A-Za-z0-9_'-]+)?)(?:'s\s+[a-zA-Z]+)?)\s+"
        r"(?P<verb>(?:am|is|have\s+been|has\s+been)\s+[a-z]+(?:\s+[a-z]+){0,2}|"
        r"[a-z]+(?:ed|ing|s)?(?:\s+(?:to|in|on|at|with|for|about|from))?)\s+"
        r"(?P<obj>.+)$"
    )

    def __init__(self, rule_extractor: Optional[RuleExtractor] = None) -> None:
        self.rules = rule_extractor or RuleExtractor()

    def _nlp_fallback_clause(
        self,
        raw_clause: str,
        resolved_clause: str,
        source: Source,
        confidence: float,
        reference_date: datetime,
        extra_context: Optional[dict[str, str]],
        speaker: str,
    ) -> list[Fact]:
        if not resolved_clause or resolved_clause.endswith("?") or _FILLER_SENTENCE_RE.match(resolved_clause):
            return []
        cleaned, ctx, parsed_vf, parsed_vt = extract_context_and_dates(
            resolved_clause, reference_date=reference_date
        )
        m = self._NLP_CLAUSE_RE.match(cleaned)
        if not m:
            return []
        subj = m.group("subj").strip()
        verb = m.group("verb").strip()
        obj = _clean_object_phrase(m.group("obj"))

        mapped_pred: Optional[str] = None
        is_sup = False
        for v_pat, pred_name, sup_flag in self._NLP_VERB_MAP:
            if v_pat.match(verb):
                mapped_pred = pred_name
                is_sup = sup_flag
                break
        if mapped_pred is None:
            return []
        if not _is_valid_triple(subj, mapped_pred, obj):
            return []

        if extra_context:
            for k, v in extra_context.items():
                if k not in {"dataset", "session_id", "dialogue_id", "speaker", "turn_index"}:
                    ctx[k] = str(v).lower()
        metadata: dict[str, Any] = {"extractor": "hybrid_nlp"}
        if extra_context:
            for mk in ("dataset", "session_id", "dialogue_id", "speaker", "turn_index"):
                if mk in extra_context:
                    metadata[mk] = extra_context[mk]
        if speaker and "speaker" not in metadata:
            metadata["speaker"] = speaker

        intent_sup = is_sup or bool(_SUPERCEDES_RE.search(resolved_clause))
        intent_hist = bool(_HISTORICAL_RE.search(resolved_clause)) or (parsed_vt is not None)
        vf = parsed_vf or (source.timestamp if not intent_hist else None)
        vt = parsed_vt or (source.timestamp if intent_hist and parsed_vf is None else None)

        return [
            Fact(
                subject=subj,
                predicate=mapped_pred,
                object=obj,
                valid_from=vf,
                valid_to=vt,
                recorded_at=source.timestamp,
                confidence=round(max(0.5, confidence - 0.05), 4),
                context=ctx,
                metadata=metadata,
                source=source,
                raw_text=raw_clause,
                intent_historical=intent_hist,
                intent_supersedes=intent_sup,
            )
        ]

    def extract(
        self,
        text: str,
        source: Source,
        confidence: float = 0.85,
        reference_date: Optional[datetime] = None,
        extra_context: Optional[dict[str, str]] = None,
    ) -> list[Fact]:
        """Extract Facts using deterministic rules first, then NLP syntactic chunking."""
        if not text or not text.strip():
            return []
        speaker, body = self.rules._detect_speaker(text, extra_context)
        ref = ensure_utc(reference_date) or source.timestamp
        clauses = self.rules._split_clauses(body)
        facts: list[Fact] = []
        seen: set[tuple[str, str, str]] = set()

        for clause in clauses:
            resolved = self.rules._resolve_speaker_pronouns(clause, speaker)
            extracted = self.rules._extract_clause(
                raw_clause=clause,
                resolved_clause=resolved,
                source=source,
                confidence=confidence,
                reference_date=ref,
                extra_context=extra_context,
                speaker=speaker,
            )
            if not extracted:
                extracted = self._nlp_fallback_clause(
                    raw_clause=clause,
                    resolved_clause=resolved,
                    source=source,
                    confidence=confidence,
                    reference_date=ref,
                    extra_context=extra_context,
                    speaker=speaker,
                )
            for fact in extracted:
                key = (fact.subject.lower(), fact.predicate, fact.object.lower())
                if key not in seen:
                    seen.add(key)
                    facts.append(fact)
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

    Automatically falls back to HybridExtractor/RuleExtractor on missing keys,
    missing SDKs, network unavailability, or schema validation failure.
    """

    def __init__(self, fallback: Optional[RuleExtractor | HybridExtractor] = None) -> None:
        self.fallback = fallback or HybridExtractor()
        self.anthropic_key = os.getenv("ANTHROPIC_API_KEY")
        self.openai_key = os.getenv("OPENAI_API_KEY")
        self.available = bool(self.anthropic_key or self.openai_key)
        if not self.available:
            logger.info(
                "No ANTHROPIC_API_KEY or OPENAI_API_KEY found; LLMExtractor using offline fallback."
            )

    def extract(
        self,
        text: str,
        source: Source,
        confidence: float = 0.85,
        reference_date: Optional[datetime] = None,
        extra_context: Optional[dict[str, str]] = None,
    ) -> list[Fact]:
        """Extract Facts via LLM JSON output if configured, else offline fallback."""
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
            "Resolve first-person pronouns using the speaker if provided. "
            "Skip greetings and conversational filler. "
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
                if not _is_valid_triple(item.subject, item.predicate, item.object):
                    continue
                ctx = dict(item.context)
                metadata: dict[str, Any] = {"extractor": "llm"}
                if extra_context:
                    for k, v in extra_context.items():
                        if k in {"dataset", "session_id", "dialogue_id", "speaker", "turn_index"}:
                            metadata[k] = v
                        else:
                            ctx[k] = str(v).lower()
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
                        metadata=metadata,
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
                "LLMExtractor failed (%s); falling back to offline extractor.", exc
            )

        return self.fallback.extract(
            text,
            source=source,
            confidence=confidence,
            reference_date=reference_date,
            extra_context=extra_context,
        )
