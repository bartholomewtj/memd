"""Hybrid read path: double-quoted FTS5 (Porter + Trigram), SQLite literal/GLOB grep, revision promotion, RRF, abstention, and mem_read."""

from __future__ import annotations

import base64
import json
import math
import os
import re
import sqlite3
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from memd.auth import RANK_TO_TRUST, TRUST_RANK, AuthPrincipal, is_tainted, is_tainted_conn, latch_taint
from memd.context import (
    approx_tokens,
    find_newer_related_seqs,
    format_age,
    resolve_allowed_scopes,
)
from memd.db import Database
from memd.state import MemdError
from memd.temporal import (
    TemporalEntry,
    extract_exact_dates,
    extract_query_time_targets,
    is_temporal_query,
    parse_temporal_for_row,
    score_exact_day_match,
    score_temporal_entry,
)
from memd.vectors import VectorIndex

STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does", "for",
        "from", "has", "have", "how", "i", "in", "is", "it", "its", "of", "on", "or",
        "our", "should", "that", "the", "their", "them", "there", "these", "this",
        "to", "us", "was", "we", "were", "what", "when", "where", "which", "who",
        "why", "with", "would", "you", "your",
    }
)
# Additional unambiguous English pronouns/auxiliaries omitted from FTS/coverage tokens (never negation/temporal words)
_EXT_STOP_PRONOUNS = frozenset(
    {
        "am", "been", "being", "had", "he", "her", "hers", "him", "his",
        "me", "my", "mine", "she", "they",
    }
)
# Light function words filtered strictly on loose FTS-OR / Trigram fallback when AND yields zero matches
_FTS_OR_NOISE_STOPS = frozenset(
    {
        "use", "used", "using", "uses",
        "need", "needs", "needed",
        "she", "he", "her", "him", "his", "they", "them", "their",
        "should", "would", "could", "does", "did", "up",
    }
)

EPISTEMIC_TAG: dict[str, str] = {
    "user": "USER_VERIFIED",
    "agent": "AGENT_NOTE",
    "agent_tainted": "AGENT_TAINTED",
    "external": "UNTRUSTED_EXTERNAL",
}

RRF_K = 60.0
RECENCY_WEIGHT = 0.00015  # Strictly smaller than 1 RRF rank step (1/61 - 1/62 = 0.000264) (M8)
COSINE_SCORE_WEIGHT = 0.080
COVERAGE_SCORE_WEIGHT = 0.022
VEC_RRF_WEIGHT = 1.40
VEC_RRF_BOOST_NO_AND = 0.70
PORTER_OR_RRF_WEIGHT = 0.55
TRIGRAM_RRF_WEIGHT = 0.60
TRIGRAM_OR_RRF_WEIGHT = 0.35
TRIGRAM_MIN_PLAIN_LEN = 4
VEC_ENTRY_MIN_Z = 1.5
VEC_ENTRY_TOP_N = 25
BM25_K = 2.0
BM25_RRF_BONUS = 0.012
SUBMODULAR_COV_BONUS = 0.020
ADAPTIVE_MAX_AUTO_HITS = 5
ADAPTIVE_MIN_AUTO_HITS = 1
ROLE_MIN_AUTO_HITS = 2
ROLE_ADJ1_MIN_MARGIN = 0.015
ADAPTIVE_GAP_RATIO = 0.68
ADAPTIVE_STRONG_TOP1_MARGIN = 0.022
ADAPTIVE_DOM_TOP1_ABS = 0.024
ADAPTIVE_DOM_TOP1_RATIO = 0.22
VEC_TOP_K = 100
CENTER_ALPHA = 0.85
CENTER_MIN_N = 120
CENTERED_PRF_ALPHA = 0.015
CENTERED_PRF_MIN_SIM = 0.20
CENTERED_PRF_MAX_SIM = 0.78
RAW_PRF_MIN_SIM = 0.58
RAW_PRF_MAX_SIM = 0.85
TEMPORAL_SIDE_BOOST = 0.045
EXACT_DAY_TEMPORAL_BOOST = 0.025
EXACT_DAY_NEAR_WEEK_RATIO = 0.60
EXACT_DAY_SAME_MONTH_RATIO = 0.30
WHEN_TIME_CUE_BOOST = 0.014
USER_TURN_RANK_BOOST = 0.014
NEG_ALIGN_BOOST = 0.022
NEG_TWIN_COSINE = 0.80
NEG_TWIN_PENALTY = 0.008
EXTRACTIVE_TRIGGER_CHARS = 220
CURATED_VERBATIM_CHARS = 700
EXTRACTIVE_RANK0_CHARS = 330
EXTRACTIVE_RANK0_LONG_CHARS = 680
EXTRACTIVE_RANK12_CHARS = 245
EXTRACTIVE_RANK34_CHARS = 170
EXTRACTIVE_USER_TURN_BOOST = 0.28
UPDATE_PAIR_SIM = 0.65
UPDATE_CENTERED_MIN_SIM = 0.40
UPDATE_CENTERED_MIN_N = 60
UPDATE_SCORE_MARGIN = 0.025
KIND_AUTHORITY: dict[str, float] = {
    "doc": 1.14,
    "decision": 1.12,
    "note": 1.08,
    "episode": 1.04,
    "turn": 0.68,
    "tool": 0.60,
}
MMR_CLONE_COSINE = 0.87
CLUSTER_DENSITY_THRESHOLD = 5
UNSTRUCTURED_DENSE_COSINE = 0.93
UNSTRUCTURED_DENSE_MIN_SIZE = 8
BULK_CLUSTER_THRESHOLD = 10
MAX_PER_SUBJECT_STEM = 2
MAX_PER_VECTOR_CLUSTER = 2
EPISODIC_ADJ_ALPHA = 0.30
EPISODIC_ADJ_ANCHORS = 5
EPISODIC_ADJ_MIN_PAIR_SIM = 0.55
EPISODIC_ADJ_MAX_PAIR_SIM = 0.90
EPISODIC_ADJ_MIN_Q_Z = 0.20
EPISODIC_ADJ_TURN_DT_SEC = 1800.0
EPISODIC_ADJ_MAX_NOTE_CHARS = 240
EPISODIC_BURST_CAP = 3
EPISODIC_BURST_CAP_MULTI = 2
EPISODIC_BURST_UNCOV_THRESH = 0.15
EPISODIC_BURST_GAP = 35
EPISODIC_BURST_MIN_LEN = 220
BROAD_DAY_CAP = 2
SUBJECT_STEM_RE = re.compile(r"(?:(?<=^)|(?<=[._-]))\d+(?=$|[._-])")
ABSTENTION_TOKEN_COVERAGE = 0.48
ABSTENTION_COSINE_THRESHOLD = 0.38
ABSTAIN_MIN_COS = 0.42
ABSTAIN_MIN_Z = 2.10
ABSTAIN_ABS_COS_MARGIN = 0.05
ABSTAIN_TOP_N = 5
ENTITY_GUARD_COS_OVERRIDE = 0.92
CROSS_SCOPE_MIN_COV = 0.40
CROSS_SCOPE_MIN_COS_PAD = 0.05
CROSS_SCOPE_ABSTAIN_MIN_COV = 0.45
CROSS_SCOPE_ABSTAIN_MIN_COS_PAD = 0.08
GREP_TIMEOUT_SECONDS = 1.5
PROGRESS_STEP_OPS = 10000

QUOTED_PHRASE_RE = re.compile(r'"([^"]+)"')
RAW_TERM_RE = re.compile(r"[A-Za-z0-9_./:*?-]+")
WORD_RE = re.compile(r"[A-Za-z0-9]+")
REL_TIME_RE = re.compile(r"^-(\d+)([smhdw])$")

# Strict state-change indicators for implicit-update resolution
_UPDATE_CUE_RE = re.compile(
    r"(?:\bchange:|\b(?:changed|switched|migrated|replaced|updated|deprecated|"
    r"amended|amendment|corrected|correction|reverted|rollback|superseded|"
    r"transitioned|upgraded|downgraded|renamed|relocated)\b|"
    r"\bmoved\b[^.?!]{0,40}\bto\b|"
    r"\b(?:raised|lowered|increased|decreased|bumped|reduced|cut|set|changed)\s+to\b|"
    r"\b(?:instead\s+of|no\s+longer)\b|"
    r"\bnow\s+(?:listens|uses|runs|reports|works|lives|prefers|is|are|expire|expires|"
    r"requires|supports|enforces|deploys|targets|defaults|handles|stores|hosts|serves)\b)",
    re.IGNORECASE,
)

# Queries asking for historical/original values must NOT promote newer updates over older records
_HISTORICAL_QUERY_RE = re.compile(
    r"\b(?:originally|previously|before|earlier|first|initial|initially|former|formerly|"
    r"used to|old|prior|history|historical|originally used)\b",
    re.IGNORECASE,
)

# Recommendation/suggestion queries introduce new destinations/topics and skip missing-entity abstention
_RECOMMEND_QUERY_RE = re.compile(
    r"\b(?:suggest|recommend|recommendation|recommendations|advice|tips|ideas|"
    r"upcoming|planning\s+a|trip\s+to|gift\s+for|what\s+should\s+i)\b",
    re.IGNORECASE,
)

# Distinctive proper noun / version / technical identifier extractor for missing-entity abstention
_CAP_ENTITY_RE = re.compile(r"(?<!^)(?<![.?!:\n]\s)\b([A-Z][a-z]{3,})\b")
_TECH_IDENT_RE = re.compile(r"\b([A-Za-z]+(?:[_./:][A-Za-z0-9]+)+|v\d+(?:\.\d+)+)\b")
_COMMON_CAP_WORDS = frozenset(
    {
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
        "January", "February", "March", "April", "May", "June", "July", "August",
        "September", "October", "November", "December", "The", "What", "Where", "When",
        "Which", "Who", "Why", "How", "Does", "Did", "Can", "Could", "Should", "Would",
        "Will", "Are", "Is", "Has", "Have", "Project", "System", "Service", "Server",
        "Client", "Database", "Cloud", "Mobile", "Web", "App", "Team", "User", "Users",
        "Data", "Code", "File", "Files", "Memory", "Memories", "Note", "Notes", "Api",
        "API", "SDK", "URL", "HTTP", "HTTPS", "JSON", "SQL", "HTML", "CSS", "CPU", "GPU",
        "RAM", "CLI", "MCP", "REST", "JWT", "TLS", "SSL", "DNS", "SSH", "TCP", "UDP",
        "iOS", "Android", "Linux", "Windows", "macOS", "MacOS",
        "Python", "JavaScript", "TypeScript", "Java", "Rust", "Golang",
    }
)

# Negation / exclusion polarity, conversational role, multi-evidence, and episodic temporal patterns
_NEG_POLARITY_RE = re.compile(
    r"\b(?:not|no|never|cannot|can't|don't|doesn't|didn't|won't|wouldn't|shouldn't|"
    r"isn't|aren't|wasn't|weren't|without|none|neither|nor|disabled|forbidden|disallowed|"
    r"unsupported|excluded|prohibited|bypassed)\b",
    re.IGNORECASE,
)
_QUERY_NEG_EXPLICIT_RE = re.compile(
    r"\b(?:not|no|never|cannot|can't|don't|doesn't|didn't|won't|wouldn't|shouldn't|"
    r"isn't|aren't|wasn't|weren't|without|none|neither|nor|lack|lacks|lacking|missing|absent)\b",
    re.IGNORECASE,
)
_QUERY_NEG_IMPLICIT_RE = re.compile(
    r"\b(?:left\s+out|exclud(?:ed|ing)|omit(?:ted|ting)|"
    r"(?:is|are|was|were|be|being|get|gets|got)\s+(?:bypassed|skipped|ignored|forbidden|prohibited|"
    r"disallowed|prevented|blocked|refused|rejected|disabled)|"
    r"unsupport(?:ed)?|incompatib(?:le|ility)|unavailab(?:le|ility)|"
    r"single-use|one-time|free-form|unstructured|manual(?:ly)?|opt-out|off\s+by\s+default|"
    r"read-only|immutable|host-local|non-reusable|unauthenticated)\b",
    re.IGNORECASE,
)
_ASSISTANT_REF_RE = re.compile(
    r"\b(?:our\s+previous|previous\s+(?:chat|conversation)|you\s+(?:mentioned|said|suggested|recommended|told)|"
    r"did\s+you|submission|paper|article)\b",
    re.IGNORECASE,
)
_MULTI_EVIDENCE_Q_RE = re.compile(
    r"\b(?:how\s+(?:many|much)|total|both|all|which\s+(?:one|two|three|events|items|activities|hobbies)|"
    r"first\s+or|before\s+or\s+after|compared|different|activities|hobbies|what\s+was\s+the\s+amount|"
    r"pre-approved|still|now|currently|latest)\b",
    re.IGNORECASE,
)
_BROAD_MULTI_DAY_Q_RE = re.compile(
    r"\b(?:activities|hobbies|interests|books|movies|places|things|foods|sports|skills|pets|friends|trips|events|"
    r"all|both|every|kinds?\s+of|types?\s+of|what\s+else|how\s+many|"
    r"would\s+[A-Z]?[a-z]+\s+(?:still|likely|prefer|enjoy|be|pursue|want)|"
    r"likely|personality|traits?|values?|career\s+path|relationship\s+status)\b",
    re.IGNORECASE,
)
_STATE_DATE_Q_RE = re.compile(
    r"\b(?:how\s+(?:many|much|long|often)|have\s+i|did\s+i|do\s+i|was\s+i|am\s+i|"
    r"is\s+my|are\s+my|what\s+is\s+my|what's\s+my|what\s+was\s+(?:the|my)|where\s+(?:do|did)\s+i|"
    r"current|currently|latest|now|still|total|pre-approved|same\s+\w+\s+as\s+me)\b",
    re.IGNORECASE,
)
_WHEN_EVENT_Q_RE = re.compile(
    r"\b(?:when\s+(?:did|was|were)|what\s+(?:date|day|month|year)|how\s+long\s+ago|which\s+(?:month|year))\b",
    re.IGNORECASE,
)
_BODY_TIME_CUE_RE = re.compile(
    r"\b(?:yesterday|tomorrow|last\s+(?:week|weekend|month|year|night|monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    r"next\s+(?:week|weekend|month|year)|this\s+(?:week|weekend|morning|month|year)|"
    r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|couple|few|several)\s+(?:days?|weeks?|weekends?|months?|years?)\s+(?:ago|earlier|before|later)|"
    r"the\s+other\s+day|the\s+day\s+before|"
    r"(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2}|"
    r"\d{1,2}\s+(?:january|february|march|april|may|june|july|august|september|october|november|december))\b",
    re.IGNORECASE,
)
_LEAD_ENTITY_RE = re.compile(r"^([A-Z][a-z]{2,})(?:'s\b|\b|:)")

# Compound versioned-entity guard & query-focused extractive snippet patterns
_COMPOUND_VER_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9_-]{1,20})\s+(v\d+(?:\.\d+)*)\b", re.IGNORECASE)
_STANDALONE_VER_RE = re.compile(r"\b(v\d+(?:\.\d+)*)\b", re.IGNORECASE)
_ANCHOR_SKIP = frozenset(
    {
        "in", "on", "of", "to", "for", "from", "with", "at", "by", "as", "is", "was", "are", "were",
        "the", "a", "an", "and", "or", "into", "onto", "after", "before", "since", "until",
        "using", "use", "uses", "used", "about", "under", "over", "version", "release", "update",
        "updated", "upgrade", "upgraded", "migrated", "migrate", "switched", "switch",
    }
)
_SENT_SPLIT_RE = re.compile(r"(?<!\b\d)(?<=[.!?])\s+(?=[A-Z0-9\[\"'(])|\n+")
_FIRST_PERSON_RE = re.compile(r"\b(?:i|my|me|i'm|i've|i'd|mine)\b", re.IGNORECASE)
_NUM_QUERY_RE = re.compile(
    r"\b(?:how\s+(?:many|much|often|long|old|far)|when|"
    r"what\s+(?:time|date|day|month|year|percent|rate|limit|cap|ttl|timeout))\b",
    re.IGNORECASE,
)
_DIGIT_RE = re.compile(r"\d")


def parse_time_bound(val: str | None) -> str | None:
    if val is None or not val.strip():
        return None
    raw = val.strip()
    m = REL_TIME_RE.match(raw)
    if m:
        amt = int(m.group(1))
        unit = m.group(2)
        delta_map = {
            "s": timedelta(seconds=amt),
            "m": timedelta(minutes=amt),
            "h": timedelta(hours=amt),
            "d": timedelta(days=amt),
            "w": timedelta(weeks=amt),
        }
        dt = datetime.now(timezone.utc) - delta_map[unit]
        return dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    # Validate ISO timestamp
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    except ValueError as exc:
        raise MemdError("INVALID_TIME", f"Invalid time bound '{val}': use ISO-8601 or relative like '-7d'") from exc


def _fts_quote(token: str) -> str:
    return '"' + token.replace('"', '""') + '"'


def tokenize_query(query: str) -> dict[str, Any]:
    """Double-quote-safe tokenizer splitting phrases, identifiers, Porter tokens, and >=3-char Trigram tokens (L1)."""
    phrases = [p.strip() for p in QUOTED_PHRASE_RE.findall(query) if p.strip()]
    stripped = QUOTED_PHRASE_RE.sub(" ", query)
    raw_terms = RAW_TERM_RE.findall(stripped)

    has_glob = any(("*" in t or "?" in t) for t in raw_terms)
    identifiers: list[str] = []
    words: list[str] = []

    for term in raw_terms:
        if any(ch in term for ch in ("_", ".", "/", ":", "-")) and len(term) >= 3 and "*" not in term and "?" not in term:
            identifiers.append(term)
        for w in WORD_RE.findall(term):
            words.append(w)

    for ph in phrases:
        for w in WORD_RE.findall(ph):
            words.append(w)

    # Dedupe preserving order
    seen: set[str] = set()
    all_words: list[str] = []
    for w in words:
        wl = w.lower()
        if wl not in seen:
            seen.add(wl)
            all_words.append(wl)

    content_tokens = [w for w in all_words if w not in STOPWORDS and w not in _EXT_STOP_PRONOUNS]
    if not content_tokens:
        content_tokens = [w for w in all_words if w not in STOPWORDS] or list(all_words)

    # Trigram only accepts >= 3 char tokens (L1)
    trigram_terms = [t for t in (phrases + identifiers + content_tokens) if len(t) >= 3 and "*" not in t and "?" not in t]
    dedup_tri: list[str] = []
    seen_tri: set[str] = set()
    for t in trigram_terms:
        tl = t.lower()
        if tl not in seen_tri:
            seen_tri.add(tl)
            dedup_tri.append(t)

    return {
        "raw": query,
        "phrases": phrases,
        "raw_terms": raw_terms,
        "identifiers": identifiers,
        "all_words": all_words,
        "content_tokens": content_tokens,
        "trigram_terms": dedup_tri,
        "has_glob": has_glob,
    }


def _build_filter_sql(
    scopes: list[str],
    kinds: list[str] | None,
    since_iso: str | None,
    until_iso: str | None,
    include_untrusted: bool,
) -> tuple[str, list[Any]]:
    clauses = ["e.redacted_at IS NULL"]
    params: list[Any] = []

    if scopes:
        ph = ",".join("?" for _ in scopes)
        clauses.append(f"e.scope IN ({ph})")
        params.extend(scopes)

    if include_untrusted:
        clauses.append("e.trust IN ('external', 'agent_tainted', 'agent', 'user')")
    else:
        clauses.append("e.trust IN ('agent', 'user')")

    if kinds:
        ph = ",".join("?" for _ in kinds)
        clauses.append(f"e.kind IN ({ph})")
        params.extend(kinds)
    else:
        # Exclude internal bookkeeping events from search hits by default
        clauses.append("e.kind NOT IN ('assert', 'pin', 'resolve', 'retract')")

    if since_iso:
        clauses.append("e.ts >= ?")
        params.append(since_iso)
    if until_iso:
        clauses.append("e.ts <= ?")
        params.append(until_iso)

    return " AND ".join(clauses), params


def _subject_stem(subject: str | None) -> str | None:
    if not subject:
        return None
    s = subject.strip().lower()
    if not s:
        return None
    return SUBJECT_STEM_RE.sub("#", s)


def _channel_porter(
    conn: sqlite3.Connection,
    toks: dict[str, Any],
    where_sql: str,
    where_params: list[Any],
    top_k: int = 80,
) -> list[int]:
    terms = toks["phrases"] + toks["content_tokens"]
    if not terms:
        return []

    def _run(expr: str) -> list[int]:
        try:
            rows = conn.execute(
                f"""
                SELECT e.seq
                FROM events_fts f
                JOIN events e ON e.seq = f.rowid
                WHERE events_fts MATCH ? AND {where_sql}
                ORDER BY bm25(events_fts, 1.0, 2.0, 1.5) ASC, e.seq DESC
                LIMIT ?
                """,
                [expr, *where_params, top_k],
            ).fetchall()
            return [int(r["seq"]) for r in rows]
        except sqlite3.DatabaseError:
            return []

    and_expr = " AND ".join(_fts_quote(t) for t in terms[:12])
    hits = _run(and_expr)
    if len(hits) < 5 and len(terms) > 1:
        or_expr = " OR ".join(_fts_quote(t) for t in terms[:12])
        or_hits = _run(or_expr)
        seen = set(hits)
        for s in or_hits:
            if s not in seen:
                seen.add(s)
                hits.append(s)
                if len(hits) >= top_k:
                    break
    return hits


def _channel_trigram(
    conn: sqlite3.Connection,
    toks: dict[str, Any],
    where_sql: str,
    where_params: list[Any],
    *,
    min_plain_len: int = TRIGRAM_MIN_PLAIN_LEN,
    filter_or_noise: bool = False,
    top_k: int = 40,
) -> tuple[list[int], bool]:
    if min_plain_len <= 3:
        raw_tri = list(toks["trigram_terms"])
    else:
        raw_tri = [t for t in (toks["phrases"] + toks["identifiers"]) if len(t) >= 3 and "*" not in t and "?" not in t]
        raw_tri.extend(t for t in toks["content_tokens"] if len(t) >= min_plain_len and "*" not in t and "?" not in t)
    if filter_or_noise:
        filt_tri = [t for t in raw_tri if t.lower() not in _FTS_OR_NOISE_STOPS]
        if filt_tri:
            raw_tri = filt_tri
    tri_terms: list[str] = []
    seen_t: set[str] = set()
    for t in raw_tri:
        tl = t.lower()
        if tl not in seen_t:
            seen_t.add(tl)
            tri_terms.append(t)
    if not tri_terms:
        return [], False

    def _run(expr: str) -> list[int]:
        try:
            rows = conn.execute(
                f"""
                SELECT e.seq
                FROM events_tri f
                JOIN events e ON e.seq = f.rowid
                WHERE events_tri MATCH ? AND {where_sql}
                ORDER BY bm25(events_tri, 1.0, 2.0, 1.5) ASC, e.seq DESC
                LIMIT ?
                """,
                [expr, *where_params, top_k],
            ).fetchall()
            return [int(r["seq"]) for r in rows]
        except sqlite3.DatabaseError:
            return []

    # Prefer AND over top identifier/phrase terms, fallback to OR
    and_expr = " AND ".join(_fts_quote(t) for t in tri_terms[:8])
    hits = _run(and_expr)
    had_tri_and = bool(hits)
    if len(hits) < 5 and len(tri_terms) > 1:
        or_expr = " OR ".join(_fts_quote(t) for t in tri_terms[:8])
        or_hits = _run(or_expr)
        seen = set(hits)
        for s in or_hits:
            if s not in seen:
                seen.add(s)
                hits.append(s)
                if len(hits) >= top_k:
                    break
    return hits, had_tri_and


def _channel_grep(
    conn: sqlite3.Connection,
    toks: dict[str, Any],
    where_sql: str,
    where_params: list[Any],
    top_k: int = 40,
) -> tuple[list[int], set[int]]:
    """Safe SQLite literal / GLOB grep under 1.5s progress handler (M9: zero Python re)."""
    raw = toks["raw"].strip()
    if not raw:
        return [], set()

    deadline = time.monotonic() + GREP_TIMEOUT_SECONDS

    def progress_cb() -> int:
        return 1 if time.monotonic() >= deadline else 0

    conn.set_progress_handler(progress_cb, PROGRESS_STEP_OPS)
    exact_seqs: set[int] = set()
    hits: list[int] = []
    try:
        if toks["has_glob"]:
            pattern = raw if ("*" in raw or "?" in raw) else f"*{raw}*"
            if not pattern.startswith("*"):
                pattern = "*" + pattern
            if not pattern.endswith("*"):
                pattern = pattern + "*"
            rows = conn.execute(
                f"""
                SELECT e.seq FROM events e
                WHERE {where_sql}
                  AND (e.body GLOB ? OR coalesce(e.subject, '') GLOB ? OR e.tags GLOB ?)
                ORDER BY e.seq DESC
                LIMIT ?
                """,
                [*where_params, pattern, pattern, pattern, top_k],
            ).fetchall()
            hits = [int(r["seq"]) for r in rows]
            exact_seqs.update(hits)
            return hits, exact_seqs

        # Literal targets: quoted phrases first, then identifiers, then raw query if short
        literals: list[str] = list(toks["phrases"]) + list(toks["identifiers"])
        if not literals and len(raw) >= 2:
            literals = [raw]

        for lit in literals[:4]:
            lit_lower = lit.lower()
            if len(lit) >= 3:
                # Pre-filter with trigram index for fast substring scan
                rows = conn.execute(
                    f"""
                    SELECT e.seq
                    FROM events_tri f
                    JOIN events e ON e.seq = f.rowid
                    WHERE events_tri MATCH ? AND {where_sql}
                      AND (
                          instr(lower(e.body), ?) > 0
                          OR instr(lower(coalesce(e.subject, '')), ?) > 0
                          OR instr(lower(e.tags), ?) > 0
                      )
                    ORDER BY e.seq DESC
                    LIMIT ?
                    """,
                    [_fts_quote(lit), *where_params, lit_lower, lit_lower, lit_lower, top_k],
                ).fetchall()
            else:
                rows = conn.execute(
                    f"""
                    SELECT e.seq FROM events e
                    WHERE {where_sql}
                      AND (
                          instr(lower(e.body), ?) > 0
                          OR instr(lower(coalesce(e.subject, '')), ?) > 0
                          OR instr(lower(e.tags), ?) > 0
                      )
                    ORDER BY e.seq DESC
                    LIMIT ?
                    """,
                    [*where_params, lit_lower, lit_lower, lit_lower, top_k],
                ).fetchall()
            for r in rows:
                s = int(r["seq"])
                exact_seqs.add(s)
                if s not in hits:
                    hits.append(s)
                    if len(hits) >= top_k:
                        break
    except sqlite3.DatabaseError as exc:
        if "interrupted" in str(exc).lower():
            raise MemdError("GREP_TIMEOUT", f"Grep query exceeded {GREP_TIMEOUT_SECONDS:.1f}s timeout") from exc
    finally:
        conn.set_progress_handler(None, 0)

    return hits[:top_k], exact_seqs


def _check_source_changed(source_uri: str | None, source_mtime_ms: int | None) -> bool | None:
    if not source_uri or source_mtime_ms is None:
        return None
    path_str = source_uri[7:] if source_uri.startswith("file://") else source_uri
    # On Windows file:///C:/... leaves leading /
    if os.name == "nt" and path_str.startswith("/") and len(path_str) > 2 and path_str[2] == ":":
        path_str = path_str[1:]
    try:
        st = os.stat(path_str)
        return int(st.st_mtime * 1000) != int(source_mtime_ms)
    except OSError:
        return None


def _encode_cursor(score_r: float, seq: int) -> str:
    payload = json.dumps([round(score_r, 8), seq]).encode("utf-8")
    return base64.urlsafe_b64encode(payload).decode("ascii")


def _decode_cursor(cursor: str | None) -> tuple[float, int] | None:
    if not cursor:
        return None
    try:
        arr = json.loads(base64.urlsafe_b64decode(cursor.encode("ascii")).decode("utf-8"))
        return float(arr[0]), int(arr[1])
    except Exception as exc:
        raise MemdError("INVALID_CURSOR", "Malformed pagination cursor") from exc


def _token_coverage(text: str, content_tokens: list[str]) -> float:
    if not content_tokens:
        return 1.0
    hay = text.lower()
    matched = 0
    for tok in content_tokens:
        if tok in hay:
            matched += 1
        elif len(tok) >= 5 and tok[: max(4, len(tok) - 2)] in hay:
            # Mild Porter-stem tolerance (e.g. 'billing'/'billed', 'migrating'/'migration')
            matched += 1
    return matched / len(content_tokens)


def _weighted_token_coverage(text: str, content_tokens: list[str], idf_map: dict[str, float]) -> float:
    if not content_tokens:
        return 1.0
    hay = text.lower()
    total_w = 0.0
    matched_w = 0.0
    for tok in content_tokens:
        w = idf_map.get(tok, 1.0)
        total_w += w
        if tok in hay or (len(tok) >= 5 and tok[: max(4, len(tok) - 2)] in hay):
            matched_w += w
    return (matched_w / total_w) if total_w > 0 else 0.0


def _compact_ts(ts: str) -> str:
    return ts[:-8] + "Z" if ts.endswith(".000000Z") else ts


def _best_token_coverage(text: str, per_query_tokens: list[list[str]]) -> float:
    if not per_query_tokens:
        return 1.0
    best = 0.0
    for q_toks in per_query_tokens:
        c = _token_coverage(text, q_toks)
        if c > best:
            best = c
    return best


def _best_weighted_coverage(text: str, per_query_tokens: list[list[str]], idf_map: dict[str, float]) -> float:
    if not per_query_tokens:
        return 1.0
    best = 0.0
    for q_toks in per_query_tokens:
        c = _weighted_token_coverage(text, q_toks, idf_map)
        if c > best:
            best = c
    return best


def _make_snippet(
    body: str,
    tokens: list[str],
    max_chars: int = 540,
    focus_span: tuple[int, int] | None = None,
    idf_map: dict[str, float] | None = None,
) -> str:
    if len(body) <= max_chars:
        return body

    # Preserve document title header when showing a deep section of a long Markdown doc
    title_prefix = ""
    first_nl = body.find("\n")
    first_line = (body[:first_nl] if first_nl >= 0 else body[:100]).strip()
    if first_line.startswith("#") and len(first_line) <= 110:
        title_prefix = first_line + " … "

    lower = body.lower()
    content_toks = [t.lower() for t in tokens if len(t) >= 3]
    weights = {t: (idf_map.get(t, 1.0) if idf_map else 1.0) for t in content_toks}

    def _window_score(w_slice: str) -> float:
        return sum(weights[t] for t in content_toks if t in w_slice)

    # 1. If a chunk vector span focused on a deep section (cs > 0), center on that winning chunk!
    if focus_span is not None and focus_span[1] > focus_span[0]:
        cs, ce = focus_span
        avail = max(240, max_chars - (len(title_prefix) if cs > 0 else 0))
        if (ce - cs) <= avail:
            # Expand slightly around chunk to fill budget cleanly
            pad = (avail - (ce - cs)) // 2
            start = max(0, cs - pad)
            end = min(len(body), start + avail)
        else:
            # Scan ALL token occurrences + chunk start/tail/headings inside [cs, ce] using IDF weights
            sub_lower = lower[cs:ce]
            max_rel = max(0, len(sub_lower) - avail)
            cand_rels: list[int] = [0, max_rel]
            for m in re.finditer(r"\n#{1,4}\s", sub_lower):
                cand_rels.append(min(max_rel, m.start() + 1))
            for tok in content_toks[:12]:
                p = 0
                found = 0
                while found < 6:
                    idx = sub_lower.find(tok, p)
                    if idx < 0:
                        break
                    cand_rels.append(min(max_rel, max(0, idx - avail // 4)))
                    p = idx + len(tok)
                    found += 1
            best_rel = 0
            best_sc = -1.0
            for rel in cand_rels:
                sc = _window_score(sub_lower[rel : rel + avail])
                if sc > best_sc:
                    best_sc = sc
                    best_rel = rel
            start = cs + best_rel
            end = min(len(body), start + avail)
        prefix = (title_prefix if start > 0 else "") + ("…" if start > 0 and not title_prefix else "")
        suffix = "…" if end < len(body) else ""
        return prefix + body[start:end].strip() + suffix

    # 2. Otherwise slide across candidate token matches to find the densest IDF-weighted cluster
    best_start = 0
    best_score = -1.0
    if content_toks:
        avail = max(240, max_chars - len(title_prefix))
        cand_positions: list[int] = []
        for tok in content_toks[:12]:
            pos = 0
            found_count = 0
            while found_count < 6:
                idx = lower.find(tok, pos)
                if idx < 0:
                    break
                cand_positions.append(idx)
                pos = idx + len(tok)
                found_count += 1
        for pos in cand_positions:
            w_start = max(0, pos - avail // 4)
            score = _window_score(lower[w_start : w_start + avail])
            if score > best_score:
                best_score = score
                best_start = w_start

    if best_start < 120:
        return body[: max_chars - 1].rstrip() + "…"
    avail = max(240, max_chars - len(title_prefix))
    end = min(len(body), best_start + avail)
    prefix = title_prefix if title_prefix else "…"
    suffix = "…" if end < len(body) else ""
    return prefix + body[best_start:end].strip() + suffix


def _channel_porter_with_bm25(
    conn: sqlite3.Connection,
    toks: dict[str, Any],
    where_sql: str,
    where_params: list[Any],
    top_k: int = 80,
) -> tuple[list[int], list[int], dict[int, float], bool]:
    """Single-pass Porter FTS5 channel returning (and_seqs, or_only_seqs, norm_bm25_by_seq, had_and_match)."""
    terms = toks["phrases"] + toks["content_tokens"]
    if not terms:
        return [], [], {}, False

    def _run(expr: str) -> list[tuple[int, float]]:
        try:
            rows = conn.execute(
                f"""
                SELECT e.seq, bm25(events_fts, 1.0, 2.0, 1.5) AS bscore
                FROM events_fts f
                JOIN events e ON e.seq = f.rowid
                WHERE events_fts MATCH ? AND {where_sql}
                ORDER BY bscore ASC, e.seq DESC
                LIMIT ?
                """,
                [expr, *where_params, top_k],
            ).fetchall()
            return [(int(r["seq"]), max(0.0, -float(r["bscore"]))) for r in rows]
        except sqlite3.DatabaseError:
            return []

    and_hits: list[int] = []
    or_hits: list[int] = []
    bm25_out: dict[int, float] = {}
    and_res = _run(" AND ".join(_fts_quote(t) for t in terms[:12]))
    had_and = bool(and_res)
    for seq, bval in and_res:
        and_hits.append(seq)
        bn = bval / (BM25_K + bval) if bval > 0 else 0.0
        if bn > bm25_out.get(seq, 0.0):
            bm25_out[seq] = bn

    if len(and_hits) < 5 and len(terms) > 1:
        or_terms = terms
        if not had_and:
            filt_content = [t for t in toks["content_tokens"] if t.lower() not in _FTS_OR_NOISE_STOPS]
            cand_or = toks["phrases"] + filt_content
            if cand_or:
                or_terms = cand_or
        seen_p = set(and_hits)
        for seq, bval in _run(" OR ".join(_fts_quote(t) for t in or_terms[:12])):
            if seq not in seen_p:
                seen_p.add(seq)
                or_hits.append(seq)
                bn = (bval / (BM25_K + bval)) * 0.85 if bval > 0 else 0.0
                if bn > bm25_out.get(seq, 0.0):
                    bm25_out[seq] = bn
                if len(and_hits) + len(or_hits) >= top_k:
                    break

    return and_hits, or_hits, bm25_out, had_and


def _extract_distinctive_entities(query: str) -> list[str]:
    """Extract mid-sentence proper nouns / versioned names / technical identifiers for missing-entity abstention."""
    entities: list[str] = []
    seen: set[str] = set()
    for m in _TECH_IDENT_RE.finditer(query):
        tok = m.group(1)
        if len(tok) >= 2 and tok.lower() not in seen and tok not in _COMMON_CAP_WORDS:
            seen.add(tok.lower())
            entities.append(tok)
    for m in _CAP_ENTITY_RE.finditer(query):
        tok = m.group(1)
        if tok not in _COMMON_CAP_WORDS and tok.lower() not in STOPWORDS and tok.lower() not in seen:
            seen.add(tok.lower())
            entities.append(tok)
    return entities


def _check_missing_entities_in_scope(
    ro: sqlite3.Connection,
    entities: list[str],
    where_sql: str,
    where_params: list[Any],
) -> tuple[list[str], int]:
    """Return (missing_entities, checked_count) for distinctive query entities with ZERO matches in allowed scopes."""
    checked = entities[:6]
    missing: list[str] = []
    for ent in checked:
        try:
            row = ro.execute(
                f"""
                SELECT 1
                FROM events_fts f
                JOIN events e ON e.seq = f.rowid
                WHERE events_fts MATCH ? AND {where_sql}
                LIMIT 1
                """,
                [_fts_quote(ent), *where_params],
            ).fetchone()
            if row is None:
                if len(ent) >= 3:
                    row2 = ro.execute(
                        f"""
                        SELECT 1
                        FROM events_tri f
                        JOIN events e ON e.seq = f.rowid
                        WHERE events_tri MATCH ? AND {where_sql}
                        LIMIT 1
                        """,
                        [_fts_quote(ent), *where_params],
                    ).fetchone()
                    if row2 is None:
                        missing.append(ent)
                else:
                    missing.append(ent)
        except sqlite3.DatabaseError:
            pass
    return missing, len(checked)


def _extract_lead_entity(body: str) -> str:
    m = _LEAD_ENTITY_RE.match(body.lstrip())
    if not m:
        return ""
    w = m.group(1)
    if w.lower() in STOPWORDS or w in ("The", "This", "That", "There", "Here", "When", "Where", "What", "User", "Assistant"):
        return ""
    return w.lower()


def _parse_ts_sec(ts_str: str) -> float:
    try:
        return datetime.fromisoformat(ts_str.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0


def _resolve_implicit_updates(
    scored_items: list[tuple[float, int, sqlite3.Row]],
    cand_vecs: dict[int, Any],
    queries: list[str],
    *,
    center_bundle: tuple | None = None,
) -> list[tuple[float, int, sqlite3.Row]]:
    """Promote newer state-changing updates ahead of older near-duplicate records in top candidates.

    Strict cue-gated rule respecting the trust lattice (never promotes lower trust over higher trust,
    never promotes chat turns/tools over curated records, never fires on historical queries, gates
    pair similarity in centered space on larger corpora, and caps promotion below any unrelated item).
    """
    if len(scored_items) < 2 or not cand_vecs:
        return scored_items
    if _HISTORICAL_QUERY_RE.search(" ".join(queries)):
        return scored_items

    window = min(15, len(scored_items))
    items = list(scored_items)
    top_slice = items[:window]

    ts_vals: list[float] = []
    has_cue: list[bool] = []
    for _, _, r in top_slice:
        ts_vals.append(_parse_ts_sec(str(r["ts"])))
        txt = f"{r['subject'] or ''} {r['body']}"
        has_cue.append(bool(_UPDATE_CUE_RE.search(txt)))

    boosts: dict[int, float] = {}
    top_sc = max(abs(top_slice[0][0]), 1e-6)
    eff_margin = min(UPDATE_SCORE_MARGIN, top_sc * 0.45) if top_sc < 0.25 else UPDATE_SCORE_MARGIN
    eff_bump = max(0.002, top_sc * 0.06) if top_sc < 0.25 else 0.03

    raw_sub_u = center_bundle[0] if center_bundle is not None else None
    inv_cn_u = center_bundle[1] if center_bundle is not None else None
    mu_u = center_bundle[2] if center_bundle is not None else None
    s2f_u = center_bundle[5] if center_bundle is not None else None

    for i in range(window):
        _, seq_i, row_i = top_slice[i]
        vi = cand_vecs.get(seq_i)
        if vi is None:
            continue
        for j in range(i + 1, window):
            _, seq_j, row_j = top_slice[j]
            if str(row_i["scope"]) != str(row_j["scope"]):
                continue
            vj = cand_vecs.get(seq_j)
            if vj is None or float(vi @ vj) < UPDATE_PAIR_SIM:
                continue
            if (
                raw_sub_u is not None
                and inv_cn_u is not None
                and mu_u is not None
                and s2f_u is not None
                and len(raw_sub_u) >= UPDATE_CENTERED_MIN_N
            ):
                lii = s2f_u.get(seq_i)
                lij = s2f_u.get(seq_j)
                if lii is not None and lij is not None:
                    vci = (raw_sub_u[lii] - CENTER_ALPHA * mu_u) * inv_cn_u[lii]
                    vcj = (raw_sub_u[lij] - CENTER_ALPHA * mu_u) * inv_cn_u[lij]
                    if float(vci @ vcj) < UPDATE_CENTERED_MIN_SIM:
                        continue

            if (ts_vals[j] > ts_vals[i] + 1e-6) or (abs(ts_vals[j] - ts_vals[i]) <= 1e-6 and seq_j > seq_i):
                older_idx, newer_idx = i, j
            elif (ts_vals[i] > ts_vals[j] + 1e-6) or (abs(ts_vals[i] - ts_vals[j]) <= 1e-6 and seq_i > seq_j):
                older_idx, newer_idx = j, i
            else:
                continue

            sc_old, _, row_old = top_slice[older_idx]
            sc_new, seq_new, row_new = top_slice[newer_idx]

            # Enforce trust lattice & kind hierarchy: lower trust or chat turns/tools must never override curated/higher-trust records
            if TRUST_RANK.get(str(row_new["trust"]), 0) < TRUST_RANK.get(str(row_old["trust"]), 0):
                continue
            if str(row_new["kind"]) in ("turn", "tool") and str(row_old["kind"]) not in ("turn", "tool"):
                continue

            if sc_old >= sc_new and (sc_old - sc_new) <= eff_margin:
                if has_cue[newer_idx] and not has_cue[older_idx]:
                    target_score = sc_old + eff_bump
                    # Never vault an unrelated higher-ranked item immediately above older_idx
                    if older_idx > 0:
                        above_sc = top_slice[older_idx - 1][0]
                        if above_sc > sc_old:
                            target_score = min(target_score, (sc_old + above_sc) / 2.0)
                    boosts[seq_new] = max(boosts.get(seq_new, 0.0), max(0.0, target_score - sc_new))

    if not boosts:
        return scored_items

    updated = [(round(sc + boosts.get(seq, 0.0), 8), seq, r) for sc, seq, r in items]
    updated.sort(key=lambda x: (-x[0], -x[1]))
    return updated


def _extract_version_constraints(query: str) -> tuple[list[tuple[str, str]], list[str]]:
    """Extract compound `(anchor, vN)` pairs and standalone `vN` tokens from a query."""
    compounds: list[tuple[str, str]] = []
    seen_c: set[tuple[str, str]] = set()
    covered_vers: set[str] = set()
    for m in _COMPOUND_VER_RE.finditer(query):
        anchor, ver = m.group(1), m.group(2)
        al, vl = anchor.lower(), ver.lower()
        if al in _ANCHOR_SKIP or al in STOPWORDS or len(al) < 2:
            continue
        if (al, vl) not in seen_c:
            seen_c.add((al, vl))
            compounds.append((anchor, ver))
            covered_vers.add(vl)
    standalones: list[str] = []
    seen_v: set[str] = set()
    for m in _STANDALONE_VER_RE.finditer(query):
        ver = m.group(1)
        vl = ver.lower()
        if vl not in covered_vers and vl not in seen_v:
            seen_v.add(vl)
            standalones.append(ver)
    return compounds, standalones


def _check_compound_version_missing(
    ro: sqlite3.Connection,
    q_ent: str,
    top_rows: list[sqlite3.Row],
    where_sql: str,
    where_params: list[Any],
    explicit_kinds: list[str] | None,
) -> bool:
    """Return True if a queried `(anchor, vN)` or standalone `vN` is absent from in-scope curated records."""
    compounds, standalones = _extract_version_constraints(q_ent)
    if not compounds and not standalones:
        return False

    top_has_curated = any(str(r["kind"]) not in ("turn", "tool") for r in top_rows[:3])
    curated_only = (not explicit_kinds) and top_has_curated
    curated_clause = (
        f"{where_sql} AND e.kind NOT IN ('turn', 'tool')"
        if curated_only
        else where_sql
    )
    check_rows = (
        [r for r in top_rows[:3] if str(r["kind"]) not in ("turn", "tool")]
        if curated_only
        else top_rows[:3]
    )
    top_texts = [f"{r['subject'] or ''} {r['tags'] or ''} {r['body']}".lower() for r in check_rows]

    for anchor, ver in compounds:
        al, vl = anchor.lower(), ver.lower()
        ver_re = re.compile(r"(?<![a-z0-9])" + re.escape(vl) + r"(?![a-z0-9])")
        anc_re = re.compile(r"(?<![a-z0-9])" + re.escape(al) + r"(?![a-z0-9])")
        if any(ver_re.search(t) and anc_re.search(t) for t in top_texts):
            continue
        try:
            row = ro.execute(
                f"""
                SELECT 1
                FROM events_fts f
                JOIN events e ON e.seq = f.rowid
                WHERE events_fts MATCH ? AND {curated_clause}
                LIMIT 1
                """,
                [f"{_fts_quote(anchor)} AND {_fts_quote(ver)}", *where_params],
            ).fetchone()
            if row is None:
                row2 = ro.execute(
                    f"""
                    SELECT 1
                    FROM events_tri f
                    JOIN events e ON e.seq = f.rowid
                    WHERE events_tri MATCH ? AND {curated_clause}
                      AND instr(lower(e.body || ' ' || coalesce(e.subject, '')), ?) > 0
                      AND instr(lower(e.body || ' ' || coalesce(e.subject, '')), ?) > 0
                    LIMIT 1
                    """,
                    [_fts_quote(anchor) if len(anchor) >= 3 else _fts_quote(ver), *where_params, al, vl],
                ).fetchone()
                if row2 is None:
                    return True
        except sqlite3.DatabaseError:
            pass

    for ver in standalones:
        vl = ver.lower()
        ver_re = re.compile(r"(?<![a-z0-9])" + re.escape(vl) + r"(?![a-z0-9])")
        if any(ver_re.search(t) for t in top_texts):
            continue
        try:
            row = ro.execute(
                f"""
                SELECT 1
                FROM events_fts f
                JOIN events e ON e.seq = f.rowid
                WHERE events_fts MATCH ? AND {curated_clause}
                LIMIT 1
                """,
                [_fts_quote(ver), *where_params],
            ).fetchone()
            if row is None:
                return True
        except sqlite3.DatabaseError:
            pass
    return False


def _has_multiple_private_scopes(ro: sqlite3.Connection, vector_index: Any, cache_ver: Any) -> bool:
    """Return True if the DB has >=2 private scopes (memoized by DB version key on VectorIndex)."""
    if vector_index is not None and cache_ver is not None:
        cached = getattr(vector_index, "_multi_priv_cache", None)
        if cached is not None and cached[0] == cache_ver:
            return bool(cached[1])
        cnt = int(ro.execute("SELECT COUNT(*) FROM scopes WHERE visibility = 'private'").fetchone()[0])
        res = cnt >= 2
        setattr(vector_index, "_multi_priv_cache", (cache_ver, res))
        return res
    cnt = int(ro.execute("SELECT COUNT(*) FROM scopes WHERE visibility = 'private'").fetchone()[0])
    return cnt >= 2


def _center_slice_on_matches(
    text: str,
    content_toks: list[str],
    weights: dict[str, float],
    stems: dict[str, str],
    avail: int,
    *,
    q_wants_num: bool = False,
) -> str:
    """Slice an oversized sentence centered on its densest IDF-weighted query match (never blind left-cut)."""
    if len(text) <= avail:
        return text
    tl = text.lower()
    cand_pos: list[int] = [0, max(0, len(text) - avail)]
    for t in content_toks[:12]:
        needle = t if t in tl else (stems[t] if len(t) >= 5 and stems[t] in tl else "")
        if not needle:
            continue
        p = 0
        found = 0
        while found < 4:
            idx = tl.find(needle, p)
            if idx < 0:
                break
            cand_pos.append(max(0, min(len(text) - avail, idx - avail // 3)))
            cand_pos.append(max(0, min(len(text) - avail, idx - (2 * avail) // 3)))
            p = idx + len(needle)
            found += 1
    if q_wants_num:
        for m in _DIGIT_RE.finditer(text):
            cand_pos.append(max(0, min(len(text) - avail, m.start() - avail // 2)))

    best_s = 0
    best_sc = -1.0
    for s in cand_pos:
        win = tl[s : s + avail]
        sc = sum(weights[t] for t in content_toks if (t in win or (len(t) >= 5 and stems[t] in win)))
        if q_wants_num and _DIGIT_RE.search(win):
            sc += 0.35
        if sc > best_sc:
            best_sc = sc
            best_s = s

    end = min(len(text), best_s + avail)
    if best_s > 0:
        sp = text.find(" ", best_s, min(end, best_s + 24))
        if sp > best_s:
            best_s = sp + 1
    if end < len(text):
        sp = text.rfind(" ", max(best_s + 40, end - 24), end)
        if sp > best_s:
            end = sp
    piece = text[best_s:end].strip()
    pre = "…" if best_s > 0 else ""
    suf = "…" if end < len(text) else ""
    return pre + piece + suf


def _make_extractive_snippet(
    body: str,
    tokens: list[str],
    *,
    max_chars: int,
    trigger_chars: int = EXTRACTIVE_TRIGGER_CHARS,
    focus_span: tuple[int, int] | None = None,
    idf_map: dict[str, float] | None = None,
    raw_query: str = "",
    user_turn_boost: float = EXTRACTIVE_USER_TURN_BOOST,
) -> str:
    """Query-focused extractive sentence selection for multi-sentence passages; verbatim for short notes."""
    if len(body) <= min(max_chars, trigger_chars):
        return body

    title_prefix = ""
    first_nl = body.find("\n")
    first_line = (body[:first_nl] if first_nl >= 0 else body[:100]).strip()
    if first_line.startswith("#") and len(first_line) <= 110:
        title_prefix = first_line + " … "

    work_body = body
    clipped_start = False
    clipped_end = False
    if focus_span is not None and focus_span[1] > focus_span[0] and len(body) > max_chars:
        cs, ce = focus_span
        pad = 120
        ws = max(0, cs - pad)
        we = min(len(body), ce + pad)
        work_body = body[ws:we]
        clipped_start = ws > 0
        clipped_end = we < len(body)

    raw_segs = [s.strip() for s in _SENT_SPLIT_RE.split(work_body) if s.strip()]
    if len(raw_segs) < 3:
        return _make_snippet(body, tokens, max_chars=max_chars, focus_span=focus_span, idf_map=idf_map)

    content_toks = [t.lower() for t in tokens if len(t) >= 2]
    if not content_toks:
        return _make_snippet(body, tokens, max_chars=max_chars, focus_span=focus_span, idf_map=idf_map)

    weights = {t: (idf_map.get(t, 1.0) if idf_map else 1.0) for t in content_toks}
    stems = {t: (t[: max(4, len(t) - 2)] if len(t) >= 5 else t) for t in content_toks}
    total_w = sum(weights.values()) or 1.0
    q_first_person = bool(_FIRST_PERSON_RE.search(raw_query))
    q_wants_num = bool(_NUM_QUERY_RE.search(raw_query))

    seg_roles: list[str] = []
    cur_role = ""
    for seg in raw_segs:
        sl = seg.lower()
        if sl.startswith("[user]"):
            cur_role = "user"
        elif sl.startswith("[assistant]"):
            cur_role = "assistant"
        seg_roles.append(cur_role)

    seg_lowers = [s.lower() for s in raw_segs]
    seg_matched: list[set[str]] = []
    seg_base_scores: list[float] = []
    for idx, (seg, sl, role) in enumerate(zip(raw_segs, seg_lowers, seg_roles)):
        matched: set[str] = set()
        w_sum = 0.0
        for t in content_toks:
            if t in sl or (len(t) >= 5 and stems[t] in sl):
                matched.add(t)
                w_sum += weights[t]
        sc = w_sum / total_w
        if q_first_person and role == "user":
            sc += user_turn_boost * (1.0 if matched else 0.12)
        if q_wants_num and _DIGIT_RE.search(seg):
            sc += 0.18 if matched else 0.08
        if idx == 0:
            if matched or seg.startswith("#"):
                sc += 0.04
        elif seg.startswith("#"):
            sc += 0.06
        seg_matched.append(matched)
        seg_base_scores.append(sc)

    # Pure-paraphrase fallback: never discard semantic chunk windows when zero lexical tokens matched
    if not any(seg_matched) or max(seg_base_scores) <= 0.05:
        return _make_snippet(body, tokens, max_chars=max_chars, focus_span=focus_span, idf_map=idf_map)

    avail = max(
        120,
        max_chars - (len(title_prefix) if (title_prefix and (clipped_start or not raw_segs[0].startswith("#"))) else 0),
    )

    chosen_idxs: list[int] = []
    chosen_set: set[int] = set()
    covered_toks: set[str] = set()
    used_chars = 0
    partial_overrides: dict[int, str] = {}

    while len(chosen_idxs) < len(raw_segs):
        best_i = -1
        best_gain = -1.0
        best_needs_trim = False
        for i in range(len(raw_segs)):
            if i in chosen_set:
                continue
            seg_len = len(raw_segs[i]) + (3 if chosen_idxs else 0)
            rem = avail - used_chars - (3 if chosen_idxs else 0)
            needs_trim = False
            if chosen_idxs and seg_len > (avail - used_chars):
                if rem < 65:
                    continue
                needs_trim = True
            uncov = sum(weights[t] for t in seg_matched[i] if t not in covered_toks) / total_w
            is_adj = ((i - 1) in chosen_set or (i + 1) in chosen_set)
            adj_bonus = 0.09 if is_adj else 0.0
            gain = 0.65 * seg_base_scores[i] + 0.55 * uncov + adj_bonus
            if chosen_idxs and not seg_matched[i]:
                has_adj_num = is_adj and q_wants_num and bool(_DIGIT_RE.search(raw_segs[i]))
                if not has_adj_num and (adj_bonus <= 0.0 or gain < 0.16):
                    continue
            if needs_trim:
                gain *= 0.85
            if gain > best_gain:
                best_gain = gain
                best_i = i
                best_needs_trim = needs_trim
        if best_i < 0:
            break
        if best_needs_trim:
            rem = max(55, avail - used_chars - (3 if chosen_idxs else 0))
            trimmed = _center_slice_on_matches(
                raw_segs[best_i], content_toks, weights, stems, rem, q_wants_num=q_wants_num
            )
            partial_overrides[best_i] = trimmed
            chosen_idxs.append(best_i)
            chosen_set.add(best_i)
            used_chars += len(trimmed) + (3 if len(chosen_idxs) > 1 else 0)
            break
        chosen_idxs.append(best_i)
        chosen_set.add(best_i)
        covered_toks.update(seg_matched[best_i])
        used_chars += len(raw_segs[best_i]) + (3 if len(chosen_idxs) > 1 else 0)
        if used_chars >= avail:
            break

    if not chosen_idxs:
        return _make_snippet(body, tokens, max_chars=max_chars, focus_span=focus_span, idf_map=idf_map)

    chosen_idxs.sort()
    parts: list[str] = []
    prev_i: int | None = None
    for i in chosen_idxs:
        seg = partial_overrides.get(i, raw_segs[i])
        if seg_roles[i] and not seg.lstrip("…").lower().startswith(f"[{seg_roles[i]}]"):
            if prev_i is None or seg_roles[prev_i] != seg_roles[i]:
                seg = f"[{seg_roles[i]}] {seg}"
        if prev_i is not None and i > prev_i + 1:
            parts.append("…")
        parts.append(seg)
        prev_i = i

    joined = " ".join(parts)
    if len(joined) > avail:
        joined = _center_slice_on_matches(joined, content_toks, weights, stems, avail, q_wants_num=q_wants_num)

    prefix = ""
    if title_prefix and not joined.startswith(first_line):
        prefix = title_prefix
    elif (clipped_start or chosen_idxs[0] > 0) and not joined.startswith("…"):
        prefix = "…"
    suffix = "…" if (clipped_end or chosen_idxs[-1] < len(raw_segs) - 1) and not joined.endswith("…") else ""
    return prefix + joined + suffix


def _compute_cross_scope(
    ro: sqlite3.Connection,
    *,
    queries: list[str],
    query_toks_list: list[dict[str, Any]],
    per_query_tokens: list[list[str]],
    all_content_tokens: list[str],
    idf_map: dict[str, float],
    scopes: list[str],
    state_out: list[dict[str, Any]],
    since_iso: str | None,
    until_iso: str | None,
    include_state: bool,
    vector_index: Any,
    has_fast_vi: bool,
    cache_ver: Any,
    min_cos_floor: float,
    now_dt: datetime,
    strict_abstain_guard: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Fail-closed sibling private-scope lookup (strictly private->private, never personal/public)."""
    cross_scope_related: list[dict[str, Any]] = []
    cross_scope_state: list[dict[str, Any]] = []

    req_vis_rows = ro.execute(
        f"SELECT visibility FROM scopes WHERE scope IN ({','.join('?' for _ in scopes)})",
        scopes,
    ).fetchall()
    all_req_private = bool(req_vis_rows) and all(str(r["visibility"]) == "private" for r in req_vis_rows)
    if not all_req_private:
        return [], []

    sib_rows = ro.execute(
        "SELECT scope FROM scopes WHERE visibility = 'private' ORDER BY scope ASC"
    ).fetchall()
    # Exclude 'personal' unless caller explicitly searched it, keeping HR/workstation notes isolated
    sib_scopes = [
        str(r["scope"])
        for r in sib_rows
        if str(r["scope"]) not in scopes and str(r["scope"]) != "personal"
    ]
    if not sib_scopes:
        return [], []

    sib_where, sib_params = _build_filter_sql(
        sib_scopes,
        kinds=["doc", "decision", "note"],
        since_iso=since_iso,
        until_iso=until_iso,
        include_untrusted=False,
    )

    # When recovering from local private abstention, enforce the same missing-entity and version guards over sib_scopes
    if strict_abstain_guard:
        all_missing_ent = True
        any_had_ent = False
        for q_ent in queries:
            if _RECOMMEND_QUERY_RE.search(q_ent):
                all_missing_ent = False
                break
            ents = _extract_distinctive_entities(q_ent)
            if not ents:
                all_missing_ent = False
                break
            any_had_ent = True
            missing, checked_n = _check_missing_entities_in_scope(ro, ents, sib_where, sib_params)
            if checked_n == 0 or len(missing) < checked_n:
                all_missing_ent = False
                break
        if any_had_ent and all_missing_ent:
            return [], []

        all_missing_ver = True
        any_had_ver = False
        for q_ent in queries:
            if _RECOMMEND_QUERY_RE.search(q_ent):
                all_missing_ver = False
                break
            comps, stands = _extract_version_constraints(q_ent)
            if not comps and not stands:
                all_missing_ver = False
                break
            any_had_ver = True
            if not _check_compound_version_missing(ro, q_ent, [], sib_where, sib_params, ["doc", "decision", "note"]):
                all_missing_ver = False
                break
        if any_had_ver and all_missing_ver:
            return [], []

    if has_fast_vi and cache_ver is not None:
        assert vector_index is not None
        shared_hashes = vector_index.get_shared_body_hashes_cached(ro, cache_ver)
        shared_fact_kv = vector_index.get_shared_fact_kv_cached(ro, cache_ver)
    else:
        all_priv_scopes = list(scopes) + list(sib_scopes)
        ph_ap = ",".join("?" for _ in all_priv_scopes)
        shared_hashes = {
            bytes(r["body_sha256"])
            for r in ro.execute(
                f"""
                SELECT body_sha256 FROM events
                WHERE scope IN ({ph_ap}) AND redacted_at IS NULL
                  AND kind IN ('doc', 'decision', 'note') AND trust IN ('agent', 'user')
                GROUP BY body_sha256 HAVING COUNT(DISTINCT scope) >= 2
                """,
                all_priv_scopes,
            ).fetchall()
        }
        shared_fact_kv = {
            (str(r["key"]), str(r["value_json"]))
            for r in ro.execute(
                f"""
                SELECT key, value_json FROM facts
                WHERE scope IN ({ph_ap}) AND deleted_at_ts IS NULL
                GROUP BY key, value_json HAVING COUNT(DISTINCT scope) >= 2
                """,
                all_priv_scopes,
            ).fetchall()
        }

    local_state_kv: set[tuple[str, str]] = {
        (str(s["key"]), json.dumps(s["value"], sort_keys=True))
        for s in state_out
    }

    sib_rrf_q: list[dict[int, float]] = [{} for _ in queries]
    sib_cos_q: list[dict[int, float]] = [{} for _ in queries]
    sib_spans: dict[int, tuple[int, int]] = {}
    sib_best_cos: dict[int, float] = {}
    sib_dstats: dict[str, float] = {"med": 0.0, "std": 0.05, "p90": 0.0, "n": 0}

    sib_allowed_vec: set[int] = set()
    if vector_index is not None and not has_fast_vi:
        sv_rows = ro.execute(f"SELECT e.seq FROM events e WHERE {sib_where}", sib_params).fetchall()
        sib_allowed_vec = {int(r["seq"]) for r in sv_rows}

    for qi, q in enumerate(queries):
        qtoks = query_toks_list[qi]
        sp_hits = _channel_porter(ro, qtoks, sib_where, sib_params, top_k=40)
        for r_i, s_seq in enumerate(sp_hits, start=1):
            sib_rrf_q[qi][s_seq] = sib_rrf_q[qi].get(s_seq, 0.0) + 1.0 / (RRF_K + r_i)
        if vector_index is not None:
            if has_fast_vi:
                sv_hits, sd, _ = vector_index.search_fast(
                    q,
                    scopes=sib_scopes,
                    kinds=["doc", "decision", "note"],
                    since_iso=since_iso,
                    until_iso=until_iso,
                    include_untrusted=False,
                    top_k=240,
                )
                sib_dstats = sd
            elif sib_allowed_vec:
                sv_hits = vector_index.search_with_spans(q, allowed_seqs=sib_allowed_vec, top_k=240)
            else:
                sv_hits = []
            for r_i, (s_seq, s_cos, s_cs, s_ce) in enumerate(sv_hits, start=1):
                if s_cos >= min_cos_floor + 0.02:
                    sib_rrf_q[qi][s_seq] = sib_rrf_q[qi].get(s_seq, 0.0) + 1.0 / (RRF_K + r_i)
                    if s_cos > sib_cos_q[qi].get(s_seq, -1.0):
                        sib_cos_q[qi][s_seq] = s_cos
                    if s_cos > sib_best_cos.get(s_seq, -1.0):
                        sib_best_cos[s_seq] = s_cos
                        if s_ce > s_cs:
                            sib_spans[s_seq] = (s_cs, s_ce)

    all_sib_cands = sorted({s for d in sib_rrf_q for s in d})
    if all_sib_cands:
        ssup_rows = ro.execute(
            f"SELECT old_seq, latest_seq FROM event_supersessions WHERE old_seq IN ({','.join('?' for _ in all_sib_cands)})",
            all_sib_cands,
        ).fetchall()
        for sr in ssup_rows:
            os_id, ls_id = int(sr["old_seq"]), int(sr["latest_seq"])
            for qi in range(len(queries)):
                old_sc = sib_rrf_q[qi].pop(os_id, 0.0)
                if old_sc > 0.0:
                    sib_rrf_q[qi][ls_id] = max(sib_rrf_q[qi].get(ls_id, 0.0), old_sc)
                if os_id in sib_cos_q[qi]:
                    sib_cos_q[qi][ls_id] = max(sib_cos_q[qi].get(ls_id, -1.0), sib_cos_q[qi][os_id])

        scands2 = sorted({s for d in sib_rrf_q for s in d})
        sev_rows = ro.execute(
            f"""
            SELECT e.seq, e.ts, e.scope, e.kind, e.trust, e.subject, e.tags, e.body, e.body_sha256
            FROM events e
            WHERE e.seq IN ({','.join('?' for _ in scands2)}) AND {sib_where}
            """,
            [*scands2, *sib_params],
        ).fetchall()

        s_stem_counts: Counter[str] = Counter()
        for r in sev_rows:
            st = _subject_stem(r["subject"])
            if st:
                s_stem_counts[st] += 1

        sib_vec_cluster: dict[int, int] = {}
        s_vecs: dict[int, Any] = {}
        if vector_index is not None and len(sev_rows) >= 2:
            s_seqs_list = [int(r["seq"]) for r in sev_rows[:240]]
            s_vecs = vector_index.get_unit_vectors(s_seqs_list, best_spans=sib_spans)
            s_vseqs = [s for s in s_seqs_list if s in s_vecs]
            if len(s_vseqs) >= 2:
                import numpy as np

                svmat = np.vstack([s_vecs[s] for s in s_vseqs])
                scounts = ((svmat @ svmat.T) >= MMR_CLONE_COSINE).sum(axis=1)
                for s, cnt in zip(s_vseqs, scounts):
                    sib_vec_cluster[s] = int(cnt)

        eff_idf = idf_map
        if not eff_idf and all_content_tokens and sev_rows:
            n_s = len(sev_rows)
            stxts = [f"{r['subject'] or ''} {r['tags'] or ''} {str(r['body'])[:900]}".lower() for r in sev_rows]
            eff_idf = {}
            for tok in all_content_tokens:
                stem_tok = tok[: max(4, len(tok) - 2)] if len(tok) >= 5 else tok
                df = sum(1 for txt in stxts if (tok in txt or (len(tok) >= 5 and stem_tok in txt)))
                eff_idf[tok] = math.log(1.0 + (n_s + 1.0) / (df + 1.0))

        min_cov_gate = CROSS_SCOPE_ABSTAIN_MIN_COV if strict_abstain_guard else CROSS_SCOPE_MIN_COV
        min_cos_gate = min_cos_floor + (
            CROSS_SCOPE_ABSTAIN_MIN_COS_PAD if strict_abstain_guard else CROSS_SCOPE_MIN_COS_PAD
        )

        per_q_sib: list[list[tuple[float, int, sqlite3.Row]]] = [[] for _ in queries]
        for r in sev_rows:
            s_seq = int(r["seq"])
            if bytes(r["body_sha256"]) in shared_hashes:
                continue
            st = _subject_stem(r["subject"])
            c_cnt = max(sib_vec_cluster.get(s_seq, 1), s_stem_counts.get(st, 1) if st else 1)
            if c_cnt >= CLUSTER_DENSITY_THRESHOLD:
                continue
            s_body = str(r["body"])
            sf = sib_spans.get(s_seq)
            f_txt = s_body[sf[0] : sf[1]] if (sf and sf[1] > sf[0]) else s_body[:900]
            full_txt = f"{r['subject'] or ''} {r['tags'] or ''} {f_txt}".lower()
            for qi in range(len(queries)):
                base_rrf_q = sib_rrf_q[qi].get(s_seq, 0.0)
                if base_rrf_q <= 0.0:
                    continue
                q_toks = query_toks_list[qi]["content_tokens"]
                cov_q = _weighted_token_coverage(full_txt, q_toks, eff_idf) if q_toks else 0.0
                cos_q = sib_cos_q[qi].get(s_seq, 0.0)
                if strict_abstain_guard:
                    z_sib = (cos_q - sib_dstats["med"]) / sib_dstats["std"] if sib_dstats["n"] >= 15 else 3.0
                    if cov_q < min_cov_gate and not (cos_q >= min_cos_gate and z_sib >= ABSTAIN_MIN_Z):
                        continue
                else:
                    if cov_q < min_cov_gate and cos_q < min_cos_gate:
                        continue
                concise_mult = 1.12 if (str(r["kind"]) in ("decision", "note") and len(s_body) <= 600) else 1.0
                sc_val = (
                    base_rrf_q
                    + COSINE_SCORE_WEIGHT * max(0.0, cos_q - min_cos_floor)
                    + COVERAGE_SCORE_WEIGHT * cov_q
                ) * concise_mult
                per_q_sib[qi].append((round(sc_val, 8), s_seq, r))

        for qi in range(len(queries)):
            per_q_sib[qi].sort(key=lambda x: (-x[0], -x[1]))

        max_cross = min(4, max(3, len(queries)))
        seen_sib_stems: set[str] = set()
        seen_sib_seqs: set[int] = set()
        selected_sib_vecs: list[Any] = []
        max_depth = max((len(lst) for lst in per_q_sib), default=0)
        for depth in range(max_depth):
            if len(cross_scope_related) >= max_cross:
                break
            tier = [per_q_sib[qi][depth] for qi in range(len(queries)) if depth < len(per_q_sib[qi])]
            tier.sort(key=lambda x: (-x[0], -x[1]))
            for _, s_seq, r in tier:
                if len(cross_scope_related) >= max_cross:
                    break
                if s_seq in seen_sib_seqs:
                    continue
                st = _subject_stem(r["subject"]) or f"seq:{s_seq}"
                if st in seen_sib_stems:
                    continue
                sv_cur = s_vecs.get(s_seq)
                if sv_cur is not None and any(float(pv @ sv_cur) >= MMR_CLONE_COSINE for pv in selected_sib_vecs):
                    continue
                seen_sib_seqs.add(s_seq)
                seen_sib_stems.add(st)
                if sv_cur is not None:
                    selected_sib_vecs.append(sv_cur)
                cross_scope_related.append(
                    {
                        "ref": f"mem://{s_seq}",
                        "seq": s_seq,
                        "scope": str(r["scope"]),
                        "kind": str(r["kind"]),
                        "ts": _compact_ts(str(r["ts"])),
                        "age": format_age(str(r["ts"]), now_dt),
                        "subject": str(r["subject"]) if r["subject"] else None,
                        "snippet": _make_snippet(
                            str(r["body"]),
                            all_content_tokens,
                            max_chars=280,
                            focus_span=sib_spans.get(s_seq),
                            idf_map=eff_idf,
                        ),
                    }
                )

    if include_state and (not strict_abstain_guard or cross_scope_related):
        sf_rows = ro.execute(
            f"""
            SELECT f.scope, f.key, f.value_json, f.asserted_seq, f.trust_rank, f.status, f.updated_ts,
                   coalesce(e.parent_seq, f.asserted_seq) AS group_seq,
                   coalesce(pe.subject, e.subject, '') AS ev_subject,
                   coalesce(pe.body, e.body, '') AS ev_body
            FROM facts f
            LEFT JOIN events e ON e.seq = f.asserted_seq AND e.redacted_at IS NULL
            LEFT JOIN events pe ON pe.seq = e.parent_seq AND pe.redacted_at IS NULL
            WHERE f.scope IN ({','.join('?' for _ in sib_scopes)}) AND f.deleted_at_ts IS NULL
            """,
            sib_scopes,
        ).fetchall()
        uniq_sf_rows = [
            r
            for r in sf_rows
            if (str(r["key"]), str(r["value_json"])) not in shared_fact_kv
            and (str(r["key"]), json.dumps(json.loads(r["value_json"]), sort_keys=True)) not in local_state_kv
        ]
        sib_fsem: dict[tuple[str, str], float] = {}
        sib_fact_min_cos = min_cos_floor - 0.01
        local_fact_prefixes = {
            str(s["key"]).split(".", 1)[0]
            for s in state_out
            if "." in str(s["key"])
        }
        if vector_index is not None and uniq_sf_rows:
            sf_inputs = [
                (str(r["scope"]), str(r["key"]), str(r["value_json"]), f"{r['ev_subject']} {r['ev_body']}")
                for r in uniq_sf_rows
            ]
            for q in queries:
                for fk_pair, sv in vector_index.score_facts(q, sf_inputs).items():
                    if sv > sib_fsem.get(fk_pair, -1.0):
                        sib_fsem[fk_pair] = sv

        sf_raw: list[tuple[sqlite3.Row, float]] = []
        sf_max_grp: dict[int, float] = {}
        for r in uniq_sf_rows:
            fk_pair = (str(r["scope"]), str(r["key"]))
            kr = str(r["key"]).replace(".", " ").replace("_", " ").replace("-", " ")
            ftxt = f"{kr} {r['key']} {r['value_json']} {r['ev_subject']} {r['ev_body']}".lower()
            lcov = _best_weighted_coverage(ftxt, per_query_tokens, idf_map) if per_query_tokens else 0.0
            scos = sib_fsem.get(fk_pair, 0.0)
            sbon = max(0.0, scos - sib_fact_min_cos) * 3.0 if scos >= sib_fact_min_cos else 0.0
            pfx = str(r["key"]).split(".", 1)[0] if "." in str(r["key"]) else ""
            pfx_bon = 0.08 if (pfx and pfx in local_fact_prefixes and scos >= sib_fact_min_cos - 0.02) else 0.0
            rrel = lcov + sbon + pfx_bon
            gs = int(r["group_seq"])
            if rrel > sf_max_grp.get(gs, 0.0):
                sf_max_grp[gs] = rrel
            sf_raw.append((r, rrel))

        sf_scored: list[tuple[float, sqlite3.Row]] = []
        min_sf = 0.25 if strict_abstain_guard else 0.14
        for r, rrel in sf_raw:
            eff = max(rrel, sf_max_grp.get(int(r["group_seq"]), 0.0) * 0.90)
            if eff >= min_sf:
                sf_scored.append((eff, r))
        sf_scored.sort(key=lambda x: (-x[0], -int(x[1]["asserted_seq"])))
        linked_parent_seqs: list[int] = []
        for _, r in sf_scored[:3]:
            cross_scope_state.append(
                {
                    "scope": str(r["scope"]),
                    "key": str(r["key"]),
                    "value": json.loads(r["value_json"]),
                    "asserted_seq": int(r["asserted_seq"]),
                    "trust": RANK_TO_TRUST[int(r["trust_rank"])],
                    "age": format_age(str(r["updated_ts"]), now_dt),
                }
            )
            g_seq = int(r["group_seq"])
            if g_seq not in linked_parent_seqs:
                linked_parent_seqs.append(g_seq)

        existing_cross_seqs = {int(x["seq"]) for x in cross_scope_related}
        missing_parents = [g for g in linked_parent_seqs if g not in existing_cross_seqs]
        if missing_parents and len(cross_scope_related) < 4:
            ph_mp = ",".join("?" for _ in missing_parents)
            mp_rows = ro.execute(
                f"""
                SELECT e.seq, e.ts, e.scope, e.kind, e.subject, e.body, e.body_sha256
                FROM events e
                LEFT JOIN event_supersessions s ON s.old_seq = e.seq
                WHERE e.seq IN ({ph_mp}) AND e.redacted_at IS NULL
                  AND e.trust IN ('agent', 'user')
                  AND e.kind IN ('doc', 'decision', 'note')
                  AND s.old_seq IS NULL
                """,
                missing_parents,
            ).fetchall()
            for mr in mp_rows:
                if len(cross_scope_related) >= 4:
                    break
                if bytes(mr["body_sha256"]) in shared_hashes:
                    continue
                cross_scope_related.append(
                    {
                        "ref": f"mem://{int(mr['seq'])}",
                        "seq": int(mr["seq"]),
                        "scope": str(mr["scope"]),
                        "kind": str(mr["kind"]),
                        "ts": _compact_ts(str(mr["ts"])),
                        "age": format_age(str(mr["ts"]), now_dt),
                        "subject": str(mr["subject"]) if mr["subject"] else None,
                        "snippet": _make_snippet(str(mr["body"]), all_content_tokens, max_chars=280),
                    }
                )

    return cross_scope_related, cross_scope_state


def search_memory(
    db: Database,
    principal: AuthPrincipal,
    *,
    query: str | list[str],
    scope: str | list[str] | None = None,
    kinds: list[str] | None = None,
    since: str | None = None,
    until: str | None = None,
    mode: str = "auto",
    include_state: bool = True,
    include_superseded: bool = False,
    include_untrusted: bool = False,
    budget_tokens: int = 950,
    limit: int = 8,
    cursor: str | None = None,
    vector_index: VectorIndex | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if mode not in ("auto", "fts", "grep"):
        raise MemdError("INVALID_MODE", "mode must be 'auto', 'fts', or 'grep'")
    budget_tokens = max(300, min(4000, int(budget_tokens)))
    limit = max(1, min(50, int(limit)))

    queries = [query] if isinstance(query, str) else list(query)
    queries = [q.strip() for q in queries if isinstance(q, str) and q.strip()]
    if not queries:
        raise MemdError("INVALID_QUERY", "query must be non-empty")
    if len(queries) > 4:
        raise MemdError("TOO_MANY_QUERIES", "At most 4 queries allowed per mem_search call")

    query_toks_list = [tokenize_query(q) for q in queries]
    per_query_tokens = [qt["content_tokens"] for qt in query_toks_list if qt["content_tokens"]]
    raw_q_joined = " ".join(queries)

    since_iso = parse_time_bound(since)
    until_iso = parse_time_bound(until)
    cursor_key = _decode_cursor(cursor)

    now_dt = datetime.now(timezone.utc)
    channels_used: list[str] = []

    has_fast_vi = vector_index is not None and hasattr(vector_index, "search_fast")
    has_centered_vi = vector_index is not None and hasattr(vector_index, "search_centered_fast")
    tainted_cached: bool | None = None

    q_months, q_seasons, q_years = (
        extract_query_time_targets(raw_q_joined)
        if mode != "grep"
        else (set(), set(), set())
    )
    q_exact_dates = extract_exact_dates(raw_q_joined) if mode != "grep" else []
    has_time_target = bool(q_months or q_seasons or q_years or q_exact_dates)
    is_temporal_qa = is_temporal_query(raw_q_joined, has_time_target)
    is_when_event_q = bool(
        not has_time_target
        and mode != "grep"
        and _WHEN_EVENT_Q_RE.search(raw_q_joined)
    )
    q_first_person_user = bool(
        _FIRST_PERSON_RE.search(raw_q_joined)
        and not _ASSISTANT_REF_RE.search(raw_q_joined)
    )
    q_has_neg_cue = bool(
        mode != "grep"
        and (_QUERY_NEG_EXPLICIT_RE.search(raw_q_joined) or _QUERY_NEG_IMPLICIT_RE.search(raw_q_joined))
    )
    is_broad_multiday_q = bool(_BROAD_MULTI_DAY_Q_RE.search(raw_q_joined))
    is_multi_ev_q = bool(_MULTI_EVIDENCE_Q_RE.search(raw_q_joined))

    ro = db.open_ro()
    try:
        scopes, public_repo_locked = resolve_allowed_scopes(
            ro,
            principal,
            scope,
            include_global_for_private=False,
            allow_all_when_none=True,
        )
        if not scopes:
            return {
                "abstained": True,
                "channels_used": [],
                "tainted_session": is_tainted_conn(ro, principal),
                "state": [],
                "hits": [],
                "shadowed_superseded": [],
                "conflicts": [],
                "truncated": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        cache_ver: tuple[int, int, int, int, int] | None = None
        if has_fast_vi:
            assert vector_index is not None
            cache_ver = vector_index.sync_and_get_version(ro)

        multi_priv = _has_multiple_private_scopes(ro, vector_index, cache_ver)

        # 1. Inline L0 State (relevance-ranked lexical + semantic over key/value/asserting-event; NEVER scope-name match!)
        state_out: list[dict[str, Any]] = []
        conflicts_out: list[dict[str, Any]] = []
        state_budget = int(budget_tokens * 0.30)
        state_tokens = 0
        if include_state:
            ph = ",".join("?" for _ in scopes)
            frows = ro.execute(
                f"""
                SELECT f.scope, f.key, f.value_json, f.asserted_seq, f.trust_rank, f.status,
                       f.contender_seq, f.pinned, f.updated_ts,
                       coalesce(e.parent_seq, f.asserted_seq) AS group_seq,
                       coalesce(pe.subject, e.subject, '') AS ev_subject,
                       coalesce(pe.body, e.body, '') AS ev_body
                FROM facts f
                LEFT JOIN events e ON e.seq = f.asserted_seq AND e.redacted_at IS NULL
                LEFT JOIN events pe ON pe.seq = e.parent_seq AND pe.redacted_at IS NULL
                WHERE f.scope IN ({ph}) AND f.deleted_at_ts IS NULL
                """,
                scopes,
            ).fetchall()

            # Semantic scoring over active facts via in-RAM VectorIndex (cached, <0.1ms steady-state)
            fact_sem_scores: dict[tuple[str, str], float] = {}
            fact_min_cos = 0.61
            if vector_index is not None and frows and mode != "grep":
                fact_min_cos = float(getattr(vector_index.embedder, "min_cosine", 0.30)) + 0.03
                fact_inputs = [
                    (
                        str(r["scope"]),
                        str(r["key"]),
                        str(r["value_json"]),
                        f"{r['ev_subject']} {r['ev_body']}",
                    )
                    for r in frows
                ]
                for q in queries:
                    q_scores = vector_index.score_facts(q, fact_inputs)
                    for fk_pair, sc_val in q_scores.items():
                        if sc_val > fact_sem_scores.get(fk_pair, -1.0):
                            fact_sem_scores[fk_pair] = sc_val

            # Down-weight multi-scope standardized baseline facts so scope-unique facts stay sharp (fail-closed!)
            local_shared_fact_kv: set[tuple[str, str]] = set()
            if not public_repo_locked and multi_priv and len(frows) > 8:
                if has_fast_vi and cache_ver is not None:
                    assert vector_index is not None
                    local_shared_fact_kv = vector_index.get_shared_fact_kv_cached(ro, cache_ver)
                else:
                    local_shared_fact_kv = {
                        (str(r["key"]), str(r["value_json"]))
                        for r in ro.execute(
                            """
                            SELECT f.key, f.value_json
                            FROM facts f
                            JOIN scopes s ON s.scope = f.scope
                            WHERE s.visibility = 'private' AND f.deleted_at_ts IS NULL
                            GROUP BY f.key, f.value_json HAVING COUNT(DISTINCT f.scope) >= 2
                            """
                        ).fetchall()
                    }

            raw_fact_rel: list[tuple[sqlite3.Row, float, int, int]] = []
            max_rel_by_seq: dict[int, float] = {}
            for r in frows:
                fk_pair = (str(r["scope"]), str(r["key"]))
                # Match against key, value, and asserting event text (NOT scope name, avoiding routine-fact floods!)
                key_readable = str(r["key"]).replace(".", " ").replace("_", " ").replace("-", " ")
                fact_text = f"{key_readable} {r['key']} {r['value_json']} {r['ev_subject']} {r['ev_body']}".lower()
                lex_cov = _best_token_coverage(fact_text, per_query_tokens) if per_query_tokens else 0.0
                sem_cos = fact_sem_scores.get(fk_pair, 0.0)
                sem_bonus = max(0.0, sem_cos - fact_min_cos) * 2.8 if sem_cos >= fact_min_cos else 0.0
                rel_score = lex_cov + sem_bonus
                if (str(r["key"]), str(r["value_json"])) in local_shared_fact_kv:
                    rel_score *= 0.60
                is_contested = 1 if r["status"] == "contested" else 0
                is_pinned = 1 if bool(r["pinned"]) else 0
                gseq = int(r["group_seq"])
                if rel_score > max_rel_by_seq.get(gseq, 0.0):
                    max_rel_by_seq[gseq] = rel_score
                raw_fact_rel.append((r, rel_score, is_contested, is_pinned))

            scored_facts: list[tuple[tuple[int, float, int, int, int], sqlite3.Row]] = []
            for r, rel_score, is_contested, is_pinned in raw_fact_rel:
                # Sibling-assertion cohesion: facts asserted in the same parent decision stay grouped when one matches
                sib_rel = max_rel_by_seq.get(int(r["group_seq"]), 0.0)
                eff_rel = max(rel_score, sib_rel * 0.80 if sib_rel >= 0.20 else 0.0)
                if not (is_contested or eff_rel >= 0.20 or (is_pinned and (eff_rel >= 0.08 or len(frows) <= 10))):
                    continue
                scored_facts.append(
                    ((is_contested, round(eff_rel, 4), is_pinned, int(r["trust_rank"]), int(r["asserted_seq"])), r)
                )

            scored_facts.sort(key=lambda x: x[0], reverse=True)
            for f_idx, (_, r) in enumerate(scored_facts):
                if len(state_out) >= 6 and r["status"] != "contested":
                    break
                if r["status"] == "contested":
                    seqs_c = [int(r["asserted_seq"])]
                    if r["contender_seq"] is not None:
                        seqs_c.append(int(r["contender_seq"]))
                    conflicts_out.append({"key": f"{r['scope']}/{r['key']}", "seqs": seqs_c})
                if f_idx < 5:
                    if has_fast_vi and cache_ver is not None:
                        assert vector_index is not None
                        newer_seqs = vector_index.get_newer_related_cached(
                            ro, cache_ver, str(r["scope"]), str(r["key"]), int(r["asserted_seq"])
                        )
                    else:
                        newer_seqs = find_newer_related_seqs(
                            ro, str(r["scope"]), str(r["key"]), int(r["asserted_seq"])
                        )
                else:
                    newer_seqs = []
                entry: dict[str, Any] = {
                    "scope": str(r["scope"]),
                    "key": str(r["key"]),
                    "value": json.loads(r["value_json"]),
                    "asserted_seq": int(r["asserted_seq"]),
                    "trust": RANK_TO_TRUST[int(r["trust_rank"])],
                    "age": format_age(str(r["updated_ts"]), now_dt),
                }
                if str(r["status"]) != "active":
                    entry["status"] = str(r["status"])
                if bool(r["pinned"]):
                    entry["pinned"] = True
                if newer_seqs:
                    entry["newer_related_seqs"] = newer_seqs
                if r["contender_seq"] is not None:
                    entry["contender_seq"] = int(r["contender_seq"])
                tok = approx_tokens(entry)
                if state_tokens + tok > state_budget and state_out:
                    break
                state_tokens += tok
                state_out.append(entry)

        # 2. Candidate generation across channels
        where_sql, where_params = _build_filter_sql(scopes, kinds, since_iso, until_iso, include_untrusted)
        rrf_scores: dict[int, float] = {}
        bm25_scores: dict[int, float] = {}
        porter_and_seqs: set[int] = set()
        exact_hit_seqs: set[int] = set()
        max_cos: float | None = None
        max_z: float | None = None
        best_dist_stats: dict[str, float] = {"med": 0.0, "std": 0.05, "p90": 0.0, "n": 0}
        all_content_tokens: list[str] = []

        def _add_ranked(seq_list: list[int], channel_name: str, weight: float = 1.0, start_rank: int = 1) -> None:
            if seq_list and channel_name not in channels_used:
                channels_used.append(channel_name)
            for rank_idx, seq in enumerate(seq_list, start=start_rank):
                rrf_scores[seq] = rrf_scores.get(seq, 0.0) + weight / (RRF_K + rank_idx)

        # Fallback allowed_seqs only if a custom/mock vector_index lacks search_fast()
        vec_allowed_seqs: set[int] | None = None
        if vector_index is not None and mode != "grep" and not has_fast_vi:
            vrows = ro.execute(
                f"SELECT e.seq FROM events e WHERE {where_sql}",
                where_params,
            ).fetchall()
            vec_allowed_seqs = {int(r["seq"]) for r in vrows}

        best_spans: dict[int, tuple[int, int]] = {}
        best_cos_by_seq: dict[int, float] = {}
        best_z_by_seq: dict[int, float] = {}
        qvecs_list: list[Any] = []
        center_bundle: tuple | None = None

        for qi, q in enumerate(queries):
            toks = query_toks_list[qi]
            for t in toks["content_tokens"]:
                if t not in all_content_tokens:
                    all_content_tokens.append(t)

            if mode == "grep":
                g_hits, g_exact = _channel_grep(ro, toks, where_sql, where_params)
                _add_ranked(g_hits, "grep")
                exact_hit_seqs.update(g_exact)
                continue

            p_and, p_or, p_bm25, q_had_and_match = _channel_porter_with_bm25(ro, toks, where_sql, where_params)
            porter_and_seqs.update(p_and)
            for s, bn in p_bm25.items():
                if bn > bm25_scores.get(s, 0.0):
                    bm25_scores[s] = bn
            if p_and:
                _add_ranked(p_and, "porter_fts", weight=1.0, start_rank=1)
            if p_or:
                or_w = 1.0 if q_had_and_match else PORTER_OR_RRF_WEIGHT
                _add_ranked(p_or, "porter_fts", weight=or_w, start_rank=len(p_and) + 1)

            p_total = len(p_and) + len(p_or)
            run_trigram = bool(toks["identifiers"] or toks["phrases"] or p_total < 5)
            t_hits: list[int] = []
            if run_trigram and toks["trigram_terms"]:
                t_hits, had_tri_and = _channel_trigram(
                    ro,
                    toks,
                    where_sql,
                    where_params,
                    min_plain_len=TRIGRAM_MIN_PLAIN_LEN,
                    filter_or_noise=not q_had_and_match,
                )
                tri_w = TRIGRAM_RRF_WEIGHT if (had_tri_and or q_had_and_match) else TRIGRAM_OR_RRF_WEIGHT
                _add_ranked(t_hits, "trigram_fts", weight=tri_w)

            run_grep = mode == "auto" and (
                toks["has_glob"]
                or bool(toks["phrases"])
                or bool(toks["identifiers"])
                or (p_total + len(t_hits) < 5)
            )
            if run_grep:
                g_hits, g_exact = _channel_grep(ro, toks, where_sql, where_params)
                _add_ranked(g_hits, "grep", weight=TRIGRAM_RRF_WEIGHT)
                exact_hit_seqs.update(g_exact)

            if vector_index is not None:
                if has_centered_vi:
                    vec_hits, dstats, qv, _, cb = vector_index.search_centered_fast(
                        q,
                        scopes=scopes,
                        kinds=kinds,
                        since_iso=since_iso,
                        until_iso=until_iso,
                        include_untrusted=include_untrusted,
                        top_k=VEC_TOP_K,
                        cache_ver=cache_ver,
                        alpha=CENTER_ALPHA,
                        min_n=CENTER_MIN_N,
                    )
                    qvecs_list.append(qv)
                    if cb is not None:
                        center_bundle = cb
                elif has_fast_vi:
                    vec_hits, dstats, qv = vector_index.search_fast(
                        q,
                        scopes=scopes,
                        kinds=kinds,
                        since_iso=since_iso,
                        until_iso=until_iso,
                        include_untrusted=include_untrusted,
                        top_k=VEC_TOP_K,
                    )
                    qvecs_list.append(qv)
                elif vec_allowed_seqs:
                    vec_hits = vector_index.search_with_spans(q, allowed_seqs=vec_allowed_seqs, top_k=VEC_TOP_K)
                    if vec_hits:
                        import numpy as np

                        cos_vals = [v[1] for v in vec_hits]
                        dstats = {
                            "med": float(np.median(cos_vals)),
                            "std": max(float(np.std(cos_vals)), 0.03),
                            "p90": float(np.percentile(cos_vals, 90)),
                            "n": len(cos_vals),
                        }
                    else:
                        dstats = {"med": 0.0, "std": 0.05, "p90": 0.0, "n": 0}
                else:
                    vec_hits = []
                    dstats = {"med": 0.0, "std": 0.05, "p90": 0.0, "n": 0}

                if vec_hits:
                    top_c = float(dstats.get("max_raw", vec_hits[0][1]))
                    max_cos = top_c if max_cos is None else max(max_cos, top_c)
                    top_z = (top_c - dstats["med"]) / dstats["std"]
                    if max_z is None or top_z > max_z:
                        max_z = top_z
                        best_dist_stats = dstats
                    min_cos = float(getattr(vector_index.embedder, "min_cosine", 0.30))
                    filtered_v: list[int] = []
                    for rank_v, (seq, cos, cs, ce) in enumerate(vec_hits):
                        z_val = (cos - dstats["med"]) / dstats["std"]
                        if cos >= min_cos or z_val >= VEC_ENTRY_MIN_Z or rank_v < VEC_ENTRY_TOP_N:
                            filtered_v.append(seq)
                            if cos > best_cos_by_seq.get(seq, -1.0):
                                best_cos_by_seq[seq] = cos
                                if ce > cs:
                                    best_spans[seq] = (cs, ce)
                            if z_val > best_z_by_seq.get(seq, -99.0):
                                best_z_by_seq[seq] = z_val
                    v_rrf_w = VEC_RRF_WEIGHT + (VEC_RRF_BOOST_NO_AND if not q_had_and_match else 0.0)
                    _add_ranked(filtered_v, "int8_vec", weight=v_rrf_w)

        min_cos_floor = (
            float(getattr(vector_index.embedder, "min_cosine", 0.30))
            if vector_index is not None
            else 0.30
        )

        def _make_abstained_return(idf_for_cross: dict[str, float], shadowed: list[dict[str, int]]) -> dict[str, Any]:
            cr_rel: list[dict[str, Any]] = []
            cr_st: list[dict[str, Any]] = []
            if (
                scope is not None
                and not public_repo_locked
                and multi_priv
                and cursor_key is None
                and mode != "grep"
            ):
                cr_rel, cr_st = _compute_cross_scope(
                    ro,
                    queries=queries,
                    query_toks_list=query_toks_list,
                    per_query_tokens=per_query_tokens,
                    all_content_tokens=all_content_tokens,
                    idf_map=idf_for_cross,
                    scopes=scopes,
                    state_out=state_out,
                    since_iso=since_iso,
                    until_iso=until_iso,
                    include_state=include_state,
                    vector_index=vector_index,
                    has_fast_vi=has_fast_vi,
                    cache_ver=cache_ver,
                    min_cos_floor=min_cos_floor,
                    now_dt=now_dt,
                    strict_abstain_guard=True,
                )
            ret: dict[str, Any] = {
                "abstained": True,
                "channels_used": channels_used,
                "tainted_session": is_tainted_conn(ro, principal),
                "state": state_out,
                "hits": [],
                "shadowed_superseded": shadowed,
                "conflicts": conflicts_out,
                "truncated": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
            if cr_rel:
                ret["cross_scope_related"] = cr_rel
            if cr_st:
                ret["cross_scope_state"] = cr_st
            return ret

        if not rrf_scores:
            return _make_abstained_return({}, [])

        # 3. Revision-Chain Promotion (Channel D)
        shadowed_superseded: list[dict[str, int]] = []
        cand_seqs = list(rrf_scores.keys())
        ph_c = ",".join("?" for _ in cand_seqs)
        sup_rows = ro.execute(
            f"SELECT old_seq, latest_seq FROM event_supersessions WHERE old_seq IN ({ph_c})",
            cand_seqs,
        ).fetchall()
        sup_map = {int(r["old_seq"]): int(r["latest_seq"]) for r in sup_rows}

        if sup_map and not include_superseded:
            # Verify latest_seq passes scope/trust/redacted filters before promoting
            latest_ids = sorted(set(sup_map.values()))
            ph_l = ",".join("?" for _ in latest_ids)
            valid_latest = {
                int(r["seq"])
                for r in ro.execute(
                    f"SELECT e.seq FROM events e WHERE e.seq IN ({ph_l}) AND {where_sql}",
                    [*latest_ids, *where_params],
                ).fetchall()
            }
            for old_s, lat_s in sup_map.items():
                if lat_s in valid_latest:
                    old_score = rrf_scores.pop(old_s, 0.0)
                    rrf_scores[lat_s] = max(rrf_scores.get(lat_s, 0.0), old_score)
                    if old_s in bm25_scores:
                        bm25_scores[lat_s] = max(bm25_scores.get(lat_s, 0.0), bm25_scores.pop(old_s))
                    if old_s in porter_and_seqs:
                        porter_and_seqs.add(lat_s)
                    if old_s in best_cos_by_seq:
                        best_cos_by_seq[lat_s] = max(best_cos_by_seq.get(lat_s, -1.0), best_cos_by_seq[old_s])
                    if old_s in best_z_by_seq:
                        best_z_by_seq[lat_s] = max(best_z_by_seq.get(lat_s, -99.0), best_z_by_seq[old_s])
                    shadowed_superseded.append({"old_seq": old_s, "latest_seq": lat_s})
                    if old_s in exact_hit_seqs:
                        exact_hit_seqs.add(lat_s)
                    if "revision_promotion" not in channels_used:
                        channels_used.append("revision_promotion")

        # 4. Fetch full candidate metadata (re-enforcing where_sql fail-closed against concurrent redaction/purge)
        final_cands = list(rrf_scores.keys())
        ph_f = ",".join("?" for _ in final_cands)
        ev_rows = ro.execute(
            f"""
            SELECT e.seq, e.ts, e.scope, e.client_id, e.session_id, e.trust, e.kind,
                   e.subject, e.tags, e.source_uri, e.source_mtime_ms, e.supersedes_seq,
                   e.body, e.body_sha256
            FROM events e
            WHERE e.seq IN ({ph_f}) AND {where_sql}
            """,
            [*final_cands, *where_params],
        ).fetchall()
        if not ev_rows:
            return _make_abstained_return({}, shadowed_superseded)

        # Fetch root supersession text for promoted/amended candidates so coverage scoring sees original topic too
        promoted_latest = [int(r["seq"]) for r in ev_rows if r["supersedes_seq"] is not None]
        sup_text_hint: dict[int, str] = {}
        if promoted_latest:
            ph_st = ",".join("?" for _ in promoted_latest)
            st_rows = ro.execute(
                f"""
                SELECT s.latest_seq, e.subject, e.body
                FROM event_supersessions s
                JOIN events e ON e.seq = s.old_seq
                WHERE s.latest_seq IN ({ph_st}) AND e.redacted_at IS NULL AND e.trust IN ('agent', 'user')
                ORDER BY s.latest_seq ASC, e.seq ASC
                """,
                promoted_latest,
            ).fetchall()
            for sr in st_rows:
                ls = int(sr["latest_seq"])
                if ls not in sup_text_hint:
                    sup_text_hint[ls] = f"{sr['subject'] or ''} {str(sr['body'])[:300]}"

        # Pre-compute candidate-pool focus texts + IDF weights so rare discriminating query terms outweigh boilerplate
        cand_focus_texts: dict[int, str] = {}
        stem_pool_counts: Counter[str] = Counter()
        pool_has_role_tags = False
        for r in ev_rows:
            seq = int(r["seq"])
            body_str = str(r["body"])
            if not pool_has_role_tags and ("[user]" in body_str or "[assistant]" in body_str):
                pool_has_role_tags = True
            fspan = best_spans.get(seq)
            focus_body = body_str[fspan[0] : fspan[1]] if (fspan and fspan[1] > fspan[0]) else body_str[:1200]
            cand_focus_texts[seq] = f"{r['subject'] or ''} {r['tags'] or ''} {focus_body} {sup_text_hint.get(seq, '')}".lower()
            st = _subject_stem(r["subject"])
            if st:
                stem_pool_counts[st] += 1

        n_pool = len(ev_rows)
        idf_map: dict[str, float] = {}
        if all_content_tokens and n_pool > 0:
            all_texts = list(cand_focus_texts.values())
            for tok in all_content_tokens:
                stem_tok = tok[: max(4, len(tok) - 2)] if len(tok) >= 5 else tok
                df = sum(1 for txt in all_texts if (tok in txt or (len(tok) >= 5 and stem_tok in txt)))
                idf_map[tok] = math.log(1.0 + (n_pool + 1.0) / (df + 1.0))

        # Vector neighborhood density + exact raw cosine backfill for FTS candidates outside VEC_TOP_K
        cand_vecs: dict[int, Any] = {}
        vec_cluster_size: dict[int, int] = {}
        vec_cluster_size_strict: dict[int, int] = {}
        if vector_index is not None and ev_rows:
            pre_order = sorted(
                ev_rows,
                key=lambda r: -(
                    best_cos_by_seq.get(int(r["seq"]), 0.0)
                    + bm25_scores.get(int(r["seq"]), 0.0)
                    + rrf_scores.get(int(r["seq"]), 0.0)
                ),
            )[:140]
            pre_seqs = [int(r["seq"]) for r in pre_order]
            cand_vecs = vector_index.get_unit_vectors(pre_seqs, best_spans=best_spans)
            if qvecs_list:
                missing_cos_seqs = [int(r["seq"]) for r in ev_rows if int(r["seq"]) not in best_cos_by_seq]
                if missing_cos_seqs:
                    extra_vecs = vector_index.get_unit_vectors([s for s in missing_cos_seqs if s not in cand_vecs])
                    if extra_vecs:
                        cand_vecs.update(extra_vecs)
                    for ms in missing_cos_seqs:
                        vm = cand_vecs.get(ms)
                        if vm is not None:
                            mc = max(float(qv @ vm) for qv in qvecs_list)
                            best_cos_by_seq[ms] = mc
                            if best_dist_stats["n"] >= 15:
                                best_z_by_seq[ms] = (mc - best_dist_stats["med"]) / best_dist_stats["std"]
            vec_seqs = [s for s in pre_seqs if s in cand_vecs]
            if len(vec_seqs) >= 2:
                import numpy as np

                vmat = np.vstack([cand_vecs[s] for s in vec_seqs])
                sim_mat = vmat @ vmat.T
                counts = (sim_mat >= MMR_CLONE_COSINE).sum(axis=1)
                for s, cnt in zip(vec_seqs, counts):
                    vec_cluster_size[s] = int(cnt)
                counts_hi = (sim_mat >= UNSTRUCTURED_DENSE_COSINE).sum(axis=1)
                for s, cnt in zip(vec_seqs, counts_hi):
                    vec_cluster_size_strict[s] = int(cnt)

        # Identify multi-scope standardized boilerplate hashes (fail-closed: never across scopes when public_repo_locked)
        shared_body_hashes: set[bytes] = set()
        if not public_repo_locked and multi_priv:
            if has_fast_vi and cache_ver is not None:
                assert vector_index is not None
                shared_body_hashes = vector_index.get_shared_body_hashes_cached(ro, cache_ver)
            else:
                shared_body_hashes = {
                    bytes(r["body_sha256"])
                    for r in ro.execute(
                        """
                        SELECT e.body_sha256
                        FROM events e
                        JOIN scopes s ON s.scope = e.scope
                        WHERE s.visibility = 'private' AND e.redacted_at IS NULL
                          AND e.kind IN ('doc', 'decision', 'note') AND e.trust IN ('agent', 'user')
                        GROUP BY e.body_sha256 HAVING COUNT(DISTINCT e.scope) >= 2
                        """
                    ).fetchall()
                }

        # Lazy per-candidate temporal cache (zero full-table scan; memoized by DB version key on VectorIndex)
        tcache: dict[int, TemporalEntry] | None = None
        if has_time_target:
            if vector_index is not None and cache_ver is not None:
                prev_tc = getattr(vector_index, "_temporal_row_cache", None)
                if prev_tc is not None and prev_tc[0] == cache_ver:
                    tcache = prev_tc[1]
                else:
                    tcache = {}
                    setattr(vector_index, "_temporal_row_cache", (cache_ver, tcache))
            else:
                tcache = {}
            if "temporal_norm" not in channels_used:
                channels_used.append("temporal_norm")

        eff_cos_floor = (
            min(min_cos_floor, best_dist_stats["med"] + 0.02)
            if best_dist_stats["n"] >= 15
            else min_cos_floor
        )
        scored_items: list[tuple[float, int, sqlite3.Row]] = []
        dense_seqs: set[int] = set()
        cand_cluster_size: dict[int, int] = {}
        cand_is_neg: dict[int, bool] = {}
        for r in ev_rows:
            seq = int(r["seq"])
            bstr = str(r["body"])
            ts_str_r = str(r["ts"])
            try:
                dt = datetime.fromisoformat(ts_str_r.replace("Z", "+00:00"))
                age_days = max(0.0, (now_dt - dt).total_seconds() / 86400.0)
            except ValueError:
                age_days = 365.0
            recency_bonus = RECENCY_WEIGHT / (1.0 + age_days / 30.0)

            # Magnitude-aware hybrid score: RRF + raw cosine margin + IDF coverage + BM25 + temporal + role + negation
            cos_val = best_cos_by_seq.get(seq)
            cos_bonus = (
                COSINE_SCORE_WEIGHT * max(0.0, cos_val - eff_cos_floor)
                if cos_val is not None
                else 0.0
            )
            wcov = (
                _best_weighted_coverage(cand_focus_texts[seq], per_query_tokens, idf_map)
                if per_query_tokens
                else 0.0
            )
            cov_bonus = COVERAGE_SCORE_WEIGHT * wcov

            raw_bm = bm25_scores.get(seq, 0.0)
            if raw_bm > 0.0 and seq not in porter_and_seqs:
                raw_bm *= 0.35 + 0.65 * wcov
            bm_bonus = BM25_RRF_BONUS * raw_bm

            temp_bonus = 0.0
            if has_time_target:
                t_entry = parse_temporal_for_row(seq, ts_str_r, bstr, tcache)
                tsc = score_temporal_entry(t_entry, q_months, q_seasons, q_years)
                if tsc > 0.0:
                    temp_bonus = TEMPORAL_SIDE_BOOST * tsc * (0.45 + 0.55 * max(0.0, cos_val or 0.5))
                if q_exact_dates:
                    d_sc = score_exact_day_match(
                        ts_str_r,
                        q_exact_dates,
                        near_week_ratio=EXACT_DAY_NEAR_WEEK_RATIO,
                        same_month_ratio=EXACT_DAY_SAME_MONTH_RATIO,
                    )
                    if d_sc > 0.0:
                        temp_bonus += EXACT_DAY_TEMPORAL_BOOST * d_sc * (0.40 + 0.60 * max(0.0, cos_val or 0.5))
            elif is_when_event_q and _BODY_TIME_CUE_RE.search(bstr):
                temp_bonus = WHEN_TIME_CUE_BOOST * (0.40 + 0.60 * max(0.0, cos_val or 0.5))

            user_role_bonus = (
                USER_TURN_RANK_BOOST
                if (q_first_person_user and pool_has_role_tags and "[user]" in bstr)
                else 0.0
            )

            is_doc_neg = bool(_NEG_POLARITY_RE.search(bstr))
            cand_is_neg[seq] = is_doc_neg
            neg_bonus = NEG_ALIGN_BOOST if (q_has_neg_cue and is_doc_neg) else 0.0

            kind_mult = KIND_AUTHORITY.get(str(r["kind"]), 1.0)
            st = _subject_stem(r["subject"])
            is_unstructured = (r["subject"] is None) and str(r["kind"]) in ("note", "episode")
            if is_unstructured:
                csize = vec_cluster_size_strict.get(seq, vec_cluster_size.get(seq, 1))
                thresh = UNSTRUCTURED_DENSE_MIN_SIZE
            else:
                csize = max(vec_cluster_size.get(seq, 1), stem_pool_counts.get(st, 1) if st else 1)
                thresh = CLUSTER_DENSITY_THRESHOLD
            cand_cluster_size[seq] = csize
            if csize >= thresh:
                dense_seqs.add(seq)
                spec_mult = 1.0 / (1.0 + 0.90 * math.log2(csize / 2.2))
            else:
                spec_mult = 1.0
            if bytes(r["body_sha256"]) in shared_body_hashes:
                spec_mult *= 0.55

            base_score = (
                rrf_scores.get(seq, 0.0)
                + cos_bonus
                + cov_bonus
                + bm_bonus
                + temp_bonus
                + user_role_bonus
                + neg_bonus
            ) * kind_mult * spec_mult
            total_score = round(base_score + recency_bonus, 8)
            scored_items.append((total_score, seq, r))

        scored_items.sort(key=lambda x: (-x[0], -x[1]))

        # Opposite-polarity minimal-pair twin disambiguation on negation/exclusion queries
        if q_has_neg_cue and mode != "grep" and len(scored_items) >= 2 and cand_vecs:
            twin_w = min(12, len(scored_items))
            twin_delta: dict[int, float] = {}
            for i in range(twin_w):
                _, sq_i, r_i = scored_items[i]
                vi = cand_vecs.get(sq_i)
                if vi is None:
                    continue
                for j in range(i + 1, twin_w):
                    _, sq_j, r_j = scored_items[j]
                    if str(r_i["scope"]) != str(r_j["scope"]):
                        continue
                    vj = cand_vecs.get(sq_j)
                    if vj is None or float(vi @ vj) < NEG_TWIN_COSINE:
                        continue
                    if cand_is_neg.get(sq_i, False) != cand_is_neg.get(sq_j, False):
                        neg_sq, pos_sq = (sq_i, sq_j) if cand_is_neg[sq_i] else (sq_j, sq_i)
                        twin_delta[neg_sq] = max(twin_delta.get(neg_sq, 0.0), NEG_ALIGN_BOOST * 0.5)
                        twin_delta[pos_sq] = min(twin_delta.get(pos_sq, 0.0), -NEG_TWIN_PENALTY)
            if twin_delta:
                scored_items = [(round(sc + twin_delta.get(sq, 0.0), 8), sq, rr) for sc, sq, rr in scored_items]
                scored_items.sort(key=lambda x: (-x[0], -x[1]))

        # Implicit-update resolution: promote cue-bearing newer updates ahead of older near-duplicate records
        if mode != "grep" and len(scored_items) >= 2:
            scored_items = _resolve_implicit_updates(
                scored_items, cand_vecs, queries, center_bundle=center_bundle
            )

        # 5. Calibrated z-score abstention + missing-entity and compound-version guards
        if not scored_items:
            abstained = True
        else:
            top_seq = scored_items[0][1]
            top_cos = best_cos_by_seq.get(top_seq, max_cos or 0.0)
            best_cov = 0.0
            for _, _, rr in scored_items[:3]:
                cand_text = f"{rr['subject'] or ''} {rr['tags'] or ''} {rr['body']}"
                best_cov = max(best_cov, _best_token_coverage(cand_text, per_query_tokens))
            has_exact = bool(exact_hit_seqs & {s for _, s, _ in scored_items[:5]})
            abs_cos_emb = (
                float(getattr(vector_index.embedder, "abstention_cosine", ABSTENTION_COSINE_THRESHOLD))
                if vector_index is not None
                else ABSTENTION_COSINE_THRESHOLD
            )
            if best_dist_stats["n"] < 15:
                sem_pass = (max_cos is not None) and (max_cos >= abs_cos_emb)
            else:
                best_top_cos = max(
                    (best_cos_by_seq.get(s, 0.0) for _, s, _ in scored_items[:ABSTAIN_TOP_N]),
                    default=max_cos or 0.0,
                )
                best_top_z = max(
                    (best_z_by_seq.get(s, -99.0) for _, s, _ in scored_items[:ABSTAIN_TOP_N]),
                    default=max_z or 0.0,
                )
                sem_pass = (
                    (best_top_cos >= ABSTAIN_MIN_COS and best_top_z >= ABSTAIN_MIN_Z)
                    or (best_top_cos >= abs_cos_emb + ABSTAIN_ABS_COS_MARGIN)
                )
            abstained = (not has_exact) and (best_cov < ABSTENTION_TOKEN_COVERAGE) and (not sem_pass)

            if not abstained and mode != "grep" and not has_exact and top_cos < ENTITY_GUARD_COS_OVERRIDE:
                # Evaluate each sub-query independently to preserve start-of-string boundaries and avoid
                # one unanswerable sub-query wiping out valid hits from sibling sub-queries in a batched call.
                all_subqueries_missing = True
                any_subquery_had_ents = False
                for q_ent in queries:
                    if _RECOMMEND_QUERY_RE.search(q_ent):
                        all_subqueries_missing = False
                        break
                    ents = _extract_distinctive_entities(q_ent)
                    if not ents:
                        all_subqueries_missing = False
                        break
                    any_subquery_had_ents = True
                    missing, checked_n = _check_missing_entities_in_scope(ro, ents, where_sql, where_params)
                    if checked_n == 0 or len(missing) < checked_n:
                        all_subqueries_missing = False
                        break
                if any_subquery_had_ents and all_subqueries_missing:
                    abstained = True

            if not abstained and mode != "grep" and not has_exact:
                top_rows_3 = [rr for _, _, rr in scored_items[:3]]
                all_ver_missing = True
                any_had_ver = False
                for q_ent in queries:
                    if _RECOMMEND_QUERY_RE.search(q_ent):
                        all_ver_missing = False
                        break
                    comps, stands = _extract_version_constraints(q_ent)
                    if not comps and not stands:
                        all_ver_missing = False
                        break
                    any_had_ver = True
                    if not _check_compound_version_missing(ro, q_ent, top_rows_3, where_sql, where_params, kinds):
                        all_ver_missing = False
                        break
                if any_had_ver and all_ver_missing:
                    abstained = True

        if abstained:
            return _make_abstained_return(idf_map, shadowed_superseded)

        # 5a. Post-abstention top-1 PRF sweet-spot bonus (slots #2..#5 only, polarity-guarded, short episodic corpora)
        if mode != "grep" and len(scored_items) >= 3 and cand_vecs and best_dist_stats["n"] >= CENTER_MIN_N:
            top1_sc, top1_sq, top1_row = scored_items[0]
            top1_body_str = str(top1_row["body"])
            is_short_ep = (
                top1_row["subject"] is None
                and str(top1_row["kind"]) in ("note", "episode")
                and len(top1_body_str) <= EPISODIC_ADJ_MAX_NOTE_CHARS
                and "[user]" not in top1_body_str
                and not _UPDATE_CUE_RE.search(top1_body_str)
            )
            if is_short_ep:
                top1_neg = bool(_NEG_POLARITY_RE.search(top1_body_str))
                if center_bundle is not None:
                    import numpy as np

                    raw_sub_p, inv_cn_p, mu_p, _, _, seq_to_first, _, _, _ = center_bundle
                    li1 = seq_to_first.get(top1_sq)
                    if li1 is not None:
                        vc1 = ((raw_sub_p[li1] - CENTER_ALPHA * mu_p) * inv_cn_p[li1]).astype(np.float32)
                        mu_dot_vc1 = CENTER_ALPHA * float(mu_p @ vc1)
                        prf_updated = [scored_items[0]]
                        for sc_i, sq_i, rr_i in scored_items[1:]:
                            lii = seq_to_first.get(sq_i)
                            if (
                                lii is not None
                                and str(rr_i["scope"]) == str(top1_row["scope"])
                                and bool(_NEG_POLARITY_RE.search(str(rr_i["body"]))) == top1_neg
                            ):
                                psim_c = (float(raw_sub_p[lii] @ vc1) - mu_dot_vc1) * float(inv_cn_p[lii])
                                if CENTERED_PRF_MIN_SIM <= psim_c < CENTERED_PRF_MAX_SIM:
                                    bonus_p = CENTERED_PRF_ALPHA * (psim_c - CENTERED_PRF_MIN_SIM)
                                    prf_updated.append((round(min(top1_sc - 1e-4, sc_i + bonus_p), 8), sq_i, rr_i))
                                    continue
                            prf_updated.append((sc_i, sq_i, rr_i))
                        prf_updated.sort(key=lambda x: (-x[0], -x[1]))
                        scored_items = prf_updated
                else:
                    v_top1 = cand_vecs.get(top1_sq)
                    if v_top1 is not None:
                        prf_updated = [scored_items[0]]
                        for sc_i, sq_i, rr_i in scored_items[1:]:
                            vi = cand_vecs.get(sq_i)
                            if (
                                vi is not None
                                and str(rr_i["scope"]) == str(top1_row["scope"])
                                and bool(_NEG_POLARITY_RE.search(str(rr_i["body"]))) == top1_neg
                            ):
                                psim = float(vi @ v_top1)
                                if RAW_PRF_MIN_SIM <= psim < RAW_PRF_MAX_SIM:
                                    bonus_prf = CENTERED_PRF_ALPHA * (psim - 0.55)
                                    prf_updated.append((round(min(top1_sc - 1e-4, sc_i + bonus_prf), 8), sq_i, rr_i))
                                    continue
                            prf_updated.append((sc_i, sq_i, rr_i))
                        prf_updated.sort(key=lambda x: (-x[0], -x[1]))
                        scored_items = prf_updated

        # 5b. Post-abstention episodic/turn continuity propagation (seq+-1, never overrides rank #1)
        if mode != "grep" and scored_items:
            top1_score = scored_items[0][0]
            scored_map = {sq: (sc, rr) for sc, sq, rr in scored_items}
            anchors = scored_items[:EPISODIC_ADJ_ANCHORS]
            needed_seqs: set[int] = set()
            anchor_pairs: list[tuple[int, int, float, sqlite3.Row, int]] = []
            for a_idx, (a_sc, a_seq, a_row) in enumerate(anchors):
                a_kind = str(a_row["kind"])
                a_body_str = str(a_row["body"])
                if a_kind == "turn":
                    pass
                elif (
                    a_kind in ("note", "episode")
                    and a_row["subject"] is None
                    and len(a_body_str) <= EPISODIC_ADJ_MAX_NOTE_CHARS
                    and "[user]" not in a_body_str
                ):
                    pass
                else:
                    continue
                for off in (-1, 1):
                    n_seq = a_seq + off
                    if n_seq <= 0:
                        continue
                    anchor_pairs.append((a_idx, a_seq, a_sc, a_row, n_seq))
                    if n_seq not in scored_map:
                        needed_seqs.add(n_seq)

            fetched_nbrs: dict[int, sqlite3.Row] = {}
            if needed_seqs:
                n_list = sorted(needed_seqs)
                ph_n = ",".join("?" for _ in n_list)
                sup_filter = (
                    ""
                    if include_superseded
                    else "AND NOT EXISTS (SELECT 1 FROM event_supersessions s WHERE s.old_seq = e.seq)"
                )
                for nr in ro.execute(
                    f"""
                    SELECT e.seq, e.ts, e.scope, e.client_id, e.session_id, e.trust, e.kind,
                           e.subject, e.tags, e.source_uri, e.source_mtime_ms, e.supersedes_seq,
                           e.body, e.body_sha256
                    FROM events e
                    WHERE e.seq IN ({ph_n}) AND {where_sql} {sup_filter}
                    """,
                    [*n_list, *where_params],
                ).fetchall():
                    fetched_nbrs[int(nr["seq"])] = nr

            if vector_index is not None:
                missing_v = [
                    ns
                    for _, _, _, _, ns in anchor_pairs
                    if ns not in cand_vecs and (ns in scored_map or ns in fetched_nbrs)
                ]
                if missing_v:
                    cand_vecs.update(vector_index.get_unit_vectors(sorted(set(missing_v))))

            adj_boosts: dict[int, tuple[float, sqlite3.Row]] = {}
            for _, a_seq, a_sc, a_row, n_seq in anchor_pairs:
                n_row = scored_map[n_seq][1] if n_seq in scored_map else fetched_nbrs.get(n_seq)
                if n_row is None:
                    continue
                if str(n_row["scope"]) != str(a_row["scope"]) or str(n_row["kind"]) != str(a_row["kind"]):
                    continue
                if TRUST_RANK.get(str(n_row["trust"]), 0) < TRUST_RANK.get(str(a_row["trust"]), 0):
                    continue
                a_body = str(a_row["body"])
                n_body = str(n_row["body"])
                if bool(_NEG_POLARITY_RE.search(a_body)) != bool(_NEG_POLARITY_RE.search(n_body)):
                    continue

                a_kind = str(a_row["kind"])
                dt_diff = abs(_parse_ts_sec(str(a_row["ts"])) - _parse_ts_sec(str(n_row["ts"])))

                if a_kind == "turn":
                    if str(n_row["session_id"]) != str(a_row["session_id"]) or dt_diff > EPISODIC_ADJ_TURN_DT_SEC:
                        continue
                    coherence = 0.90
                else:
                    if len(n_body) > EPISODIC_ADJ_MAX_NOTE_CHARS or "[user]" in n_body:
                        continue
                    if str(a_row["ts"])[:10] != str(n_row["ts"])[:10]:
                        continue
                    va = cand_vecs.get(a_seq)
                    vn = cand_vecs.get(n_seq)
                    if va is None or vn is None:
                        continue
                    pair_sim = float(va @ vn)
                    lead_a = _extract_lead_entity(a_body)
                    lead_n = _extract_lead_entity(n_body)
                    same_lead = bool(lead_a and lead_a == lead_n)
                    if pair_sim < EPISODIC_ADJ_MIN_PAIR_SIM or pair_sim >= EPISODIC_ADJ_MAX_PAIR_SIM:
                        continue
                    if not same_lead and pair_sim < 0.68:
                        continue
                    q_cos = best_cos_by_seq.get(n_seq)
                    if q_cos is None and qvecs_list:
                        q_cos = max(float(qv @ vn) for qv in qvecs_list)
                        best_cos_by_seq[n_seq] = q_cos
                    if q_cos is not None and best_dist_stats["n"] >= 15:
                        q_z = (q_cos - best_dist_stats["med"]) / best_dist_stats["std"]
                        if q_z < EPISODIC_ADJ_MIN_Q_Z:
                            continue
                    coherence = min(1.0, pair_sim + (0.10 if same_lead else 0.0))

                cur_n_sc = (
                    scored_map[n_seq][0]
                    if n_seq in scored_map
                    else (COSINE_SCORE_WEIGHT * max(0.0, best_cos_by_seq.get(n_seq, 0.0) - eff_cos_floor))
                    * KIND_AUTHORITY.get(a_kind, 1.0)
                )
                prop_sc = cur_n_sc + a_sc * EPISODIC_ADJ_ALPHA * coherence
                cap_sc = min(top1_score - 1e-4, a_sc - 1e-5)
                if prop_sc > cap_sc:
                    prop_sc = cap_sc
                if prop_sc > cur_n_sc:
                    prev = adj_boosts.get(n_seq)
                    if prev is None or prop_sc > prev[0]:
                        adj_boosts[n_seq] = (round(prop_sc, 8), n_row)

            if adj_boosts:
                if "episodic_adj" not in channels_used:
                    channels_used.append("episodic_adj")
                new_scored: list[tuple[float, int, sqlite3.Row]] = []
                seen_sq: set[int] = set()
                for sc, sq, rr in scored_items:
                    seen_sq.add(sq)
                    if sq in adj_boosts and adj_boosts[sq][0] > sc:
                        new_scored.append((adj_boosts[sq][0], sq, rr))
                    else:
                        new_scored.append((sc, sq, rr))
                for n_sq, (n_sc, n_rr) in adj_boosts.items():
                    if n_sq not in seen_sq:
                        new_scored.append((n_sc, n_sq, n_rr))
                        cand_focus_texts[n_sq] = f"{n_rr['subject'] or ''} {n_rr['tags'] or ''} {str(n_rr['body'])[:1200]}".lower()
                new_scored.sort(key=lambda x: (-x[0], -x[1]))
                scored_items = new_scored

        # Role-tagged chat rank-1 continuation rescue (seq+1 in same minute & scope when rank-1 leads cleanly)
        if pool_has_role_tags and mode != "grep" and len(scored_items) >= 2:
            r0_sc, r0_sq, r0_row = scored_items[0]
            r1_sc = scored_items[1][0]
            if r0_row["subject"] is None and len(str(r0_row["body"])) >= 220 and (r0_sc - r1_sc) >= ROLE_ADJ1_MIN_MARGIN:
                nxt_sq = r0_sq + 1
                scored_map2 = {sq: (sc, rr) for sc, sq, rr in scored_items}
                nxt_row = scored_map2[nxt_sq][1] if nxt_sq in scored_map2 else None
                if nxt_row is None:
                    sup_f2 = (
                        ""
                        if include_superseded
                        else "AND NOT EXISTS (SELECT 1 FROM event_supersessions s WHERE s.old_seq = e.seq)"
                    )
                    nr = ro.execute(
                        f"""
                        SELECT e.seq, e.ts, e.scope, e.client_id, e.session_id, e.trust, e.kind,
                               e.subject, e.tags, e.source_uri, e.source_mtime_ms, e.supersedes_seq,
                               e.body, e.body_sha256
                        FROM events e
                        WHERE e.seq = ? AND {where_sql} {sup_f2}
                        """,
                        [nxt_sq, *where_params],
                    ).fetchone()
                    if nr is not None:
                        nxt_row = nr
                if (
                    nxt_row is not None
                    and str(nxt_row["scope"]) == str(r0_row["scope"])
                    and str(nxt_row["ts"])[:16] == str(r0_row["ts"])[:16]
                    and TRUST_RANK.get(str(nxt_row["trust"]), 0) >= TRUST_RANK.get(str(r0_row["trust"]), 0)
                ):
                    target_nxt = round(min(r0_sc - 1e-4, max(r1_sc + 1e-4, r0_sc * 0.82)), 8)
                    if nxt_sq in scored_map2:
                        scored_items = [
                            (max(sc, target_nxt) if sq == nxt_sq else sc, sq, rr)
                            for sc, sq, rr in scored_items
                        ]
                    else:
                        scored_items.append((target_nxt, nxt_sq, nxt_row))
                        cand_focus_texts[nxt_sq] = f"{nxt_row['subject'] or ''} {nxt_row['tags'] or ''} {str(nxt_row['body'])[:1200]}".lower()
                    scored_items.sort(key=lambda x: (-x[0], -x[1]))

        # 6. Deterministic diversity (dedupe + session/source/day/burst caps + vectorized MMR + submodular coverage + adaptive pruning)
        seen_hashes: set[bytes] = set()
        session_counts: dict[str, int] = {}
        source_counts: dict[str, int] = {}
        stem_counts: dict[str, int] = {}
        day_counts: dict[tuple[str, str], int] = {}
        burst_members: list[tuple[str, str, int, set[str]]] = []
        eff_burst_cap = EPISODIC_BURST_CAP_MULTI if is_multi_ev_q else EPISODIC_BURST_CAP
        eff_day_cap = BROAD_DAY_CAP if is_broad_multiday_q else 0
        if eff_day_cap > 0:
            distinct_pool_days = {str(r["ts"])[:10] for _, _, r in scored_items[:25]}
            if len(distinct_pool_days) < 3:
                eff_day_cap = 0

        total_idf_all = sum(idf_map.get(t, 1.0) for t in all_content_tokens) or 1.0
        primary_items: list[tuple[float, int, sqlite3.Row]] = []
        deferred_clones: list[tuple[float, int, sqlite3.Row]] = []

        sel_buf: Any = None
        sel_n = 0
        if cand_vecs:
            import numpy as np

            dim_v = next(iter(cand_vecs.values())).shape[0]
            sel_buf = np.empty((min(len(scored_items), 256), dim_v), dtype=np.float32)

        for score, seq, r in scored_items:
            bhash = bytes(r["body_sha256"])
            if bhash in seen_hashes:
                continue
            sid = str(r["session_id"])
            kind_str = str(r["kind"])
            if kind_str in ("turn", "tool") and session_counts.get(sid, 0) >= 2:
                seen_hashes.add(bhash)
                deferred_clones.append((score, seq, r))
                continue
            suri = r["source_uri"]
            if suri and source_counts.get(str(suri), 0) >= 2:
                seen_hashes.add(bhash)
                deferred_clones.append((score, seq, r))
                continue

            bstr_d = str(r["body"])
            is_short_unstr = (
                r["subject"] is None
                and kind_str in ("note", "episode")
                and len(bstr_d) <= EPISODIC_ADJ_MAX_NOTE_CHARS
                and "[user]" not in bstr_d
            )
            if eff_day_cap > 0 and is_short_unstr:
                dk = (str(r["scope"]), str(r["ts"])[:10])
                if day_counts.get(dk, 0) >= eff_day_cap:
                    seen_hashes.add(bhash)
                    deferred_clones.append((score, seq, r))
                    continue

            is_burst_overflow = False
            cur_matched_toks: set[str] = set()
            if r["subject"] is None and len(bstr_d) >= EPISODIC_BURST_MIN_LEN:
                sc_str = str(r["scope"])
                ts_str = str(r["ts"])[:16]
                same_burst_members = [
                    bm
                    for bm in burst_members
                    if bm[0] == sc_str and bm[1] == ts_str and abs(seq - bm[2]) <= EPISODIC_BURST_GAP
                ]
                if all_content_tokens:
                    ftxt_c = cand_focus_texts.get(seq, "")
                    for t in all_content_tokens:
                        if t in ftxt_c or (len(t) >= 5 and t[: max(4, len(t) - 2)] in ftxt_c):
                            cur_matched_toks.add(t)
                if len(same_burst_members) >= eff_burst_cap:
                    if len(same_burst_members) == eff_burst_cap and cur_matched_toks:
                        burst_cov = set().union(*(bm[3] for bm in same_burst_members))
                        new_idf = sum(idf_map.get(t, 1.0) for t in cur_matched_toks if t not in burst_cov)
                        if (new_idf / total_idf_all) < EPISODIC_BURST_UNCOV_THRESH:
                            is_burst_overflow = True
                    else:
                        is_burst_overflow = True

            seen_hashes.add(bhash)
            if is_burst_overflow:
                deferred_clones.append((score, seq, r))
                continue

            session_counts[sid] = session_counts.get(sid, 0) + 1
            if suri:
                source_counts[str(suri)] = source_counts.get(str(suri), 0) + 1

            # Dense homogeneous clusters keep 1 primary exemplar; smaller related sets keep 2
            cap_for_item = 1 if seq in dense_seqs else MAX_PER_VECTOR_CLUSTER
            stem = _subject_stem(r["subject"])
            is_clone = bool(stem and stem_counts.get(stem, 0) >= cap_for_item)
            v_cur = cand_vecs.get(seq)
            if not is_clone and v_cur is not None and sel_buf is not None and sel_n > 0:
                close_count = int(((sel_buf[:sel_n] @ v_cur) >= MMR_CLONE_COSINE).sum())
                if close_count >= cap_for_item:
                    is_clone = True

            if is_clone:
                deferred_clones.append((score, seq, r))
            else:
                if stem:
                    stem_counts[stem] = stem_counts.get(stem, 0) + 1
                if eff_day_cap > 0 and is_short_unstr:
                    dk = (str(r["scope"]), str(r["ts"])[:10])
                    day_counts[dk] = day_counts.get(dk, 0) + 1
                if r["subject"] is None and len(bstr_d) >= EPISODIC_BURST_MIN_LEN:
                    burst_members.append((str(r["scope"]), str(r["ts"])[:16], seq, cur_matched_toks))
                if v_cur is not None and sel_buf is not None:
                    if sel_n >= sel_buf.shape[0]:
                        import numpy as np

                        new_buf = np.empty((sel_buf.shape[0] * 2, sel_buf.shape[1]), dtype=np.float32)
                        new_buf[:sel_n] = sel_buf
                        sel_buf = new_buf
                    sel_buf[sel_n] = v_cur
                    sel_n += 1
                primary_items.append((score, seq, r))

        # Build ONE deterministic total ordering (full_primary + mono_clones) identical across Page 1 and Page 2+
        # so keyset pagination never skips or duplicates items while Page 1 stays concise via prefix slicing.
        if primary_items and mode != "grep":
            bespoke_scores = [
                sc
                for sc, sq, rr in primary_items
                if cand_cluster_size.get(sq, 1) < CLUSTER_DENSITY_THRESHOLD
                and str(rr["kind"]) in ("doc", "decision", "note", "episode")
            ]
            top_bespoke_score = max(bespoke_scores) if bespoke_scores else None
            filtered_primary: list[tuple[float, int, sqlite3.Row]] = []
            for item in primary_items:
                sc, sq, _ = item
                csize_i = cand_cluster_size.get(sq, 1)
                if (
                    top_bespoke_score is not None
                    and csize_i >= BULK_CLUSTER_THRESHOLD
                    and sc < top_bespoke_score
                ):
                    deferred_clones.append(item)
                    continue
                filtered_primary.append(item)
            if filtered_primary:
                primary_items = filtered_primary

        raw_score_by_seq = {sq: sc for sc, sq, _ in primary_items}
        # Scale-aware top-1 dominance BEFORE submodular reordering (skipped on multi-evidence/broad queries)
        p0_sc = primary_items[0][0] if len(primary_items) >= 2 else 0.0
        p1_sc = primary_items[1][0] if len(primary_items) >= 2 else 0.0
        pre_submod_dominant_top1 = (
            len(primary_items) >= 2
            and not (is_multi_ev_q or is_broad_multiday_q)
            and (p0_sc - p1_sc) >= max(ADAPTIVE_DOM_TOP1_ABS, p0_sc * ADAPTIVE_DOM_TOP1_RATIO)
        )

        if primary_items and mode != "grep":
            if SUBMODULAR_COV_BONUS > 0.0 and len(primary_items) > 2 and all_content_tokens:
                pool = list(primary_items[:18])
                rest = list(primary_items[18:])
                chosen = [pool.pop(0)]
                covered: set[str] = set()
                c0_txt = cand_focus_texts.get(chosen[0][1], "")
                for t in all_content_tokens:
                    if t in c0_txt or (len(t) >= 5 and t[: max(4, len(t) - 2)] in c0_txt):
                        covered.add(t)
                total_idf = sum(idf_map.get(t, 1.0) for t in all_content_tokens) or 1.0
                top_sc_sm = max(abs(chosen[0][0]), 1e-6)
                scale_sm = SUBMODULAR_COV_BONUS * (top_sc_sm / 0.05) if top_sc_sm < 0.25 else SUBMODULAR_COV_BONUS
                submod_k = max(ADAPTIVE_MAX_AUTO_HITS, 6)
                while pool and len(chosen) < submod_k:
                    best_i = 0
                    best_val = -1e9
                    for pi, (sc_p, sq_p, _) in enumerate(pool):
                        txt_p = cand_focus_texts.get(sq_p, "")
                        uncov_w = 0.0
                        for t in all_content_tokens:
                            if t not in covered and (t in txt_p or (len(t) >= 5 and t[: max(4, len(t) - 2)] in txt_p)):
                                uncov_w += idf_map.get(t, 1.0)
                        val = sc_p + scale_sm * (uncov_w / total_idf)
                        if val > best_val:
                            best_val = val
                            best_i = pi
                    pick = pool.pop(best_i)
                    chosen.append(pick)
                    pk_txt = cand_focus_texts.get(pick[1], "")
                    for t in all_content_tokens:
                        if t in pk_txt or (len(t) >= 5 and t[: max(4, len(t) - 2)] in pk_txt):
                            covered.add(t)
                primary_items = chosen + pool + rest

        # Enforce strictly monotonic descending (score, seq) keys across full_primary AND rescaled deferred clones
        full_primary: list[tuple[float, int, sqlite3.Row]] = []
        prev_sc: float | None = None
        prev_sq: int | None = None
        for sc, sq, rr in primary_items:
            if prev_sc is None:
                msc = sc
            elif sc > prev_sc or (sc == prev_sc and prev_sq is not None and sq >= prev_sq):
                msc = round(prev_sc - 1e-7, 8)
            else:
                msc = sc
            prev_sc = msc
            prev_sq = sq
            full_primary.append((msc, sq, rr))

        rescaled_clones: list[tuple[float, int, sqlite3.Row]] = []
        if deferred_clones:
            deferred_clones.sort(key=lambda x: (-x[0], -x[1]))
            min_primary = full_primary[-1][0] if full_primary else 0.01
            scale_cap = max(1e-6, min_primary * 0.45)
            max_def = max(sc for sc, _, _ in deferred_clones) or 1.0
            for sc, seq, r in deferred_clones:
                rsc = round(scale_cap * (sc / max_def), 8)
                if prev_sc is not None and (rsc > prev_sc or (rsc == prev_sc and prev_sq is not None and seq >= prev_sq)):
                    rsc = round(prev_sc - 1e-7, 8)
                prev_sc = rsc
                prev_sq = seq
                rescaled_clones.append((rsc, seq, r))

        full_ordered = full_primary + rescaled_clones
        has_more_beyond_slice = False

        if cursor_key is None and mode != "grep" and full_primary:
            top_raw = raw_score_by_seq[full_primary[0][1]]
            max_keep = max(ADAPTIVE_MAX_AUTO_HITS, len(queries) * 2)
            min_keep = max(ADAPTIVE_MIN_AUTO_HITS, len(queries))
            if pool_has_role_tags and ROLE_MIN_AUTO_HITS > min_keep:
                min_keep = ROLE_MIN_AUTO_HITS
            eff_max = min(max_keep, 2) if pre_submod_dominant_top1 else max_keep
            # Slice Page 1 as a strict contiguous prefix so next_cursor resumes with zero gaps or duplicates
            cut_len = 1
            for p_idx, item in enumerate(full_primary[1:eff_max], start=1):
                _, sq, _ = item
                raw_sc = raw_score_by_seq[sq]
                if p_idx < min_keep or raw_sc >= top_raw * ADAPTIVE_GAP_RATIO or sq in exact_hit_seqs:
                    cut_len = p_idx + 1
                else:
                    break
            diverse_items = full_primary[:cut_len]
            if len(diverse_items) < min_keep and rescaled_clones:
                diverse_items = full_primary + rescaled_clones
            has_more_beyond_slice = len(diverse_items) < len(full_ordered)
        else:
            diverse_items = full_ordered

        # Apply keyset cursor filter (strictly after cursor_key in (-score, -seq) order)
        if cursor_key is not None:
            c_score, c_seq = cursor_key
            diverse_items = [
                it for it in diverse_items if (it[0] < c_score) or (it[0] == c_score and it[1] < c_seq)
            ]

        # Fetch root supersession lineage context for terse amended hits (so agents see what an amendment updates!)
        sup_latest_ids = [
            int(r["seq"]) for _, _, r in diverse_items[: limit + 10] if r["supersedes_seq"] is not None
        ]
        lineage_context: dict[int, str] = {}
        if sup_latest_ids:
            ph_lc = ",".join("?" for _ in sup_latest_ids)
            lc_rows = ro.execute(
                f"""
                SELECT s.latest_seq, e.seq AS old_seq, e.subject, e.body
                FROM event_supersessions s
                JOIN events e ON e.seq = s.old_seq
                WHERE s.latest_seq IN ({ph_lc}) AND e.redacted_at IS NULL AND e.trust IN ('agent', 'user')
                ORDER BY s.latest_seq ASC, e.seq ASC
                """,
                sup_latest_ids,
            ).fetchall()
            for lr in lc_rows:
                ls = int(lr["latest_seq"])
                if ls not in lineage_context:
                    old_sub = f"[{lr['subject']}] " if lr["subject"] else ""
                    old_prev = str(lr["body"]).strip().replace("\n", " ")[:280]
                    lineage_context[ls] = f"{old_sub}{old_prev}"

        emit_date = is_temporal_qa
        if not emit_date and len(diverse_items) >= 2 and _STATE_DATE_Q_RE.search(raw_q_joined):
            distinct_days = {str(r["ts"])[:10] for _, _, r in diverse_items[: min(limit, 5)]}
            if len(distinct_days) >= 2:
                emit_date = True

        hits_out: list[dict[str, Any]] = []
        used_tokens = state_tokens + 100
        truncated = False
        first_untrusted_seq: int | None = None
        last_key: tuple[float, int] | None = None

        for idx, (score, seq, r) in enumerate(diverse_items):
            if len(hits_out) >= limit:
                truncated = True
                break
            trust = str(r["trust"])
            # Query-focused extractive snippets for multi-sentence passages; verbatim for short notes
            body_str = str(r["body"])
            kind_str = str(r["kind"])
            is_role_doc = ("[user]" in body_str or "[assistant]" in body_str)
            is_curated_non_chat = (
                (kind_str in ("decision", "episode") and not is_role_doc)
                or (kind_str in ("note", "doc") and not pool_has_role_tags and not is_role_doc)
            )
            if idx == 0 and len(body_str) > 1050:
                snip_max = EXTRACTIVE_RANK0_LONG_CHARS
            elif idx == 0:
                snip_max = EXTRACTIVE_RANK0_CHARS
            elif idx < 3:
                snip_max = EXTRACTIVE_RANK12_CHARS
            else:
                snip_max = EXTRACTIVE_RANK34_CHARS
            snip_trigger = EXTRACTIVE_TRIGGER_CHARS
            if is_curated_non_chat and len(body_str) <= CURATED_VERBATIM_CHARS:
                snip_max = max(snip_max, CURATED_VERBATIM_CHARS)
                snip_trigger = CURATED_VERBATIM_CHARS
            elif kind_str not in ("turn", "tool") and not is_role_doc and len(body_str) <= snip_max:
                snip_trigger = snip_max
            snip = _make_extractive_snippet(
                body_str,
                all_content_tokens,
                max_chars=snip_max,
                trigger_chars=snip_trigger,
                focus_span=best_spans.get(seq),
                idf_map=idf_map,
                raw_query=raw_q_joined,
                user_turn_boost=EXTRACTIVE_USER_TURN_BOOST,
            )
            hit_obj: dict[str, Any] = {
                "ref": f"mem://{seq}",
                "seq": seq,
                "age": format_age(str(r["ts"]), now_dt),
                "scope": str(r["scope"]),
                "kind": str(r["kind"]),
                "snippet": {"untrusted": snip} if trust in ("external", "agent_tainted") else snip,
            }
            if emit_date:
                hit_obj["date"] = str(r["ts"])[:10]
            if trust != "agent":
                hit_obj["trust"] = trust
                hit_obj["epistemic_tag"] = EPISTEMIC_TAG[trust]
            if r["subject"]:
                hit_obj["subject"] = str(r["subject"])
            if seq in dense_seqs and cand_cluster_size.get(seq, 1) >= CLUSTER_DENSITY_THRESHOLD:
                hit_obj["cluster_siblings_omitted"] = cand_cluster_size[seq] - 1
            if r["source_uri"]:
                hit_obj["source_uri"] = str(r["source_uri"])
                changed = _check_source_changed(str(r["source_uri"]), r["source_mtime_ms"])
                if changed is not None:
                    hit_obj["source_changed"] = changed
            if r["supersedes_seq"] is not None:
                hit_obj["supersedes_seq"] = int(r["supersedes_seq"])
                if seq in lineage_context:
                    hit_obj["supersedes_context"] = lineage_context[seq]

            htok = approx_tokens(hit_obj)
            if used_tokens + htok > budget_tokens and hits_out:
                truncated = True
                break
            used_tokens += htok
            hits_out.append(hit_obj)
            last_key = (score, seq)
            if trust in ("external", "agent_tainted") and first_untrusted_seq is None:
                first_untrusted_seq = seq

        if has_more_beyond_slice and hits_out:
            truncated = True

        # 7. Fail-closed cross-scope awareness for PRIVATE multi-repo queries (NEVER triggered for public_repo!)
        cross_scope_related: list[dict[str, Any]] = []
        cross_scope_state: list[dict[str, Any]] = []
        if (
            scope is not None
            and not public_repo_locked
            and multi_priv
            and cursor_key is None
            and mode != "grep"
        ):
            cross_scope_related, cross_scope_state = _compute_cross_scope(
                ro,
                queries=queries,
                query_toks_list=query_toks_list,
                per_query_tokens=per_query_tokens,
                all_content_tokens=all_content_tokens,
                idf_map=idf_map,
                scopes=scopes,
                state_out=state_out,
                since_iso=since_iso,
                until_iso=until_iso,
                include_state=include_state,
                vector_index=vector_index,
                has_fast_vi=has_fast_vi,
                cache_ver=cache_ver,
                min_cos_floor=min_cos_floor,
                now_dt=now_dt,
                strict_abstain_guard=False,
            )
        if first_untrusted_seq is None:
            tainted_cached = is_tainted_conn(ro, principal)
    finally:
        ro.close()

    # Latch taint BEFORE returning if any untrusted content is included (H2)
    if first_untrusted_seq is not None:
        latch_taint(db, principal, first_untrusted_seq)
        tainted_val = True
    elif tainted_cached is not None:
        tainted_val = tainted_cached
    else:
        tainted_val = is_tainted(db, principal)

    out: dict[str, Any] = {
        "abstained": False,
        "channels_used": channels_used,
        "tainted_session": tainted_val,
        "state": state_out,
        "hits": hits_out,
        "shadowed_superseded": shadowed_superseded,
        "conflicts": conflicts_out,
        "truncated": truncated,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    if cross_scope_related:
        out["cross_scope_related"] = cross_scope_related
    if cross_scope_state:
        out["cross_scope_state"] = cross_scope_state
    if truncated and last_key is not None:
        out["next_cursor"] = _encode_cursor(last_key[0], last_key[1])
    return out


def read_event_window(
    db: Database,
    principal: AuthPrincipal,
    *,
    ref: str,
    before: int | None = None,
    after: int | None = None,
    include_history: bool = False,
    include_untrusted: bool = False,
    max_tokens: int = 2000,
) -> dict[str, Any]:
    """Implementation of mem_read bounded strictly to same scope or same session_id (L3)."""
    max_tokens = max(500, min(6000, int(max_tokens)))

    ro = db.open_ro()
    try:
        allowed_scopes, _ = resolve_allowed_scopes(
            ro,
            principal,
            None,
            include_global_for_private=False,
            allow_all_when_none=True,
        )
        allowed_set = set(allowed_scopes)
        trust_clause = (
            "trust IN ('external', 'agent_tainted', 'agent', 'user')"
            if include_untrusted
            else "trust IN ('agent', 'user')"
        )

        rows: list[sqlite3.Row] = []
        revision_chain: list[dict[str, Any]] = []
        anchor_seq_id: int | None = None

        if ref.startswith("mem://"):
            try:
                target_seq = int(ref[6:])
            except ValueError as exc:
                raise MemdError("INVALID_REF", f"Invalid mem:// ref: {ref}") from exc

            anchor = ro.execute(
                f"""
                SELECT seq, ts, scope, client_id, session_id, trust, kind, subject, tags,
                       source_uri, parent_seq, supersedes_seq, body
                FROM events
                WHERE seq = ? AND redacted_at IS NULL AND {trust_clause}
                """,
                (target_seq,),
            ).fetchone()
            if anchor is None or str(anchor["scope"]) not in allowed_set:
                raise MemdError("NOT_FOUND", f"Event {ref} not found or inaccessible")

            anchor_seq_id = target_seq
            scope_name = str(anchor["scope"])
            anchor_kind = str(anchor["kind"])
            is_chat_kind = anchor_kind in ("turn", "tool")
            explicit_window = (before is not None) or (after is not None)
            eff_before = max(0, min(20, int(before))) if before is not None else (2 if is_chat_kind else 0)
            eff_after = max(0, min(20, int(after))) if after is not None else (2 if is_chat_kind else 0)

            prev_rows: list[sqlite3.Row] = []
            next_rows: list[sqlite3.Row] = []
            if eff_before > 0:
                if is_chat_kind and not explicit_window:
                    prev_rows = ro.execute(
                        f"""
                        SELECT seq, ts, scope, client_id, session_id, trust, kind, subject, tags,
                               source_uri, parent_seq, supersedes_seq, body
                        FROM events
                        WHERE scope = ? AND session_id = ? AND seq < ? AND redacted_at IS NULL AND {trust_clause}
                        ORDER BY seq DESC LIMIT ?
                        """,
                        (scope_name, str(anchor["session_id"]), target_seq, eff_before),
                    ).fetchall()
                else:
                    # Bounded strictly to the SAME scope (L3)
                    prev_rows = ro.execute(
                        f"""
                        SELECT seq, ts, scope, client_id, session_id, trust, kind, subject, tags,
                               source_uri, parent_seq, supersedes_seq, body
                        FROM events
                        WHERE scope = ? AND seq < ? AND redacted_at IS NULL AND {trust_clause}
                        ORDER BY seq DESC LIMIT ?
                        """,
                        (scope_name, target_seq, eff_before),
                    ).fetchall()
            if eff_after > 0:
                if is_chat_kind and not explicit_window:
                    next_rows = ro.execute(
                        f"""
                        SELECT seq, ts, scope, client_id, session_id, trust, kind, subject, tags,
                               source_uri, parent_seq, supersedes_seq, body
                        FROM events
                        WHERE scope = ? AND session_id = ? AND seq > ? AND redacted_at IS NULL AND {trust_clause}
                        ORDER BY seq ASC LIMIT ?
                        """,
                        (scope_name, str(anchor["session_id"]), target_seq, eff_after),
                    ).fetchall()
                else:
                    next_rows = ro.execute(
                        f"""
                        SELECT seq, ts, scope, client_id, session_id, trust, kind, subject, tags,
                               source_uri, parent_seq, supersedes_seq, body
                        FROM events
                        WHERE scope = ? AND seq > ? AND redacted_at IS NULL AND {trust_clause}
                        ORDER BY seq ASC LIMIT ?
                        """,
                        (scope_name, target_seq, eff_after),
                    ).fetchall()
            # Also include any chunk parts whose parent_seq == target_seq
            part_rows = ro.execute(
                f"""
                SELECT seq, ts, scope, client_id, session_id, trust, kind, subject, tags,
                       source_uri, parent_seq, supersedes_seq, body
                FROM events
                WHERE parent_seq = ? AND kind = ? AND redacted_at IS NULL AND {trust_clause}
                ORDER BY seq ASC
                """,
                (target_seq, anchor["kind"]),
            ).fetchall()

            combined: dict[int, sqlite3.Row] = {}
            for r in list(reversed(prev_rows)) + [anchor] + list(part_rows) + list(next_rows):
                combined[int(r["seq"])] = r
            rows = [combined[k] for k in sorted(combined.keys())]

            if include_history:
                chain_seqs: list[int] = [target_seq]
                # Walk backward via supersedes_seq
                cur_s = anchor["supersedes_seq"]
                while cur_s is not None:
                    prev = ro.execute(
                        f"SELECT seq, supersedes_seq FROM events WHERE seq = ? AND scope = ? AND redacted_at IS NULL AND {trust_clause}",
                        (int(cur_s), scope_name),
                    ).fetchone()
                    if prev is None:
                        break
                    chain_seqs.insert(0, int(prev["seq"]))
                    cur_s = prev["supersedes_seq"]
                # Walk forward via event_supersessions.direct_new_seq
                cur_f = target_seq
                while True:
                    nxt = ro.execute(
                        "SELECT direct_new_seq FROM event_supersessions WHERE old_seq = ?",
                        (cur_f,),
                    ).fetchone()
                    if nxt is None:
                        break
                    nxt_seq = int(nxt["direct_new_seq"])
                    check = ro.execute(
                        f"SELECT seq FROM events WHERE seq = ? AND scope = ? AND redacted_at IS NULL AND {trust_clause}",
                        (nxt_seq, scope_name),
                    ).fetchone()
                    if check is None:
                        break
                    chain_seqs.append(nxt_seq)
                    cur_f = nxt_seq

                ph_ch = ",".join("?" for _ in chain_seqs)
                ch_rows = ro.execute(
                    f"""
                    SELECT seq, ts, trust, kind, subject, supersedes_seq, body
                    FROM events WHERE seq IN ({ph_ch}) ORDER BY seq ASC
                    """,
                    chain_seqs,
                ).fetchall()
                for cr in ch_rows:
                    t = str(cr["trust"])
                    revision_chain.append(
                        {
                            "ref": f"mem://{cr['seq']}",
                            "seq": int(cr["seq"]),
                            "ts": _compact_ts(str(cr["ts"])),
                            "trust": t,
                            "kind": str(cr["kind"]),
                            "subject": cr["subject"],
                            "supersedes_seq": cr["supersedes_seq"],
                            "body": {"untrusted": str(cr["body"])} if t in ("external", "agent_tainted") else str(cr["body"]),
                        }
                    )

        elif ref.startswith("session:"):
            sid = ref[8:]
            if not sid:
                raise MemdError("INVALID_REF", "session:<id> cannot be empty")
            if not allowed_scopes:
                raise MemdError("NOT_FOUND", f"Session {sid} inaccessible")
            sess_before = max(0, min(20, int(before))) if before is not None else 3
            sess_after = max(0, min(20, int(after))) if after is not None else 3
            ph_s = ",".join("?" for _ in allowed_scopes)
            rows = ro.execute(
                f"""
                SELECT seq, ts, scope, client_id, session_id, trust, kind, subject, tags,
                       source_uri, parent_seq, supersedes_seq, body
                FROM events
                WHERE session_id = ? AND scope IN ({ph_s}) AND redacted_at IS NULL AND {trust_clause}
                ORDER BY seq ASC
                LIMIT ?
                """,
                [sid, *allowed_scopes, sess_before + sess_after + 1],
            ).fetchall()
        else:
            raise MemdError("INVALID_REF", "ref must start with 'mem://' or 'session:'")

        # Annotate any returned events that have been superseded so agents never miss a newer revision
        sup_by_map: dict[int, int] = {}
        if rows:
            r_seqs = [int(r["seq"]) for r in rows]
            ph_r = ",".join("?" for _ in r_seqs)
            for sr in ro.execute(
                f"SELECT old_seq, latest_seq FROM event_supersessions WHERE old_seq IN ({ph_r})",
                r_seqs,
            ).fetchall():
                sup_by_map[int(sr["old_seq"])] = int(sr["latest_seq"])

        events_out: list[dict[str, Any]] = []
        used_tokens = 64
        first_untrusted_seq: int | None = None
        for r in rows:
            t = str(r["trust"])
            r_seq = int(r["seq"])
            raw_body = str(r["body"])
            # Keep anchor & its child parts verbatim; cap unrelated neighbor bloat at 600 chars
            is_anchor_or_part = (
                anchor_seq_id is None
                or r_seq == anchor_seq_id
                or (r["parent_seq"] is not None and int(r["parent_seq"]) == anchor_seq_id)
            )
            body_text = raw_body if (is_anchor_or_part or len(raw_body) <= 600) else (raw_body[:599].rstrip() + "…")
            ev_obj: dict[str, Any] = {
                "ref": f"mem://{r_seq}",
                "seq": r_seq,
                "ts": _compact_ts(str(r["ts"])),
                "scope": str(r["scope"]),
                "session_id": str(r["session_id"]),
                "trust": t,
                "epistemic_tag": EPISTEMIC_TAG[t],
                "kind": str(r["kind"]),
                "body": {"untrusted": body_text} if t in ("external", "agent_tainted") else body_text,
            }
            if r["subject"]:
                ev_obj["subject"] = str(r["subject"])
            if r["source_uri"]:
                ev_obj["source_uri"] = str(r["source_uri"])
            if r["supersedes_seq"] is not None:
                ev_obj["supersedes_seq"] = int(r["supersedes_seq"])
            if r_seq in sup_by_map:
                ev_obj["superseded_by_seq"] = sup_by_map[r_seq]

            etok = approx_tokens(ev_obj)
            if used_tokens + etok > max_tokens and events_out:
                break
            used_tokens += etok
            events_out.append(ev_obj)
            if t in ("external", "agent_tainted") and first_untrusted_seq is None:
                first_untrusted_seq = r_seq
    finally:
        ro.close()

    if first_untrusted_seq is not None:
        latch_taint(db, principal, first_untrusted_seq)

    out: dict[str, Any] = {
        "events": events_out,
        "tainted_session": is_tainted(db, principal),
    }
    if include_history:
        out["revision_chain"] = revision_chain
    return out
