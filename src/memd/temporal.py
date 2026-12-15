"""Zero-LLM deterministic relative-date normalization and temporal query scoring.

Pure stdlib implementation anchored to each event's ISO-8601 `ts`. Never mutates
event bodies or pollutes FTS5/vector embeddings; evaluated lazily on candidate
rows when a query specifies explicit temporal constraints (month, season, or year).
"""

from __future__ import annotations

import calendar
import re
from datetime import date, datetime, timedelta, timezone

_WORD_NUMS: dict[str, int] = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "couple": 2,
    "couple of": 2,
    "few": 3,
    "several": 3,
}

_WEEKDAYS: dict[str, int] = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}

_MONTH_SEASON: dict[int, str] = {
    12: "winter",
    1: "winter",
    2: "winter",
    3: "spring",
    4: "spring",
    5: "spring",
    6: "summer",
    7: "summer",
    8: "summer",
    9: "fall autumn",
    10: "fall autumn",
    11: "fall autumn",
}

_MONTH_NAMES: dict[str, int] = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}

_SEASONS = frozenset({"spring", "summer", "fall", "autumn", "winter"})
_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
_MONTH_ALT = "|".join(sorted(_MONTH_NAMES.keys(), key=len, reverse=True))
_DMY_RE = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTH_ALT})(?:,?\s+(19\d{{2}}|20\d{{2}}))?\b",
    re.IGNORECASE,
)
_MDY_RE = re.compile(
    rf"\b({_MONTH_ALT})\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(19\d{{2}}|20\d{{2}}))?\b",
    re.IGNORECASE,
)
_ISO_DAY_RE = re.compile(r"\b(19\d{2}|20\d{2})-(\d{2})-(\d{2})\b")
_TS_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})")

_NUM_PAT = (
    r"(?:\d+|a\s+couple\s+of|a\s+couple|a\s+few|couple\s+of|couple|few|several|"
    r"one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|an?)"
)
_AGO_RE = re.compile(
    rf"\b({_NUM_PAT})\s+(day|days|week|weeks|weekend|weekends|month|months|year|years)\s+"
    r"(ago|earlier|before|later|from\s+now)\b",
    re.IGNORECASE,
)
_LAST_NEXT_WD_RE = re.compile(
    r"\b(last|this|next|previous)\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
    re.IGNORECASE,
)
_REL_SIMPLE_RE = re.compile(
    r"\b(yesterday|tomorrow|today|tonight|last\s+night|this\s+morning|this\s+afternoon|this\s+evening|"
    r"last\s+week|next\s+week|this\s+week|the\s+previous\s+week|the\s+week\s+before|"
    r"last\s+weekend|next\s+weekend|this\s+weekend|the\s+previous\s+weekend|"
    r"last\s+month|next\s+month|this\s+month|last\s+year|next\s+year|this\s+year|"
    r"the\s+day\s+before|the\s+other\s+day|recently|just)\b",
    re.IGNORECASE,
)

_TEMPORAL_QA_CUE_RE = re.compile(
    r"\b(?:when|what\s+(?:date|day|month|year|time)|how\s+(?:long\s+ago|recently|many\s+(?:days?|weeks?|months?|years?)\s+ago)|"
    r"which\s+(?:month|year|day)|before\s+or\s+after|first\s+or\s+second|first\s+time|"
    r"earlier|later|most\s+recent|latest|currently|nowadays|since\s+(?:i|we|my|our|he|she|they)|"
    r"last\s+(?:week|month|year)|"
    r"in\s+(?:january|february|march|april|may|june|july|august|september|october|november|december|20\d{2}))\b",
    re.IGNORECASE,
)

TemporalEntry = tuple[frozenset[int], frozenset[str], frozenset[int], str]


def _shift_months(dt: datetime, delta_months: int) -> datetime:
    m0 = (dt.month - 1) + delta_months
    yr = dt.year + m0 // 12
    mo = (m0 % 12) + 1
    day = min(dt.day, calendar.monthrange(yr, mo)[1])
    return dt.replace(year=yr, month=mo, day=day)


def _fmt_date_tag(dt: datetime, *, precision: str = "day") -> str:
    mon = dt.strftime("%B")
    season = _MONTH_SEASON[dt.month]
    if precision == "year":
        return f"{dt.year}"
    if precision == "month":
        return f"{mon} {dt.year} ({season})"
    return f"{dt.strftime('%d %B %Y')} ({dt.strftime('%Y-%m-%d')}, {mon} {dt.year}, {season})"


def resolve_relative_dates(body: str, ts_iso: str) -> str:
    """Deterministically resolve relative temporal phrases in `body` anchored to `ts_iso`.

    Returns a compact temporal tag string (empty string if `ts_iso` is unparseable).
    """
    try:
        anchor = datetime.fromisoformat(ts_iso.replace("Z", "+00:00"))
        if anchor.tzinfo is None:
            anchor = anchor.replace(tzinfo=timezone.utc)
    except ValueError:
        return ""

    resolved: list[str] = []
    seen: set[str] = set()

    def _add(label: str, target: datetime, precision: str = "day") -> None:
        tag = _fmt_date_tag(target, precision=precision)
        key = f"{precision}:{target.strftime('%Y-%m-%d')}"
        if key not in seen:
            seen.add(key)
            resolved.append(f"{label}={tag}")

    # 1. Explicit "<N> <unit> ago/earlier/before/later/from now"
    for m in _AGO_RE.finditer(body):
        raw_n = re.sub(r"\s+", " ", m.group(1).lower().strip())
        if raw_n.isdigit():
            n = int(raw_n)
        else:
            raw_n = raw_n.removeprefix("a ")
            n = _WORD_NUMS.get(raw_n, 1)
        unit = m.group(2).lower().rstrip("s")
        direction = -1 if m.group(3).lower() in ("ago", "earlier", "before") else 1
        if unit == "day":
            _add(m.group(0), anchor + timedelta(days=direction * n), "day")
        elif unit in ("week", "weekend"):
            _add(m.group(0), anchor + timedelta(days=direction * 7 * n), "month" if n >= 2 else "day")
        elif unit == "month":
            _add(m.group(0), _shift_months(anchor, direction * n), "month")
        elif unit == "year":
            _add(m.group(0), _shift_months(anchor, direction * 12 * n), "year")

    # 2. "last/this/next/previous <weekday>"
    for m in _LAST_NEXT_WD_RE.finditer(body):
        qual = m.group(1).lower()
        wd = _WEEKDAYS[m.group(2).lower()]
        cur_wd = anchor.weekday()
        if qual in ("last", "previous"):
            diff = (cur_wd - wd) % 7 or 7
            _add(m.group(0), anchor - timedelta(days=diff), "day")
        elif qual == "next":
            diff = (wd - cur_wd) % 7 or 7
            _add(m.group(0), anchor + timedelta(days=diff), "day")
        else:
            _add(m.group(0), anchor + timedelta(days=wd - cur_wd), "day")

    # 3. Simple relative expressions
    for m in _REL_SIMPLE_RE.finditer(body):
        ph = re.sub(r"\s+", " ", m.group(1).lower())
        if ph in ("yesterday", "last night", "the day before"):
            _add(ph, anchor - timedelta(days=1), "day")
        elif ph == "tomorrow":
            _add(ph, anchor + timedelta(days=1), "day")
        elif ph in ("today", "tonight", "this morning", "this afternoon", "this evening"):
            _add(ph, anchor, "day")
        elif ph in ("last week", "the previous week", "the week before", "last weekend", "the previous weekend"):
            _add(ph, anchor - timedelta(days=7), "day")
        elif ph in ("next week", "next weekend"):
            _add(ph, anchor + timedelta(days=7), "day")
        elif ph in ("this week", "this weekend", "the other day", "recently", "just"):
            _add(ph, anchor, "month")
        elif ph == "last month":
            _add(ph, _shift_months(anchor, -1), "month")
        elif ph == "next month":
            _add(ph, _shift_months(anchor, 1), "month")
        elif ph == "this month":
            _add(ph, anchor, "month")
        elif ph == "last year":
            _add(ph, _shift_months(anchor, -12), "year")
        elif ph == "next year":
            _add(ph, _shift_months(anchor, 12), "year")
        elif ph == "this year":
            _add(ph, anchor, "year")

    base_tag = f"Session date: {anchor.strftime('%d %B %Y')} ({anchor.strftime('%B %Y')}, {_MONTH_SEASON[anchor.month]})"
    if resolved:
        return f"[{base_tag}; {'; '.join(resolved[:3])}]"
    return f"[{base_tag}]"


def extract_query_time_targets(query: str) -> tuple[set[int], set[str], set[int]]:
    """Extract explicit (months, seasons, years) referenced in a search query."""
    ql = query.lower()
    words = re.findall(r"[a-z0-9]+", ql)
    months: set[int] = set()
    seasons: set[str] = set()
    for w in words:
        if w in _MONTH_NAMES:
            if w == "may" and not re.search(
                r"\b(?:in|on|during|by|since|until|of|from|before|after)\s+may\b|\bmay\s+\d{1,4}\b",
                ql,
            ):
                continue
            months.add(_MONTH_NAMES[w])
        if w in _SEASONS:
            seasons.add("fall" if w == "autumn" else w)
    years = {int(y) for y in _YEAR_RE.findall(ql)}
    return months, seasons, years


def is_temporal_query(query: str, has_time_target: bool = False) -> bool:
    """Return True when the query asks about timing/dates and benefits from hit-level `date`."""
    return bool(has_time_target or _TEMPORAL_QA_CUE_RE.search(query))


def parse_temporal_for_row(
    seq: int,
    ts_str: str,
    body: str,
    cache_dict: dict[int, TemporalEntry] | None,
) -> TemporalEntry | None:
    """Compute and memoize resolved temporal metadata strictly for candidate rows."""
    if cache_dict is not None:
        cached = cache_dict.get(seq)
        if cached is not None:
            return cached
    resolved = resolve_relative_dates(body, ts_str)
    if not resolved:
        return None
    rl = resolved.lower()
    mos: set[int] = set()
    seas: set[str] = set()
    yrs: set[int] = {int(y) for y in _YEAR_RE.findall(rl)}
    for w in re.findall(r"[a-z]+", rl):
        if w in _MONTH_NAMES and (len(w) > 3 or w == "may"):
            mos.add(_MONTH_NAMES[w])
        if w in _SEASONS:
            seas.add("fall" if w == "autumn" else w)
    bl = body.lower()
    for w in re.findall(r"[a-z]+", bl):
        if w in _MONTH_NAMES and len(w) > 3:
            mos.add(_MONTH_NAMES[w])
        if w in _SEASONS:
            seas.add("fall" if w == "autumn" else w)
    yrs.update(int(y) for y in _YEAR_RE.findall(bl))
    entry: TemporalEntry = (frozenset(mos), frozenset(seas), frozenset(yrs), resolved)
    if cache_dict is not None and len(cache_dict) < 8192:
        cache_dict[seq] = entry
    return entry


def score_temporal_entry(
    entry: TemporalEntry | None,
    q_months: set[int],
    q_seasons: set[str],
    q_years: set[int],
) -> float:
    """Score match between a candidate's resolved temporal entry and query time targets in [0, 1]."""
    if entry is None:
        return 0.0
    mos, seas, yrs, _ = entry
    hit = 0.0
    denom = 0.0
    if q_months:
        denom += 1.0
        if mos & q_months:
            hit += 1.0
    if q_seasons:
        denom += 0.7
        if seas & q_seasons:
            hit += 0.7
    if q_years:
        denom += 0.6
        if yrs & q_years:
            hit += 0.6
    return (hit / denom) if denom > 0 else 0.0


def extract_exact_dates(query: str) -> list[tuple[int | None, int, int]]:
    """Extract explicit (year_or_None, month, day) calendar targets from a query."""
    found: list[tuple[int | None, int, int]] = []
    seen: set[tuple[int | None, int, int]] = set()
    for m in _ISO_DAY_RE.finditer(query):
        yr, mo, dy = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= dy <= 31:
            t = (yr, mo, dy)
            if t not in seen:
                seen.add(t)
                found.append(t)
    for m in _DMY_RE.finditer(query):
        dy = int(m.group(1))
        mo = _MONTH_NAMES.get(m.group(2).lower(), 0)
        yr = int(m.group(3)) if m.group(3) else None
        if 1 <= mo <= 12 and 1 <= dy <= 31:
            t = (yr, mo, dy)
            if t not in seen:
                seen.add(t)
                found.append(t)
    for m in _MDY_RE.finditer(query):
        mo = _MONTH_NAMES.get(m.group(1).lower(), 0)
        dy = int(m.group(2))
        yr = int(m.group(3)) if m.group(3) else None
        if 1 <= mo <= 12 and 1 <= dy <= 31:
            t = (yr, mo, dy)
            if t not in seen:
                seen.add(t)
                found.append(t)
    return found


def score_exact_day_match(
    ts_str: str,
    exact_dates: list[tuple[int | None, int, int]],
    *,
    near_week_ratio: float = 0.60,
    same_month_ratio: float = 0.30,
) -> float:
    """Return [0, 1] exact-calendar-day proximity score for an event's ISO timestamp."""
    if not exact_dates or not ts_str:
        return 0.0
    m = _TS_DATE_RE.match(ts_str)
    if not m:
        return 0.0
    ey, em, ed = int(m.group(1)), int(m.group(2)), int(m.group(3))
    try:
        ev_d = date(ey, em, ed)
    except ValueError:
        return 0.0
    best = 0.0
    for qy, qm, qd in exact_dates:
        if qy is not None and abs(qy - ey) > 1:
            continue
        use_y = qy if qy is not None else ey
        try:
            q_d = date(use_y, qm, qd)
        except ValueError:
            continue
        delta = abs((ev_d - q_d).days)
        if delta <= 1:
            best = max(best, 1.0)
        elif delta <= 7:
            best = max(best, near_week_ratio)
        elif em == qm and (qy is None or ey == qy):
            best = max(best, same_month_ratio)
    return best
