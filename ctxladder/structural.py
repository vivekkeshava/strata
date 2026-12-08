"""Level-1 "structural" reduction: removes redundancy, not information.

* ANSI codes, carriage-return progress bars, trailing spaces, blank-line runs
* JSON -> minified; arrays of records -> a header + CSV-ish rows, with columns
  that hold one constant value hoisted into the header
* runs of lines sharing a *template* (numbers/hex/timestamps masked) are folded
  into first + last + count, BUT lines that are anomalous are kept: error words,
  or a numeric field that deviates from the run's median (e.g. one 500 among 200s,
  one 9000ms request among 40ms ones). This is where naive dedup loses needles.
"""
from __future__ import annotations

import json
import re
import statistics
from typing import Any, List

from .analyze import _ERR

_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_MASK = [
    (re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?"), "<ts>"),
    (re.compile(r"\b\d{2}:\d{2}:\d{2}(?:[.,]\d+)?\b"), "<t>"),
    (re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I), "<uuid>"),
    (re.compile(r"\b0x[0-9a-f]+\b|\b(?=[0-9a-f]*\d)[0-9a-f]{8,}\b", re.I), "<hex>"),
    # only standalone numbers: digits inside identifiers (setting_4, user77) are names, not values
    (re.compile(r"(?<![A-Za-z_\d])\d+(?:\.\d+)?"), "<n>"),
]
_NUM = re.compile(r"(?<![A-Za-z_\d.])-?\d+(?:\.\d+)?(?![\d.])")
_TSRX = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?|\b\d{2}:\d{2}:\d{2}(?:[.,]\d+)?\b")


def template(line: str) -> str:
    t = line
    for rx, rep in _MASK:
        t = rx.sub(rep, t)
    return t


def clean(text: str) -> str:
    text = _ANSI.sub("", text)
    out = []
    blank = 0
    for raw in text.split("\n"):
        line = raw.rsplit("\r", 1)[-1] if "\r" in raw else raw
        line = line.rstrip()
        if not line:
            blank += 1
            if blank > 1:
                continue
        else:
            blank = 0
        out.append(line)
    return "\n".join(out).strip("\n")


# ---------------------------------------------------------------- JSON
def _scalar(v: Any) -> bool:
    return v is None or isinstance(v, (str, int, float, bool))


def _cell(v: Any) -> str:
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False) if ("," in v or "\n" in v or v == "") else v
    return json.dumps(v, ensure_ascii=False, separators=(",", ":"))


def _row_flags(rows: List[dict], cols: List[str]) -> set:
    """Rows worth keeping when the table is later thinned: rare categorical
    values, numeric outliers, and per-column extremes."""
    flags = set()
    n = len(rows)
    for k in cols:
        vals = [r.get(k) for r in rows]
        nums = [(i, float(v)) for i, v in enumerate(vals)
                if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if len(nums) >= n * 0.8 and n >= 5:
            xs = [x for _, x in nums]
            if len(set(xs)) == n and xs == sorted(xs):
                continue                                   # monotonic id column
            flags.add(max(nums, key=lambda t: t[1])[0])
            flags.add(min(nums, key=lambda t: t[1])[0])
            med = statistics.median(xs)
            mad = statistics.median([abs(x - med) for x in xs])
            if mad:
                flags.update(i for i, x in nums if abs(x - med) > 8 * mad)
            continue
        strs = [json.dumps(v) for v in vals]
        cnt = {}
        for v in strs:
            cnt[v] = cnt.get(v, 0) + 1
        if n >= 10 and len(cnt) <= max(3, n * 0.2):
            rare = {v for v, c in cnt.items() if c <= max(1, n * 0.03)}
            flags.update(i for i, v in enumerate(strs) if v in rare)
    return flags


def _table(rows: List[dict], flagged: set = None) -> str:
    keys: List[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    const = {}
    for k in keys:
        vals = [r.get(k, None) for r in rows]
        if all(_scalar(v) for v in vals) and len({json.dumps(v) for v in vals}) == 1:
            const[k] = vals[0]
    cols = [k for k in keys if k not in const]
    head = f"[{len(rows)} rows]"
    prof = []
    for k in cols:
        vals = [json.dumps(r.get(k)) for r in rows if _scalar(r.get(k))]
        cnt: dict = {}
        for v in vals:
            cnt[v] = cnt.get(v, 0) + 1
        if len(rows) >= 10 and 2 <= len(cnt) <= 8 and len(vals) == len(rows):
            prof.append(k + "{" + ",".join(f"{json.loads(v)}:{c}" for v, c in
                                           sorted(cnt.items(), key=lambda t: -t[1])) + "}")
    if prof:
        head += " counts:" + " ".join(prof)
    if const:
        head += " all:" + ",".join(f"{k}={_cell(v)}" for k, v in const.items())
    lines = [head, ",".join(cols)]
    marks = _row_flags(rows, cols) if flagged is not None else set()
    for i, r in enumerate(rows):
        line = ",".join(_cell(r.get(k, "")) if k in r else "" for k in cols)
        lines.append(line)
        if i in marks:
            flagged.add(line)
    return "\n".join(lines)


def compact_json(obj: Any, flagged: set = None) -> str:
    if isinstance(obj, list) and len(obj) >= 3 and all(isinstance(r, dict) for r in obj) \
            and all(all(_scalar(v) or isinstance(v, (list, dict)) for v in r.values()) for r in obj):
        flat = [{k: (v if _scalar(v) else json.dumps(v, separators=(",", ":"))) for k, v in r.items()}
                for r in obj]
        return _table(flat, flagged)
    if isinstance(obj, dict):
        parts, tables = [], []
        for k, v in obj.items():
            if isinstance(v, list) and len(v) >= 3 and all(isinstance(r, dict) for r in v):
                tables.append(f"{k}: " + compact_json(v, flagged))
            else:
                parts.append(f"{json.dumps(k)}:{json.dumps(v, ensure_ascii=False, separators=(',', ':'))}")
        head = "{" + ",".join(parts) + "}" if parts else ""
        return "\n".join(x for x in [head] + tables if x)
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


# ---------------------------------------------------------------- folding
def _numbers(line: str) -> List[float]:
    return [float(x) for x in _NUM.findall(_TSRX.sub(" ", line))]


def _anomalies(run: List[str]) -> List[int]:
    """Indexes of lines in a same-template run that stand out."""
    keep = {i for i, l in enumerate(run) if _ERR.search(l)}
    vecs = [_numbers(l) for l in run]
    width = min(len(v) for v in vecs) if vecs else 0
    for j in range(width):
        col = [v[j] for v in vecs]
        med = statistics.median(col)
        mad = statistics.median([abs(x - med) for x in col])
        distinct = len(set(col))
        if mad == 0:
            if distinct <= max(2, len(col) // 10):     # mostly constant -> rare values stand out
                keep.update(i for i, x in enumerate(col) if x != med)
        else:
            keep.update(i for i, x in enumerate(col) if abs(x - med) > 8 * mad)
    return sorted(keep)


def fold(lines: List[str], min_run: int = 4, flagged: set = None) -> List[str]:
    out: List[str] = []
    i = 0
    tpl = [template(l) for l in lines]
    while i < len(lines):
        j = i
        while j + 1 < len(lines) and tpl[j + 1] == tpl[i] and lines[i].strip():
            j += 1
        run = lines[i:j + 1]
        if len(run) >= min_run:
            keep = set(_anomalies(run)) | {0, len(run) - 1}
            if len(keep) > len(run) * 0.5:
                out.extend(run)
            else:
                last = -1
                for k in sorted(keep):
                    gap = k - last - 1
                    if gap > 0:
                        out.append(f"  …[{gap} similar]")
                    out.append(run[k])
                    if flagged is not None and 0 < k < len(run) - 1:
                        flagged.add(run[k])
                    last = k
        else:
            out.extend(run)
        i = j + 1
    return out


def group_fold(lines: List[str], flagged: set = None) -> List[str]:
    """Drain-style: group ALL lines by template (not just consecutive runs),
    fold each group to first/last + anomalies, keep rare templates verbatim
    (a lone 502 among thousands of 200s is the line that matters)."""
    n = len(lines)
    tpl = [template(l) for l in lines]
    groups: dict = {}
    for i, t in enumerate(tpl):
        groups.setdefault(t, []).append(i)
    if len(groups) > n * 0.3:
        return fold(lines, flagged=flagged)
    entries = []
    for t, idx in groups.items():
        run = [lines[i] for i in idx]
        if len(run) < 4:
            for i in idx:
                entries.append((i, lines[i]))
                if flagged is not None and lines[i].strip() and len(run) <= max(1, n // 100):
                    flagged.add(lines[i])
            continue
        keep = set(_anomalies(run)) | {0, len(run) - 1}
        for k in sorted(keep):
            entries.append((idx[k], run[k]))
            if flagged is not None and 0 < k < len(run) - 1:
                flagged.add(run[k])
        entries.append((idx[0] + 0.5, f"  …[{len(run) - len(keep)} more like the line above]"))
    entries.sort(key=lambda e: e[0])
    return [e[1] for e in entries]


def structural(text: str, kind: str, flagged: set = None) -> str:
    """flagged (out): lines kept by folding because they are anomalous."""
    if kind == "json":
        try:
            return compact_json(json.loads(text), flagged)
        except Exception:
            pass
    text = clean(text)
    if kind in ("code", "diff", "prose"):
        return text
    lines = text.split("\n")
    if kind == "log" or (kind in ("text", "listing") and len(lines) >= 30):
        return "\n".join(group_fold(lines, flagged))
    return "\n".join(fold(lines, flagged=flagged))
