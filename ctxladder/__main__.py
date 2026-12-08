"""CLI.

  ctxladder compact convo.json [-o out.json] [--ratio 0.4 | --budget 8000 | --lam 0.004] [--store s.json]
  some-command | ctxladder pipe [--ratio 0.4] [--query "why did it fail"]
  ctxladder recall <ref> --store s.json [--grep REGEX]
"""
from __future__ import annotations

import argparse
import json
import sys

from . import compact, compact_text
from .store import Store


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ctxladder")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compact", help="compact a JSON list of chat messages")
    c.add_argument("file")
    c.add_argument("-o", "--out")
    c.add_argument("--ratio", type=float)
    c.add_argument("--budget", type=int)
    c.add_argument("--lam", type=float, default=0.004)
    c.add_argument("--min-fidelity", type=float, default=0.5)
    c.add_argument("--fill", action="store_true", help="spend the whole budget/ratio")
    c.add_argument("--query")
    c.add_argument("--protect-recent", type=int, default=2)
    c.add_argument("--store")
    p = sub.add_parser("pipe", help="compact stdin text")
    p.add_argument("--ratio", type=float, default=0.4)
    p.add_argument("--query", default="")
    r = sub.add_parser("recall", help="print original content for a ref")
    r.add_argument("ref")
    r.add_argument("--store", required=True)
    r.add_argument("--grep")
    a = ap.parse_args(argv)

    if a.cmd == "compact":
        with (sys.stdin if a.file == "-" else open(a.file, encoding="utf-8")) as f:
            data = json.load(f)
        msgs = data["messages"] if isinstance(data, dict) else data
        store = Store(a.store)
        res = compact(msgs, budget=a.budget, ratio=a.ratio, lam=a.lam, min_fidelity=a.min_fidelity, fill=a.fill, query=a.query,
                      protect_recent=a.protect_recent, store=store)
        store.save()
        out = json.dumps(res.messages, ensure_ascii=False, indent=1)
        if a.out:
            open(a.out, "w", encoding="utf-8").write(out)
        else:
            print(out)
        print(f"ctxladder: {res.tokens_before} -> {res.tokens_after} tokens "
              f"({100 * (1 - res.ratio):.1f}% saved) levels={res.levels} "
              f"{res.elapsed_ms:.0f}ms", file=sys.stderr)
    elif a.cmd == "pipe":
        sys.stdout.write(compact_text(sys.stdin.read(), ratio=a.ratio, query=a.query) + "\n")
    elif a.cmd == "recall":
        print(Store(a.store).recall(a.ref, a.grep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
