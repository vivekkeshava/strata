"""Render docs/heldout.svg: tokens saved vs QA accuracy on the held-out set.

Two panels (query-blind, query-aware) sharing one y-scale. ctxladder's budget
settings are joined into a trade-off curve. Light/dark via prefers-color-scheme.
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE.parent / "docs" / "heldout.svg"

SERIES = {  # name -> (css class, shape)
    "ctxladder": ("s1", "circle"), "ctxladder@25%": ("s1", "circle"), "ctxladder@10%": ("s1", "circle"),
    "rtk": ("s2", "square"), "headroom": ("s3", "diamond"),
    "full": ("ref", "ring"), "window": ("ref", "ring"),
}
LABEL = {"ctxladder": "ctxladder (adaptive)", "ctxladder@25%": "ctxladder ≤25%", "ctxladder@10%": "ctxladder ≤10%",
         "rtk": "RTK", "headroom": "Headroom", "full": "Full context", "window": "Sliding window"}


def summarize(path):
    d = json.loads(path.read_text())
    agg = {}
    for key, r in d.items():
        m, _ = key.split("|")
        a = agg.setdefault(m, {"tok": 0, "qa": []})
        a["tok"] += r["tokens"]
        a["qa"] += r.get("qa", [])
    full = agg["full"]["tok"]
    return {m: (100 * (1 - a["tok"] / full), 100 * sum(a["qa"]) / len(a["qa"])) for m, a in agg.items()
            if m in SERIES and a["qa"]}


W, H, PW, PH = 920, 470, 360, 290
L0, T0 = 70, 108
YMIN, YMAX = 0, 100


def mark(shape, x, y, cls):
    if shape == "circle":
        return f'<circle class="{cls} m" cx="{x:.1f}" cy="{y:.1f}" r="6"/>'
    if shape == "square":
        return f'<rect class="{cls} m" x="{x - 5.5:.1f}" y="{y - 5.5:.1f}" width="11" height="11" rx="2"/>'
    if shape == "diamond":
        return f'<path class="{cls} m" d="M{x:.1f},{y - 7.5:.1f} l7.5,7.5 l-7.5,7.5 l-7.5,-7.5z"/>'
    return f'<circle class="ring" cx="{x:.1f}" cy="{y:.1f}" r="5.5"/>'


# label offsets (dx, dy, anchor) tuned per point to avoid collisions
OFF = {"ctxladder": (10, -9, "start"), "ctxladder@25%": (-6, 22, "end"), "ctxladder@10%": (-10, 17, "end"),
       "rtk": (-8, 20, "end"), "headroom": (-10, -10, "end"), "full": (10, 4, "start"),
       "window": (-10, 4, "end")}


def panel(ox, title, pts):
    sx = lambda v: ox + v / 100 * PW
    sy = lambda v: T0 + (YMAX - v) / (YMAX - YMIN) * PH
    g = [f'<text class="pt" x="{ox}" y="{T0 - 22}">{title}</text>']
    for v in range(0, 101, 25):
        g.append(f'<line class="grid" x1="{ox}" x2="{ox + PW}" y1="{sy(v):.1f}" y2="{sy(v):.1f}"/>')
        g.append(f'<text class="tick" x="{ox - 8}" y="{sy(v) + 4:.1f}" text-anchor="end">{v}%</text>')
        g.append(f'<text class="tick" x="{sx(v):.1f}" y="{T0 + PH + 18}" text-anchor="middle">{v}%</text>')
    g.append(f'<line class="axis" x1="{ox}" x2="{ox + PW}" y1="{T0 + PH}" y2="{T0 + PH}"/>')
    curve = [pts[m] for m in ("ctxladder", "ctxladder@25%", "ctxladder@10%") if m in pts]
    if len(curve) > 1:
        d = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for i, (x, y) in enumerate(curve))
        g.append(f'<path class="s1 line" d="{d}"/>')
    for m, (x, y) in pts.items():
        cls, shape = SERIES[m]
        g.append(f'<g><title>{LABEL[m]}: {x:.1f}% tokens saved, {y:.1f}% answers correct</title>'
                 + mark(shape, sx(x), sy(y), cls) + "</g>")
        dx, dy, anc = OFF[m]
        g.append(f'<text class="lbl" x="{sx(x) + dx:.1f}" y="{sy(y) + dy:.1f}" text-anchor="{anc}">'
                 f'{LABEL[m]} <tspan class="val">{y:.0f}%</tspan></text>')
    return "\n".join(g)


def main():
    res = HERE / "results"
    blind = summarize(res / "details_heldout_haiku.json")
    aware = summarize(res / "details_heldout_haiku_qaware.json")
    css = """
    .bg{fill:#ffffff}.t{fill:#1f1f1f;font:600 17px system-ui,-apple-system,Segoe UI,sans-serif}
    .sub,.tick,.ax{fill:#6b6b6b;font:12px system-ui,-apple-system,Segoe UI,sans-serif}
    .pt{fill:#1f1f1f;font:600 13px system-ui,-apple-system,Segoe UI,sans-serif}
    .lbl{fill:#1f1f1f;font:12px system-ui,-apple-system,Segoe UI,sans-serif}.val{fill:#6b6b6b}
    .grid{stroke:#ececec;stroke-width:1}.axis{stroke:#bdbdbd;stroke-width:1}
    .m{stroke:#ffffff;stroke-width:2}
    .s1{fill:#257de0;stroke:#257de0}.s2{fill:#f47230}.s3{fill:#00b894}
    .ring{fill:none;stroke:#8a8a8a;stroke-width:2}
    .s1.line{fill:none;stroke-width:2;opacity:.5}
    @media (prefers-color-scheme: dark){
      .bg{fill:#191919}.t,.pt,.lbl{fill:#efefef}.sub,.tick,.ax,.val{fill:#9c9c9c}
      .grid{stroke:#2c2c2c}.axis{stroke:#4a4a4a}.m{stroke:#191919}
      .s1{fill:#338ced;stroke:#338ced}.s2{fill:#e76624}.s3{fill:#00a888}.ring{stroke:#8f8f8f}}
    """
    p1 = panel(L0, "Compaction blind to the next question", blind)
    p2 = panel(L0 + PW + 100, "Next question known (agent loop)", aware)
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img"
 aria-labelledby="title desc">
<title id="title">Held-out benchmark: tokens saved vs answers correct</title>
<desc id="desc">Seven unseen agent sessions, 126 questions, Claude Haiku reader. Up and right is better.</desc>
<style>{css}</style>
<rect class="bg" width="{W}" height="{H}" rx="8"/>
<text class="t" x="{L0 - 50}" y="30">Held-out: ctxladder saves the most tokens at comparable or better accuracy</text>
<text class="sub" x="{L0 - 50}" y="48">7 unseen sessions · 126 questions × 3 trials · reader: Claude Haiku · up and to the right is better</text>
{p1}
{p2}
<text class="ax" x="{L0 + PW / 2}" y="{H - 14}" text-anchor="middle">tokens saved vs full context →</text>
<text class="ax" x="{L0 + PW * 1.5 + 100}" y="{H - 14}" text-anchor="middle">tokens saved vs full context →</text>
<text class="ax" transform="translate(18,{T0 + PH / 2}) rotate(-90)" text-anchor="middle">questions answered correctly →</text>
</svg>
"""
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(svg)
    print(OUT, blind, aware, sep="\n")


if __name__ == "__main__":
    main()
