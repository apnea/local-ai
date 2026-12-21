#!/usr/bin/env python3
"""Generate the five SVG charts for the embeddings timing/quality bake-off.

Stdlib only (no matplotlib). Deterministic: sorted iteration everywhere, no
timestamps, no randomness -- re-running produces byte-identical output.

Outputs (into this directory):
  timing-bulk-throughput.svg        slopegraph, c16 vs c32 texts/s
  timing-tokens-per-sec.svg         bars, median tokens/s
  timing-latency-scaling.svg        small multiples, p50/p95 vs concurrency
  pareto-quality-vs-throughput.svg  MRR vs bulk texts/s (c32), 3 workloads
  pareto-quality-vs-latency.svg     MRR vs p50 ms (c1), x reversed
"""
import glob
import json
import os
import re
import statistics
from math import atan2, cos, floor, log10, sin
from xml.sax.saxutils import escape

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.normpath(os.path.join(HERE, os.pardir, "runs"))

FONT = "Helvetica, Arial, sans-serif"
INK = "#1a1a1a"
SOFT = "#444444"
FAINT = "#777777"
GRID = "#dcdcdc"
AXIS = "#555555"

META = {
    "E0": dict(short="nomic-embed-text", color="#1f77b4", shape="circle"),
    "E1": dict(short="qwen3-0.6b", color="#d62728", shape="square"),
    "E2": dict(short="qwen3-0.6b+instr", color="#e07b00", shape="triangle"),
    "E3": dict(short="gemma-300m", color="#2a9d5c", shape="diamond"),
    "E4": dict(short="arctic-568m", color="#7b4fb5", shape="cross"),
}
LABELS = sorted(META)

# ---------------------------------------------------------------- svg helpers

def T(x, y, s, size=12, anchor="start", fill=INK, weight="normal", style="normal"):
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" '
        f'text-anchor="{anchor}" fill="{fill}" font-weight="{weight}" '
        f'font-style="{style}">{escape(s)}</text>'
    )


def rot_caption(x, y, s, size=12):
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" '
        f'text-anchor="middle" fill="{SOFT}" '
        f'transform="rotate(-90 {x:.1f} {y:.1f})">{escape(s)}</text>'
    )


def tlines(x, y, items, anchor="start", size=10.5):
    """Multi-line text block; items = [(text, fill, weight), ...]."""
    out = [
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" '
        f'text-anchor="{anchor}">'
    ]
    for i, (t, f, w) in enumerate(items):
        dy = 0 if i == 0 else 12.5
        out.append(
            f'<tspan x="{x:.1f}" dy="{dy:.1f}" fill="{f}" '
            f'font-weight="{w}">{escape(t)}</tspan>'
        )
    out.append("</text>")
    return "".join(out)


def LN(x1, y1, x2, y2, stroke=AXIS, width=1, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{stroke}" stroke-width="{width}"{d}/>'
    )


def dot(cx, cy, r, fill, opacity=1.0, stroke="#ffffff"):
    return (
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="1" opacity="{opacity}"/>'
    )


def R(x, y, w, h, fill, opacity=1.0):
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
        f'fill="{fill}" opacity="{opacity}"/>'
    )


def frame(x0, top, x1, bottom):
    return (
        f'<rect x="{x0:.1f}" y="{top:.1f}" width="{x1 - x0:.1f}" '
        f'height="{bottom - top:.1f}" fill="none" stroke="{GRID}" stroke-width="1"/>'
    )


def marker(shape, x, y, color, s=5.5):
    if shape == "circle":
        return dot(x, y, s, color)
    if shape == "square":
        return R(x - s + 0.5, y - s + 0.5, 2 * s - 1, 2 * s - 1, color)
    if shape == "triangle":
        pts = (f"{x:.1f},{y - s:.1f} {x + s * 0.9:.1f},{y + s * 0.7:.1f} "
               f"{x - s * 0.9:.1f},{y + s * 0.7:.1f}")
        return f'<polygon points="{pts}" fill="{color}" stroke="#ffffff" stroke-width="1"/>'
    if shape == "diamond":
        pts = (f"{x:.1f},{y - s * 1.2:.1f} {x + s:.1f},{y:.1f} "
               f"{x:.1f},{y + s * 1.2:.1f} {x - s:.1f},{y:.1f}")
        return f'<polygon points="{pts}" fill="{color}" stroke="#ffffff" stroke-width="1"/>'
    if shape == "cross":
        return LN(x - s, y - s, x + s, y + s, color, 2.4) + LN(x - s, y + s, x + s, y - s, color, 2.4)
    raise ValueError(shape)


def arrow(x1, y1, x2, y2, color="#888888", width=1.6):
    ang = atan2(y2 - y1, x2 - x1)
    head = 8.0
    p1 = (x2 - head * cos(ang - 0.42), y2 - head * sin(ang - 0.42))
    p2 = (x2 - head * cos(ang + 0.42), y2 - head * sin(ang + 0.42))
    return (
        LN(x1, y1, x2, y2, color, width)
        + f'<path d="M {x2:.1f} {y2:.1f} L {p1[0]:.1f} {p1[1]:.1f} '
        f'L {p2[0]:.1f} {p2[1]:.1f} Z" fill="{color}"/>'
    )


def header(title, subtitle):
    return [
        T(40, 28, title, size=18, weight="bold"),
        T(40, 50, subtitle, size=12.5, fill=SOFT),
    ]


# ------------------------------------------------------------- label plumbing

def _hit(box, boxes):
    x, y, w, h = box
    for (bx, by, bw, bh) in boxes:
        if x < bx + bw and bx < x + w and y < by + bh and by < y + h:
            return True
    return False


def place_block(px, py, w, h, boxes, bounds=None):
    """Pick a non-overlapping spot for a label block near point (px, py).

    The returned top-left (bx, by) is where an anchor='start' text block goes.
    Deterministic candidate order.
    """
    pad = 9.0
    cands = [
        (px + pad, py - h / 2 - 2),
        (px + pad, py + h / 2 + 2),
        (px - pad - w, py - h / 2 - 2),
        (px - pad - w, py + h / 2 + 2),
        (px - w / 2, py - h / 2 - pad),
        (px - w / 2, py + h / 2 + pad),
        (px + pad, py - h - 14),
        (px - pad - w, py + 14),
        (px - w / 2, py - h - pad - 16),
        (px - w / 2, py + h / 2 + pad + 16),
    ]
    for c in cands:
        box = (c[0], c[1], w, h)
        if bounds is not None:
            bx0, by0, bx1, by1 = bounds
            if c[0] < bx0 or c[1] < by0 or c[0] + w > bx1 or c[1] + h > by1:
                continue
        if not _hit(box, boxes):
            boxes.append(box)
            return c[0], c[1]
    boxes.append((cands[0][0], cands[0][1], w, h))
    return cands[0][0], cands[0][1]


def place_side(px, py, w, h, boxes, side, bounds=None):
    """Label block for a slopegraph: box hugs the column, text drawn outward.

    side='left'  -> text anchored 'end' at x=px,   box = (px-w, by)
    side='right' -> text anchored 'start' at x=px, box = (px,   by)
    """
    bx = px - w if side == "left" else px
    cands = [(bx, py - h / 2 + dy, w, h) for dy in (0, -(h + 6), h + 6, -2 * (h + 6), 2 * (h + 6))]
    for c in cands:
        if bounds is not None:
            x0, y0, x1, y1 = bounds
            if c[0] < x0 or c[1] < y0 or c[0] + w > x1 or c[1] + h > y1:
                continue
        if not _hit(c, boxes):
            boxes.append(c)
            return c[0], c[1]
    boxes.append(cands[0])
    return cands[0][0], cands[0][1]


def nice_step(raw):
    mag = 10 ** floor(log10(raw)) if raw > 0 else 1.0
    for m in (1, 2, 2.5, 5, 10):
        s = m * mag
        if s >= raw - 1e-9:
            return s
    return 10 * mag


def yscale(vmax, top, bottom, nticks=4):
    step = nice_step(vmax * 1.03 / nticks)
    ymax = (int(vmax * 1.06 / step) + 1) * step
    def yfun(v):
        return bottom - (v / ymax) * (bottom - top)
    ticks = [i * step for i in range(int(round(ymax / step)) + 1)]
    return ymax, ticks, yfun


# ---------------------------------------------------------------- data access

def load_timing():
    out = {}
    for d in sorted(glob.glob(os.path.join(RUNS, "*-E[0-4]-time"))):
        m = re.search(r"-E(\d+)-time$", os.path.basename(d))
        if not m:
            continue
        lab = "E" + m.group(1)
        with open(os.path.join(d, "timing.json"), encoding="utf-8") as fh:
            out[lab] = json.load(fh)
    return out


def load_quality():
    out = {}
    for d in sorted(glob.glob(os.path.join(RUNS, "*-E[0-4]"))):
        base = os.path.basename(d)
        if base.endswith("-time"):
            continue
        lab = base.rsplit("-", 1)[-1]
        if lab in out:  # sorted-first bake-off record per label
            continue
        with open(os.path.join(d, "results.json"), encoding="utf-8") as fh:
            out[lab] = json.load(fh)
    return out


def med(vals):
    return statistics.median(sorted(vals))


def bulk_series(timing):
    out = {}
    for lab in LABELS:
        bulk = timing[lab]["bulk"]
        r16 = sorted(b["texts_per_s"] for b in bulk if b["concurrency"] == 16)
        r32 = sorted(b["texts_per_s"] for b in bulk if b["concurrency"] == 32)
        toks = [b["tokens_per_s"] for b in bulk if b.get("tokens_per_s") is not None]
        out[lab] = {
            "c16": r16, "c32": r32,
            "med16": med(r16), "med32": med(r32),
            "tok_med": med(toks) if toks else None,
        }
    return out


def latency_series(timing):
    out = {}
    for lab in LABELS:
        out[lab] = {e["concurrency"]: (e["p50_ms"], e["p95_ms"]) for e in timing[lab]["latency"]}
    return out


# ------------------------------------------------------- 1. bulk slopegraph

def chart_bulk(timing):
    W, H = 960, 560
    top, bottom, x0, x1 = 130, 470, 120, 905
    cx16, cx32 = 250, 700
    ymax, step = 25.0, 5.0
    def yfun(v):
        return bottom - (v / ymax) * (bottom - top)

    series = bulk_series(timing)
    corpus = timing["E0"]["corpus"]

    p = header(
        "Bulk embedding throughput is flat from c16 to c32",
        "Median texts/s per config (thick ticks) with all three runs as dots; the near-horizontal lines are the "
        "finding: doubling concurrency 16\u219232 moves throughput by at most 0.2%.",
    )
    for t in [i * step for i in range(int(ymax / step) + 1)]:
        if t > 0:
            p.append(LN(x0, yfun(t), x1, yfun(t), GRID, 1))
        p.append(T(x0 - 8, yfun(t) + 4, f"{t:g}", size=10, anchor="end", fill=SOFT))
    p.append(LN(x0, bottom, x1, bottom, AXIS, 1.2))
    p.append(rot_caption(16, (top + bottom) / 2, "texts per second"))
    p.append(T(cx16, 112, "c16", size=13, anchor="middle", weight="bold"))
    p.append(T(cx32, 112, "c32", size=13, anchor="middle", weight="bold"))

    boxes = []
    for lab in LABELS:
        s = series[lab]
        c = META[lab]["color"]
        y16, y32 = yfun(s["med16"]), yfun(s["med32"])
        p.append(LN(cx16, y16, cx32, y32, c, 2))
        for i, v in enumerate(s["c16"]):
            p.append(dot(cx16 - 9 + 9 * i, yfun(v), 3.4, c, opacity=0.85))
        for i, v in enumerate(s["c32"]):
            p.append(dot(cx32 - 9 + 9 * i, yfun(v), 3.4, c, opacity=0.85))
        p.append(LN(cx16 - 16, y16, cx16 + 16, y16, c, 3.4))
        p.append(LN(cx32 - 16, y32, cx32 + 16, y32, c, 3.4))
        pct = (s["med32"] - s["med16"]) / s["med16"] * 100.0
        # left label: "E0" / median c16
        line2 = f"{s['med16']:.1f} t/s"
        w_l = max(len(lab) * 7.2, len(line2) * 6.2) + 2
        bx, by = place_side(cx16 - 14, y16, w_l, 26, boxes, "left",
                            bounds=(x0 - 100, top - 20, cx16 - 14, bottom + 4))
        p.append(tlines(cx16 - 14, by + 10, [(lab, INK, "bold"), (line2, SOFT, "normal")],
                        anchor="end"))
        # right label: "E0 nomic-embed-text" / median c32 + delta
        r2 = f"{s['med32']:.1f} t/s ({pct:+.1f}%)"
        w_r = max(len(f"{lab} {META[lab]['short']}") * 6.4, len(r2) * 6.0) + 2
        bx, by = place_side(cx32 + 14, y32, w_r, 26, boxes, "right",
                            bounds=(cx32 + 14, top - 20, W - 8, bottom + 4))
        p.append(tlines(cx32 + 14, by + 10,
                        [(f"{lab} {META[lab]['short']}", INK, "bold"), (r2, SOFT, "normal")]))
    p.append(T(40, H - 14,
               f"Source: threads/embeddings/runs/*-E{{0-4}}-time/timing.json \u2014 bulk corpus runs, "
               f"3 repeats per level; corpus {corpus['path']} ({corpus['units']} units).",
               size=10.5, fill=FAINT))
    return W, H, p


# ---------------------------------------------------- 2. tokens/s bar chart

def chart_tokens(timing):
    W, H = 960, 560
    top, bottom, x0, x1 = 130, 460, 120, 905
    series = bulk_series(timing)
    order = sorted(LABELS, key=lambda l: (-series[l]["tok_med"], l))
    ymax, step = 12000.0, 2000.0

    def yfun(v):
        return bottom - (v / ymax) * (bottom - top)

    p = header(
        "Median bulk token throughput by config",
        "tokens/s over the bulk corpus, median of all six runs (c16 and c32 medians differ by <0.2%, so levels "
        "are pooled); sorted descending.",
    )
    for t in [i * step for i in range(int(ymax / step) + 1)]:
        if t > 0:
            p.append(LN(x0, yfun(t), x1, yfun(t), GRID, 1))
        p.append(T(x0 - 8, yfun(t) + 4, f"{t:,.0f}", size=10, anchor="end", fill=SOFT))
    p.append(LN(x0, bottom, x1, bottom, AXIS, 1.2))
    p.append(rot_caption(16, (top + bottom) / 2, "tokens per second (median)"))

    slot = (x1 - x0) / len(order)
    barw = 96.0
    for i, lab in enumerate(order):
        v = series[lab]["tok_med"]
        c = META[lab]["color"]
        cx = x0 + slot * (i + 0.5)
        p.append(R(cx - barw / 2, yfun(v), barw, bottom - yfun(v), c))
        p.append(T(cx, yfun(v) - 10, f"{v:,.0f}", size=13, anchor="middle", weight="bold"))
        p.append(T(cx, bottom + 22, lab, size=12.5, anchor="middle", weight="bold"))
        p.append(T(cx, bottom + 38, META[lab]["short"], size=11, anchor="middle", fill=SOFT))
    p.append(T(40, H - 14,
               "Source: threads/embeddings/runs/*-E{0-4}-time/timing.json \u2014 bulk entries, "
               "tokens_per_s field (present for all 30 runs).",
               size=10.5, fill=FAINT))
    return W, H, p


# ------------------------------------------------- 3. latency small multiples

def chart_latency(timing):
    W, H = 960, 400
    pw, ph, gap = 152.0, 205.0, 26.0
    top, bottom = 118.0, 118.0 + ph
    lat = latency_series(timing)
    levels = sorted(lat["E0"].keys())

    p = header(
        "Latency scales linearly with queue depth",
        "p50 (solid) and p95 (dashed) vs in-flight requests; dotted gray = ideal \u00d7c scaling of the c1 p50 "
        "(linear y, ms).",
    )
    lx = 300.0
    for txt, dash, col in (("p50 (solid)", None, INK),
                           ("p95 (dashed)", "6 4", INK),
                           ("ideal \u00d7c from c1 (dotted)", "2 4", "#999999")):
        p.append(LN(lx, 76, lx + 22, 76, col, 2.2, dash))
        p.append(T(lx + 27, 80, txt, size=11, fill=SOFT))
        lx += 27 + len(txt) * 6.2 + 34

    for i, lab in enumerate(LABELS):
        px0 = 62 + i * (pw + gap)
        px1 = px0 + pw
        vmax = max(v[1] for v in lat[lab].values())
        _, ticks, yfun = yscale(vmax, top, bottom, nticks=4)
        def xfun(c):
            return px0 + 16 + (c - 1) / 7.0 * (pw - 32)

        p.append(T((px0 + px1) / 2, top - 12, f"{lab} \u00b7 {META[lab]['short']}",
                   size=11.5, anchor="middle", weight="bold"))
        for t in ticks:
            if t > 0:
                p.append(LN(px0, yfun(t), px1, yfun(t), GRID, 1))
            p.append(T(px0 - 5, yfun(t) + 3.5, f"{t:g}", size=9, anchor="end", fill=SOFT))
        for c in levels:
            p.append(LN(xfun(c), top, xfun(c), bottom, GRID, 1))
        p.append(frame(px0, top, px1, bottom))
        p.append(LN(px0, bottom, px1, bottom, AXIS, 1.2))
        for c in levels:
            p.append(T(xfun(c), bottom + 16, str(c), size=9.5, anchor="middle", fill=SOFT))

        p50 = [(xfun(c), yfun(lat[lab][c][0])) for c in levels]
        p95 = [(xfun(c), yfun(lat[lab][c][1])) for c in levels]
        i1 = (xfun(1), yfun(lat[lab][1][0]))
        i2 = (xfun(8), yfun(8 * lat[lab][1][0]))
        p.append(LN(i1[0], i1[1], i2[0], i2[1], "#999999", 1.2, "2 4"))
        pts95 = " ".join(f"{x:.1f},{y:.1f}" for x, y in p95)
        pts50 = " ".join(f"{x:.1f},{y:.1f}" for x, y in p50)
        p.append(f'<polyline points="{pts95}" fill="none" stroke="{META[lab]["color"]}" '
                 f'stroke-width="2" stroke-dasharray="6 4"/>')
        p.append(f'<polyline points="{pts50}" fill="none" stroke="{META[lab]["color"]}" '
                 f'stroke-width="2"/>')
        for x, y in p95:
            p.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.6" fill="#ffffff" '
                     f'stroke="{META[lab]["color"]}" stroke-width="1.4"/>')
        for x, y in p50:
            p.append(dot(x, y, 3.0, META[lab]["color"]))

    p.append(T((62 + 62 + 4 * (pw + gap) + pw) / 2, bottom + 36,
               "concurrency (requests in flight)", size=10.5, anchor="middle", fill=SOFT))
    p.append(rot_caption(20, (top + bottom) / 2, "latency (ms) \u2014 linear scale"))
    p.append(T(40, H - 14,
               "Source: threads/embeddings/runs/*-E{0-4}-time/timing.json \u2014 latency blocks, "
               "48 samples per point.",
               size=10.5, fill=FAINT))
    return W, H, p


# --------------------------------------------------------- 4/5. pareto charts

WORKLOADS = ("text", "code", "entity")


def pareto_chart(timing, quality, mode):
    W, H = 960, 410
    pw, ph, gap = 250.0, 210.0, 60.0
    top, bottom = 120.0, 120.0 + ph
    series = bulk_series(timing)
    lat = latency_series(timing)

    if mode == "throughput":
        title = "Pareto: retrieval quality vs bulk throughput"
        sub = ("MRR (y) vs median bulk texts/s at c32 (x) per workload; one point per config. "
               "Top-right is better: high quality and high throughput.")
        xlab = "median texts/s @ c32 \u2014 higher \u2192 right"
    else:
        title = "Pareto: retrieval quality vs query latency"
        sub = ("MRR (y) vs p50 ms at c=1 (x, axis reversed: lower latency sits further right). "
               "Top-right is better: high quality and low latency.")
        xlab = "\u2190 p50 ms @ c=1 \u2014 lower sits right"

    p = header(title, sub)

    for i, wl in enumerate(WORKLOADS):
        px0 = 80 + i * (pw + gap)
        px1 = px0 + pw
        n = quality["E0"]["metrics"]["per_workload"][wl]["n"]
        pts = []
        for lab in LABELS:
            mrr = quality[lab]["metrics"]["per_workload"][wl]["mrr"]
            xv = series[lab]["med32"] if mode == "throughput" else lat[lab][1][0]
            pts.append((lab, xv, mrr))

        if mode == "throughput":
            xmax, xticks = 25.0, [0, 5, 10, 15, 20, 25]
            def xfun(v):
                return px0 + (v / xmax) * pw
        else:
            xmax, xticks = 80.0, [0, 20, 40, 60, 80]
            def xfun(v):
                return px0 + (1 - v / xmax) * pw  # reversed: low p50 at right

        yvmax = max(m for _, _, m in pts)
        _, yticks, yfun = yscale(yvmax, top, bottom, nticks=4)

        p.append(T(px0, top - 12, wl, size=13.5, weight="bold"))
        p.append(T(px0 + 56, top - 12, f"n={n}", size=10.5, fill=FAINT))
        for t in yticks:
            if t > 0:
                p.append(LN(px0, yfun(t), px1, yfun(t), GRID, 1))
            p.append(T(px0 - 6, yfun(t) + 3.5, f"{t:g}", size=9.5, anchor="end", fill=SOFT))
        for t in xticks:
            p.append(LN(xfun(t), top, xfun(t), bottom, GRID, 1))
            p.append(T(xfun(t), bottom + 16, f"{t:g}", size=9.5, anchor="middle", fill=SOFT))
        p.append(frame(px0, top, px1, bottom))
        p.append(LN(px0, bottom, px1, bottom, AXIS, 1.2))
        p.append(T((px0 + px1) / 2, bottom + 34, xlab, size=10.5, anchor="middle", fill=SOFT))

        # "better" arrow toward the top-right inner corner (reserved box)
        boxes = [(px1 - 62, top + 4, 62, 44)]
        p.append(arrow(px1 - 58, top + 40, px1 - 20, top + 14))
        p.append(T(px1 - 22, top + 10, "better", size=10, anchor="end", fill=FAINT, style="italic"))

        for lab, xv, mrr in sorted(pts, key=lambda t: t[0]):
            cx, cy = xfun(xv), yfun(mrr)
            p.append(marker(META[lab]["shape"], cx, cy, META[lab]["color"]))
            l1, l2, l3 = lab, META[lab]["short"], f"mrr {mrr:.3f}"
            w = max(len(l1) * 7.2, len(l2) * 6.3, len(l3) * 5.8) + 2
            bx, by = place_block(cx, cy, w, 38, boxes,
                                 bounds=(px0 - 2, top - 2, px1 + 2, bottom + 2))
            p.append(tlines(bx, by + 10, [(l1, INK, "bold"),
                                          (l2, SOFT, "normal"),
                                          (l3, FAINT, "normal")], size=10.5))

    p.append(rot_caption(24, (top + bottom) / 2, "MRR"))
    p.append(T(40, H - 14,
               "Sources: timing.json (bulk c32 median / latency c1 p50) + bake-off results.json per_workload MRR, "
               "n=10 queries per workload. E1/E2 nearly coincide (same model).",
               size=10.5, fill=FAINT))
    return W, H, p


# ------------------------------------------------------------------- assembly

def write_svg(name, W, H, parts):
    svg = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}">\n' + "\n".join(parts) + "\n</svg>\n"
    )
    path = os.path.join(HERE, name)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(svg)
    return path


def verify(paths):
    import xml.etree.ElementTree as ET
    required = {
        "timing-bulk-throughput.svg": [
            "Bulk embedding throughput is flat", "c16", "c32",
            "E0", "E1", "E2", "E3", "E4", "nomic-embed-text",
        ],
        "timing-tokens-per-sec.svg": [
            "Median bulk token throughput", "E0", "E1", "E2", "E3", "E4",
            "nomic-embed-text", "arctic-568m",
        ],
        "timing-latency-scaling.svg": [
            "Latency scales linearly", "p50", "p95", "E0", "E1", "E2", "E3", "E4",
            "concurrency",
        ],
        "pareto-quality-vs-throughput.svg": [
            "Pareto: retrieval quality vs bulk throughput", "text", "code", "entity",
            "E0", "E1", "E2", "E3", "E4", "gemma-300m", "arctic-568m",
        ],
        "pareto-quality-vs-latency.svg": [
            "Pareto: retrieval quality vs query latency", "text", "code", "entity",
            "E0", "E1", "E2", "E3", "E4", "gemma-300m",
        ],
    }
    for name, subs in required.items():
        path = os.path.join(HERE, name)
        ET.parse(path)  # must be valid XML
        with open(path, encoding="utf-8") as fh:
            txt = fh.read()
        missing = [s for s in subs if s not in txt]
        assert not missing, f"{name}: missing {missing}"
        print(f"  {name}: {len(txt.encode('utf-8'))} bytes, XML OK, "
              f"{len(subs)} label checks passed")


def main():
    timing = load_timing()
    quality = load_quality()
    assert sorted(timing) == LABELS, f"timing labels: {sorted(timing)}"
    assert sorted(quality) == LABELS, f"quality labels: {sorted(quality)}"
    charts = [
        ("timing-bulk-throughput.svg", chart_bulk(timing)),
        ("timing-tokens-per-sec.svg", chart_tokens(timing)),
        ("timing-latency-scaling.svg", chart_latency(timing)),
        ("pareto-quality-vs-throughput.svg", pareto_chart(timing, quality, "throughput")),
        ("pareto-quality-vs-latency.svg", pareto_chart(timing, quality, "latency")),
    ]
    paths = []
    for name, (W, H, parts) in charts:
        paths.append(write_svg(name, W, H, parts))
    print("Generated:")
    verify(paths)


if __name__ == "__main__":
    main()
