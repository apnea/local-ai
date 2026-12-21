#!/usr/bin/env python3
"""Generate SVG quality charts for the embeddings thread.

Stdlib only. Deterministic: no timestamps, no randomness, all iteration over
sorted/fixed lists. Re-running must produce byte-identical SVGs.

Data source: threads/embeddings/runs/<UTC>-<LABEL>/results.json (parsed, never
transcribed from markdown). Output: six SVGs next to this script.
"""

import json
import math
import os
from glob import glob
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # threads/embeddings
RUNS = os.path.join(BASE, "runs")
OUT = os.path.dirname(os.path.abspath(__file__))

# ---------- palette (fixed; dark text on white) ----------
DARK = "#1a1a1a"
MUTED = "#555555"
GRID = "#dcdcdc"
AXIS = "#666666"
EMB_COLORS = {
    "E0": "#648fff",
    "E1": "#785ef0",
    "E2": "#dc267f",
    "E3": "#fe6100",
    "E4": "#ffb000",
}
SERIES_COLORS = {"MRR": "#1a5fb4", "nDCG@10": "#c01c28"}
FONT = "Helvetica,Arial,sans-serif"

# ---------- data loading ----------


def load_label(label):
    """Load results.json for a run label; sorted-first dir whose name ends in -<label>."""
    hits = sorted(glob(os.path.join(RUNS, f"*-{label}")))
    hits = [h for h in hits if os.path.basename(h).rsplit("-", 1)[-1] == label]
    if not hits:
        raise SystemExit(f"no run dir found for label {label}")
    with open(os.path.join(hits[0], "results.json"), encoding="utf-8") as f:
        return json.load(f)


def metrics(label, workload):
    pw = load_label(label)["metrics"]["per_workload"][workload]
    return pw  # dict with mrr / ndcg@10 / (separation on entity)


def mrr(label, workload="text"):
    return metrics(label, workload)["mrr"]


def ndcg(label, workload="text"):
    return metrics(label, workload)["ndcg@10"]


def sep(label):
    return metrics(label, "entity")["separation"]


# ---------- svg primitives ----------


def r1(v):
    return round(v, 1)


def text_el(x, y, s, size=12, anchor="middle", weight="normal", fill=DARK, style=None):
    st = f' font-style="{style}"' if style else ""
    return (
        f'<text x="{r1(x)}" y="{r1(y)}" font-family="{FONT}" font-size="{size}"'
        f' text-anchor="{anchor}" font-weight="{weight}" fill="{fill}"{st}>'
        f"{escape(s)}</text>"
    )


def rect_el(x, y, w, h, fill, stroke=None):
    st = f' stroke="{stroke}" stroke-width="1"' if stroke else ""
    return f'<rect x="{r1(x)}" y="{r1(y)}" width="{r1(w)}" height="{r1(h)}" fill="{fill}"{st}/>'


def line_el(x1, y1, x2, y2, stroke, width=1):
    return f'<line x1="{r1(x1)}" y1="{r1(y1)}" x2="{r1(x2)}" y2="{r1(y2)}" stroke="{stroke}" stroke-width="{width}"/>'


def tick_decimals(step):
    return max(1, int(round(-math.log10(step))))


def fmt_tick(v, step):
    return f"{round(v, 6):.{tick_decimals(step)}f}"


def svg_doc(width, height, body):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"'
        f' viewBox="0 0 {width} {height}">\n'
        f"{rect_el(0, 0, width, height, '#ffffff')}\n" + "\n".join(body) + "\n</svg>\n"
    )


def legend_row(cx, y, items, size=12):
    """Horizontally centered legend: [(color, label), ...]."""
    widths = [22 + len(lbl) * size * 0.56 for _, lbl in items]
    total = sum(widths)
    x = cx - total / 2
    parts = []
    for (color, lbl), w in zip(items, widths):
        parts.append(rect_el(x, y - 11, 14, 14, color))
        parts.append(text_el(x + 20, y + 1, lbl, size=size, anchor="start"))
        x += w
    return parts


def y_scale(lo, hi, y0_px, y1_px):
    span = hi - lo

    def sy(v):
        return y1_px - (v - lo) / span * (y1_px - y0_px)

    return sy


def frame(x0, x1, y0, y1, lo, hi, ystep, ylabel, xlab=None):
    """Axes + gridlines + y tick labels; returns (parts, sy)."""
    parts = []
    sy = y_scale(lo, hi, y0, y1)
    v = lo
    while v <= hi + 1e-9:
        yy = sy(v)
        parts.append(line_el(x0, yy, x1, yy, GRID, 1))
        parts.append(text_el(x0 - 8, yy + 4, fmt_tick(v, ystep), size=11, anchor="end", fill=MUTED))
        v += ystep
    parts.append(line_el(x0, y0, x0, y1, AXIS, 1))
    parts.append(line_el(x0, y1, x1, y1, AXIS, 1))
    parts.append(text_el(x0 - 46, (y0 + y1) / 2, ylabel, size=12, fill=MUTED))
    if xlab:
        parts.append(text_el((x0 + x1) / 2, y1 + 42, xlab, size=12, fill=MUTED))
    return parts, sy


def title_block(title, subtitle=None):
    parts = [text_el(480, 28, title, size=18, weight="bold")]
    if subtitle:
        parts.append(text_el(480, 47, subtitle, size=12, fill=MUTED, style="italic"))
    return parts


def footers(y, lines):
    return [text_el(30, y + 18 * i, s, size=11, fill=MUTED, anchor="start") for i, s in enumerate(lines)]


# ---------- grouped bar chart ----------


def grouped_bar_svg(title, subtitle, groups, group_labels, series, ylabel, xlab,
                    ymax, ystep, footer_lines, label_fs=10, bar_cap=64, height=500):
    W = 960
    x0, x1 = 90, 930
    plot_top = 84 if subtitle else 76
    y1 = height - 70 - 18 * len(footer_lines)
    parts = title_block(title, subtitle)
    parts += legend_row(W / 2, plot_top - 14, [(c, n) for n, c, _ in series])
    fr, sy = frame(x0, x1, plot_top, y1, 0.0, ymax, ystep, ylabel, xlab)
    parts += fr

    n_g, n_s = len(groups), len(series)
    band = (x1 - x0) / n_g
    gap = 6
    inner = band - 2 * min(24, band * 0.12)
    bar_w = min(bar_cap, (inner - (n_s - 1) * gap) / n_s)
    for gi, g in enumerate(groups):
        total = n_s * bar_w + (n_s - 1) * gap
        bx = x0 + gi * band + (band - total) / 2
        for si, (_, color, vals) in enumerate(series):
            v = vals[gi]
            by = sy(v)
            parts.append(rect_el(bx, by, bar_w, y1 - by, color))
            parts.append(text_el(bx + bar_w / 2, by - 5, f"{v:.3f}", size=label_fs))
            bx += bar_w + gap
        parts.append(text_el(x0 + gi * band + band / 2, y1 + 20, group_labels[gi], size=12))
    parts += footers(height - 18 * len(footer_lines) - 4, footer_lines)
    return svg_doc(W, height, parts)


# ---------- chart builders ----------

EMB = ["E0", "E1", "E2", "E3", "E4"]
EMB_KEY = ("E0 nomic-embed-text | E1 qwen3-embedding:0.6b | E2 = E1 + client-side query instruction | "
           "E3 embeddinggemma:300m | E4 snowflake-arctic-embed2:568m")
XL_EMB = ["E0 nomic", "E1 qwen3", "E2 qwen3+instr", "E3 gemma-300m", "E4 arctic-568m"]


def chart_bakeoff(metric, which, fname, title):
    groups = ["text", "code", "entity"]
    series = [(e, EMB_COLORS[e], [which(e, w) for w in groups]) for e in EMB]
    return grouped_bar_svg(
        title=title,
        subtitle=None,
        groups=groups,
        group_labels=[f"{g} (n=10)" for g in groups],
        series=series,
        ylabel=metric,
        xlab="workload",
        ymax=1.0,
        ystep=0.2,
        footer_lines=[EMB_KEY, "corpus: code.jsonl + text.jsonl (parent) | golden-v1"],
        label_fs=10,
    )


def chart_entity_separation():
    vals = [sep(e) for e in EMB]
    W, height = 960, 500
    x0, x1 = 90, 930
    plot_top, y1 = 92, 330
    parts = title_block("Entity workload: separation (E0-E4)",
                        "higher = relevant pairs separate from hard negatives")
    fr, sy = frame(x0, x1, plot_top, y1, 0.0, 0.30, 0.05, "separation", "embedder")
    parts += fr
    band = (x1 - x0) / 5
    bar_w = 90
    for i, e in enumerate(EMB):
        v = vals[i]
        bx = x0 + i * band + (band - bar_w) / 2
        by = sy(v)
        parts.append(rect_el(bx, by, bar_w, y1 - by, EMB_COLORS[e]))
        parts.append(text_el(bx + bar_w / 2, by - 5, f"{v:.3f}", size=11))
        parts.append(text_el(x0 + i * band + band / 2, y1 + 20, XL_EMB[i], size=12))
    parts += legend_row(W / 2, 74, [(EMB_COLORS[e], e) for e in EMB])
    parts += footers(360, [EMB_KEY,
                           "corpus: code.jsonl + text.jsonl (parent) | golden-v1 | entity n=10"])
    return svg_doc(W, height, parts)


def chart_chunk_sweep():
    W, height = 960, 560
    plot_top, y1 = 118, 430
    parts = title_block("Chunk sweep - text workload: MRR & nDCG@10",
                        "left: E0 nomic-embed-text | right: E2 qwen3-embedding:0.6b + query instruction")
    parts += legend_row(W / 2, 88, [(SERIES_COLORS["MRR"], "MRR"),
                                    (SERIES_COLORS["nDCG@10"], "nDCG@10")])
    arms = ["parent", "256w", "512w", "1024w"]
    panels = [
        (90, 470, "E0 (parent corpus E0 row)", [("parent", "E0"), ("256w", "E5"), ("512w", "E6"), ("1024w", "E7")]),
        (530, 930, "E2 (+ instruction)", [("parent", "E2"), ("256w", "E8"), ("512w", "E9"), ("1024w", "E10")]),
    ]
    for px0, px1, panel_title, labels in panels:
        parts.append(text_el((px0 + px1) / 2, plot_top - 14, panel_title, size=13, weight="bold"))
        fr, sy = frame(px0, px1, plot_top, y1, 0.0, 1.0, 0.2, "score")
        parts += fr
        band = (px1 - px0) / len(arms)
        gap = 5
        bar_w = (band - 18 - gap) / 2
        for ai, (arm, label_id) in enumerate(labels):
            m, n = mrr(label_id, "text"), ndcg(label_id, "text")
            bx = px0 + ai * band + (band - (2 * bar_w + gap)) / 2
            for si, (v, color) in enumerate([(m, SERIES_COLORS["MRR"]), (n, SERIES_COLORS["nDCG@10"])]):
                by = sy(v)
                parts.append(rect_el(bx, by, bar_w, y1 - by, color))
                parts.append(text_el(bx + bar_w / 2, by - 4, f"{v:.3f}", size=8.5))
                bx += bar_w + gap
            parts.append(text_el(px0 + ai * band + band / 2, y1 + 20, arm, size=12))
    parts.append(text_el(480, y1 + 46, "chunk arm (words per chunk; parent = text.jsonl)", size=12, fill=MUTED))
    parts += footers(470, [
        "text-1024 is a boundary arm (splits nothing).",
        "E0's 512w arm is metric-identical to its parent row despite the corpus changing (34/921 docs split at 512w).",
        "sibling corpora unchanged per arm: code workload rides code.jsonl throughout.",
    ])
    return svg_doc(W, height, parts)


def chart_header_sweep():
    groups = [("E3 parent", "E3"), ("E3 noheader", "E11"), ("E4 parent", "E4"), ("E4 noheader", "E12")]
    series = [
        ("MRR", SERIES_COLORS["MRR"], [mrr(l, "code") for _, l in groups]),
        ("nDCG@10", SERIES_COLORS["nDCG@10"], [ndcg(l, "code") for _, l in groups]),
    ]
    return grouped_bar_svg(
        title="Header sweep - code workload: parent vs no-header",
        subtitle="left pair: E3 embeddinggemma:300m | right pair: E4 snowflake-arctic-embed2:568m",
        groups=[g for g, _ in groups],
        group_labels=[g for g, _ in groups],
        series=series,
        ylabel="score",
        xlab="code corpus variant",
        ymax=1.0,
        ystep=0.2,
        footer_lines=[
            "headers included = bake-off rows (E3/E4 parent).",
            "both embedders drop on the no-header corpus (E3 MRR 0.645->0.620, E4 0.539->0.536).",
        ],
        label_fs=10,
        bar_cap=64,
    )


def chart_dims_sweep():
    W, height = 960, 540
    plot_top, y1 = 118, 420
    parts = title_block("Dimension sweep - qwen3-embedding:0.6b (E2 embedder)",
                        "parent corpora (text.jsonl + code.jsonl); E13=1024d | E15=768d | E16=512d")
    parts += legend_row(W / 2, 88, [(SERIES_COLORS["MRR"], "MRR"),
                                    (SERIES_COLORS["nDCG@10"], "nDCG@10")])
    dims = [("512", "E16"), ("768", "E15"), ("1024", "E13")]  # ascending x
    panels = [(90, 470, "text workload", "text"), (550, 930, "code workload", "code")]

    def zoom(vals):
        step = 0.04
        lo = math.floor((min(vals) - 0.02) / step) * step
        hi = math.ceil((max(vals) + 0.02) / step) * step
        return round(lo, 2), round(hi, 2), step

    for px0, px1, panel_title, wl in panels:
        parts.append(text_el((px0 + px1) / 2, plot_top - 14, panel_title, size=13, weight="bold"))
        mvals = [mrr(l, wl) for _, l in dims]
        nvals = [ndcg(l, wl) for _, l in dims]
        lo, hi, step = zoom(mvals + nvals)
        parts.append(text_el(px0, y1 + 58, f"y-axis {fmt_tick(lo, step)}-{fmt_tick(hi, step)} (zoomed)", size=10, fill=MUTED, anchor="start"))
        fr, sy = frame(px0, px1, plot_top, y1, lo, hi, step, "score", "effective dims")
        parts += fr
        xs = [px0 + 50 + i * ((px1 - px0 - 100) / (len(dims) - 1)) for i in range(len(dims))]
        for vals, color, above in [(mvals, SERIES_COLORS["MRR"], True), (nvals, SERIES_COLORS["nDCG@10"], False)]:
            pts = " ".join(f"{r1(x)},{r1(sy(v))}" for x, v in zip(xs, vals))
            parts.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2"/>')
            for x, v in zip(xs, vals):
                yy = sy(v)
                parts.append(f'<circle cx="{r1(x)}" cy="{r1(yy)}" r="4" fill="{color}"/>')
                dy = -10 if above else 20
                parts.append(text_el(x, yy + dy, f"{v:.3f}", size=10))
        for x, (dl, _l) in zip(xs, dims):
            parts.append(text_el(x, y1 + 22, dl, size=12))
    parts.append(text_el(480, y1 + 46, "effective dims (native 1024, client-side truncation)", size=12, fill=MUTED))
    parts += footers(486, [
        "y-axes are zoomed and do not start at 0 - read gaps, not magnitudes.",
        "text MRR/nDCG rise with dims; code MRR falls with dims (code n=10 per workload).",
    ])
    return svg_doc(W, height, parts)


# ---------- verification ----------


def verify(files):
    ok = True
    print(f"{'file':44s} {'bytes':>8s}  xml  asserts")
    for fname, title, series_labels in files:
        path = os.path.join(OUT, fname)
        raw = open(path, "rb").read()
        try:
            ET.fromstring(raw.decode("utf-8"))
            xml_ok = "ok"
        except ET.ParseError as e:
            ok = False
            xml_ok = f"FAIL: {e}"
        body = raw.decode("utf-8")
        assert title in body, f"{fname}: title missing"
        assert any(s in body for s in series_labels), f"{fname}: no series label"
        print(f"{fname:44s} {len(raw):8d}  {xml_ok}  ok")
    if not ok:
        raise SystemExit("XML verification failed")
    print(f"{len(files)} SVGs verified (parse + title + series label).")


def main():
    charts = {
        "bakeoff-mrr-by-workload.svg": chart_bakeoff("MRR", mrr, "bakeoff-mrr-by-workload.svg",
                                                     "Bake-off: MRR by workload (E0-E4)"),
        "bakeoff-ndcg-by-workload.svg": chart_bakeoff("nDCG@10", ndcg, "bakeoff-ndcg-by-workload.svg",
                                                      "Bake-off: nDCG@10 by workload (E0-E4)"),
        "bakeoff-entity-separation.svg": chart_entity_separation(),
        "sweep-chunk-text.svg": chart_chunk_sweep(),
        "sweep-header-code.svg": chart_header_sweep(),
        "sweep-dims-qwen3.svg": chart_dims_sweep(),
    }
    os.makedirs(OUT, exist_ok=True)
    for fname, svg in charts.items():
        with open(os.path.join(OUT, fname), "w", encoding="utf-8", newline="\n") as f:
            f.write(svg)
    expected = [
        ("bakeoff-mrr-by-workload.svg", "Bake-off: MRR by workload (E0-E4)", ["E0", "MRR"]),
        ("bakeoff-ndcg-by-workload.svg", "Bake-off: nDCG@10 by workload (E0-E4)", ["E0", "nDCG@10"]),
        ("bakeoff-entity-separation.svg", "Entity workload: separation (E0-E4)", ["E0", "separation"]),
        ("sweep-chunk-text.svg", "Chunk sweep - text workload: MRR &amp; nDCG@10", ["MRR", "nDCG@10"]),
        ("sweep-header-code.svg", "Header sweep - code workload: parent vs no-header", ["MRR", "nDCG@10"]),
        ("sweep-dims-qwen3.svg", "Dimension sweep - qwen3-embedding:0.6b (E2 embedder)", ["MRR", "nDCG@10"]),
    ]
    verify(expected)


if __name__ == "__main__":
    main()
