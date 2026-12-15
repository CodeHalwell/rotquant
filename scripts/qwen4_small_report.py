"""Build an offline, interactive Qwen4 report from verified paired measurements."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from html import escape
from pathlib import Path

ROT = ("e15", "e18", "e20")
LABELS = {**{k: k.upper() for k in ROT}, "UD-IQ1_S": "IQ1_S", "UD-Q2_K_XL": "Q2_K_XL"}
FOLLOWUPS = ("r15", "r18", "r20", "b18")
SPLITS = (("extra16", "Additional", 16), ("original8", "Original", 8), ("pooled24", "Pooled", 24))
CI = "ppl_change_percent_ci95"


def _read(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Report checksum mismatch for {path}")
    return json.loads(data)


def _runtime(root, evidence):
    rows = {}
    for key in ROT + FOLLOWUPS:
        if key not in evidence:
            continue
        files = evidence[key]
        trial = _read(root / key / "report.json", files["report_sha256"])
        extra = _read(root / key / "confirm/quality.json", files["confirm_sha256"])
        timing = trial["timing"]
        protocol = (timing["prompt_tokens"], timing["updates"], len(timing["rounds"]))
        if protocol != (128, 32, 3):
            raise ValueError("Unexpected timing protocol")
        speed = [timing[f"median_{p}_tokens_per_second"] for p in ("prefill", "decode")]
        if any(not math.isfinite(x) or x <= 0 for x in speed):
            raise ValueError("Invalid speed")
        rows[key] = (trial["device"], speed, trial["routing"], extra["routing"])
    return rows


def _points(comp, split, count):
    quality = comp[split]["vs_teacher"]
    if (
        not set(LABELS) <= set(quality) <= set(LABELS).union(FOLLOWUPS)
        or quality.keys() != comp["evidence"].keys()
        or comp[split]["targets"] != count * 127
    ):
        raise ValueError(f"Incomplete measurements for {split}")
    ref = quality["e15"]["teacher_ppl"]
    points = []
    for key, q in quality.items():
        boot = q["paired_bootstrap"]
        lo, hi = boot[CI]
        delta, ppl = q["ppl_change_percent"], q["ppl"]
        size = comp["evidence"][key]["artifact_bytes"]
        if (
            type(size) is not int
            or size <= 0
            or q["documents"] != count
            or q["targets"] != count * 127
            or q["teacher_ppl"] != ref
            or ref <= 0
            or ppl <= 0
            or not all(map(math.isfinite, (ref, ppl, delta, lo, hi)))
            or lo > hi
            or not math.isclose(100 * (ppl / ref - 1), delta, abs_tol=1e-8)
            or (boot["unit"], boot["draws"]) != ("document", 2000)
        ):
            raise ValueError(f"Inconsistent {split} values for {key}")
        points.append((size, key, ppl, delta, lo, hi))
    return ref, sorted(points)


def _scale(points):
    """One scale across panels, including zero, the target and every interval."""
    low = min(0, *(min(r[3], r[4]) for r in points))
    high = max(2, *(max(r[3], r[5]) for r in points))
    unit = 10 ** math.floor(math.log10((high - low) / 5))
    step = next(s * unit for s in (1, 2, 2.5, 5, 10) if s * unit >= (high - low) / 5)
    return [i * step for i in range(math.floor(low / step), math.ceil(high / step) + 1)]


def _point(row, x, y):
    size, key, ppl, change, lo, hi = row
    color = "rot" if key in ROT else "gg"
    trial = "E20 · 20.75 GB trial" if key == "e20" else key
    title = f"{trial} · {size:,} bytes · PPL {ppl:.4f} · {change:+.2f}% · 95% CI {lo:+.2f}% to {hi:+.2f}%"
    # Keep labels for the two similarly sized files on opposite sides of their guides.
    anchor = {"e20": "end", "UD-IQ1_S": "start", "UD-Q2_K_XL": "end"}.get(key, "middle")
    shape = '<circle r="5.5"/>' if key in ROT else '<path d="M0 -7L7 0L0 7L-7 0Z"/>'
    a, b, center = y(hi), y(lo), y(change)
    return f"""<g class="pt {color} {LABELS[key]}" tabindex="0" role="img" aria-label="{title}"
    transform="translate({x(size / 1e9)} 0)"><title>{title}</title>
    <text y="17" text-anchor="{anchor}">{LABELS[key]}</text>
    <path opacity=".35" stroke-dasharray="2 4" d="M0 23V{a}"/>
    <path class="ci" d="M0 {a}V{b}M-5 {a}h10M-5 {b}h10"/>
    <g class="dot" transform="translate(0 {center})">{shape}</g></g>"""


def _chart(points, ticks, compact):
    w, h = (340, 285) if compact else (940, 314)
    left, right, bottom = 43, w - 30, h - 51
    xmin = math.floor(points[0][0] / 1e9) - 1
    xmax = math.ceil(points[-1][0] / 1e9) + 1

    def x(gb):
        return round(left + (right - left) * (gb - xmin) / (xmax - xmin), 2)

    def y(value):
        return round(bottom - (bottom - 39) * (value - ticks[0]) / (ticks[-1] - ticks[0]), 2)

    size = "compact" if compact else "wide"
    parts = [
        f'<svg class="{size}" viewBox="0 0 {w} {h}" ',
        'role="group" aria-label="Checkpoint GB against perplexity change with 95% intervals">',
    ]
    for tick in ticks:
        stroke = "#90a5ae" if tick == 0 else "#dce5e9"
        parts.append(
            f'<path stroke="{stroke}" d="M{left} {y(tick)}H{right}"/>'
            f'<text x="{left - 6}" y="{y(tick) + 4}" text-anchor="end">{tick:g}%</text>'
        )
    for tick in range(xmin + 1, xmax, 3 if compact else 2):
        parts.append(f'<text x="{x(tick)}" y="{bottom + 22}" text-anchor="middle">{tick}</text>')
    parts.append(
        f'<text x="{w / 2}" y="{h - 5}" text-anchor="middle">File size (GB)</text>'
        f'<path class="threshold" d="M{left} {y(2)}H{right}"/>'
        f'<text x="{right + 3}" y="{y(2) + 4}" fill="#995126">+2%</text>'
    )
    return "".join(parts + [_point(p, x, y) for p in points]) + "</svg>"


def _rows(points, runtime, split):
    scores, metrics = [], []
    lowest = {
        "rot": min(row[2] for row in points if row[1] in runtime),
        "gg": min(row[2] for row in points if row[1] not in runtime),
    }
    for size, key, ppl, change, lo, hi in points:
        label = LABELS.get(key, key.upper())
        color = "rot" if key in runtime else "gg"
        title = f"RotQuant {label}" if key in runtime else f"Unsloth {key}"
        if key in ("e20", "r20"):
            title += "<small>20.75 GB trial</small>"
        name = f'<th class="{color}" scope="row">{title}</th>'
        score = f"{ppl:.3f}"
        if ppl == lowest[color]:
            score = f'<strong class="lowest {color}">{score}</strong>'
        scores.append(f"""<tr class="{label}">{name}
            <td title="{size:,} bytes">{size / 1e9:.3f}</td><td>{score}</td>
            <td>{change:+.2f}%</td><td>{lo:+.2f}% to {hi:+.2f}%</td></tr>""")
        if key not in runtime:
            continue
        device, (prefill, decode), original, extra = runtime[key]
        selected = {"original8": [original], "extra16": [extra], "pooled24": [original, extra]}[
            split
        ]
        if not all(
            0 <= r["retained"] <= r["decisions"]
            and r["decisions"] > 0
            and 0 <= r["top1_agreement"] <= 1
            for r in selected
        ):
            raise ValueError(f"Invalid routing metrics for {key}")
        n = sum(r["decisions"] for r in selected)
        top = sum(r["decisions"] * r["top1_agreement"] for r in selected) / n
        overlap = sum(r["retained"] for r in selected) / n
        metrics.append(f"""<tr class="{label}"><th scope="row">{label}<small>{escape(device)}</small></th>
            <td>{prefill:.2f}</td><td>{decode:.2f}</td><td>{top:.1%}</td><td>{overlap:.1%}</td></tr>""")
    return "".join(scores), "".join(metrics)


def _notes(runtime):
    notes = []
    if set(runtime).intersection(FOLLOWUPS):
        notes.append(
            "The chart shows the original five checkpoints. Both tables include the follow-ups."
        )
    adjusted = [k.upper() for k in runtime if k.startswith("r")]
    if adjusted:
        notes.append(
            f"Only the eight calibration windows informed the expert RMS adjustments for "
            f"{', '.join(adjusted)}."
        )
    if "b18" in runtime:
        notes.append(
            "B18 keeps E18’s expert choices. It fits a 6-bit body into the 18 GB budget "
            "by using ternary weights for more n-gram shards."
        )
    return "<p>" + " ".join(notes) + "</p>" if notes else ""


def _panel(split, name, count, ref, points, ticks, runtime):
    scores, metrics = _rows(points, runtime, split)
    plotted = [row for row in points if row[1] in LABELS]
    active = " checked" if split == "extra16" else ""
    return f"""<input type="radio" name="windows" id="{split}"{active}>
<label for="{split}">{name} {count}</label>
<section aria-label="{name} {count} documents">
<div class="summary"><span>{count} C4 documents · {count * 127:,} targets</span>
<strong>Teacher PPL {ref:.3f}</strong></div>
<h2>Perplexity change from the teacher</h2>
<p class="legend"><b class="rot">● RotQuant</b><b class="gg">◆ Unsloth</b>
<span>Whiskers show 95% intervals</span><span class="limit">– – +2% target</span></p>
{_chart(plotted, ticks, False)}{_chart(plotted, ticks, True)}
{_notes(runtime)}
<p>Bold PPL marks the lowest measured value within each family on these windows.</p>
<table aria-label="Measured size and perplexity">
<thead><tr><th>Checkpoint</th><th>GB</th><th>PPL</th><th>Change</th><th>95% interval</th></tr></thead>
<tbody>{scores}</tbody></table>
<p>File sizes use decimal GB. Each Unsloth GGUF includes 0.487 GB of multi-token prediction
weights, disabled during scoring. The RotQuant text checkpoints omit these weights.</p>
<h2>RotQuant speed and routing</h2>
<table class="speed" aria-label="RotQuant throughput and routing agreement">
<thead><tr><th>CUDA run</th><th>Prefill</th><th>Decode</th><th>Top 1</th><th>Top 8</th></tr></thead>
<tbody>{metrics}</tbody></table>
<p>Speed is the median tokens per second over three batch-one runs with a warm n-gram cache.
Each run uses a separate 128-token prompt and 32 greedy updates. The GGUFs ran on
llama.cpp with Metal. Timings are not compared across runtimes.</p>
<p>Top 1 measures agreement with the teacher’s first expert. Top 8 measures the fraction
of the teacher’s eight selected experts retained across tokens and layers.</p>
</section>"""


_STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#fff;color:#162e3c;font:16px/1.45 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1000px;margin:auto;padding:32px 26px 48px}
header{border-top:4px solid #122e3b;padding-top:15px}
h1{font:normal clamp(30px,5vw,52px)/1.1 Georgia,serif;letter-spacing:-.025em;margin:9px 0}
h2{font-size:1.18rem;margin:22px 0 8px}
p{font-size:14px;color:#465c6a;max-width:90ch;margin:10px 0}
header p{font-size:16px}header b{letter-spacing:.1em;text-transform:uppercase;font-size:12px}
.tabs{display:grid;grid-template-columns:repeat(3,1fr);margin-top:23px}
input{position:absolute;opacity:0;width:1px;height:1px}
label{grid-row:1;background:#eef3f5;text-align:center;color:#364e5e;padding:12px 0;cursor:pointer;font-weight:600}
label:hover{background:#dce8ee}
input:checked+label{background:#163c50;color:#fff}
input:focus-visible+label{outline:3px solid #dc942c;outline-offset:2px;z-index:1}
section,.compact{display:none}
input:checked+label+section{display:block;grid-column:1/-1;min-width:0}
.summary,.legend{display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap}
.summary{font-size:14px;padding:15px 0;border-bottom:1px solid #ccd7dc}
.legend{justify-content:flex-start;gap:6px 22px;font-size:13px}
.rot{color:#006c69}.gg{color:#5e46ae}.limit{color:#995126}
.lowest{font-weight:750}.lowest.rot{background:#e2f4f0}.lowest.gg{background:#f1eefd}
svg{width:100%;font:13px system-ui,sans-serif;fill:#40596a}
.pt{stroke:currentColor;cursor:help}.pt text{stroke:none;fill:currentColor;font-weight:700}
.ci{stroke-width:2;fill:none}.dot{fill:currentColor;stroke:white;stroke-width:1.4}
.threshold{stroke:#995126;stroke-width:1.5;stroke-dasharray:7 5}
.pt:is(:focus,:hover) .ci{stroke-width:4}.pt:is(:focus,:hover) .dot{stroke:#102532}
table{border-collapse:collapse;width:100%;font-size:14px;border-top:1px solid #aac0ca}
th,td{text-align:right;border-bottom:1px solid #dce5e9;padding:10px 8px;white-space:nowrap}
th:first-child{text-align:left}thead{background:#f3f6f8;color:#465c6a;font-size:13px}
small{font-weight:400;display:block;color:#465c6a}
tbody tr:hover{background:#f0f6f8}
footer{margin-top:24px;border-top:1px solid #aac0ca;padding-top:6px}
@media(max-width:670px){
main{padding:16px 12px 32px}.wide{display:none}.compact{display:block;font-size:11px}
label,.summary{font-size:13px}.legend{gap:5px 10px;font-size:12px}
h2{font-size:17px}.tabs{margin-top:16px}header p,p{font-size:14px}
table,tbody{display:block}thead{position:absolute;clip-path:inset(50%);height:1px;overflow:hidden}
tbody tr{display:grid;grid-template-columns:repeat(4,1fr);border-bottom:1px solid #dce5e9;padding:9px 0}
th,td{border:0;text-align:left;font-size:13px;padding:2px 0}
th:first-child{grid-column:1/-1}small{display:inline;margin-left:8px}
td:before{display:block;font-size:11px;color:#526778}
td:nth-child(2):before{content:"GB"}td:nth-child(3):before{content:"PPL"}
td:nth-child(4):before{content:"Change"}td:nth-child(5):before{content:"95% interval"}
table:not(.speed) tr{grid-template-columns:1fr 1fr 1.2fr 2fr}
.speed td:nth-child(2):before{content:"Prefill"}.speed td:nth-child(3):before{content:"Decode"}
.speed td:nth-child(4):before{content:"Top 1"}.speed td:nth-child(5):before{content:"Top 8"}
}
@media(max-width:390px){table:not(.speed) tr{grid-template-columns:repeat(3,1fr)}
table:not(.speed) td:last-child{grid-column:1/-1}td:last-child:before{display:inline;margin-right:6px}
.speed td:last-child:before{display:block}}
"""


def render(comparison, root):
    if comparison["protocol"] != "qwen4-paired-c4-v1":
        raise ValueError("Expected a Qwen4 paired comparison")
    runtime = _runtime(root, comparison["evidence"])
    series = [_points(comparison, split, count) for split, _, count in SPLITS]
    ticks = _scale([row for _, points in series for row in points if row[1] in LABELS])
    panels = "".join(
        _panel(*split, ref, points, ticks, runtime)
        for split, (ref, points) in zip(SPLITS, series, strict=True)
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Qwen4-35B-A3B · File size and perplexity</title><style>{_STYLE}</style></head>
<body><main><header><b>Qwen4-35B-A3B · C4 text evaluation</b>
<h1>File size and perplexity</h1>
<p>Lower perplexity (PPL) means better next-token predictions. Negative changes indicate
lower perplexity than the original model. Smaller files appear further left.</p></header>
<div class="tabs" role="group" aria-label="Document set">{panels}</div>
<footer><strong>How to read the intervals</strong>
<p>Every model received identical 128-token windows. Each window provides 127 next-token
predictions. Intervals use 2,000 paired bootstrap resamples of whole documents.
If an interval crosses +2%, these documents do not resolve whether the model meets the target.</p>
<p>The pooled estimate combines all 24 windows and reuses the original eight.
These short samples measure next-token prediction on C4 only.</p></footer></main></body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("comparison", "root", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    page = render(json.loads(args.comparison.read_bytes()), args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        f.write(page)


if __name__ == "__main__":
    main()
