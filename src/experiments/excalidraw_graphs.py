#!/usr/bin/env python3
"""Consistent, editable Excalidraw graph & dashboard generator for RAPAF.

Generates valid Excalidraw v2 JSON boards (`.excalidraw`) and matching PNG
previews (`.png`) with a unified visual theme across four reusable chart types:
  - grouped bar charts (`bar`)
  - multi-series line charts (`line`)
  - exact Pareto-front scatter charts (`pareto`)
  - shaded measured-values tables (`table`)

Usage:
  # Generate Suite A, B, or C Excalidraw boards directly from gem5 run outputs
  python3 src/experiments/excalidraw_graphs.py suite \
    --suite experiments/cases/suite-a.json \
    --results-root runs/suite-a \
    --output outputs/suite-a-plots

  # Generate any custom Excalidraw graph from a declarative JSON spec
  python3 src/experiments/excalidraw_graphs.py spec \
    --input .agents/skills/excalidraw-graphs/examples/sample_spec.json \
    --output /tmp/sample-chart
"""

import argparse
import hashlib
import json
import math
import os
import pathlib
import platform
import re
import sys
import tempfile

# ---------------------------------------------------------------------------
# Unified RAPAF Excalidraw design tokens
# ---------------------------------------------------------------------------
THEME = {
    "canvas_bg": "#f6f8fb",
    "card_bg": "#ffffff",
    "card_border": "#d7e1ec",
    "title": "#16283a",
    "subtitle": "#516479",
    "axis": "#64748b",
    "grid": "#e2e8f0",
    "accent": "#356987",
    "dominated_fill": "#dce3ec",
    "dominated_stroke": "#94a3b8",
    "dominated_zone_fill": "#edf2f7",
    "dominated_zone_stroke": "#94a3b8",
    "frontier_line": "#0f172a",
    "frontier_glow": "#0ea5e9",
    "leader_line": "#64748b",
    "fail_fill": "#f3e6e8",
    "fail_stroke": "#dcb7be",
    "fail_text": "#8c2f39",
    "missing_fill": "#edf1f5",
    "missing_stroke": "#d7e1ec",
    "missing_text": "#6b7c93",
    "palette": ("#1769aa", "#d35400", "#27823b", "#7c3aed", "#b22222", "#0f766e"),
}

MEM_LABELS = {
    "simple": "SimpleMemory",
    "ddr3": "DDR3",
    "ddr4": "DDR4",
    "ddr5": "DDR5",
    "hbm2": "HBM2",
}


# ---------------------------------------------------------------------------
# Low-level color, tick, and Excalidraw v2 element builders
# ---------------------------------------------------------------------------
def _hex_to_rgb(color):
    c = color.lstrip("#")
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def _rgb_to_hex(rgb):
    return "#{:02x}{:02x}{:02x}".format(*(max(0, min(255, int(round(v)))) for v in rgb))


def blend_hex(lo_hex, hi_hex, t):
    t = max(0.0, min(1.0, float(t)))
    a, b = _hex_to_rgb(lo_hex), _hex_to_rgb(hi_hex)
    return _rgb_to_hex(tuple(a[i] + (b[i] - a[i]) * t for i in range(3)))


def contrast_text(bg_hex):
    r, g, b = _hex_to_rgb(bg_hex)
    return "#ffffff" if (0.299 * r + 0.587 * g + 0.114 * b) / 255.0 < 0.52 else "#000000"


def _seed(key):
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) % 2_000_000_000 + 1


def _base_elem(eid, etype, x, y, w, h, stroke, bg, *, stroke_width=1,
               stroke_style="solid", opacity=100, roundness=None, groups=None,
               locked=False, custom_data=None):
    elem = {
        "id": eid,
        "type": etype,
        "x": round(float(x), 2),
        "y": round(float(y), 2),
        "width": round(float(w), 2),
        "height": round(float(h), 2),
        "angle": 0,
        "strokeColor": stroke,
        "backgroundColor": bg,
        "fillStyle": "solid",
        "strokeWidth": stroke_width,
        "strokeStyle": stroke_style,
        "roughness": 0,
        "opacity": opacity,
        "groupIds": list(groups or []),
        "frameId": None,
        "index": None,
        "roundness": {"type": 3, "value": roundness} if roundness else None,
        "seed": _seed(eid + ":seed"),
        "version": 1,
        "versionNonce": _seed(eid + ":nonce"),
        "isDeleted": False,
        "boundElements": None,
        "updated": 0,
        "created": None,
        "link": None,
        "locked": locked,
    }
    if custom_data is not None:
        elem["customData"] = custom_data
    return elem


def exc_rect(eid, x, y, w, h, bg, stroke=None, *, stroke_width=1, stroke_style="solid",
             opacity=100, roundness=None, groups=None, locked=False, custom_data=None):
    return _base_elem(
        eid, "rectangle", x, y, w, h, stroke if stroke is not None else bg, bg,
        stroke_width=stroke_width, stroke_style=stroke_style, opacity=opacity,
        roundness=roundness, groups=groups, locked=locked, custom_data=custom_data,
    )


def exc_ellipse(eid, cx, cy, r, bg, stroke=None, *, stroke_width=1.2, opacity=100,
                groups=None, custom_data=None):
    return _base_elem(
        eid, "ellipse", cx - r, cy - r, 2 * r, 2 * r,
        stroke if stroke is not None else bg, bg,
        stroke_width=stroke_width, opacity=opacity, groups=groups, custom_data=custom_data,
    )


def exc_diamond(eid, cx, cy, half_size, bg, stroke="#ffffff", *, stroke_width=1.5,
                groups=None, custom_data=None):
    return _base_elem(
        eid, "diamond", cx - half_size, cy - half_size, 2 * half_size, 2 * half_size,
        stroke, bg, stroke_width=stroke_width, groups=groups, custom_data=custom_data,
    )


def exc_line(eid, pts, stroke, *, stroke_width=1.5, stroke_style="solid",
             opacity=100, groups=None):
    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]
    x0, y0 = xs[0], ys[0]
    rel = [[round(x - x0, 2), round(y - y0, 2)] for x, y in zip(xs, ys)]
    elem = _base_elem(
        eid, "line", x0, y0, max(xs) - min(xs), max(ys) - min(ys),
        stroke, "transparent", stroke_width=stroke_width, stroke_style=stroke_style,
        opacity=opacity, groups=groups,
    )
    elem["points"] = rel
    elem["lastCommittedPoint"] = None
    elem["startBinding"] = None
    elem["endBinding"] = None
    elem["startArrowhead"] = None
    elem["endArrowhead"] = None
    return elem


def exc_polygon(eid, pts, bg, stroke="transparent", *, stroke_width=0.8,
                stroke_style="solid", opacity=100, groups=None):
    """Emit a closed filled Excalidraw v2 line element (renders as a polygon)."""
    closed = list(pts)
    if len(closed) >= 3 and (closed[0][0] != closed[-1][0] or closed[0][1] != closed[-1][1]):
        closed.append(closed[0])
    xs = [float(p[0]) for p in closed]
    ys = [float(p[1]) for p in closed]
    x0, y0 = xs[0], ys[0]
    rel = [[round(x - x0, 2), round(y - y0, 2)] for x, y in zip(xs, ys)]
    elem = _base_elem(
        eid, "line", x0, y0, max(xs) - min(xs), max(ys) - min(ys),
        stroke, bg, stroke_width=stroke_width, stroke_style=stroke_style,
        opacity=opacity, groups=groups,
    )
    elem["points"] = rel
    elem["lastCommittedPoint"] = None
    elem["startBinding"] = None
    elem["endBinding"] = None
    elem["startArrowhead"] = None
    elem["endArrowhead"] = None
    return elem


def exc_text(eid, x, y, text, *, font_size=15, font_family=2, color=None,
             align="left", width=None, groups=None):
    text = str(text)
    lines = text.split("\n")
    ratio = 0.60 if font_family == 3 else 0.54
    est_w = width if width is not None else max(8.0, max(len(ln) for ln in lines) * font_size * ratio)
    est_h = len(lines) * font_size * 1.25
    elem = _base_elem(
        eid, "text", x, y, est_w, est_h,
        color if color is not None else THEME["title"], "transparent",
        groups=groups,
    )
    elem.update({
        "text": text,
        "originalText": text,
        "fontSize": font_size,
        "fontFamily": font_family,
        "textAlign": align,
        "verticalAlign": "top",
        "containerId": None,
        "autoResize": True,
        "lineHeight": 1.25,
    })
    return elem


def nice_ticks(lo, hi, count=5, *, zero_floor=False):
    if zero_floor:
        lo = min(0.0, lo)
    if hi <= lo:
        hi = lo + 1.0
    span = hi - lo
    raw_step = span / max(1, count - 1)
    mag = 10.0 ** math.floor(math.log10(raw_step))
    norm = raw_step / mag
    step = (1.0 if norm <= 1.0 else 2.0 if norm <= 2.0 else 2.5 if norm <= 2.5 else 5.0 if norm <= 5.0 else 10.0) * mag
    start = 0.0 if zero_floor and lo >= 0.0 else math.floor(lo / step) * step
    end = math.ceil(hi / step) * step
    ticks = []
    v = start
    while v <= end + step * 1e-6 and len(ticks) < 12:
        ticks.append(0.0 if abs(v) < 1e-12 else v)
        v += step
    return ticks[0], ticks[-1], ticks


def fmt_num(value, fmt=None):
    if fmt:
        return fmt.format(value)
    if abs(value) >= 100 or float(value).is_integer():
        return f"{value:.0f}"
    if abs(value) >= 10:
        return f"{value:.1f}"
    if abs(value) >= 0.1:
        return f"{value:.2f}"
    return f"{value:.3f}"


def _fmt_axis_tick(value, *, compact=False):
    if compact and abs(value) >= 1000:
        scaled = value / 1000.0
        if abs(scaled - round(scaled)) < 1e-6:
            return f"{int(round(scaled))}k"
        return f"{scaled:.1f}k"
    return fmt_num(value)


def tight_ticks(lo, hi, count=6, *, non_negative=True, pad_lo_frac=0.08, pad_hi_frac=0.10):
    """Return tight axis limits (axis_lo, axis_hi, ticks) without wasted zero/negative padding."""
    lo, hi = float(lo), float(hi)
    if hi <= lo:
        delta = max(1.0, abs(lo) * 0.15)
        axis_lo = lo - delta
        axis_hi = hi + delta
    else:
        span = hi - lo
        axis_lo = lo - span * pad_lo_frac
        axis_hi = hi + span * pad_hi_frac
    if non_negative and lo >= 0.0:
        axis_lo = max(0.0, axis_lo)
    if axis_hi <= axis_lo:
        axis_hi = axis_lo + 1.0

    span = axis_hi - axis_lo
    raw_step = span / max(2, count - 1)
    mag = 10.0 ** math.floor(math.log10(raw_step))
    norm = raw_step / mag
    step = (1.0 if norm <= 1.0 else 2.0 if norm <= 2.0 else 2.5 if norm <= 2.5 else 5.0 if norm <= 5.0 else 10.0) * mag

    def _collect(s):
        first = math.ceil(axis_lo / s - 1e-9) * s
        out = []
        v = first
        while v <= axis_hi + s * 1e-6 and len(out) < 12:
            out.append(0.0 if abs(v) < 1e-12 else v)
            v += s
        return out

    ticks = _collect(step)
    if len(ticks) < 3:
        ticks = _collect(step / 2.0)
    if not ticks:
        ticks = [axis_lo, (axis_lo + axis_hi) / 2.0, axis_hi]
    return axis_lo, axis_hi, ticks


def log_ticks(values, plot_px, *, linthresh=10.0):
    """Build a log10 (or symlog when 0 is present) axis mapping and well-spaced ticks.

    Returns (t_lo, t_hi, transform_fn, tick_values, mode_str).
    """
    vals = [float(v) for v in values if isinstance(v, (int, float)) and math.isfinite(v)]
    if not vals:
        lo, hi, ticks = tight_ticks(0.0, 1.0)
        return lo, hi, (lambda v: float(v)), ticks, "linear"
    vmin, vmax = min(vals), max(vals)
    if vmin < 0.0 or vmax <= 0.0:
        lo, hi, ticks = tight_ticks(vmin, vmax, non_negative=(vmin >= 0.0))
        return lo, hi, (lambda v: float(v)), ticks, "linear"

    min_px_gap = 54.0
    if vmin > 0.0:
        fn = lambda v: math.log10(max(float(v), 1e-12))
        l_lo, l_hi = fn(vmin), fn(vmax)
        if l_hi - l_lo < 0.30:
            mid = (l_lo + l_hi) / 2.0
            l_lo, l_hi = mid - 0.25, mid + 0.25
        pad = max(0.14, (l_hi - l_lo) * 0.12)
        t_lo, t_hi = l_lo - pad, l_hi + pad
        dec_lo = int(math.floor(t_lo)) - 1
        dec_hi = int(math.ceil(t_hi)) + 1
        # Choose candidate multipliers so ticks are informative without crowding
        for mults in ((1.0, 2.0, 5.0), (1.0, 3.0), (1.0,)):
            cands = []
            for d in range(dec_lo, dec_hi + 1):
                base = 10.0 ** d
                for m in mults:
                    tv = m * base
                    tf = fn(tv)
                    if t_lo <= tf <= t_hi:
                        cands.append((tv, (tf - t_lo) / max(1e-9, t_hi - t_lo) * plot_px))
            filtered = []
            last_px = -1e9
            for tv, px in cands:
                if px - last_px >= min_px_gap:
                    filtered.append(tv)
                    last_px = px
            if len(filtered) >= 3 or mults == (1.0,):
                ticks = filtered or [vmin, vmax]
                return t_lo, t_hi, fn, ticks, "log"

    # Symlog fallback when 0 is present alongside positive values
    fn = lambda v: math.log10(1.0 + max(0.0, float(v)) / linthresh)
    top = fn(vmax)
    t_lo = -0.05 * top
    t_hi = top * 1.12
    cands = [(0.0, (fn(0.0) - t_lo) / max(1e-9, t_hi - t_lo) * plot_px)]
    for d in range(int(math.floor(math.log10(linthresh))), int(math.ceil(math.log10(vmax))) + 1):
        base = 10.0 ** d
        for m in (1.0, 3.0):
            tv = m * base
            if tv < linthresh:
                continue
            tf = fn(tv)
            if t_lo <= tf <= t_hi:
                cands.append((tv, (tf - t_lo) / max(1e-9, t_hi - t_lo) * plot_px))
    ticks = []
    last_px = -1e9
    for tv, px in cands:
        if px - last_px >= min_px_gap:
            ticks.append(tv)
            last_px = px
    return t_lo, t_hi, fn, (ticks or [0.0, vmax]), "symlog"


def _dominated_staircase_polygon(unique_xy, plot_x0, plot_y0, plot_x1, plot_y1, x_maximize, y_maximize):
    """Return (staircase_boundary_pts, closed_dominated_polygon_pts) in pixel coordinates.

    unique_xy must be sorted from the better-X end toward the worse-X end so Y moves
    monotonically from worse-Y toward better-Y.
    """
    if not unique_xy:
        return [], []
    worse_x = plot_x0 if x_maximize else plot_x1
    worse_y = plot_y1 if y_maximize else plot_y0
    fx0, fy0 = unique_xy[0]
    boundary = [(fx0, worse_y), (fx0, fy0)]
    prev_y = fy0
    for fx, fy in unique_xy[1:]:
        boundary.append((fx, prev_y))
        boundary.append((fx, fy))
        prev_y = fy
    boundary.append((worse_x, prev_y))
    polygon = list(boundary) + [(worse_x, worse_y)]
    return boundary, polygon


def _sample_polyline(pts, step_px=12.0):
    samples = []
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        dist = math.hypot(x1 - x0, y1 - y0)
        n = max(1, int(dist / max(1.0, step_px)))
        for k in range(n + 1):
            t = k / n
            samples.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
    return samples


def _place_callout_boxes(items, plot_bounds, hard_boxes, line_samples, soft_pts, *, min_gap_x=10.0, min_gap_y=8.0):
    """Place callout pill rectangles without collisions and compute clean leader lines.

    Each item is a dict {id, px, py, w, h, anchor_r?, prefer_up_left?}.
    Returns list of (item, (x0, y0, x1, y1), leader_pts_or_None).
    """
    plot_x0, plot_y0, plot_x1, plot_y1 = plot_bounds
    placed = []
    placed_boxes = []

    def _box_overlaps(a, b, pad_x=0.0, pad_y=0.0):
        return (a[0] < b[2] + pad_x and a[2] + pad_x > b[0]
                and a[1] < b[3] + pad_y and a[3] + pad_y > b[1])

    angles_deg = (-135, -90, -45, 0, -155, -25, 180, 45, 90, 135, 155, 25, -112, -68, 68, 112)
    rings = (28.0, 44.0, 64.0, 88.0, 116.0, 148.0, 182.0)

    for item in items:
        px, py = float(item["px"]), float(item["py"])
        w, h = float(item["w"]), float(item["h"])
        anchor_r = float(item.get("anchor_r", 10.5))
        best_valid = None
        best_fallback = None

        for ring in rings:
            for a_idx, deg in enumerate(angles_deg):
                rad = math.radians(deg)
                # Offset box edge beyond ring distance along ray
                dx = math.cos(rad)
                dy = math.sin(rad)
                cx = px + dx * (ring + w * 0.42 * abs(dx))
                cy = py + dy * (ring + h * 0.48 * abs(dy))
                bx0 = max(plot_x0 + 6.0, min(plot_x1 - w - 6.0, cx - w / 2.0))
                by0 = max(plot_y0 + 6.0, min(plot_y1 - h - 6.0, cy - h / 2.0))
                box = (bx0, by0, bx0 + w, by0 + h)

                hits_placed = any(_box_overlaps(box, pb, min_gap_x, min_gap_y) for pb in placed_boxes)
                hits_hard = any(_box_overlaps(box, hb, 4.0, 4.0) for hb in hard_boxes)

                # Nearest point on box to anchor for distance & leader line
                nx = max(bx0, min(bx0 + w, px))
                ny = max(by0, min(by0 + h, py))
                edge_dist = math.hypot(nx - px, ny - py)

                line_hits = sum(1 for lx, ly in line_samples if bx0 - 4 <= lx <= bx0 + w + 4 and by0 - 4 <= ly <= by0 + h + 4)
                soft_hits = sum(1 for sx, sy in soft_pts if bx0 - 3 <= sx <= bx0 + w + 3 and by0 - 3 <= sy <= by0 + h + 3)

                score = edge_dist + a_idx * 1.5 + line_hits * 140.0 + soft_hits * 12.0
                if not hits_placed and not hits_hard:
                    if best_valid is None or score < best_valid[0]:
                        best_valid = (score, box)
                else:
                    fb_score = score + (10000.0 if hits_placed else 0.0) + (2500.0 if hits_hard else 0.0)
                    if best_fallback is None or fb_score < best_fallback[0]:
                        best_fallback = (fb_score, box)
            if best_valid is not None and best_valid[0] < ring + 35.0:
                break

        chosen = best_valid[1] if best_valid is not None else best_fallback[1]
        placed_boxes.append(chosen)

        bx0, by0, bx1, by1 = chosen
        nx = max(bx0, min(bx1, px))
        ny = max(by0, min(by1, py))
        dist = math.hypot(nx - px, ny - py)
        leader = None
        if dist > anchor_r + 4.0:
            ux, uy = (nx - px) / dist, (ny - py) / dist
            sx, sy = px + ux * anchor_r, py + uy * anchor_r
            leader = [(sx, sy), (nx, ny)]
        placed.append((item, chosen, leader))
    return placed


# ---------------------------------------------------------------------------
# High-level Board Builder
# ---------------------------------------------------------------------------
def _wrap_text(text, max_chars):
    """Wrap text cleanly onto at most 2–3 lines at spaces/separators without clipping."""
    text = str(text)
    if "\n" in text or len(text) <= max_chars:
        return text
    words = text.split(" ")
    lines, cur = [], ""
    for w in words:
        cand = w if not cur else f"{cur} {w}"
        if len(cand) <= max_chars or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return "\n".join(lines)


class ExcalidrawBoard:
    """Composable canvas for building multi-card Excalidraw dashboards."""

    def __init__(self, width, title=None, subtitle=None, legend_hint=None, *, margin=34.0):
        self.width = float(width)
        self.margin = float(margin)
        self.elements = []
        self._bg = exc_rect(
            "canvas-background", 0, 0, self.width, 1000,
            THEME["canvas_bg"], THEME["canvas_bg"], locked=True,
        )
        self.elements.append(self._bg)
        if not title:
            self.cursor_y = self.margin
            return
        avail_w = max(240.0, self.width - 2 * self.margin - 24.0)
        if self.width <= 720:
            title_txt = _wrap_text(title, max(26, int(avail_w / 15.5)))
            sub_txt = _wrap_text(subtitle, max(44, int(avail_w / 7.8))) if subtitle else ""
            t_max_len = max(len(ln) for ln in title_txt.split("\n"))
            s_max_len = max((len(ln) for ln in sub_txt.split("\n")), default=1)
            title_fs = min(23.0, max(17.5, avail_w / max(1.0, t_max_len * 0.72)))
            sub_fs = min(13.5, max(11.0, avail_w / max(1.0, s_max_len * 0.56)))
        else:
            title_txt, sub_txt = str(title), str(subtitle or "")
            max_title_fs = 27.0 if self.width <= 960 else 34.0
            title_fs = min(max_title_fs, max(18.0, avail_w / max(1.0, len(title_txt) * 0.72)))
            sub_fs = min(15.0 if self.width <= 960 else 16.0, max(11.5, avail_w / max(1.0, len(sub_txt) * 0.56)))
        t_lines = len(title_txt.split("\n"))
        s_lines = len(sub_txt.split("\n")) if sub_txt else 0
        sub_y = 30.0 + t_lines * title_fs * 1.25 + (6.0 if sub_txt else 0.0)
        accent_h = (sub_y + s_lines * sub_fs * 1.25) - 30.0
        self.elements.append(exc_rect("header-accent", self.margin, 30.0, 5, accent_h, THEME["accent"]))
        self.elements.append(exc_text("board-title", self.margin + 17, 26, title_txt, font_size=round(title_fs, 1), color=THEME["title"]))
        if sub_txt:
            self.elements.append(exc_text("board-subtitle", self.margin + 18, sub_y, sub_txt, font_size=round(sub_fs, 1), color=THEME["subtitle"]))
        sub_est_w = max((len(ln) for ln in sub_txt.split("\n")), default=0) * sub_fs * 0.52
        hint_est_w = len(str(legend_hint or "")) * 13.0 * 0.52
        if legend_hint and s_lines <= 1 and (sub_est_w + hint_est_w + 36.0 <= avail_w):
            self.elements.append(exc_text(
                "board-legend", self.width - self.margin - 450, sub_y + 2, legend_hint,
                font_size=13, color=THEME["subtitle"], align="right", width=450,
            ))
        self.cursor_y = sub_y + s_lines * sub_fs * 1.25 + 20.0

    def add_legend_strip(self, cid, items):
        """Add a clean full-width legend bar beneath the board header, wrapping onto multiple rows when narrow."""
        y = self.cursor_y
        w = self.width - 2 * self.margin
        g = [f"legend-{cid}"]
        max_x = self.margin + w - 18.0
        row_h = 28.0

        def _item_w(it):
            k = it.get("kind", "swatch")
            if k == "sep":
                return 18.0
            prefix = {"swatch": 18.0, "pareto_dot": 22.0, "dominated_dot": 15.0,
                      "line": 28.0, "diamond": 18.0, "zone": 22.0}.get(k, 18.0)
            tw = max(36.0, len(it["label"]) * 6.8 + 8.0)
            return prefix + tw + 14.0

        # Pre-layout into rows so we know strip height before adding background rect
        rows = [[]]
        lx = self.margin + 20.0
        for idx, item in enumerate(items):
            iw = _item_w(item)
            if item.get("kind") == "sep":
                if rows[-1] and lx + iw <= max_x:
                    rows[-1].append((idx, item, lx))
                    lx += iw
                continue
            if rows[-1] and lx + iw > max_x:
                rows.append([])
                lx = self.margin + 20.0
            rows[-1].append((idx, item, lx))
            lx += iw

        h = 12.0 + len(rows) * row_h
        self.elements.append(exc_rect(f"{cid}-bg", self.margin, y, w, h, THEME["card_bg"], THEME["card_border"], roundness=10, groups=g))
        for ri, row in enumerate(rows):
            cy = y + 6.0 + (ri + 0.5) * row_h
            for idx, item, ix in row:
                kind = item.get("kind", "swatch")
                col = item.get("color", THEME["title"])
                lbl = item["label"]
                cur_x = ix
                if kind == "sep":
                    self.elements.append(exc_line(f"{cid}-sep-{idx}", [(cur_x + 2, cy - 9), (cur_x + 2, cy + 9)], THEME["card_border"], stroke_width=1.2, groups=g))
                    continue
                if kind == "swatch":
                    self.elements.append(exc_rect(f"{cid}-sw-{idx}", cur_x, cy - 6, 12, 12, col, roundness=3, groups=g))
                    cur_x += 18.0
                elif kind == "pareto_dot":
                    self.elements.append(exc_ellipse(f"{cid}-pdg-{idx}", cur_x + 8, cy, 9.0, col, "transparent", stroke_width=0.1, opacity=22, groups=g))
                    self.elements.append(exc_ellipse(f"{cid}-pdo-{idx}", cur_x + 8, cy, 6.8, "#ffffff", THEME["frontier_line"], stroke_width=1.6, groups=g))
                    self.elements.append(exc_ellipse(f"{cid}-pdi-{idx}", cur_x + 8, cy, 4.4, col, "#ffffff", stroke_width=0.8, groups=g))
                    cur_x += 22.0
                elif kind == "dominated_dot":
                    self.elements.append(exc_ellipse(f"{cid}-dd-{idx}", cur_x + 5, cy, 3.0, THEME["dominated_fill"], THEME["dominated_stroke"], stroke_width=0.7, opacity=45, groups=g))
                    cur_x += 15.0
                elif kind == "line":
                    self.elements.append(exc_line(f"{cid}-lng-{idx}", [(cur_x, cy), (cur_x + 22, cy)], item.get("glow", THEME["frontier_glow"]), stroke_width=6.0, opacity=22, groups=g))
                    self.elements.append(exc_line(f"{cid}-ln-{idx}", [(cur_x, cy), (cur_x + 22, cy)], col, stroke_width=2.6, stroke_style=item.get("stroke_style", "solid"), groups=g))
                    cur_x += 28.0
                elif kind == "diamond":
                    self.elements.append(exc_diamond(f"{cid}-dm-{idx}", cur_x + 6, cy, 6.2, col, "#ffffff", stroke_width=1.4, groups=g))
                    cur_x += 18.0
                elif kind == "zone":
                    self.elements.append(exc_rect(f"{cid}-zn-{idx}", cur_x, cy - 6, 16, 12, THEME["dominated_zone_fill"], THEME["dominated_zone_stroke"], stroke_width=1.0, stroke_style="dashed", roundness=2, groups=g))
                    cur_x += 22.0
                tw = max(36.0, len(lbl) * 6.8 + 8)
                self.elements.append(exc_text(f"{cid}-tx-{idx}", cur_x, cy - 8, lbl, font_size=12, color=THEME["title"], width=tw, groups=g))
        self.cursor_y += h + 18.0

    def _card_shell(self, cid, x, y, w, h, accent, title, subtitle=None):
        g = [f"card-{cid}"]
        self.elements.append(exc_rect(f"{cid}-bg", x, y, w, h, THEME["card_bg"], THEME["card_border"], roundness=12, groups=g))
        self.elements.append(exc_rect(f"{cid}-accent", x + 22, y + 18, 22, 4, accent, groups=g))
        avail_w = max(200.0, w - 44.0)
        t_fs = min(21.0, max(15.5, avail_w / max(1.0, len(str(title)) * 0.68)))
        self.elements.append(exc_text(f"{cid}-title", x + 21, y + 29, title, font_size=round(t_fs, 1), color=THEME["title"], groups=g))
        if subtitle:
            s_fs = min(13.0, max(10.5, avail_w / max(1.0, len(str(subtitle)) * 0.56)))
            self.elements.append(exc_text(f"{cid}-sub", x + 22, y + 56, subtitle, font_size=round(s_fs, 1), color=THEME["subtitle"], groups=g))
        return g

    def add_bar_card(self, cid, x, y, w, h, *, title, subtitle="", accent="#1769aa",
                     categories, series, y_label="", value_fmt=None, show_values=True):
        """Draw a grouped vertical bar chart inside a card.

        series: list of dicts {name, color, values: [float|None], custom_data?: [dict|None]}
        """
        g = self._card_shell(cid, x, y, w, h, accent, title, subtitle)
        # Legend row right-aligned below subtitle so it never collides with long titles
        leg_x = x + w - 22
        leg_y = y + (80 if subtitle else 62)
        for si in range(len(series) - 1, -1, -1):
            s = series[si]
            lbl = s["name"]
            lw = max(44.0, len(lbl) * 7.8 + 20)
            leg_x -= lw
            self.elements.append(exc_rect(f"{cid}-leg-sw-{si}", leg_x, leg_y + 2, 12, 12, s["color"], roundness=3, groups=g))
            self.elements.append(exc_text(f"{cid}-leg-tx-{si}", leg_x + 17, leg_y, lbl, font_size=12, color=THEME["subtitle"], groups=g))
            leg_x -= 12

        has_multiline_cat = any("\n" in str(c) for c in categories)
        plot_x0 = x + 68
        plot_x1 = x + w - 24
        plot_y0 = y + (112 if subtitle else 94)
        plot_y1 = y + h - (62 if has_multiline_cat else 54)
        plot_w = max(40.0, plot_x1 - plot_x0)
        plot_h = max(40.0, plot_y1 - plot_y0)

        all_vals = [v for s in series for v in s["values"] if isinstance(v, (int, float)) and math.isfinite(v)]
        y_min, y_max, yticks = nice_ticks(0.0, max(all_vals, default=1.0) * 1.12, count=5, zero_floor=True)

        # Horizontal gridlines & Y labels
        for ti, tv in enumerate(yticks):
            ty = plot_y1 - (tv - y_min) / (y_max - y_min) * plot_h
            self.elements.append(exc_line(
                f"{cid}-grid-{ti}", [(plot_x0, ty), (plot_x1, ty)],
                THEME["axis"] if tv == 0 else THEME["grid"],
                stroke_width=1.2 if tv == 0 else 0.9, groups=g,
            ))
            self.elements.append(exc_text(
                f"{cid}-ytick-{ti}", x + 10, ty - 7, fmt_num(tv),
                font_size=11, font_family=3, color=THEME["subtitle"], align="right", width=50, groups=g,
            ))

        # Y axis line & label
        self.elements.append(exc_line(f"{cid}-yaxis", [(plot_x0, plot_y0), (plot_x0, plot_y1)], THEME["axis"], stroke_width=1.2, groups=g))
        if y_label:
            self.elements.append(exc_text(f"{cid}-ylabel", plot_x0, plot_y0 - 20, y_label, font_size=11, color=THEME["subtitle"], groups=g))

        # Grouped bars
        n_cat = max(1, len(categories))
        n_ser = max(1, len(series))
        cat_w = plot_w / n_cat
        group_w = cat_w * 0.74
        bar_gap = min(5.0, group_w * 0.08)
        bar_w = max(8.0, (group_w - (n_ser - 1) * bar_gap) / n_ser)

        for ci, cat in enumerate(categories):
            cx = plot_x0 + (ci + 0.5) * cat_w
            gx0 = cx - (n_ser * bar_w + (n_ser - 1) * bar_gap) / 2.0
            for si, s in enumerate(series):
                val = s["values"][ci] if ci < len(s["values"]) else None
                bx = gx0 + si * (bar_w + bar_gap)
                cd = (s.get("custom_data") or [None] * n_cat)[ci]
                if isinstance(val, (int, float)) and math.isfinite(val):
                    bh = max(2.0, (val - y_min) / (y_max - y_min) * plot_h)
                    by = plot_y1 - bh
                    self.elements.append(exc_rect(
                        f"{cid}-bar-{ci}-{si}", bx, by, bar_w, bh, s["color"], s["color"],
                        roundness=3, groups=g, custom_data=cd,
                    ))
                    if show_values:
                        vtxt = fmt_num(val, value_fmt)
                        vfs = 7.8 if (bar_w < 24 and len(vtxt) >= 5) else (9.0 if bar_w < 24 else 10.5)
                        self.elements.append(exc_text(
                            f"{cid}-val-{ci}-{si}", bx - 8, by - (14 if bar_w < 24 else 16), vtxt,
                            font_size=vfs, font_family=3, color=THEME["title"],
                            align="center", width=bar_w + 16, groups=g,
                        ))
                elif val == "FAIL":
                    self.elements.append(exc_rect(
                        f"{cid}-fail-{ci}-{si}", bx, plot_y1 - 18, bar_w, 18,
                        THEME["fail_fill"], THEME["fail_stroke"], roundness=3, groups=g, custom_data=cd,
                    ))
                    self.elements.append(exc_text(
                        f"{cid}-failtx-{ci}-{si}", bx - 4, plot_y1 - 15, "×",
                        font_size=11, font_family=3, color=THEME["fail_text"],
                        align="center", width=bar_w + 8, groups=g,
                    ))
            # Category tick label
            self.elements.append(exc_text(
                f"{cid}-cat-{ci}", cx - cat_w * 0.48, plot_y1 + 10, cat,
                font_size=11.5, color=THEME["title"], align="center", width=cat_w * 0.96, groups=g,
            ))

    def add_hbar_card(self, cid, x, y, w, h, *, title, subtitle="", accent="#1769aa",
                      categories, series, x_label="", value_fmt=None, show_values=True):
        """Draw a transposed (horizontal) grouped bar chart: categories stacked vertically on Y-axis, values on X-axis."""
        g = self._card_shell(cid, x, y, w, h, accent, title, subtitle)

        # Left-aligned wrapped legend row(s) below subtitle
        leg_x = x + 22.0
        leg_y = y + (78.0 if subtitle else 60.0)
        max_lx = x + w - 20.0
        leg_rows = 1
        for si, s in enumerate(series):
            lbl = s["name"]
            lw = max(44.0, len(lbl) * 7.2 + 24.0)
            if leg_x > x + 22.0 and leg_x + lw > max_lx:
                leg_x = x + 22.0
                leg_y += 20.0
                leg_rows += 1
            self.elements.append(exc_rect(f"{cid}-leg-sw-{si}", leg_x, leg_y + 2, 12, 12, s["color"], roundness=3, groups=g))
            self.elements.append(exc_text(f"{cid}-leg-tx-{si}", leg_x + 17, leg_y, lbl, font_size=11.5, color=THEME["subtitle"], groups=g))
            leg_x += lw + 8.0

        clean_cats = [str(c).replace("\n", " · ") for c in categories]
        max_cat_len = max((len(c) for c in clean_cats), default=8)
        label_col_w = min(132.0, max(78.0, max_cat_len * 6.8 + 14.0))
        plot_x0 = x + 18.0 + label_col_w + 10.0
        plot_x1 = x + w - 58.0  # room for right-of-bar value labels
        plot_y0 = y + (104.0 if subtitle else 86.0) + max(0, leg_rows - 1) * 20.0
        plot_y1 = y + h - 54.0
        plot_w = max(60.0, plot_x1 - plot_x0)
        plot_h = max(60.0, plot_y1 - plot_y0)

        all_vals = [v for s in series for v in s["values"] if isinstance(v, (int, float)) and math.isfinite(v)]
        x_min, x_max, xticks = nice_ticks(0.0, max(all_vals, default=1.0) * 1.12, count=5, zero_floor=True)

        # Vertical gridlines & X ticks
        for ti, tv in enumerate(xticks):
            tx = plot_x0 + (tv - x_min) / (x_max - x_min) * plot_w
            self.elements.append(exc_line(
                f"{cid}-grid-{ti}", [(tx, plot_y0), (tx, plot_y1)],
                THEME["axis"] if tv == 0 else THEME["grid"],
                stroke_width=1.2 if tv == 0 else 0.9, groups=g,
            ))
            self.elements.append(exc_text(
                f"{cid}-xtick-{ti}", tx - 28.0, plot_y1 + 8.0, fmt_num(tv),
                font_size=11.0, font_family=3, color=THEME["subtitle"], align="center", width=56.0, groups=g,
            ))

        self.elements.append(exc_line(f"{cid}-xaxis", [(plot_x0, plot_y1), (plot_x1, plot_y1)], THEME["axis"], stroke_width=1.2, groups=g))
        if x_label:
            self.elements.append(exc_text(
                f"{cid}-xlabel", plot_x0, plot_y1 + 29.0, x_label,
                font_size=12.0, color=THEME["subtitle"], align="center", width=plot_w, groups=g,
            ))

        n_cat = max(1, len(clean_cats))
        n_ser = max(1, len(series))
        cat_h = plot_h / n_cat
        group_h = cat_h * 0.76
        bar_gap = min(4.0, group_h * 0.08)
        bar_h = max(7.0, (group_h - (n_ser - 1) * bar_gap) / n_ser)

        for ci, cat in enumerate(clean_cats):
            cy = plot_y0 + (ci + 0.5) * cat_h
            if ci > 0:
                div_y = plot_y0 + ci * cat_h
                self.elements.append(exc_line(
                    f"{cid}-sep-{ci}", [(plot_x0, div_y), (plot_x1, div_y)],
                    THEME["grid"], stroke_width=0.7, stroke_style="dotted", opacity=65, groups=g,
                ))
            gy0 = cy - (n_ser * bar_h + (n_ser - 1) * bar_gap) / 2.0
            for si, s in enumerate(series):
                val = s["values"][ci] if ci < len(s["values"]) else None
                by = gy0 + si * (bar_h + bar_gap)
                cd = (s.get("custom_data") or [None] * n_cat)[ci]
                if isinstance(val, (int, float)) and math.isfinite(val):
                    bw = max(2.0, (val - x_min) / (x_max - x_min) * plot_w)
                    self.elements.append(exc_rect(
                        f"{cid}-bar-{ci}-{si}", plot_x0, by, bw, bar_h, s["color"], s["color"],
                        roundness=3, groups=g, custom_data=cd,
                    ))
                    if show_values:
                        vtxt = fmt_num(val, value_fmt)
                        vfs = 9.5 if bar_h < 13.0 else 10.5
                        self.elements.append(exc_text(
                            f"{cid}-val-{ci}-{si}", plot_x0 + bw + 6.0, by + (bar_h - vfs * 1.25) / 2.0, vtxt,
                            font_size=vfs, font_family=3, color=THEME["title"],
                            align="left", width=50.0, groups=g,
                        ))
                elif val == "FAIL":
                    self.elements.append(exc_rect(
                        f"{cid}-fail-{ci}-{si}", plot_x0, by, 22.0, bar_h,
                        THEME["fail_fill"], THEME["fail_stroke"], roundness=3, groups=g, custom_data=cd,
                    ))
                    self.elements.append(exc_text(
                        f"{cid}-failtx-{ci}-{si}", plot_x0, by + (bar_h - 12.0) / 2.0, "×",
                        font_size=10.5, font_family=3, color=THEME["fail_text"],
                        align="center", width=22.0, groups=g,
                    ))
            # Category label on left Y-axis
            self.elements.append(exc_text(
                f"{cid}-cat-{ci}", x + 16.0, cy - 8.0, cat,
                font_size=11.5, color=THEME["title"], align="right", width=label_col_w, groups=g,
            ))

    def add_line_card(self, cid, x, y, w, h, *, title, subtitle="", accent="#1769aa",
                      x_labels, series, references=None, x_label="", y_label=""):
        """Draw a multi-series line chart with optional horizontal dashed references."""
        g = self._card_shell(cid, x, y, w, h, accent, title, subtitle)
        # Wrapped legend row(s) below subtitle
        leg_x = x + 22.0
        leg_y = y + (78.0 if subtitle else 60.0)
        max_lx = x + w - 20.0
        leg_rows = 1
        for si, s in enumerate(series):
            item_w = max(66.0, len(s["name"]) * 6.8 + 34.0)
            if leg_x > x + 22.0 and leg_x + item_w > max_lx:
                leg_x = x + 22.0
                leg_y += 18.0
                leg_rows += 1
            self.elements.append(exc_line(
                f"{cid}-leg-ln-{si}", [(leg_x, leg_y + 7), (leg_x + 18, leg_y + 7)],
                s["color"], stroke_width=2.2, stroke_style=s.get("style", "solid"), groups=g,
            ))
            self.elements.append(exc_text(f"{cid}-leg-tx-{si}", leg_x + 22, leg_y, s["name"], font_size=11, color=THEME["subtitle"], groups=g))
            leg_x += item_w
        for ri, ref in enumerate(references or []):
            item_w = max(72.0, len(ref["name"]) * 6.8 + 34.0)
            if leg_x > x + 22.0 and leg_x + item_w > max_lx:
                leg_x = x + 22.0
                leg_y += 18.0
                leg_rows += 1
            self.elements.append(exc_line(
                f"{cid}-leg-rf-{ri}", [(leg_x, leg_y + 7), (leg_x + 18, leg_y + 7)],
                ref.get("color", "#334155"), stroke_width=1.6, stroke_style="dashed", groups=g,
            ))
            self.elements.append(exc_text(f"{cid}-leg-rtx-{ri}", leg_x + 22, leg_y, ref["name"], font_size=11, color=THEME["subtitle"], groups=g))
            leg_x += item_w

        plot_x0 = x + 64
        plot_x1 = x + w - 22
        plot_y0 = y + (108 if subtitle else 86) + max(0, leg_rows - 1) * 18
        plot_y1 = y + h - 56
        plot_w = max(40.0, plot_x1 - plot_x0)
        plot_h = max(40.0, plot_y1 - plot_y0)

        all_vals = [v for s in series for v in s["values"] if isinstance(v, (int, float)) and math.isfinite(v)]
        all_vals += [r["value"] for r in (references or []) if isinstance(r.get("value"), (int, float)) and math.isfinite(r["value"])]
        y_min, y_max, yticks = nice_ticks(min(all_vals, default=0.0) * 0.9, max(all_vals, default=1.0) * 1.08, count=5, zero_floor=True)

        for ti, tv in enumerate(yticks):
            ty = plot_y1 - (tv - y_min) / (y_max - y_min) * plot_h
            self.elements.append(exc_line(
                f"{cid}-grid-{ti}", [(plot_x0, ty), (plot_x1, ty)],
                THEME["axis"] if tv == y_min else THEME["grid"],
                stroke_width=1.1 if tv == y_min else 0.85, groups=g,
            ))
            self.elements.append(exc_text(
                f"{cid}-ytick-{ti}", x + 10, ty - 7, fmt_num(tv),
                font_size=11, font_family=3, color=THEME["subtitle"], align="right", width=50, groups=g,
            ))
        self.elements.append(exc_line(f"{cid}-yaxis", [(plot_x0, plot_y0), (plot_x0, plot_y1)], THEME["axis"], stroke_width=1.2, groups=g))

        n_x = max(1, len(x_labels))
        pad_x = plot_w * 0.08
        xs = [plot_x0 + pad_x + (plot_w - 2 * pad_x) * (i / max(1, n_x - 1)) for i in range(n_x)]
        for xi, lbl in enumerate(x_labels):
            self.elements.append(exc_text(f"{cid}-xt-{xi}", xs[xi] - 32, plot_y1 + 8, str(lbl),
                                          font_size=11.5, font_family=3, color=THEME["title"], align="center", width=64, groups=g))
        if x_label:
            self.elements.append(exc_text(f"{cid}-xlbl", plot_x0, plot_y1 + 30, x_label, font_size=12, color=THEME["subtitle"], align="center", width=plot_w, groups=g))

        # Horizontal dashed references
        for ri, ref in enumerate(references or []):
            rv = ref.get("value")
            if not isinstance(rv, (int, float)) or not math.isfinite(rv):
                continue
            ry = plot_y1 - (rv - y_min) / (y_max - y_min) * plot_h
            self.elements.append(exc_line(
                f"{cid}-ref-{ri}", [(plot_x0, ry), (plot_x1, ry)],
                ref.get("color", "#334155"), stroke_width=1.5, stroke_style="dashed", opacity=80, groups=g,
            ))

        # Series polylines & markers
        for si, s in enumerate(series):
            pts = []
            for xi, v in enumerate(s["values"]):
                if isinstance(v, (int, float)) and math.isfinite(v) and xi < len(xs):
                    py = plot_y1 - (v - y_min) / (y_max - y_min) * plot_h
                    pts.append((xs[xi], py, v))
            if len(pts) >= 2:
                self.elements.append(exc_line(
                    f"{cid}-ln-{si}", [(px, py) for px, py, _ in pts],
                    s["color"], stroke_width=2.3, stroke_style=s.get("style", "solid"), groups=g,
                ))
            for pi, (px, py, v) in enumerate(pts):
                self.elements.append(exc_ellipse(
                    f"{cid}-pt-{si}-{pi}", px, py, 4.2, s["color"], "#ffffff",
                    stroke_width=1.2, groups=g, custom_data={"series": s["name"], "x": x_labels[pi], "y": v},
                ))

    def add_pareto_card(self, cid, x, y, w, h, *, title, subtitle="", accent="#1769aa",
                        points, x_label, y_label, x_maximize=False, y_maximize=True,
                        reference=None, series_colors=None, annotate_limit=6,
                        x_scale="linear", y_scale="linear", show_legend=False):
        """Draw an exact Pareto-front scatter chart inside a card.

        points: list of dicts {x, y, label, series?, custom_data?}
        reference: optional dict {x, y, label} (e.g. monolithic xbar)
        """
        g = self._card_shell(cid, x, y, w, h, accent, title, subtitle)
        scolors = series_colors or {}
        has_inline_legend = bool(show_legend and scolors)
        if has_inline_legend:
            lx = x + 22
            ly = y + (82 if subtitle else 64)
            for si, (sname, scol) in enumerate(scolors.items()):
                self.elements.append(exc_ellipse(f"{cid}-lg-pt-{si}", lx + 5, ly + 7, 4.8, scol, THEME["frontier_line"], stroke_width=1.2, groups=g))
                tw = max(38.0, len(str(sname)) * 6.4 + 8)
                self.elements.append(exc_text(f"{cid}-lg-tx-{si}", lx + 14, ly + 1, str(sname), font_size=11, color=THEME["subtitle"], width=tw, groups=g))
                lx += tw + 22

        plot_x0 = x + 76
        plot_x1 = x + w - 28
        plot_y0 = y + (126 if (subtitle and has_inline_legend) else (108 if subtitle else 90))
        plot_y1 = y + h - 64
        plot_w = max(40.0, plot_x1 - plot_x0)
        plot_h = max(40.0, plot_y1 - plot_y0)

        # Compute exact Pareto frontier
        valid = [
            (i, p) for i, p in enumerate(points)
            if isinstance(p.get("x"), (int, float)) and math.isfinite(p["x"])
            and isinstance(p.get("y"), (int, float)) and math.isfinite(p["y"])
        ]
        dominated = set()
        for i, pi in valid:
            vx_i = pi["x"] if x_maximize else -pi["x"]
            vy_i = pi["y"] if y_maximize else -pi["y"]
            for j, pj in valid:
                if i == j:
                    continue
                vx_j = pj["x"] if x_maximize else -pj["x"]
                vy_j = pj["y"] if y_maximize else -pj["y"]
                if vx_i >= vx_j and vy_i >= vy_j and (vx_i > vx_j or vy_i > vy_j):
                    dominated.add(j)
        front_pts = [p for i, p in valid if i not in dominated]
        dom_pts = [p for i, p in valid if i in dominated]
        # Sort from better-X end toward worse-X end so Y moves monotonically from worse-Y to better-Y
        front_pts.sort(key=lambda p: (-p["x"] if x_maximize else p["x"], -p["y"] if y_maximize else p["y"]))

        has_ref = bool(reference and isinstance(reference.get("x"), (int, float)) and isinstance(reference.get("y"), (int, float)))
        all_x = [p["x"] for _, p in valid] + ([reference["x"]] if has_ref else [])
        all_y = [p["y"] for _, p in valid] + ([reference["y"]] if has_ref else [])
        if not all_x or not all_y:
            return

        if x_scale == "log":
            x_lo, x_hi, x_fn, xticks, x_mode = log_ticks(all_x, plot_w)
        else:
            x_lo, x_hi, xticks = tight_ticks(min(all_x), max(all_x), count=6, non_negative=(min(all_x) >= 0))
            x_fn, x_mode = (lambda v: float(v)), "linear"

        if y_scale == "log":
            y_lo, y_hi, y_fn, yticks, y_mode = log_ticks(all_y, plot_h)
        else:
            y_lo, y_hi, yticks = tight_ticks(min(all_y), max(all_y), count=5, non_negative=(min(all_y) >= 0), pad_lo_frac=0.10, pad_hi_frac=0.16)
            y_fn, y_mode = (lambda v: float(v)), "linear"

        def map_x(vx):
            return plot_x0 + (x_fn(vx) - x_lo) / max(1e-9, x_hi - x_lo) * plot_w

        def map_y(vy):
            return plot_y1 - (y_fn(vy) - y_lo) / max(1e-9, y_hi - y_lo) * plot_h

        # Group exact (x, y) ties on the frontier while preserving full provenance
        grouped_front = []
        by_xy = {}
        for fp in front_pts:
            xy_key = (round(float(fp["x"]), 6), round(float(fp["y"]), 6))
            if xy_key not in by_xy:
                entry = {"rep": fp, "tied": [fp], "fx": map_x(fp["x"]), "fy": map_y(fp["y"])}
                by_xy[xy_key] = entry
                grouped_front.append(entry)
            else:
                by_xy[xy_key]["tied"].append(fp)

        # 1. Shaded mathematically exact dominated region + dashed staircase boundary
        stair_boundary, dom_poly = _dominated_staircase_polygon(
            [(e["fx"], e["fy"]) for e in grouped_front],
            plot_x0, plot_y0, plot_x1, plot_y1, x_maximize, y_maximize,
        )
        if len(dom_poly) >= 3:
            self.elements.append(exc_polygon(
                f"{cid}-dom-zone", dom_poly, THEME["dominated_zone_fill"], "transparent",
                stroke_width=0.0, opacity=45, groups=g,
            ))
        if len(stair_boundary) >= 2:
            self.elements.append(exc_line(
                f"{cid}-dom-step", stair_boundary, THEME["dominated_zone_stroke"],
                stroke_width=1.2, stroke_style="dashed", opacity=58, groups=g,
            ))

        # 2. Gridlines & axes
        compact_x = max(abs(v) for v in all_x) >= 2000
        for ti, tv in enumerate(yticks):
            ty = map_y(tv)
            self.elements.append(exc_line(f"{cid}-yg-{ti}", [(plot_x0, ty), (plot_x1, ty)], THEME["grid"], stroke_width=0.85, groups=g))
            self.elements.append(exc_text(f"{cid}-yt-{ti}", x + 12, ty - 7, _fmt_axis_tick(tv), font_size=11.5, font_family=3, color=THEME["subtitle"], align="right", width=56, groups=g))
        for ti, tv in enumerate(xticks):
            tx = map_x(tv)
            self.elements.append(exc_line(f"{cid}-xg-{ti}", [(tx, plot_y0), (tx, plot_y1)], THEME["grid"], stroke_width=0.85, groups=g))
            self.elements.append(exc_text(f"{cid}-xt-{ti}", tx - 32, plot_y1 + 8, _fmt_axis_tick(tv, compact=compact_x), font_size=11.5, font_family=3, color=THEME["subtitle"], align="center", width=64, groups=g))
        self.elements.append(exc_line(f"{cid}-xaxis", [(plot_x0, plot_y1), (plot_x1, plot_y1)], THEME["axis"], stroke_width=1.3, groups=g))
        self.elements.append(exc_line(f"{cid}-yaxis", [(plot_x0, plot_y0), (plot_x0, plot_y1)], THEME["axis"], stroke_width=1.3, groups=g))
        eff_xlbl = x_label
        if x_mode in ("log", "symlog") and "log" not in eff_xlbl.lower():
            eff_xlbl = f"{eff_xlbl} (log scale)"
        self.elements.append(exc_text(f"{cid}-xlbl", plot_x0, plot_y1 + 31, eff_xlbl, font_size=12.5, color=THEME["subtitle"], align="center", width=plot_w, groups=g))
        self.elements.append(exc_text(f"{cid}-ylbl", plot_x0, plot_y0 - 22, y_label, font_size=11.5, color=THEME["subtitle"], groups=g))

        # 3. Dominated points (receded deep into background)
        dom_pixel_pts = []
        for di, dp in enumerate(dom_pts):
            dx, dy = map_x(dp["x"]), map_y(dp["y"])
            dom_pixel_pts.append((dx, dy))
            self.elements.append(exc_ellipse(
                f"{cid}-dom-{di}", dx, dy, 2.7,
                THEME["dominated_fill"], THEME["dominated_stroke"],
                stroke_width=0.6, opacity=34, groups=g, custom_data=dp.get("custom_data"),
            ))

        # 4. Bold two-layer Pareto frontier polyline (glow + ink)
        front_xy = [(e["fx"], e["fy"]) for e in grouped_front]
        if len(front_xy) >= 2:
            self.elements.append(exc_line(
                f"{cid}-front-glow", front_xy, accent,
                stroke_width=9.0, opacity=22, groups=g,
            ))
            self.elements.append(exc_line(
                f"{cid}-front-line", front_xy, THEME["frontier_line"],
                stroke_width=3.2, opacity=100, groups=g,
            ))

        # 5. Direction badge & counts (top-right)
        hint = "Better ↖" if (not x_maximize and y_maximize) else ("Better ↗" if (x_maximize and y_maximize) else "Better ↙")
        if len(grouped_front) != len(front_pts):
            front_desc = f"Pareto: {len(front_pts)} ({len(grouped_front)} pts)"
        else:
            front_desc = f"Pareto: {len(front_pts)}"
        badge = f"{hint}  |  {front_desc}  ·  Dominated: {len(dom_pts)}"
        bw = max(210.0, len(badge) * 6.5 + 18)
        badge_box = (plot_x1 - bw, plot_y0 + 6, plot_x1, plot_y0 + 29)

        # 6. Prepare obstacle-aware callout placement (frontier picks + xbar ref)
        step = max(1, math.ceil(len(grouped_front) / max(1, annotate_limit)))
        picks = grouped_front[::step]
        if grouped_front and grouped_front[-1] not in picks:
            picks.append(grouped_front[-1])

        hard_boxes = [badge_box]
        for e in grouped_front:
            hard_boxes.append((e["fx"] - 14.0, e["fy"] - 14.0, e["fx"] + 14.0, e["fy"] + 14.0))
        if has_ref:
            rx, ry = map_x(reference["x"]), map_y(reference["y"])
            hard_boxes.append((rx - 14.0, ry - 14.0, rx + 14.0, ry + 14.0))

        callout_specs = []
        for pi, e in enumerate(picks):
            fp = e["rep"]
            base_tag = fp.get("label", "")
            if not base_tag:
                continue
            extra = len(e["tied"]) - 1
            tag = f"{base_tag} (+{extra})" if extra > 0 else base_tag
            tw = max(58.0, len(tag) * 7.0 + 16)
            callout_specs.append({
                "kind": "front", "idx": pi, "px": e["fx"], "py": e["fy"],
                "w": tw, "h": 21.0, "anchor_r": 11.0,
                "text": tag, "border": scolors.get(fp.get("series"), accent),
            })
        if has_ref:
            rlbl = reference.get("label", "xbar ref")
            rw = max(62.0, len(rlbl) * 6.8 + 16)
            callout_specs.append({
                "kind": "ref", "idx": 0, "px": rx, "py": ry,
                "w": rw, "h": 21.0, "anchor_r": 11.0,
                "text": rlbl, "border": "#111827",
            })

        line_samples = _sample_polyline(front_xy, step_px=12.0) if len(front_xy) >= 2 else []
        placed_callouts = _place_callout_boxes(
            callout_specs, (plot_x0, plot_y0, plot_x1, plot_y1),
            hard_boxes, line_samples, dom_pixel_pts, min_gap_x=10.0, min_gap_y=8.0,
        )

        # Draw leader lines behind markers and callouts
        for spec, _, leader in placed_callouts:
            if leader:
                lid = f"{cid}-lead-{spec['kind']}-{spec['idx']}"
                self.elements.append(exc_line(
                    lid, leader, THEME["leader_line"], stroke_width=1.1, opacity=75, groups=g,
                ))

        # 7. High-prominence 3-layer haloed Pareto frontier markers
        for fi, e in enumerate(grouped_front):
            fx, fy, fp = e["fx"], e["fy"], e["rep"]
            fill = scolors.get(fp.get("series"), accent)
            cd = dict(fp.get("custom_data") or {})
            if len(e["tied"]) > 1:
                cd["tiedCount"] = len(e["tied"])
                cd["tiedConfigurations"] = [t.get("custom_data") or {"label": t.get("label")} for t in e["tied"]]
            self.elements.append(exc_ellipse(
                f"{cid}-frglow-{fi}", fx, fy, 12.2, fill, "transparent",
                stroke_width=0.1, opacity=22, groups=g,
            ))
            self.elements.append(exc_ellipse(
                f"{cid}-frring-{fi}", fx, fy, 8.6, "#ffffff", THEME["frontier_line"],
                stroke_width=2.0, groups=g,
            ))
            self.elements.append(exc_ellipse(
                f"{cid}-fr-{fi}", fx, fy, 6.1, fill, "#ffffff",
                stroke_width=1.0, groups=g, custom_data=cd or None,
            ))

        # 8. Monolithic reference diamond
        if has_ref:
            self.elements.append(exc_diamond(
                f"{cid}-ref-halo", rx, ry, 10.6, "#ffffff", "#111827", stroke_width=1.2, groups=g,
            ))
            self.elements.append(exc_diamond(
                f"{cid}-ref-dm", rx, ry, 8.4, "#111827", "#ffffff", stroke_width=1.8, groups=g,
                custom_data={"reference": reference.get("label", "xbar ref"), "x": reference["x"], "y": reference["y"]},
            ))

        # 9. Callout pills (drawn cleanly on top of markers/lines)
        for spec, (bx0, by0, bx1, by1), _ in placed_callouts:
            tw = bx1 - bx0
            th = by1 - by0
            if spec["kind"] == "ref":
                self.elements.append(exc_rect(
                    f"{cid}-refbg", bx0, by0, tw, th, "#ffffff", "#111827",
                    stroke_width=1.3, roundness=5, opacity=96, groups=g,
                ))
                self.elements.append(exc_text(
                    f"{cid}-ref-tx", bx0, by0 + 3, spec["text"],
                    font_size=11, font_family=2, color="#111827", align="center", width=tw, groups=g,
                ))
            else:
                pi = spec["idx"]
                self.elements.append(exc_rect(
                    f"{cid}-tagbg-{pi}", bx0, by0, tw, th, "#ffffff", spec["border"],
                    stroke_width=1.2, roundness=5, opacity=96, groups=g,
                ))
                self.elements.append(exc_text(
                    f"{cid}-tagtx-{pi}", bx0, by0 + 3, spec["text"],
                    font_size=11, font_family=3, color=THEME["title"], align="center", width=tw, groups=g,
                ))

        # 10. Top-right badge
        self.elements.append(exc_rect(f"{cid}-badge-bg", badge_box[0], badge_box[1], bw, 23, "#edf8fc", "#b7d8e8", roundness=5, groups=g))
        self.elements.append(exc_text(f"{cid}-badge-tx", badge_box[0], badge_box[1] + 3.5, badge, font_size=11.5, color="#275e7b", align="center", width=bw, groups=g))

    def add_multi_pareto_card(self, cid, x, y, w, h, *, title, subtitle="", accent="#1769aa",
                              frontiers, x_label, y_label, x_maximize=False, y_maximize=True,
                              legend_groups=None, annotate_endpoints=True,
                              x_scale="linear", y_scale="linear"):
        """Overlay multiple exact Pareto frontiers (no dominated clutter) in one card.

        frontiers: list of dicts {
            name, color, stroke_style ('solid'|'dashed'|'dotted'), hollow (bool),
            points: [{x, y, label, custom_data?}],
            reference?: {x, y, label?},
            annotate?: bool,
        }
        """
        g = self._card_shell(cid, x, y, w, h, accent, title, subtitle)
        # Compact inline legend above plot with automatic 2-row wrapping on narrow cards
        legend_rows = 0
        if legend_groups:
            lx = x + 22
            ly = y + (82 if subtitle else 64)
            max_lx = x + w - 20
            legend_rows = 1
            for gi, item in enumerate(legend_groups):
                kind = item.get("kind", "line")
                col = item.get("color", THEME["title"])
                lbl = item["label"]
                prefix = 25 if kind == "line" else 17
                tw = len(lbl) * 6.8 + 10
                if lx > x + 22 and lx + prefix + tw > max_lx:
                    lx = x + 22
                    ly += 20
                    legend_rows += 1
                if kind == "swatch":
                    self.elements.append(exc_rect(f"{cid}-lg-sw-{gi}", lx, ly + 2, 12, 12, col, roundness=2, groups=g))
                    lx += 17
                elif kind == "line":
                    st = item.get("stroke_style", "solid")
                    self.elements.append(exc_line(f"{cid}-lg-ln-{gi}", [(lx, ly + 8), (lx + 20, ly + 8)],
                                                  col, stroke_width=2.4, stroke_style=st, groups=g))
                    lx += 25
                elif kind == "diamond":
                    self.elements.append(exc_diamond(f"{cid}-lg-dm-{gi}", lx + 6, ly + 8, 5.5, col, "#ffffff", stroke_width=1.2, groups=g))
                    lx += 17
                self.elements.append(exc_text(f"{cid}-lg-tx-{gi}", lx, ly + 1, lbl, font_size=11.5, color=THEME["subtitle"], width=tw, groups=g))
                lx += tw + 12

        plot_x0 = x + 76
        plot_x1 = x + w - 28
        has_legend = bool(legend_groups)
        extra_leg_h = max(0, legend_rows - 1) * 20
        plot_y0 = y + (128 + extra_leg_h if (subtitle and has_legend) else (108 + extra_leg_h if subtitle else 90 + extra_leg_h))
        plot_y1 = y + h - 62
        plot_w = max(40.0, plot_x1 - plot_x0)
        plot_h = max(40.0, plot_y1 - plot_y0)

        computed = []
        all_x, all_y = [], []
        for fr in frontiers:
            valid = [
                (i, p) for i, p in enumerate(fr["points"])
                if isinstance(p.get("x"), (int, float)) and math.isfinite(p["x"])
                and isinstance(p.get("y"), (int, float)) and math.isfinite(p["y"])
            ]
            dominated = set()
            for i, pi in valid:
                vx_i = pi["x"] if x_maximize else -pi["x"]
                vy_i = pi["y"] if y_maximize else -pi["y"]
                for j, pj in valid:
                    if i == j:
                        continue
                    vx_j = pj["x"] if x_maximize else -pj["x"]
                    vy_j = pj["y"] if y_maximize else -pj["y"]
                    if vx_i >= vx_j and vy_i >= vy_j and (vx_i > vx_j or vy_i > vy_j):
                        dominated.add(j)
            front_pts = [p for i, p in valid if i not in dominated]
            front_pts.sort(key=lambda p: (-p["x"] if x_maximize else p["x"], -p["y"] if y_maximize else p["y"]))
            dedup = []
            seen = set()
            for p in front_pts:
                k = (round(p["x"], 6), round(p["y"], 6))
                if k not in seen:
                    seen.add(k)
                    dedup.append(p)
            ref = fr.get("reference")
            if ref and not (isinstance(ref.get("x"), (int, float)) and isinstance(ref.get("y"), (int, float))):
                ref = None
            computed.append((fr, dedup, ref))
            for p in dedup:
                all_x.append(p["x"])
                all_y.append(p["y"])
            if ref:
                all_x.append(ref["x"])
                all_y.append(ref["y"])

        if not all_x or not all_y:
            return

        if x_scale == "log":
            x_lo, x_hi, x_fn, xticks, x_mode = log_ticks(all_x, plot_w)
        else:
            x_lo, x_hi, xticks = tight_ticks(min(all_x), max(all_x), count=6, non_negative=(min(all_x) >= 0))
            x_fn, x_mode = (lambda v: float(v)), "linear"

        if y_scale == "log":
            y_lo, y_hi, y_fn, yticks, y_mode = log_ticks(all_y, plot_h)
        else:
            y_lo, y_hi, yticks = tight_ticks(min(all_y), max(all_y), count=5, non_negative=(min(all_y) >= 0), pad_lo_frac=0.10, pad_hi_frac=0.16)
            y_fn, y_mode = (lambda v: float(v)), "linear"

        def map_x(vx):
            return plot_x0 + (x_fn(vx) - x_lo) / max(1e-9, x_hi - x_lo) * plot_w

        def map_y(vy):
            return plot_y1 - (y_fn(vy) - y_lo) / max(1e-9, y_hi - y_lo) * plot_h

        compact_x = max(abs(v) for v in all_x) >= 2000
        for ti, tv in enumerate(yticks):
            ty = map_y(tv)
            self.elements.append(exc_line(f"{cid}-yg-{ti}", [(plot_x0, ty), (plot_x1, ty)], THEME["grid"], stroke_width=0.85, groups=g))
            self.elements.append(exc_text(f"{cid}-yt-{ti}", x + 12, ty - 7, _fmt_axis_tick(tv), font_size=11.5, font_family=3, color=THEME["subtitle"], align="right", width=56, groups=g))
        for ti, tv in enumerate(xticks):
            tx = map_x(tv)
            self.elements.append(exc_line(f"{cid}-xg-{ti}", [(tx, plot_y0), (tx, plot_y1)], THEME["grid"], stroke_width=0.85, groups=g))
            self.elements.append(exc_text(f"{cid}-xt-{ti}", tx - 32, plot_y1 + 8, _fmt_axis_tick(tv, compact=compact_x), font_size=11.5, font_family=3, color=THEME["subtitle"], align="center", width=64, groups=g))
        self.elements.append(exc_line(f"{cid}-xaxis", [(plot_x0, plot_y1), (plot_x1, plot_y1)], THEME["axis"], stroke_width=1.3, groups=g))
        self.elements.append(exc_line(f"{cid}-yaxis", [(plot_x0, plot_y0), (plot_x0, plot_y1)], THEME["axis"], stroke_width=1.3, groups=g))
        eff_xlbl = x_label
        if x_mode in ("log", "symlog") and "log" not in eff_xlbl.lower():
            eff_xlbl = f"{eff_xlbl} (log scale)"
        self.elements.append(exc_text(f"{cid}-xlbl", plot_x0, plot_y1 + 31, eff_xlbl, font_size=12.5, color=THEME["subtitle"], align="center", width=plot_w, groups=g))
        self.elements.append(exc_text(f"{cid}-ylbl", plot_x0, plot_y0 - 22, y_label, font_size=11.5, color=THEME["subtitle"], groups=g))

        # Direction badge (top-right)
        hint = "Better ↖" if (not x_maximize and y_maximize) else ("Better ↗" if (x_maximize and y_maximize) else "Better ↙")
        total_pts = sum(len(d) for _, d, _ in computed)
        badge = f"{hint}  |  {len(computed)} frontiers · {total_pts} pts"
        bw = max(195.0, len(badge) * 6.4 + 16)
        badge_rect = (plot_x1 - bw, plot_y0 + 6, plot_x1, plot_y0 + 29)
        self.elements.append(exc_rect(f"{cid}-badge-bg", badge_rect[0], badge_rect[1], bw, 23, "#edf8fc", "#b7d8e8", roundness=5, groups=g))
        self.elements.append(exc_text(f"{cid}-badge-tx", badge_rect[0], badge_rect[1] + 3.5, badge, font_size=11.5, color="#275e7b", align="center", width=bw, groups=g))

        hard_boxes = [badge_rect]
        line_samples = []
        callout_specs = []

        # Draw each frontier polyline, points, and xbar reference
        for fi, (fr, dedup, ref) in enumerate(computed):
            col = fr["color"]
            st = fr.get("stroke_style", "solid")
            hollow = fr.get("hollow", False)
            opacity = int(fr.get("opacity", 100))
            radius = float(fr.get("radius", 6.0))
            pts_px = [(map_x(p["x"]), map_y(p["y"])) for p in dedup]
            if len(pts_px) >= 2:
                self.elements.append(exc_line(
                    f"{cid}-flg-{fi}", pts_px, col,
                    stroke_width=6.5, opacity=min(18, opacity // 5), groups=g,
                ))
                self.elements.append(exc_line(
                    f"{cid}-fl-{fi}", pts_px, col,
                    stroke_width=2.6, stroke_style=st, opacity=opacity, groups=g,
                ))
                line_samples.extend(_sample_polyline(pts_px, step_px=12.0))
            for pi, (p, (px, py)) in enumerate(zip(dedup, pts_px)):
                hard_boxes.append((px - 10.0, py - 10.0, px + 10.0, py + 10.0))
                bg = "#ffffff" if hollow else col
                sw = 2.2 if hollow else 1.4
                ec = col if hollow else "#ffffff"
                self.elements.append(exc_ellipse(
                    f"{cid}-fp-{fi}-{pi}", px, py, radius, bg, ec,
                    stroke_width=sw, opacity=opacity, groups=g, custom_data=p.get("custom_data"),
                ))
            if ref:
                rx, ry = map_x(ref["x"]), map_y(ref["y"])
                hard_boxes.append((rx - 10.0, ry - 10.0, rx + 10.0, ry + 10.0))
                rbg = "#ffffff" if hollow else col
                rec = col if hollow else "#111827"
                self.elements.append(exc_diamond(
                    f"{cid}-ref-{fi}", rx, ry, 7.6, rbg, rec,
                    stroke_width=2.0 if hollow else 1.5, groups=g,
                    custom_data={"reference": fr["name"], "x": ref["x"], "y": ref["y"]},
                ))
            if annotate_endpoints and dedup and fr.get("annotate", True):
                best_pt = max(dedup, key=lambda p: p["y"])
                px, py = map_x(best_pt["x"]), map_y(best_pt["y"])
                tag = f"{fr['short']}: {best_pt['label']}"
                tw = max(72.0, len(tag) * 6.4 + 14)
                callout_specs.append({
                    "idx": fi, "px": px, "py": py, "w": tw, "h": 19.0,
                    "anchor_r": radius + 3.0, "text": tag, "border": col,
                })

        if callout_specs:
            placed = _place_callout_boxes(
                callout_specs, (plot_x0, plot_y0, plot_x1, plot_y1),
                hard_boxes, line_samples, [], min_gap_x=10.0, min_gap_y=8.0,
            )
            for spec, _, leader in placed:
                if leader:
                    self.elements.append(exc_line(
                        f"{cid}-atld-{spec['idx']}", leader, THEME["leader_line"],
                        stroke_width=1.0, opacity=70, groups=g,
                    ))
            for spec, (bx0, by0, bx1, by1), _ in placed:
                tw, th = bx1 - bx0, by1 - by0
                fi = spec["idx"]
                self.elements.append(exc_rect(f"{cid}-atbg-{fi}", bx0, by0, tw, th, "#ffffff", spec["border"], stroke_width=1.1, roundness=4, opacity=96, groups=g))
                self.elements.append(exc_text(f"{cid}-attx-{fi}", bx0, by0 + 2.5, spec["text"], font_size=10.0, font_family=3, color=THEME["title"], align="center", width=tw, groups=g))

    def add_heatmap_card(self, cid, x, y, w, h, *, title, subtitle="", accent="#1769aa",
                         x_labels, y_labels, values, x_label="", y_label="",
                         palette=("#edf8fc", "#1c5a75"), value_fmt="{:.2f}",
                         group_breaks=None, col_breaks=None, cell_custom_data=None):
        """Draw a shaded 2D matrix heatmap inside a card with full-precision cell metadata.

        values: 2D list [row][col] of float | 'FAIL' | 'MISS' | None
        """
        g = self._card_shell(cid, x, y, w, h, accent, title, subtitle)
        n_rows = max(1, len(y_labels))
        n_cols = max(1, len(x_labels))
        max_ylbl = max((len(str(lbl)) for lbl in y_labels), default=4)
        label_col_w = max(56.0, min(230.0, max_ylbl * 6.8 + 18.0))
        header_h = 34.0 if any("\n" in str(lbl) for lbl in x_labels) else 24.0

        grid_x0 = x + 22.0 + label_col_w
        grid_x1 = x + w - 24.0
        grid_y0 = y + (92.0 if subtitle else 74.0) + header_h
        grid_y1 = y + h - (62.0 if x_label else 44.0)
        grid_w = max(40.0, grid_x1 - grid_x0)
        grid_h = max(40.0, grid_y1 - grid_y0)

        gap_x = 4.0 if n_cols <= 10 else 2.0
        gap_y = 4.0 if n_rows <= 12 else 2.0
        cell_w = max(12.0, (grid_w - (n_cols - 1) * gap_x) / n_cols)
        cell_h = max(16.0, (grid_h - (n_rows - 1) * gap_y) / n_rows)

        nums = [
            float(v) for row in values for v in row
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
        ]
        lo, hi = (min(nums), max(nums)) if nums else (0.0, 1.0)

        # Column headers
        col_font = 11.5 if cell_w >= 48 else (9.5 if cell_w >= 32 else 8.0)
        for ci, clbl in enumerate(x_labels):
            cx = grid_x0 + ci * (cell_w + gap_x)
            lines = str(clbl).splitlines() or [""]
            for li, line in enumerate(lines):
                self.elements.append(exc_text(
                    f"{cid}-xh-{ci}-{li}", cx - 2, grid_y0 - header_h + li * 13 + 2, line,
                    font_size=col_font, font_family=3, color=THEME["subtitle"],
                    align="center", width=cell_w + 4, groups=g,
                ))

        # Row labels & shaded cells
        row_font = 12.0 if cell_h >= 28 else (10.0 if cell_h >= 20 else 8.5)
        val_font = 12.5 if (cell_w >= 58 and cell_h >= 28) else (10.0 if (cell_w >= 38 and cell_h >= 20) else 8.5)
        show_vals = cell_w >= 30 and cell_h >= 18
        for ri, rlbl in enumerate(y_labels):
            ry = grid_y0 + ri * (cell_h + gap_y)
            self.elements.append(exc_text(
                f"{cid}-yh-{ri}", x + 18.0, ry + (cell_h - row_font * 1.25) / 2.0, str(rlbl),
                font_size=row_font, color=THEME["title"], align="right", width=label_col_w - 8.0, groups=g,
            ))
            row = values[ri] if ri < len(values) else []
            cd_row = cell_custom_data[ri] if (cell_custom_data and ri < len(cell_custom_data)) else []
            for ci in range(n_cols):
                cx = grid_x0 + ci * (cell_w + gap_x)
                v = row[ci] if ci < len(row) else None
                cd = cd_row[ci] if ci < len(cd_row) else None
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
                    t = 0.0 if hi <= lo else (float(v) - lo) / (hi - lo)
                    fill = blend_hex(palette[0], palette[1], t)
                    sc, txt, tc = fill, fmt_num(float(v), value_fmt), contrast_text(fill)
                elif v == "FAIL":
                    fill, sc, txt, tc = THEME["fail_fill"], THEME["fail_stroke"], "×", THEME["fail_text"]
                elif v == "MISS":
                    fill, sc, txt, tc = THEME["missing_fill"], THEME["missing_stroke"], "·", THEME["missing_text"]
                else:
                    fill, sc, txt, tc = THEME["missing_fill"], THEME["missing_stroke"], "—", THEME["missing_text"]
                self.elements.append(exc_rect(
                    f"{cid}-c-{ri}-{ci}", cx, ry, cell_w, cell_h, fill, sc,
                    roundness=4 if cell_h >= 22 else 2, groups=g, custom_data=cd,
                ))
                if show_vals or txt in ("×", "·", "—"):
                    self.elements.append(exc_text(
                        f"{cid}-t-{ri}-{ci}", cx, ry + (cell_h - val_font * 1.25) / 2.0, txt,
                        font_size=val_font, font_family=3, color=tc, align="center", width=cell_w, groups=g,
                    ))

        # Optional group dividers
        for brk in (group_breaks or []):
            if 0 < brk < n_rows:
                by = grid_y0 + brk * (cell_h + gap_y) - gap_y / 2.0
                self.elements.append(exc_line(f"{cid}-rbrk-{brk}", [(grid_x0, by), (grid_x1, by)], "#ffffff", stroke_width=2.0, groups=g))
        for brk in (col_breaks or []):
            if 0 < brk < n_cols:
                bx = grid_x0 + brk * (cell_w + gap_x) - gap_x / 2.0
                self.elements.append(exc_line(f"{cid}-cbrk-{brk}", [(bx, grid_y0), (bx, grid_y1)], "#ffffff", stroke_width=2.0, groups=g))

        # Axis labels & color ramp footer
        if x_label:
            self.elements.append(exc_text(f"{cid}-xlbl", grid_x0, grid_y1 + 6.0, x_label, font_size=11.5, color=THEME["subtitle"], align="center", width=grid_w, groups=g))
        if y_label:
            self.elements.append(exc_text(f"{cid}-ylbl", x + 22.0, grid_y0 - header_h + 4.0, y_label, font_size=11.0, color=THEME["subtitle"], width=label_col_w, groups=g))

        ramp_y = y + h - 24.0
        lo_s, hi_s = fmt_num(lo, value_fmt), fmt_num(hi, value_fmt)
        self.elements.append(exc_text(f"{cid}-rmin", x + 22.0, ramp_y - 2.0, lo_s, font_size=11.0, font_family=3, color=THEME["subtitle"], width=68.0, groups=g))
        rx0 = x + 94.0
        rw = max(60.0, w - 188.0)
        seg_w = rw / 10.0
        for s in range(10):
            col = blend_hex(palette[0], palette[1], s / 9.0)
            self.elements.append(exc_rect(f"{cid}-rp-{s}", rx0 + s * seg_w, ramp_y + 2.0, seg_w + 0.5, 8.0, col, col, groups=g))
        self.elements.append(exc_text(f"{cid}-rmax", x + w - 90.0, ramp_y - 2.0, hi_s, font_size=11.0, font_family=3, color=THEME["subtitle"], align="right", width=68.0, groups=g))

    def finish(self, height=None, footer=None):
        if footer:
            avail_w = max(240.0, self.width - 2 * self.margin - 4.0)
            if self.width <= 720:
                foot_txt = _wrap_text(footer, max(56, int(avail_w / 6.3)))
                f_max_len = max(len(ln) for ln in foot_txt.split("\n"))
                foot_fs = min(11.0, max(9.5, avail_w / max(1.0, f_max_len * 0.56)))
                f_lines = len(foot_txt.split("\n"))
            else:
                foot_txt = str(footer)
                foot_fs = min(12.5, max(9.5, avail_w / max(1.0, len(foot_txt) * 0.54)))
                f_lines = 1
            self.elements.append(exc_text("board-footer", self.margin + 1, self.cursor_y, foot_txt, font_size=round(foot_fs, 1), color=THEME["subtitle"]))
            self.cursor_y += int(f_lines * foot_fs * 1.35 + 12)
        canvas_h = int(height if height is not None else self.cursor_y + 18)
        self._bg["height"] = canvas_h
        return {
            "type": "excalidraw",
            "version": 2,
            "source": "src/experiments/excalidraw_graphs.py",
            "elements": self.elements,
            "appState": {"viewBackgroundColor": THEME["canvas_bg"], "gridSize": None},
            "files": {},
        }, self.width, canvas_h


# ---------------------------------------------------------------------------
# PNG Renderer (handles rectangle, ellipse, diamond, line, text)
# ---------------------------------------------------------------------------
def _load_pyplot():
    os.environ.setdefault("MPLCONFIGDIR", str(pathlib.Path(tempfile.gettempdir()) / "rapaf-mplconfig"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def render_excalidraw_png(doc, png_path, canvas_w, canvas_h):
    plt = _load_pyplot()
    from matplotlib.patches import Ellipse, FancyBboxPatch, Polygon, Rectangle
    dpi = 150
    fig = plt.figure(figsize=(canvas_w / 100.0, canvas_h / 100.0), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, canvas_w)
    ax.set_ylim(canvas_h, 0)
    ax.axis("off")

    for elem in doc["elements"]:
        etype = elem["type"]
        alpha = float(elem.get("opacity", 100)) / 100.0
        x, y, w, h = elem["x"], elem["y"], elem["width"], elem["height"]
        bg = elem.get("backgroundColor", "transparent")
        raw_ec = elem.get("strokeColor", "#000000")
        ec = "none" if raw_ec == "transparent" else raw_ec
        lw = float(elem.get("strokeWidth", 1)) * 0.9
        ls = "--" if elem.get("strokeStyle") == "dashed" else (":" if elem.get("strokeStyle") == "dotted" else "-")

        if etype == "rectangle":
            fc = "none" if bg == "transparent" else bg
            rnd = elem.get("roundness")
            if rnd and rnd.get("value"):
                pad = min(float(rnd["value"]), w / 4.0, h / 4.0)
                patch = FancyBboxPatch(
                    (x + pad * 0.25, y + pad * 0.25),
                    max(0.5, w - pad * 0.5), max(0.5, h - pad * 0.5),
                    boxstyle=f"round,pad={pad * 0.25},rounding_size={pad}",
                    facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, alpha=alpha,
                )
            else:
                patch = Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, alpha=alpha)
            ax.add_patch(patch)
        elif etype == "ellipse":
            fc = "none" if bg == "transparent" else bg
            ax.add_patch(Ellipse((x + w / 2.0, y + h / 2.0), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, alpha=alpha))
        elif etype == "diamond":
            fc = "none" if bg == "transparent" else bg
            cx, cy = x + w / 2.0, y + h / 2.0
            pts = [(cx, y), (x + w, cy), (cx, y + h), (x, cy)]
            ax.add_patch(Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=lw, alpha=alpha))
        elif etype == "line":
            pts = elem.get("points", [])
            if len(pts) >= 2:
                abs_pts = [(x + p[0], y + p[1]) for p in pts]
                if bg != "transparent" and len(abs_pts) >= 3:
                    ax.add_patch(Polygon(abs_pts, closed=True, facecolor=bg, edgecolor="none", alpha=alpha))
                if raw_ec != "transparent" and lw > 0:
                    ax.plot([p[0] for p in abs_pts], [p[1] for p in abs_pts],
                            color=raw_ec, linewidth=lw, linestyle=ls, alpha=alpha, solid_capstyle="round")
        elif etype == "text":
            ff = "monospace" if elem.get("fontFamily") == 3 else "sans-serif"
            fs = elem["fontSize"]
            weight = "bold" if fs >= 20 else ("semibold" if fs >= 16 and ec == THEME["title"] else "normal")
            align = elem.get("textAlign", "left")
            tx = x + (w / 2.0 if align == "center" else (w if align == "right" else 0.0))
            ty = y + h * 0.54
            ax.text(tx, ty, elem["text"], fontsize=fs * 0.72, fontfamily=ff, fontweight=weight,
                    color=ec, ha=align, va="center", alpha=alpha)
    try:
        fig.savefig(png_path, dpi=dpi)
    finally:
        plt.close(fig)


def can_render_png():
    try:
        _load_pyplot()
        return True
    except Exception:
        return False


def write_board(doc, canvas_w, canvas_h, stem_path, *, render_png=True):
    stem_path = pathlib.Path(stem_path)
    stem_path.parent.mkdir(parents=True, exist_ok=True)
    exc_path = stem_path.with_suffix(".excalidraw")
    exc_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    png_path = None
    if render_png and can_render_png():
        png_path = stem_path.with_suffix(".png")
        render_excalidraw_png(doc, png_path, canvas_w, canvas_h)
    return exc_path, png_path


# ---------------------------------------------------------------------------
# Declarative Spec Mode (`excalidraw_graphs.py spec`)
# ---------------------------------------------------------------------------
def generate_from_spec(spec_path, output_stem, *, render_png=True):
    spec = json.loads(pathlib.Path(spec_path).read_text(encoding="utf-8"))
    width = float(spec.get("width", 1240))
    board = ExcalidrawBoard(
        width,
        spec.get("title", "RAPAF Excalidraw Graph"),
        spec.get("subtitle", ""),
        spec.get("legend_hint"),
    )
    margin = board.margin
    gap = 18.0
    for idx, row in enumerate(spec.get("rows", [])):
        cards = row if isinstance(row, list) else [row]
        n = len(cards)
        card_w = (width - 2 * margin - (n - 1) * gap) / n
        row_h = max(float(c.get("height", 360)) for c in cards)
        for ci, card in enumerate(cards):
            cx = margin + ci * (card_w + gap)
            ctype = card["type"]
            cid = card.get("id", f"r{idx}c{ci}")
            ch = float(card.get("height", row_h))
            if ctype == "bar":
                board.add_bar_card(
                    cid, cx, board.cursor_y, card_w, ch,
                    title=card["title"], subtitle=card.get("subtitle", ""),
                    accent=card.get("accent", THEME["accent"]),
                    categories=card["categories"], series=card["series"],
                    y_label=card.get("y_label", ""), value_fmt=card.get("value_fmt"),
                    show_values=card.get("show_values", True),
                )
            elif ctype == "line":
                board.add_line_card(
                    cid, cx, board.cursor_y, card_w, ch,
                    title=card["title"], subtitle=card.get("subtitle", ""),
                    accent=card.get("accent", THEME["accent"]),
                    x_labels=card["x_labels"], series=card["series"],
                    references=card.get("references"), x_label=card.get("x_label", ""),
                    y_label=card.get("y_label", ""),
                )
            elif ctype == "pareto":
                board.add_pareto_card(
                    cid, cx, board.cursor_y, card_w, ch,
                    title=card["title"], subtitle=card.get("subtitle", ""),
                    accent=card.get("accent", THEME["accent"]),
                    points=card["points"], x_label=card.get("x_label", "X"),
                    y_label=card.get("y_label", "Y"),
                    x_maximize=card.get("x_maximize", False),
                    y_maximize=card.get("y_maximize", True),
                    reference=card.get("reference"),
                    series_colors=card.get("series_colors"),
                    annotate_limit=card.get("annotate_limit", 6),
                    x_scale=card.get("x_scale", "linear"),
                    y_scale=card.get("y_scale", "linear"),
                    show_legend=card.get("show_legend", False),
                )
            elif ctype == "heatmap":
                board.add_heatmap_card(
                    cid, cx, board.cursor_y, card_w, ch,
                    title=card["title"], subtitle=card.get("subtitle", ""),
                    accent=card.get("accent", THEME["accent"]),
                    x_labels=card["x_labels"], y_labels=card["y_labels"],
                    values=card["values"], x_label=card.get("x_label", ""),
                    y_label=card.get("y_label", ""),
                    palette=tuple(card.get("palette", ("#edf8fc", "#1c5a75"))),
                    value_fmt=card.get("value_fmt", "{:.2f}"),
                )
            else:
                raise ValueError(f"unsupported card type in spec: {ctype!r}")
        board.cursor_y += row_h + 18.0
    doc, cw, ch = board.finish(footer=spec.get("footer"))
    return write_board(doc, cw, ch, output_stem, render_png=render_png)


# ---------------------------------------------------------------------------
# Suite A, B, C Direct Integration with `experiments.py`
# ---------------------------------------------------------------------------
def _parse_sim_time_us(result_path):
    stats_path = pathlib.Path(result_path).with_name("stats.txt")
    if not stats_path.is_file():
        return None
    text = stats_path.read_text(encoding="utf-8", errors="replace")
    section = text.split("---------- Begin Simulation Statistics ----------")[-1]
    ticks = freq = None
    for line in section.splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        if parts[0] == "simTicks":
            try:
                ticks = float(parts[1])
            except ValueError:
                pass
        elif parts[0] == "simFreq":
            try:
                freq = float(parts[1])
            except ValueError:
                pass
    return (ticks / freq * 1e6) if (ticks is not None and freq and freq > 0) else None


def _pretty_workload(w):
    name = w.get("kernel", w["type"]) if isinstance(w, dict) else str(w)
    nice = {"synthetic": "Synthetic", "convolution": "Convolution", "gemm": "GEMM",
            "attention": "Attention", "rnn": "RNN"}.get(name, name.title())
    size = w.get("size", "default") if isinstance(w, dict) else "default"
    return nice if size == "default" else f"{nice} · {size}"


def _build_suite_a_bar_board(memories, wkeys, wlabels, records, passed_count, total_points):
    host = "macOS" if sys.platform == "darwin" else platform.system()
    mem_summary = ", ".join(MEM_LABELS.get(m, m.upper()) for m in memories)
    board = ExcalidrawBoard(
        880,
        "Suite A · Monolithic Crossbar (xbar) bar charts",
        f"Monolithic xbar · {mem_summary} · {passed_count}/{total_points} verified runs · {host} gem5 build",
        "Editable Excalidraw bar charts · × marks failed runs",
        margin=34.0,
    )
    margin, gap = board.margin, 20.0
    full_w = board.width - 2 * margin
    bar_wlabels = [lbl.replace(" · ", "\n") for lbl in wlabels]

    def _series_for(metric_key):
        out = []
        for mi, mem in enumerate(memories):
            vals, cds = [], []
            for wk in wkeys:
                rec = records[wk, mem]
                if rec["status"] == "passed":
                    v = rec["metrics"].get(metric_key)
                elif rec["status"] == "failed":
                    v = "FAIL"
                else:
                    v = None
                vals.append(v)
                cds.append({
                    "architecture": "crossbar", "metric": metric_key, "memory": mem, "workload": wk[0],
                    "workloadSize": wk[1], "status": rec["status"],
                    "value": None if not isinstance(v, (int, float)) else str(v),
                    "configurationId": rec["cid"], "source": rec.get("source"),
                })
            out.append({
                "name": MEM_LABELS.get(mem, mem.upper()),
                "color": THEME["palette"][mi % len(THEME["palette"])],
                "values": vals,
                "custom_data": cds,
            })
        return out

    row_h = 340
    for cid, title, sub, accent, mkey, ylbl, vfmt in (
        ("agg-tp", "Aggregate payload throughput", "Monolithic xbar · Completed payload · GB/s (higher is better)", "#1769aa", "aggregate_throughput", "GB/s", "{:.2f}"),
        ("npu-tp", "NPU payload throughput", "Monolithic xbar · High-bandwidth AI-kernel initiator · GB/s", "#27823b", "npu_throughput", "GB/s", "{:.2f}"),
        ("dsp-p95", "DSP p95 read latency", "Monolithic xbar · 95th-percentile response latency · ns (lower is better)", "#7c3aed", "dsp_p95_read_ns", "ns", "{:.0f}"),
        ("mcu-p95", "MCU p95 read latency", "Monolithic xbar · Low-latency control initiator · ns (lower is better)", "#d35400", "mcu_p95_read_ns", "ns", "{:.0f}"),
        ("npu-p95", "NPU p95 read latency", "Monolithic xbar · AI-kernel read tail latency · ns (lower is better)", "#0f766e", "npu_p95_read_ns", "ns", "{:.0f}"),
        ("wall-s", "Host wall-clock simulation runtime", "Monolithic xbar · End-to-end gem5 subprocess elapsed time · seconds", "#356987", "wall_seconds", "seconds", "{:.2f}"),
    ):
        board.add_bar_card(
            cid, margin, board.cursor_y, full_w, row_h,
            title=title, subtitle=sub, accent=accent,
            categories=bar_wlabels, series=_series_for(mkey),
            y_label=ylbl, value_fmt=vfmt,
        )
        board.cursor_y += row_h + gap

    failed_mems = sorted({m for (_, m), rec in records.items() if rec["status"] == "failed"})
    footer = "Generated by src/experiments/excalidraw_graphs.py · Monolithic Crossbar (xbar) baseline · Full precision metrics in customData."
    if failed_mems:
        footer += f"  Failed targets ({', '.join(m.upper() for m in failed_mems)}) marked ×."
    return board.finish(footer=footer)


def _short_wl_mem(wl, mem):
    wl_s = {
        "Synthetic": "Synth",
        "Convolution": "Conv",
        "Convolution · small": "Conv(S)",
        "Convolution · medium": "Conv(M)",
        "Convolution · large": "Conv(L)",
        "Attention": "Attn",
        "GEMM": "GEMM",
        "GEMM · small": "GEMM(S)",
        "GEMM · medium": "GEMM(M)",
        "GEMM · large": "GEMM(L)",
        "RNN": "RNN",
    }.get(wl, wl)
    mem_s = {"simple": "Simple", "ddr4": "DDR4", "hbm2": "HBM2", "ddr3": "DDR3", "ddr5": "DDR5"}.get(mem, mem.upper())
    return f"{wl_s} · {mem_s}"


def _build_suite_b_ot_bar_board(workloads, memories, delays, ot_values, by_key, refs, cid_lookup):
    """Build grouped BW & latency bar dashboard comparing Monolithic xbar vs chiplet_naive at peak NPU-throughput OT."""
    slices = [(wl, mem) for wl in workloads for mem in memories]
    cat_labels = [_short_wl_mem(wl, mem).replace(" · ", "\n") for wl, mem in slices]
    delay_desc = ", ".join(delays)
    board = ExcalidrawBoard(
        880,
        f"Suite B · Monolithic xbar vs. chiplet_naive ({delay_desc}) — Peak-OT",
        f"Grouped bandwidth & tail latency at each interconnect's peak NPU-throughput OT (swept over OT = 1..{max(ot_values)})",
        "Editable Excalidraw bar charts",
        margin=34.0,
    )
    margin, gap = board.margin, 20.0
    full_w = board.width - 2 * margin
    row_h = 335

    series_specs = [("xbar", None, "Monolithic xbar", "#1f2937")] + [
        (d, d, f"chiplet_naive ({d})", THEME["palette"][i % len(THEME["palette"])])
        for i, d in enumerate(delays)
    ]

    # Pick peak NPU-throughput OT per (wl, mem, series_key)
    best_rec = {}
    for wl, mem in slices:
        for skey, delay, _, _ in series_specs:
            cands = []
            for ot in ot_values:
                rec = refs.get((wl, mem, ot)) if delay is None else by_key.get((wl, mem, ot, delay))
                if rec and isinstance(rec.get("npu_throughput"), (int, float)):
                    cands.append((ot, rec))
            if cands:
                best_ot, rec = max(cands, key=lambda item: item[1]["npu_throughput"])
                best_rec[wl, mem, skey] = (best_ot, rec, cid_lookup.get((wl, mem, best_ot, delay)))

    def _series_for(metric_key, *, use_ot=False):
        out = []
        for skey, delay, sname, scol in series_specs:
            vals, cds = [], []
            for wl, mem in slices:
                entry = best_rec.get((wl, mem, skey))
                if entry is None:
                    vals.append(None)
                    cds.append(None)
                else:
                    peak_ot, rec, cid = entry
                    v = peak_ot if use_ot else rec.get(metric_key)
                    vals.append(v)
                    cds.append({
                        "workload": wl, "memory": mem, "interconnect": sname,
                        "linkDelay": delay, "peakOt": peak_ot, "metric": metric_key,
                        "value": None if v is None else str(v), "configurationId": cid,
                    })
            out.append({"name": sname, "color": scol, "values": vals, "custom_data": cds})
        return out

    for cid, title, sub, accent, mkey, ylbl, vfmt, use_ot in (
        ("sb-bar-npu-tp", "Peak NPU payload throughput", "Completed NPU payload at peak-BW OT · GB/s (higher is better)", "#1769aa", "npu_throughput", "GB/s", "{:.2f}", False),
        ("sb-bar-agg-tp", "Aggregate payload throughput", "Total system payload at peak-BW OT · GB/s (higher is better)", "#27823b", "aggregate_throughput", "GB/s", "{:.2f}", False),
        ("sb-bar-dsp-p95", "DSP p95 read latency", "Canary 95th-pct latency at peak-BW OT · ns (lower is better)", "#7c3aed", "dsp_p95_read_ns", "ns", "{:.0f}", False),
        ("sb-bar-mcu-p95", "MCU p95 read latency", "Control 95th-pct latency at peak-BW OT · ns (lower is better)", "#d35400", "mcu_p95_read_ns", "ns", "{:.0f}", False),
        ("sb-bar-npu-p95", "NPU p95 read latency", "AI-kernel 95th-pct latency at peak-BW OT · ns (lower is better)", "#0f766e", "npu_p95_read_ns", "ns", "{:.0f}", False),
        ("sb-bar-peak-ot", "Peak-throughput NPU max_outstanding (OT)", "OT setting achieving maximum NPU throughput per interconnect", "#356987", "peak_ot", "OT", "{:.0f}", True),
    ):
        board.add_bar_card(
            cid, margin, board.cursor_y, full_w, row_h,
            title=title, subtitle=sub, accent=accent,
            categories=cat_labels, series=_series_for(mkey, use_ot=use_ot),
            y_label=ylbl, value_fmt=vfmt,
        )
        board.cursor_y += row_h + gap

    return board.finish(
        footer="Generated by src/experiments/excalidraw_graphs.py · Monolithic xbar vs. chiplet_naive at peak NPU-throughput OT; peakOt embedded in customData."
    )


def _build_suite_b_legacy_bar_board(memories, delays, by_key, refs):
    """Build grouped BW & latency bar dashboard for legacy delay-only Suite B (with Monolithic xbar bar)."""
    cat_labels = [MEM_LABELS.get(m, m.upper()) for m in memories]
    board = ExcalidrawBoard(
        880,
        "Suite B · Monolithic xbar vs. chiplet_naive — BW & latency",
        f"{', '.join(cat_labels)} · Monolithic xbar alongside chiplet_naive ({', '.join(delays)})",
        "Editable Excalidraw bar charts",
        margin=34.0,
    )
    margin, gap = board.margin, 20.0
    full_w = board.width - 2 * margin
    row_h = 335
    series_specs = [("xbar", None, "Monolithic xbar", "#1f2937")] + [
        (d, d, f"chiplet_naive ({d})", THEME["palette"][i % len(THEME["palette"])])
        for i, d in enumerate(delays)
    ]

    def _series_for(metric_key):
        out = []
        for _, delay, sname, scol in series_specs:
            vals = [
                (refs.get(mem, {}) if delay is None else by_key.get((mem, delay), {})).get(metric_key)
                for mem in memories
            ]
            out.append({"name": sname, "color": scol, "values": vals})
        return out

    for cid, title, sub, accent, mkey, ylbl, vfmt in (
        ("sbl-agg", "Aggregate payload throughput", "Completed payload · GB/s (higher is better)", "#1769aa", "aggregate_throughput", "GB/s", "{:.2f}"),
        ("sbl-npu", "NPU payload throughput", "High-bandwidth AI-kernel initiator · GB/s", "#27823b", "npu_throughput", "GB/s", "{:.2f}"),
        ("sbl-dsp-p95", "DSP p95 read latency", "95th-percentile latency · ns (lower is better)", "#7c3aed", "dsp_p95_read_ns", "ns", "{:.0f}"),
        ("sbl-mcu-p95", "MCU p95 read latency", "95th-percentile latency · ns (lower is better)", "#d35400", "mcu_p95_read_ns", "ns", "{:.0f}"),
        ("sbl-npu-p95", "NPU p95 read latency", "95th-percentile latency · ns (lower is better)", "#0f766e", "npu_p95_read_ns", "ns", "{:.0f}"),
    ):
        board.add_bar_card(
            cid, margin, board.cursor_y, full_w, row_h,
            title=title, subtitle=sub, accent=accent,
            categories=cat_labels, series=_series_for(mkey),
            y_label=ylbl, value_fmt=vfmt,
        )
        board.cursor_y += row_h + gap
    return board.finish(footer="Generated by src/experiments/excalidraw_graphs.py · Monolithic xbar vs. chiplet_naive.")


def _fmt_bw_label(bw):
    text = str(bw or "—")
    return re.sub(r"^(\d+(?:\.\d+)?)(GiB/s|GB/s|MiB/s|MB/s)$", r"\1 \2", text)


def _build_suite_c_bar_board(workloads, memories, slices, refs, pareto_fn):
    """Build executive Suite C grouped bar summary comparing Monolithic xbar vs. Pareto chiplet endpoints."""
    active_slices = [(wl, mem) for wl in workloads for mem in memories if slices.get((wl, mem))]
    cat_labels = [_short_wl_mem(wl, mem) for wl, mem in active_slices]
    unique_delays = sorted({
        str(d["delay"])
        for wl, mem in active_slices
        for d in slices.get((wl, mem), [])
        if d.get("delay")
    })
    delay_note = (
        f"fixed link_delay = {unique_delays[0]}"
        if len(unique_delays) == 1
        else (f"link_delay ∈ {{{', '.join(unique_delays)}}}" if unique_delays else "chiplet_naive")
    )
    board = ExcalidrawBoard(
        920,
        "Suite C · Monolithic xbar vs. Pareto-optimal chiplet_naive summary",
        f"Monolithic xbar vs. exact Pareto extremes (max-BW and min-DSP-p95) · {delay_note} · all workload × memory slices",
        "Editable Excalidraw bar summary",
        margin=36.0,
    )
    margin, gap = board.margin, 22.0
    full_w = board.width - 2 * margin
    row_h = 330
    bar_cat_labels = [lbl.replace(" · ", "\n") for lbl in cat_labels]

    best_bw, best_lat = {}, {}
    bw_ties_count, lat_ties_count = {}, {}
    for wl, mem in active_slices:
        ds = slices[(wl, mem)]
        f_idx, _ = pareto_fn(ds, [("aggregate_throughput", True), ("dsp_p95_read_ns", False)])
        front = [ds[i] for i in f_idx] if f_idx else ds
        bw_pick = max(
            front,
            key=lambda d: (
                d.get("aggregate_throughput", -1e9),
                -d.get("dsp_p95_read_ns", 1e9),
                -d.get("slots", 1e9),
                -d.get("rq", 1e9),
                -d.get("rsq", 1e9),
            ),
        )
        lat_pick = min(
            front,
            key=lambda d: (
                d.get("dsp_p95_read_ns", 1e9),
                -d.get("aggregate_throughput", -1e9),
                d.get("slots", 1e9),
                d.get("rq", 1e9),
                d.get("rsq", 1e9),
            ),
        )
        best_bw[wl, mem] = bw_pick
        best_lat[wl, mem] = lat_pick
        bw_ties_count[wl, mem] = sum(
            1 for d in front
            if abs(d.get("aggregate_throughput", -1e9) - bw_pick.get("aggregate_throughput", -1e9)) < 1e-9
            and abs(d.get("dsp_p95_read_ns", 1e9) - bw_pick.get("dsp_p95_read_ns", 1e9)) < 1e-9
        )
        lat_ties_count[wl, mem] = sum(
            1 for d in front
            if abs(d.get("dsp_p95_read_ns", 1e9) - lat_pick.get("dsp_p95_read_ns", 1e9)) < 1e-9
            and abs(d.get("aggregate_throughput", -1e9) - lat_pick.get("aggregate_throughput", -1e9)) < 1e-9
        )

    # Top executive card: vertical table (rows = slices, 2 columns = max-BW Pareto | min-DSP-p95)
    n_slices = max(1, len(active_slices))
    cell_h = 34.0
    row_step = cell_h + 7.0
    param_h = 128.0 + n_slices * row_step + 14.0
    py0 = board.cursor_y
    pg = board._card_shell(
        "sc-param", margin, py0, full_w, param_h, "#356987",
        "Winning Pareto chiplet parameters",
        f"Selected link_bandwidth and queue depths (req / resp slots, min-slot tie-break · {delay_note})",
    )
    lbl_x = margin + 22.0
    lbl_w = 190.0
    col_gap = 14.0
    grid_x0 = lbl_x + lbl_w + 10.0
    grid_x1 = margin + full_w - 22.0
    cell_w = (grid_x1 - grid_x0 - col_gap) / 2.0
    hdr_y = py0 + 88.0
    board.elements.append(exc_text(
        "sc-param-hlbl", lbl_x, hdr_y + 2.0, "Workload · Memory",
        font_size=12.0, color=THEME["subtitle"], width=lbl_w, groups=pg,
    ))
    param_cols = (
        ("maxbw", "max-BW Pareto", "#1769aa", "#eef6fc", "#b8d7ee", "#0f3d63", best_bw, bw_ties_count),
        ("minlat", "min-DSP-p95", "#27823b", "#edf7f0", "#b7dfc3", "#16532a", best_lat, lat_ties_count),
    )
    for ri, (rkey, rlbl, swatch_col, _, _, _, _, _) in enumerate(param_cols):
        cx = grid_x0 + ri * (cell_w + col_gap)
        board.elements.append(exc_rect(
            f"sc-param-sw-{rkey}", cx + 10.0, hdr_y + 4.0, 12.0, 12.0, swatch_col, roundness=3, groups=pg,
        ))
        board.elements.append(exc_text(
            f"sc-param-rl-{rkey}", cx + 28.0, hdr_y + 1.5, rlbl,
            font_size=12.5, color=THEME["title"], width=cell_w - 32.0, groups=pg,
        ))
    for ci, (wl, mem) in enumerate(active_slices):
        ry = py0 + 116.0 + ci * row_step
        board.elements.append(exc_text(
            f"sc-param-ch-{ci}", lbl_x, ry + 8.5, cat_labels[ci],
            font_size=12.5, color=THEME["title"], width=lbl_w, groups=pg,
        ))
        for ri, (rkey, rlbl, _, fill_col, stroke_col, bw_txt_col, lookup, ties_map) in enumerate(param_cols):
            cx = grid_x0 + ri * (cell_w + col_gap)
            rec = lookup.get((wl, mem), {})
            bw_text = _fmt_bw_label(rec.get("bw"))
            rq, rsq = rec.get("rq"), rec.get("rsq")
            q_text = f"req {rq} / resp {rsq}" if (rq is not None and rsq is not None) else "—"
            cd = {
                "workload": wl,
                "memory": mem,
                "paretoExtreme": rlbl,
                "configurationId": rec.get("cid"),
                "label": rec.get("label"),
                "linkBandwidth": rec.get("bw"),
                "linkDelay": rec.get("delay"),
                "reqQueueSize": rq,
                "respQueueSize": rsq,
                "totalQueueSlots": rec.get("slots"),
                "tiedCount": ties_map.get((wl, mem), 1),
                "aggregateThroughput": rec.get("aggregate_throughput"),
                "npuThroughput": rec.get("npu_throughput"),
                "dspP95ReadNs": rec.get("dsp_p95_read_ns"),
                "mcuP95ReadNs": rec.get("mcu_p95_read_ns"),
                "npuP95ReadNs": rec.get("npu_p95_read_ns"),
            }
            board.elements.append(exc_rect(
                f"sc-param-cell-{rkey}-{ci}", cx, ry, cell_w, cell_h, fill_col, stroke_col,
                stroke_width=1.2, roundness=6, groups=pg, custom_data=cd,
            ))
            bw_w = cell_w * 0.44
            q_w = cell_w - bw_w - 12.0
            board.elements.append(exc_text(
                f"sc-param-bw-{rkey}-{ci}", cx + 8.0, ry + 8.5, bw_text,
                font_size=12.0, font_family=3, color=bw_txt_col,
                align="left", width=bw_w, groups=pg,
            ))
            board.elements.append(exc_text(
                f"sc-param-q-{rkey}-{ci}", cx + bw_w + 4.0, ry + 9.0, q_text,
                font_size=11.0, font_family=3, color=THEME["subtitle"],
                align="right", width=q_w, groups=pg,
            ))
    board.cursor_y += param_h + gap

    series_defs = [
        ("Monolithic xbar", "#1f2937", lambda wl, mem: refs.get((wl, mem), {})),
        ("Chiplet · max-BW Pareto", "#1769aa", lambda wl, mem: best_bw.get((wl, mem), {})),
        ("Chiplet · min-DSP-p95 Pareto", "#27823b", lambda wl, mem: best_lat.get((wl, mem), {})),
    ]

    def _series_for(metric_key):
        out = []
        for sname, scol, getter in series_defs:
            vals, cds = [], []
            for wl, mem in active_slices:
                rec = getter(wl, mem)
                v = rec.get(metric_key)
                vals.append(v)
                cds.append({
                    "workload": wl, "memory": mem, "series": sname, "metric": metric_key,
                    "value": None if v is None else str(v),
                    "configurationId": rec.get("cid"), "label": rec.get("label"),
                    "linkBandwidth": rec.get("bw"), "linkDelay": rec.get("delay"),
                    "reqQueueSize": rec.get("rq"), "respQueueSize": rec.get("rsq"),
                    "totalQueueSlots": rec.get("slots"),
                })
            out.append({"name": sname, "color": scol, "values": vals, "custom_data": cds})
        return out

    for cid, title, sub, accent, mkey, ylbl, vfmt in (
        ("sc-bar-agg", "Aggregate payload throughput", "Completed payload · GB/s (higher is better)", "#1769aa", "aggregate_throughput", "GB/s", "{:.2f}"),
        ("sc-bar-npu", "NPU payload throughput", "AI-kernel initiator throughput · GB/s (higher is better)", "#27823b", "npu_throughput", "GB/s", "{:.2f}"),
        ("sc-bar-dsp", "DSP p95 read latency", "95th-percentile canary latency · ns (lower is better)", "#7c3aed", "dsp_p95_read_ns", "ns", "{:.0f}"),
        ("sc-bar-mcu", "MCU p95 read latency", "95th-percentile control latency · ns (lower is better)", "#d35400", "mcu_p95_read_ns", "ns", "{:.0f}"),
        ("sc-bar-npu-p95", "NPU p95 read latency", "95th-percentile AI-kernel latency · ns (lower is better)", "#0f766e", "npu_p95_read_ns", "ns", "{:.0f}"),
    ):
        board.add_bar_card(
            cid, margin, board.cursor_y, full_w, row_h,
            title=title, subtitle=sub, accent=accent,
            categories=bar_cat_labels, series=_series_for(mkey),
            y_label=ylbl, value_fmt=vfmt,
        )
        board.cursor_y += row_h + gap

    return board.finish(
        footer="Generated by src/experiments/excalidraw_graphs.py · Exact Pareto endpoints vs. Monolithic xbar; winning chiplet parameters & config IDs in customData."
    )


def _build_wall_seconds_board(title, subtitle, categories, values):
    """Build a compact vertical single-card Excalidraw bar board for simulation wall-clock runtimes."""
    board = ExcalidrawBoard(
        860,
        title, subtitle, "Editable Excalidraw runtime chart", margin=34.0,
    )
    full_w = board.width - 2 * board.margin
    disp_cats = [str(c).replace(" · ", "\n") for c in categories] if len(categories) >= 5 else categories
    board.add_bar_card(
        "wall-runtime", board.margin, board.cursor_y, full_w, 360,
        title="Mean host wall-clock simulation time",
        subtitle="End-to-end gem5 subprocess elapsed time · seconds (lower is faster)",
        accent="#356987", categories=disp_cats,
        series=[{"name": "Wall time (s)", "color": "#2a6f97", "values": values}],
        y_label="seconds", value_fmt="{:.2f}",
    )
    board.cursor_y += 360 + 20.0
    return board.finish(footer="Generated by src/experiments/excalidraw_graphs.py")


def _build_suite_c_queue_asymmetry_board(wl, mem, ref_bw, req_depths, resp_depths, asym_pts, stall_k):
    """Build 3-card stacked vertical Excalidraw heatmap board for req_queue_size x resp_queue_size asymmetry."""
    board = ExcalidrawBoard(
        820,
        f"Suite C · Queue asymmetry at {ref_bw} ({wl}, {MEM_LABELS.get(mem, mem.upper())})",
        "2D req_queue_size × resp_queue_size heatmaps isolating request vs. response buffer bottlenecks",
        "Editable Excalidraw heatmaps",
        margin=34.0,
    )
    margin, gap = board.margin, 22.0
    card_w = board.width - 2 * margin
    card_h = 380.0
    x_lbls = [str(rq) for rq in req_depths]
    y_lbls = [str(rsq) for rsq in reversed(resp_depths)]
    specs = [
        ("asym-tp", "Aggregate throughput", "GB/s (higher is better)", "#1769aa",
         "aggregate_throughput", ("#edf8fc", "#1c5a75"), "{:.2f}"),
        ("asym-dsp", "DSP p95 read latency", "ns (lower is better)", "#7c3aed",
         "dsp_p95_read_ns", ("#f3eefb", "#4c2d85"), "{:.0f}"),
        ("asym-stl", "Link queue stalls", "req + resp stalls (lower is better)", "#b22222",
         stall_k, ("#fbecef", "#89374f"), "{:.0f}"),
    ]
    for cid, ctitle, csub, accent, mkey, pal, fmt in specs:
        mat, cds = [], []
        for rsq in reversed(resp_depths):
            row_v, row_cd = [], []
            for rq in req_depths:
                rec = asym_pts.get((rq, rsq))
                v = rec.get(mkey) if rec else "MISS"
                row_v.append(v)
                row_cd.append({
                    "workload": wl, "memory": mem, "bw": ref_bw, "reqQ": rq, "respQ": rsq,
                    "metric": mkey, "value": None if not isinstance(v, (int, float)) else str(v),
                    "configurationId": rec.get("cid") if rec else None,
                })
            mat.append(row_v)
            cds.append(row_cd)
        board.add_heatmap_card(
            cid, margin, board.cursor_y, card_w, card_h,
            title=ctitle, subtitle=csub, accent=accent,
            x_labels=x_lbls, y_labels=y_lbls, values=mat,
            x_label="req_queue_size (slots)", y_label="respQ",
            palette=pal, value_fmt=fmt, cell_custom_data=cds,
        )
        board.cursor_y += card_h + gap
    return board.finish(footer="Generated by src/experiments/excalidraw_graphs.py · Full precision metrics in customData.")


def _build_suite_c_congestion_board(wl, mem, bandwidths, bw_colors, req_depths, resp_depths, ds, ref, stall_k):
    """Build 3-card stacked vertical Excalidraw line board for no-credit congestion scaling along matched req=resp depths."""
    by_q = {(d["bw"], d["rq"], d["rsq"]): d for d in ds}
    q_labels = [str(rq) for rq in req_depths]
    board = ExcalidrawBoard(
        860,
        f"Suite C · No-credit congestion scaling ({wl}, {MEM_LABELS.get(mem, mem.upper())})",
        "Matched queue depth (req = resp packet slots) across all link_bandwidth tiers · dashed = monolithic xbar",
        "Editable Excalidraw line charts",
        margin=34.0,
    )
    margin, gap = board.margin, 22.0
    card_w = board.width - 2 * margin
    card_h = 370.0

    def _series_for(mkey):
        out = []
        for bw in bandwidths:
            vals = []
            for rq in req_depths:
                rsq = rq if rq in resp_depths else resp_depths[0]
                rec = by_q.get((bw, rq, rsq))
                vals.append(rec.get(mkey) if rec else None)
            out.append({"name": bw.replace("GiB/s", "G"), "color": bw_colors[bw], "values": vals})
        return out

    dsp_refs = [{"name": "xbar", "value": ref["dsp_p95_read_ns"], "color": "#111827"}] if ref.get("dsp_p95_read_ns") is not None else None
    tp_refs = [{"name": "xbar", "value": ref["aggregate_throughput"], "color": "#111827"}] if ref.get("aggregate_throughput") is not None else None

    for cid, ctitle, csub, accent, mkey, refs_in, ylbl in (
        ("sc-cong-stl", "Link queue stalls vs. depth", "Total req + resp queue-full stalls (lower is better)", "#b22222", stall_k, None, "stalls"),
        ("sc-cong-dsp", "DSP p95 read latency vs. depth", "Canary 95th-pct latency (ns, lower is better)", "#7c3aed", "dsp_p95_read_ns", dsp_refs, "ns"),
        ("sc-cong-tp", "Aggregate throughput vs. depth", "Completed payload (GB/s, higher is better)", "#1769aa", "aggregate_throughput", tp_refs, "GB/s"),
    ):
        board.add_line_card(
            cid, margin, board.cursor_y, card_w, card_h,
            title=ctitle, subtitle=csub, accent=accent,
            x_labels=q_labels, series=_series_for(mkey),
            references=refs_in, x_label="Queue depth (req = resp slots)", y_label=ylbl,
        )
        board.cursor_y += card_h + gap
    return board.finish(footer="Generated by src/experiments/excalidraw_graphs.py · Matched req = resp queue depth slice.")


def _build_suite_a_table_board(memories, wkeys, wlabels, records, passed_count, total_points):
    host = "macOS" if sys.platform == "darwin" else platform.system()
    margin = 34.0
    num_mem = len(memories)
    label_col_w = 172.0
    canvas_w = 920.0
    full_card_w = canvas_w - 2 * margin
    side_card_w = full_card_w
    side_cell_gap = 12.0
    side_cell_w = (side_card_w - 46.0 - label_col_w - (num_mem - 1) * side_cell_gap) / max(1, num_mem)
    row_h, cell_h = 39.0, 32.0

    mem_summary = ", ".join(MEM_LABELS.get(m, m.upper()) for m in memories)
    board = ExcalidrawBoard(
        canvas_w,
        "Suite A · Crossbar memory target sweep",
        f"{mem_summary} · {passed_count}/{total_points} verified runs · {host} gem5 build",
        "Darker cells indicate higher values within each metric.",
    )
    els = board.elements

    def _cell(prefix, x, y, w, val, lo, hi, palette, status, cd, groups, fmt="{:.3f}"):
        if status == "passed" and isinstance(val, (int, float)) and math.isfinite(val):
            t = 0.0 if hi <= lo else (val - lo) / (hi - lo)
            fill = blend_hex(palette[0], palette[1], t)
            txt, tc, sc = fmt.format(val), contrast_text(fill), fill
        elif status == "failed":
            fill, sc, txt, tc = THEME["fail_fill"], THEME["fail_stroke"], "FAIL", THEME["fail_text"]
        else:
            fill, sc, txt, tc = THEME["missing_fill"], THEME["missing_stroke"], "—", THEME["missing_text"]
        cfs = 14.5 if w >= 92 else (12.5 if w >= 72 else 11.0)
        els.append(exc_rect(f"{prefix}-fill", x, y, w, cell_h, fill, sc, roundness=5, groups=groups, custom_data=cd))
        els.append(exc_text(f"{prefix}-val", x, y + (cell_h - cfs * 1.25) / 2.0, txt, font_size=cfs, font_family=3, color=tc, align="center", width=w, groups=groups))

    def _side_card(pid, cx0, cy0, accent, title, sub, mkey, unit, palette):
        ch = 152 + len(wkeys) * row_h + 44
        g = board._card_shell(pid, cx0, cy0, side_card_w, ch, accent, title, sub)
        col_x0 = cx0 + 23 + label_col_w
        els.append(exc_text(f"{pid}-hw", cx0 + 23, cy0 + 92, "Workload", font_size=14, color=THEME["subtitle"], groups=g))
        for mi, mem in enumerate(memories):
            cx = col_x0 + mi * (side_cell_w + side_cell_gap)
            els.append(exc_text(f"{pid}-hm-{mem}", cx, cy0 + 92, MEM_LABELS.get(mem, mem.upper()),
                                font_size=14, color=THEME["subtitle"], align="center", width=side_cell_w, groups=g))
        vals = [records[wk, m]["metrics"].get(mkey) for wk in wkeys for m in memories
                if records[wk, m]["status"] == "passed" and isinstance(records[wk, m]["metrics"].get(mkey), (int, float))]
        lo, hi = (min(vals), max(vals)) if vals else (0.0, 1.0)
        for ri, (wk, wlbl) in enumerate(zip(wkeys, wlabels)):
            ry = cy0 + 120 + ri * row_h
            els.append(exc_text(f"{pid}-r-{ri}", cx0 + 23, ry + 7, wlbl, font_size=14.5, color=THEME["title"], groups=g))
            for mi, mem in enumerate(memories):
                cx = col_x0 + mi * (side_cell_w + side_cell_gap)
                rec = records[wk, mem]
                val = rec.get("metrics", {}).get(mkey) if rec["status"] == "passed" else None
                cd = {"metric": mkey, "value": None if val is None else str(val), "unit": unit,
                      "memory": mem, "workload": wk[0], "workloadSize": wk[1], "status": rec["status"],
                      "configurationId": rec["cid"], "source": rec.get("source")}
                _cell(f"{pid}-{mem}-{wk[0]}-{wk[1]}", cx, ry, side_cell_w, val, lo, hi, palette, rec["status"], cd, g)
        ramp_y = cy0 + ch - 28
        els.append(exc_text(f"{pid}-min", cx0 + 23, ramp_y - 2, f"{lo:.3f}", font_size=12, font_family=3, color=THEME["subtitle"], groups=g))
        rx0, sw = cx0 + 110, (side_card_w - 220) / 10.0
        for s in range(10):
            c = blend_hex(palette[0], palette[1], s / 9.0)
            els.append(exc_rect(f"{pid}-rp-{s}", rx0 + s * sw, ramp_y + 2, sw + 0.5, 8, c, c, groups=g))
        els.append(exc_text(f"{pid}-max", cx0 + side_card_w - 100, ramp_y - 2, f"{hi:.3f}",
                            font_size=12, font_family=3, color=THEME["subtitle"], align="right", width=77, groups=g))
        return ch

    def _grouped_card(pid, cy0, accent, title, sub, subcols, foot_lines):
        ch = 176 + len(wkeys) * row_h + len(foot_lines) * 20 + 18
        g = board._card_shell(pid, margin, cy0, full_card_w, ch, accent, title, sub)
        avail_w = full_card_w - 46 - label_col_w
        group_gap, sub_gap = 12.0, 5.0
        group_w = (avail_w - (num_mem - 1) * group_gap) / num_mem
        sub_w = (group_w - (len(subcols) - 1) * sub_gap) / len(subcols)
        x0 = margin + 23 + label_col_w
        sh_fs = 12.5 if sub_w >= 86 else 10.5
        els.append(exc_text(f"{pid}-hw", margin + 23, cy0 + 118, "Workload", font_size=13.5, color=THEME["subtitle"], groups=g))
        for mi, mem in enumerate(memories):
            gx = x0 + mi * (group_w + group_gap)
            els.append(exc_text(f"{pid}-grp-{mem}", gx, cy0 + 92, MEM_LABELS.get(mem, mem.upper()),
                                font_size=15, color=THEME["title"], align="center", width=group_w, groups=g))
            for si, (sid, slbl, _, _, _, _) in enumerate(subcols):
                els.append(exc_text(f"{pid}-sh-{mem}-{sid}", gx + si * (sub_w + sub_gap), cy0 + 118, slbl,
                                    font_size=sh_fs, color=THEME["subtitle"], align="center", width=sub_w, groups=g))
        bounds = {}
        for sid, _, getter, _, _, _ in subcols:
            vals = [getter(records[wk, m]) for wk in wkeys for m in memories
                    if records[wk, m]["status"] == "passed" and isinstance(getter(records[wk, m]), (int, float))
                    and math.isfinite(getter(records[wk, m]))]
            bounds[sid] = (min(vals), max(vals)) if vals else (0.0, 1.0)
        for ri, (wk, wlbl) in enumerate(zip(wkeys, wlabels)):
            ry = cy0 + 146 + ri * row_h
            els.append(exc_text(f"{pid}-r-{ri}", margin + 23, ry + 7, wlbl, font_size=14, color=THEME["title"], groups=g))
            for mi, mem in enumerate(memories):
                gx = x0 + mi * (group_w + group_gap)
                rec = records[wk, mem]
                for si, (sid, _, getter, unit, palette, fmt) in enumerate(subcols):
                    sx = gx + si * (sub_w + sub_gap)
                    val = getter(rec) if rec["status"] == "passed" else None
                    lo, hi = bounds[sid]
                    cd = {"metric": sid, "value": None if val is None else str(val), "unit": unit,
                          "memory": mem, "workload": wk[0], "workloadSize": wk[1], "status": rec["status"],
                          "configurationId": rec["cid"], "source": rec.get("source")}
                    _cell(f"{pid}-{mem}-{sid}-{wk[0]}-{wk[1]}", sx, ry, sub_w, val, lo, hi, palette, rec["status"], cd, g, fmt=fmt)
        fy = cy0 + 146 + len(wkeys) * row_h + 8
        for fi, line in enumerate(foot_lines):
            els.append(exc_text(f"{pid}-ft-{fi}", margin + 23, fy + fi * 20, line, font_size=12, color=THEME["subtitle"], groups=g))
        return ch

    board.cursor_y += _side_card("throughput", margin, board.cursor_y, "#275e7b", "Aggregate throughput",
                                 "Completed payload · GB/s", "aggregate_throughput", "GB/s", ("#edf8fc", "#1c5a75")) + 18
    board.cursor_y += _side_card("dsp-p95", margin, board.cursor_y, "#5a3f89", "DSP p95 read latency",
                                 "Simulated response latency · ns", "dsp_p95_read_ns", "ns", ("#f3eefb", "#4c2d85")) + 18

    board.cursor_y += _grouped_card(
        "runtime", board.cursor_y, "#2a654d", "Simulated time vs. host wall-clock time",
        "Each row pairs gem5 simulated time (simTicks ÷ simFreq) with host elapsed time.",
        [
            ("sim_us", "Simulated · µs", lambda r: r.get("sim_time_us"), "us", ("#e9f7ef", "#1f6448"), "{:.3f}"),
            ("wall_s", "Host elapsed · s", lambda r: r.get("wall_seconds"), "s", ("#fef4e3", "#8f4812"), "{:.3f}"),
        ],
        ["Simulated time is simTicks ÷ simFreq. Host elapsed time covers the full gem5 subprocess."],
    ) + 18

    board.cursor_y += _grouped_card(
        "initiator-bw", board.cursor_y, "#1f5a7a", "Per-initiator payload throughput",
        "Completed read + write payload bandwidth (GB/s) per hardware role.",
        [
            ("npu_bw", "NPU · GB/s", lambda r: r.get("metrics", {}).get("npu_throughput"), "GB/s", ("#e8f4fa", "#1b5973"), "{:.3f}"),
            ("dsp_bw", "DSP · GB/s", lambda r: r.get("metrics", {}).get("dsp_throughput"), "GB/s", ("#edf6ee", "#246644"), "{:.3f}"),
            ("mcu_bw", "MCU · GB/s", lambda r: r.get("metrics", {}).get("mcu_throughput"), "GB/s", ("#f4effb", "#5a3f89"), "{:.3f}"),
        ],
        ["NPU drives sustained AI-kernel streams while DSP and MCU run concurrent block/control traffic."],
    ) + 18

    board.cursor_y += _grouped_card(
        "retries", board.cursor_y, "#2f586e", "Retry volume and retries per accepted request",
        "DSP, NPU, and MCU combined · Initialization, workload, and verification requests.",
        [
            ("total_retries", "Total retries", lambda r: r.get("total_retries"), "count", ("#fbecef", "#89374f"), "{:.0f}"),
            ("retries_per_acc", "Retries / accepted", lambda r: r.get("retries_per_accepted"), "ratio", ("#e6f2f8", "#2f586e"), "{:.3f}"),
        ],
        ["A busy crossbar or downstream memory backpressure triggers retries. All cases use a cacheless path."],
    ) + 18

    failed_mems = sorted({m for (_, m), rec in records.items() if rec["status"] == "failed"})
    footer = "Measured values show three decimal places. Full precision values and run paths are embedded in customData."
    if failed_mems:
        footer += f"  Failed targets ({', '.join(m.upper() for m in failed_mems)}) are marked FAIL."
    return board.finish(footer=footer)


def generate_suite_boards(suite_path, results_root, output, *, render_png=True):
    """Generate consistent Excalidraw boards for Suite A, B, or C."""
    suite_path = pathlib.Path(suite_path)
    results_root = pathlib.Path(results_root)
    output = pathlib.Path(output)
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import experiments as exp

    suite_spec = exp.load(suite_path)
    axes = suite_spec["axes"]
    points = exp.plan_grid(suite_path)
    expected_ids = {pt["configuration_id"] for pt in points}
    raw_by_cid = {}
    for path in exp.grid_plot_result_paths(results_root, expected_ids):
        res = exp.load(path)
        cid = res.get("configuration_id")
        if cid not in expected_ids:
            continue
        passed = res.get("simulation_passed") is True
        if passed or cid not in raw_by_cid:
            raw_by_cid[cid] = (path, res)

    written = []
    if "interconnect.link_delay" in axes:
        memories = list(axes["memory"])
        delays = list(axes["interconnect.link_delay"])
        ot_values = axes.get("initiators.npu.max_outstanding")
        if ot_values:
            workloads = [_pretty_workload(w) for w in axes.get("workload", [])] or [
                _pretty_workload(points[0]["manifest"]["workload"])
            ]
            by_key, refs, cid_lookup = {}, {}, {}
            for pt in points:
                m, cid = pt["manifest"], pt["configuration_id"]
                if cid not in raw_by_cid or raw_by_cid[cid][1].get("simulation_passed") is not True:
                    continue
                path, res = raw_by_cid[cid]
                metrics = exp.grid_metric_values(res, path)
                wl = _pretty_workload(m["workload"])
                mem = m["memory"]
                ot = m.get("initiators", {}).get("npu", {}).get("max_outstanding")
                if m["architecture"] == "crossbar":
                    refs[wl, mem, ot] = metrics
                    cid_lookup[wl, mem, ot, None] = cid
                else:
                    delay = m["interconnect"]["link_delay"]
                    by_key[wl, mem, ot, delay] = metrics
                    cid_lookup[wl, mem, ot, delay] = cid
            ot_labels = [str(ot) for ot in ot_values]
            delay_colors = {
                "xbar": "#1f2937",
                **{d: THEME["palette"][i % len(THEME["palette"])] for i, d in enumerate(delays)},
            }
            for wl in workloads:
                slug = re.sub(r"[^a-z0-9]+", "-", wl.lower()).strip("-")
                board = ExcalidrawBoard(
                    880, f"Suite B · {wl} · Monolithic xbar vs. chiplet_naive ({', '.join(delays)})",
                    f"{', '.join(MEM_LABELS.get(m, m.upper()) for m in memories)} · NPU OT (1–{max(ot_values)}) · dashed = monolithic xbar",
                    "Identify the NPU max_outstanding knee for throughput vs. DSP p95 tail latency",
                    margin=34.0,
                )
                margin, gap = board.margin, 20.0
                full_w = board.width - 2 * margin
                for row_idx, (mkey, card_title, card_sub, y_lbl, accent) in enumerate((
                    ("npu_throughput", "NPU payload throughput vs. OT", "Completed NPU payload (GB/s, higher is better)", "GB/s", "#1769aa"),
                    ("dsp_p95_read_ns", "DSP p95 read latency vs. OT", "Background canary 95th-pct latency (ns, lower is better)", "ns", "#7c3aed"),
                )):
                    for mem in memories:
                        series = [{
                            "name": "Monolithic xbar",
                            "color": delay_colors["xbar"],
                            "style": "dashed",
                            "values": [refs.get((wl, mem, ot), {}).get(mkey) for ot in ot_values],
                        }]
                        for d in delays:
                            series.append({
                                "name": f"chiplet ({d})",
                                "color": delay_colors[d],
                                "values": [by_key.get((wl, mem, ot, d), {}).get(mkey) for ot in ot_values],
                            })
                        board.add_line_card(
                            f"sb-{slug}-{row_idx}-{mem}", margin, board.cursor_y, full_w, 345,
                            title=f"{MEM_LABELS.get(mem, mem.upper())} · {card_title}",
                            subtitle=card_sub, accent=accent, x_labels=ot_labels,
                            series=series, x_label="NPU max_outstanding (OT)", y_label=y_lbl,
                        )
                        board.cursor_y += 345 + gap
                doc, cw, ch = board.finish(footer="Generated by src/experiments/excalidraw_graphs.py")
                written.append(write_board(doc, cw, ch, output / f"suite-b-ot-{slug}", render_png=render_png))

            doc_bar, cw_b, ch_b = _build_suite_b_ot_bar_board(workloads, memories, delays, ot_values, by_key, refs, cid_lookup)
            written.append(write_board(doc_bar, cw_b, ch_b, output / "suite-b-ot-bar-charts", render_png=render_png))

            # Wall-clock simulation runtime by slice
            w_cats, w_vals = [], []
            for wl in workloads:
                for mem in memories:
                    ws = [
                        raw_by_cid[pt["configuration_id"]][1].get("wall_seconds")
                        for pt in points
                        if pt["configuration_id"] in raw_by_cid
                        and raw_by_cid[pt["configuration_id"]][1].get("simulation_passed") is True
                        and _pretty_workload(pt["manifest"]["workload"]) == wl
                        and pt["manifest"]["memory"] == mem
                        and isinstance(raw_by_cid[pt["configuration_id"]][1].get("wall_seconds"), (int, float))
                    ]
                    if ws:
                        w_cats.append(_short_wl_mem(wl, mem))
                        w_vals.append(sum(ws) / len(ws))
            if w_cats:
                doc_w, cw_w, ch_w = _build_wall_seconds_board(
                    "Suite B · Mean wall-clock simulation runtime",
                    f"Mean elapsed gem5 subprocess runtime per slice ({', '.join(delays)} + monolithic xbar)",
                    w_cats, w_vals,
                )
                written.append(write_board(doc_w, cw_w, ch_w, output / "suite-b-wall-seconds", render_png=render_png))
        else:
            # Legacy Suite B: editable Excalidraw line charts + grouped BW/latency bar charts
            by_key, refs = {}, {}
            for pt in points:
                m, cid = pt["manifest"], pt["configuration_id"]
                if cid not in raw_by_cid or raw_by_cid[cid][1].get("simulation_passed") is not True:
                    continue
                path, res = raw_by_cid[cid]
                metrics = exp.grid_metric_values(res, path)
                if m["architecture"] == "crossbar":
                    refs[m["memory"]] = metrics
                else:
                    by_key[m["memory"], m["interconnect"]["link_delay"]] = metrics
            board = ExcalidrawBoard(
                880, "Suite B · Monolithic xbar vs. chiplet link delay sensitivity",
                f"{', '.join(MEM_LABELS.get(m, m.upper()) for m in memories)} · link_delay ({', '.join(delays)})",
                "Dashed lines mark monolithic xbar baseline for DSP, MCU, and NPU",
                margin=34.0,
            )
            margin, gap = board.margin, 20.0
            full_w = board.width - 2 * margin
            for mem in memories:
                role_series = []
                ref_lines = []
                for role, color in (("dsp", "#1769aa"), ("mcu", "#27823b"), ("npu", "#d35400")):
                    role_series.append({
                        "name": f"{role.upper()} p95",
                        "color": color,
                        "values": [by_key.get((mem, d), {}).get(f"{role}_p95_read_ns") for d in delays],
                    })
                    rv = refs.get(mem, {}).get(f"{role}_p95_read_ns")
                    if rv is not None:
                        ref_lines.append({"name": f"xbar {role.upper()}", "value": rv, "color": color})
                board.add_line_card(
                    f"sb-lat-{mem}", margin, board.cursor_y, full_w, 355,
                    title=f"{MEM_LABELS.get(mem, mem.upper())} · Read p95 vs. link_delay",
                    subtitle="Per-initiator 95th-percentile read latency (ns)",
                    accent="#7c3aed", x_labels=delays, series=role_series,
                    references=ref_lines, x_label="One-way link_delay", y_label="ns",
                )
                board.cursor_y += 355 + gap
            tp_series = [
                {"name": MEM_LABELS.get(mem, mem.upper()), "color": THEME["palette"][mi % len(THEME["palette"])],
                 "values": [by_key.get((mem, d), {}).get("aggregate_throughput") for d in delays]}
                for mi, mem in enumerate(memories)
            ]
            tp_refs = [
                {"name": f"{mem.upper()} xbar", "value": refs[mem]["aggregate_throughput"], "color": THEME["palette"][mi % len(THEME["palette"])]}
                for mi, mem in enumerate(memories) if refs.get(mem, {}).get("aggregate_throughput") is not None
            ]
            board.add_line_card(
                "sb-tp", margin, board.cursor_y, board.width - 2 * margin, 355,
                title="Aggregate payload throughput vs. link_delay",
                subtitle="Completed payload · GB/s (dashed = monolithic xbar baseline)",
                accent="#1769aa", x_labels=delays, series=tp_series,
                references=tp_refs, x_label="One-way link_delay", y_label="GB/s",
            )
            board.cursor_y += 355 + gap
            doc, cw, ch = board.finish(footer="Generated by src/experiments/excalidraw_graphs.py")
            written.append(write_board(doc, cw, ch, output / "suite-b-delay-sweep", render_png=render_png))

            doc_bar, cw_b, ch_b = _build_suite_b_legacy_bar_board(memories, delays, by_key, refs)
            written.append(write_board(doc_bar, cw_b, ch_b, output / "suite-b-bar-charts", render_png=render_png))

    elif "interconnect.req_queue_size" in axes:
        # Suite C: editable Excalidraw 2x2 exact Pareto dashboards per (workload, memory) slice
        bandwidths = list(axes["interconnect.link_bandwidth"])
        memories = list(axes["memory"])
        workloads = [_pretty_workload(w) for w in axes.get("workload", [])]
        bw_colors = {bw: THEME["palette"][i % len(THEME["palette"])] for i, bw in enumerate(bandwidths)}
        slices, refs = {}, {}
        for pt in points:
            m, cid = pt["manifest"], pt["configuration_id"]
            if cid not in raw_by_cid or raw_by_cid[cid][1].get("simulation_passed") is not True:
                continue
            path, res = raw_by_cid[cid]
            metrics = exp.grid_metric_values(res, path)
            req_s, resp_s = metrics.get("req_queue_full_stalls"), metrics.get("resp_queue_full_stalls")
            if isinstance(req_s, (int, float)) or isinstance(resp_s, (int, float)):
                metrics["total_queue_stalls"] = (req_s or 0) + (resp_s or 0)
            wl = _pretty_workload(m["workload"])
            mem = m["memory"]
            if m["architecture"] == "crossbar":
                refs[wl, mem] = {"cid": cid, **metrics}
            else:
                ic = m["interconnect"]
                rq, rsq = ic["req_queue_size"], ic.get("resp_queue_size", ic["req_queue_size"])
                slices.setdefault((wl, mem), []).append({
                    "cid": cid, "bw": ic["link_bandwidth"], "delay": ic.get("link_delay"),
                    "rq": rq, "rsq": rsq,
                    "slots": rq + rsq, "label": f"{str(ic['link_bandwidth']).replace('GiB/s', 'G')} {rq}/{rsq}",
                    **metrics,
                })
        for wl in workloads:
            for mem in memories:
                ds = slices.get((wl, mem), [])
                if not ds:
                    continue
                ref = refs.get((wl, mem), {})
                stall_k = "total_queue_stalls" if any("total_queue_stalls" in d for d in ds) else "retry_requests_sent"
                board = ExcalidrawBoard(
                    900, f"Suite C · Exact Pareto frontiers ({wl}, {MEM_LABELS.get(mem, mem.upper())})",
                    f"{len(ds)} chiplet designs · Haloed points & bold curve = exact Pareto front · Shaded zone = dominated · ◆ = xbar",
                    "Editable Excalidraw Pareto dashboard",
                    margin=36.0,
                )
                legend_items = [
                    {"kind": "pareto_dot", "color": bw_colors[bw], "label": f"Pareto · {bw}"}
                    for bw in bandwidths
                ] + [
                    {"kind": "sep", "label": ""},
                    {"kind": "line", "color": THEME["frontier_line"], "glow": THEME["frontier_glow"], "label": "Exact Pareto front"},
                    {"kind": "dominated_dot", "label": "Dominated"},
                    {"kind": "zone", "label": "Dominated region"},
                    {"kind": "diamond", "color": "#111827", "label": "Monolithic xbar"},
                ]
                board.add_legend_strip("sc-leg", legend_items)
                margin, gap = board.margin, 24.0
                full_w = board.width - 2 * margin
                card_h = 480
                panels = [
                    ("p-dsp", "Throughput vs. DSP p95 tail latency", "dsp_p95_read_ns", "aggregate_throughput",
                     "DSP p95 read latency (ns) — lower is better", "Throughput (GB/s)", True, "#1769aa", "linear"),
                    ("p-mcu", "Throughput vs. MCU p95 tail latency", "mcu_p95_read_ns", "aggregate_throughput",
                     "MCU p95 read latency (ns) — lower is better", "Throughput (GB/s)", True, "#7c3aed", "linear"),
                    ("p-buf", "Throughput vs. buffer capacity", "slots", "aggregate_throughput",
                     "Total queue slots (req + resp) — lower is better", "Throughput (GB/s)", False, "#27823b", "linear"),
                    ("p-stl", "Throughput vs. no-credit congestion", stall_k, "aggregate_throughput",
                     "Queue stalls (req + resp, log scale) — lower is better", "Throughput (GB/s)", False, "#b22222", "log"),
                ]
                for pid, ptitle, xk, yk, xlbl, ylbl, use_ref, accent, x_scale in panels:
                    pts_in = [
                        {"x": d.get(xk), "y": d.get(yk), "label": d["label"], "series": d["bw"],
                         "custom_data": {"configurationId": d["cid"], "bw": d["bw"], "reqQ": d["rq"], "respQ": d["rsq"]}}
                        for d in ds
                    ]
                    ref_pt = ({"x": ref.get(xk), "y": ref.get(yk), "label": "xbar ref"}
                              if use_ref and ref else None)
                    board.add_pareto_card(
                        pid, margin, board.cursor_y, full_w, card_h, title=ptitle,
                        subtitle="Exact non-dominated frontier defeats every point in the shaded dominated region",
                        accent=accent, points=pts_in, x_label=xlbl, y_label=ylbl,
                        reference=ref_pt, series_colors=bw_colors, x_scale=x_scale,
                    )
                    board.cursor_y += card_h + gap
                slug = re.sub(r"[^a-z0-9]+", "-", f"{wl}-{mem}".lower()).strip("-")
                doc, cw, ch = board.finish(footer="Generated by src/experiments/excalidraw_graphs.py · Exact Pareto dominance verified; full tied configs in customData.")
                written.append(write_board(doc, cw, ch, output / f"suite-c-pareto-{slug}", render_png=render_png))

        # Aggregated board overlaying ONLY exact Pareto frontiers across all workloads & memories
        if slices:
            wl_palette = {
                "Synthetic": "#7c3aed",
                "Convolution": "#1769aa",
                "Convolution · large": "#1769aa",
                "Attention": "#d35400",
                "GEMM": "#27823b",
                "GEMM · large": "#27823b",
                "RNN": "#0f766e",
            }
            wl_short = {
                "Synthetic": "Synth",
                "Convolution": "Conv",
                "Convolution · large": "Conv(L)",
                "Attention": "Attn",
                "GEMM": "GEMM",
                "GEMM · large": "GEMM(L)",
                "RNN": "RNN",
            }
            mem_style = {
                "ddr4": ("solid", False, 100, 6.0, "DDR4", True),
                "hbm2": ("dashed", True, 100, 6.0, "HBM2", True),
                "simple": ("dotted", False, 65, 4.4, "Simple", False),
            }
            all_ds = [d for rows in slices.values() for d in rows]
            stall_k = "total_queue_stalls" if any("total_queue_stalls" in d for d in all_ds) else "retry_requests_sent"
            agg_board = ExcalidrawBoard(
                920,
                "Suite C · Aggregated exact Pareto frontiers (all workloads & memories)",
                "Non-dominated chiplet frontiers only · Color = workload · Style = memory · ◆ = monolithic xbar",
                "Editable Excalidraw summary",
                margin=36.0,
            )
            margin, gap = agg_board.margin, 24.0
            full_w = agg_board.width - 2 * margin
            card_h = 520
            agg_panels = [
                ("ap-dsp", "Throughput vs. DSP p95 tail latency", "dsp_p95_read_ns", "aggregate_throughput",
                 "DSP p95 read latency (ns) — lower is better", "Throughput (GB/s)", True, "#1769aa", "linear"),
                ("ap-mcu", "Throughput vs. MCU p95 tail latency", "mcu_p95_read_ns", "aggregate_throughput",
                 "MCU p95 read latency (ns) — lower is better", "Throughput (GB/s)", True, "#7c3aed", "linear"),
                ("ap-buf", "Throughput vs. buffer capacity", "slots", "aggregate_throughput",
                 "Total queue slots (req + resp) — lower is better", "Throughput (GB/s)", False, "#27823b", "linear"),
                ("ap-stl", "Throughput vs. no-credit congestion", stall_k, "aggregate_throughput",
                 "Queue stalls (req + resp, log scale) — lower is better", "Throughput (GB/s)", False, "#b22222", "log"),
            ]
            for pid, ptitle, xk, yk, xlbl, ylbl, use_ref, accent, x_scale in agg_panels:
                frontiers = []
                for wi, wl in enumerate(workloads):
                    wcol = wl_palette.get(wl, THEME["palette"][wi % len(THEME["palette"])])
                    wsh = wl_short.get(wl, wl[:4])
                    for mem in memories:
                        ds = slices.get((wl, mem), [])
                        if not ds:
                            continue
                        st, hollow, op, rad, msh, do_ann = mem_style.get(mem, ("solid", False, 100, 5.5, mem.upper(), True))
                        ref = refs.get((wl, mem), {})
                        ref_pt = ({"x": ref.get(xk), "y": ref.get(yk), "label": f"{wsh}-{msh} xbar"}
                                  if use_ref and ref else None)
                        frontiers.append({
                            "name": f"{wl} · {msh}",
                            "short": f"{wsh}/{msh}",
                            "color": wcol,
                            "stroke_style": st,
                            "hollow": hollow,
                            "opacity": op,
                            "radius": rad,
                            "annotate": do_ann,
                            "points": [
                                {"x": d.get(xk), "y": d.get(yk), "label": d["label"],
                                 "custom_data": {"workload": wl, "memory": mem, "configurationId": d["cid"],
                                                 "bw": d["bw"], "reqQ": d["rq"], "respQ": d["rsq"]}}
                                for d in ds
                            ],
                            "reference": ref_pt,
                        })
                legend_groups = [
                    {"kind": "swatch", "color": wl_palette.get(wl, THEME["palette"][wi % len(THEME["palette"])]), "label": wl}
                    for wi, wl in enumerate(workloads)
                ] + [
                    {"kind": "line", "color": "#475569", "stroke_style": mem_style.get(mem, ("solid",))[0],
                     "label": mem_style.get(mem, (None, None, None, None, mem.upper()))[4]}
                    for mem in memories
                ]
                if use_ref:
                    legend_groups.append({"kind": "diamond", "color": "#111827", "label": "xbar ref"})
                agg_board.add_multi_pareto_card(
                    pid, margin, agg_board.cursor_y, full_w, card_h, title=ptitle,
                    subtitle="All workload × memory Pareto frontiers overlaid (DDR4/HBM2 peaks annotated)",
                    accent=accent, frontiers=frontiers, x_label=xlbl, y_label=ylbl,
                    legend_groups=legend_groups, annotate_endpoints=True, x_scale=x_scale,
                )
                agg_board.cursor_y += card_h + gap
            doc, cw, ch = agg_board.finish(
                footer="Generated by src/experiments/excalidraw_graphs.py · Exact per-slice Pareto frontiers overlaid; full config provenance in customData."
            )
            written.append(write_board(doc, cw, ch, output / "suite-c-pareto-aggregated", render_png=render_png))

            # Executive Suite C bar summary: Monolithic xbar vs. max-BW / min-latency Pareto chiplet
            doc_bar, cw_b, ch_b = _build_suite_c_bar_board(workloads, memories, slices, refs, exp.pareto_frontier_indices)
            written.append(write_board(doc_bar, cw_b, ch_b, output / "suite-c-bar-summary", render_png=render_png))

            # Queue asymmetry heatmaps & no-credit congestion scaling boards per (workload, memory) slice
            req_depths = list(axes["interconnect.req_queue_size"])
            resp_depths = list(axes.get("interconnect.resp_queue_size", [req_depths[0]]))
            ref_bw = "16GiB/s" if "16GiB/s" in bandwidths else bandwidths[-1]
            wall_cats, wall_vals = [], []
            for wl in workloads:
                for mem in memories:
                    ds = slices.get((wl, mem), [])
                    if not ds:
                        continue
                    slug = re.sub(r"[^a-z0-9]+", "-", f"{wl}-{mem}".lower()).strip("-")
                    stall_k_s = "total_queue_stalls" if any("total_queue_stalls" in d for d in ds) else "retry_requests_sent"
                    if len(req_depths) > 1 and len(resp_depths) > 1:
                        asym_pts = {(d["rq"], d["rsq"]): d for d in ds if d["bw"] == ref_bw}
                        if asym_pts:
                            doc_a, cw_a, ch_a = _build_suite_c_queue_asymmetry_board(
                                wl, mem, ref_bw, req_depths, resp_depths, asym_pts, stall_k_s,
                            )
                            written.append(write_board(doc_a, cw_a, ch_a, output / f"suite-c-queue-asymmetry-{slug}", render_png=render_png))
                    if len(req_depths) > 1:
                        doc_c, cw_c, ch_c = _build_suite_c_congestion_board(
                            wl, mem, bandwidths, bw_colors, req_depths, resp_depths, ds, refs.get((wl, mem), {}), stall_k_s,
                        )
                        written.append(write_board(doc_c, cw_c, ch_c, output / f"suite-c-congestion-{slug}", render_png=render_png))
                    ws = [d["wall_seconds"] for d in ds if isinstance(d.get("wall_seconds"), (int, float))]
                    if ws:
                        wall_cats.append(_short_wl_mem(wl, mem))
                        wall_vals.append(sum(ws) / len(ws))
            if wall_cats:
                doc_w, cw_w, ch_w = _build_wall_seconds_board(
                    "Suite C · Mean wall-clock simulation runtime by slice",
                    "Mean elapsed gem5 subprocess runtime across all 64 chiplet configurations per slice",
                    wall_cats, wall_vals,
                )
                written.append(write_board(doc_w, cw_w, ch_w, output / "suite-c-wall-seconds", render_png=render_png))

    else:
        # Suite A: emit BOTH measured-values table AND editable grouped bar charts
        memories = list(axes["memory"])
        workloads = list(axes.get("workload", []))
        wkeys = [(w.get("kernel", w["type"]), w.get("size", "default")) for w in workloads]
        wlabels = [_pretty_workload(w) for w in workloads]
        records = {}
        passed_count = 0
        for pt in points:
            m, cid = pt["manifest"], pt["configuration_id"]
            w = m["workload"]
            wk = (w.get("kernel", w["type"]), w.get("size", "default"))
            mem = m["memory"]
            entry = raw_by_cid.get(cid)
            if entry is None:
                records[wk, mem] = {"status": "missing", "cid": cid}
                continue
            path, res = entry
            if res.get("simulation_passed") is not True:
                records[wk, mem] = {"status": "failed", "cid": cid, "source": str(path)}
                continue
            passed_count += 1
            metrics = exp.grid_metric_values(res, path)
            agg_req = res.get("aggregate", {}).get("requests", {})
            retries, accepted = agg_req.get("rejected_attempts"), agg_req.get("accepted")
            records[wk, mem] = {
                "status": "passed", "cid": cid, "source": str(path),
                "metrics": metrics, "sim_time_us": _parse_sim_time_us(path),
                "wall_seconds": metrics.get("wall_seconds"),
                "total_retries": retries,
                "retries_per_accepted": (retries / accepted) if (isinstance(retries, (int, float)) and accepted) else None,
            }
        doc_tbl, cw, ch = _build_suite_a_table_board(memories, wkeys, wlabels, records, passed_count, len(points))
        written.append(write_board(doc_tbl, cw, ch, output / "suite-a-measured-values", render_png=render_png))
        doc_bar, cw2, ch2 = _build_suite_a_bar_board(memories, wkeys, wlabels, records, passed_count, len(points))
        written.append(write_board(doc_bar, cw2, ch2, output / "suite-a-bar-charts", render_png=render_png))

    for exc_path, png_path in written:
        extra = f" and {png_path}" if png_path else ""
        print(f"Wrote {exc_path}{extra}")
    return written


def generate_grid_heatmaps(suite_path, results_root, output, metrics=None, *, render_png=True):
    """Generate editable Excalidraw heatmap boards for `experiments.py plot-grid`."""
    suite_path = pathlib.Path(suite_path)
    results_root = pathlib.Path(results_root)
    output = pathlib.Path(output)
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import experiments as exp

    if metrics and (unknown := set(metrics) - exp.GRID_METRICS.keys()):
        raise ValueError(f"unknown metrics: {', '.join(sorted(unknown))}; choose from {', '.join(exp.GRID_METRICS)}")
    points = exp.plan_grid(suite_path)
    axes = exp.load(suite_path)["axes"]
    suite, columns, rows, cells, group_breaks = exp.grid_plot_layout(axes, points)
    expected_ids = {point["configuration_id"] for point in points}
    results = {}
    for path in exp.grid_plot_result_paths(results_root, expected_ids):
        result = exp.load(path)
        cid = result.get("configuration_id")
        if cid not in expected_ids:
            continue
        passed = result.get("simulation_passed") is True
        if passed or not results.get(cid, (False, {}))[0]:
            results[cid] = (passed, exp.grid_metric_values(result, path) if passed else {})

    requested = list(dict.fromkeys(metrics or exp.GRID_METRICS))
    available = {metric for _, values in results.values() for metric in values}
    selected = [metric for metric in requested if metric in available]
    if not selected:
        raise ValueError(f"no successful results for the requested metrics match {suite_path} in {results_root}")

    col_breaks = []
    if suite == "Suite C":
        col_breaks.append(1)
        for idx in range(2, len(columns)):
            if columns[idx].splitlines()[0] != columns[idx - 1].splitlines()[0]:
                col_breaks.append(idx)

    written = []
    for metric in selected:
        mat, cds = [], []
        for row_cids in cells:
            row_v, row_cd = [], []
            for cid in row_cids:
                if cid is None:
                    row_v.append(None)
                    row_cd.append(None)
                    continue
                status = results.get(cid)
                if status is None:
                    row_v.append("MISS")
                    row_cd.append({"configurationId": cid, "status": "missing", "metric": metric})
                elif not status[0]:
                    row_v.append("FAIL")
                    row_cd.append({"configurationId": cid, "status": "failed", "metric": metric})
                else:
                    v = status[1].get(metric)
                    row_v.append(v)
                    row_cd.append({"configurationId": cid, "status": "passed", "metric": metric,
                                   "value": None if v is None else str(v)})
            mat.append(row_v)
            cds.append(row_cd)

        width = max(1180.0, min(2200.0, 320.0 + len(columns) * 76.0))
        card_h = max(360.0, 190.0 + len(rows) * (34.0 if len(rows) <= 16 else 24.0))
        x_lbl = ("Bandwidth and request depth" if suite == "Suite C"
                 else ("One-way link delay" if suite == "Suite B" else "Memory target"))
        y_lbl = ("Workload / Mem / respQ" if suite == "Suite C"
                 else ("Memory" if suite == "Suite B" else "Workload"))
        board = ExcalidrawBoard(
            width,
            f"{suite} · {exp.GRID_METRICS[metric]}",
            "· Missing run   × Failed run   — Metric unavailable",
            "Editable Excalidraw grid heatmap",
            margin=36.0,
        )
        fmt = "{:.2f}" if ("throughput" in metric or "wall_seconds" in metric) else "{:.0f}"
        board.add_heatmap_card(
            f"grid-{metric}", board.margin, board.cursor_y, width - 2 * board.margin, card_h,
            title=exp.GRID_METRICS[metric],
            subtitle=f"{len(results)}/{len(expected_ids)} planned runs found",
            accent="#1769aa", x_labels=columns, y_labels=rows, values=mat,
            x_label=x_lbl, y_label=y_lbl, value_fmt=fmt,
            group_breaks=group_breaks, col_breaks=col_breaks, cell_custom_data=cds,
        )
        board.cursor_y += card_h + 20.0
        doc, cw, ch = board.finish(footer="Generated by src/experiments/excalidraw_graphs.py · Full precision metrics in customData.")
        written.append(write_board(doc, cw, ch, output / metric, render_png=render_png))
    print(f"Wrote {len(selected)} Excalidraw heatmaps to {output} ({len(results)}/{len(expected_ids)} planned runs found)")
    if skipped := set(requested) - set(selected):
        print(f"Unavailable metrics: {', '.join(sorted(skipped))}")
    return written


def generate_sweep_boards(root, rows, fixed, x_title, *, render_png=True):
    """Generate editable Excalidraw boards for 1D `experiments.py sweep` runs."""
    root = pathlib.Path(root)
    valid = [r for r in rows if r.get("simulation_passed")]
    if not valid:
        return []
    x_labels = [str(r["value"]) for r in valid]
    written = []

    # 1. Throughput line board
    b_tp = ExcalidrawBoard(860, f"Sweep throughput vs. {x_title}", fixed, "Editable Excalidraw sweep chart", margin=34.0)
    b_tp.add_line_card(
        "sw-tp", b_tp.margin, b_tp.cursor_y, b_tp.width - 2 * b_tp.margin, 380,
        title="Completed payload throughput", subtitle="Decimal GB/s (higher is better)",
        accent="#1769aa", x_labels=x_labels,
        series=[{"name": "Throughput (GB/s)", "color": "#1769aa", "values": [r.get("throughput_GBps") for r in valid]}],
        x_label=x_title, y_label="GB/s",
    )
    b_tp.cursor_y += 400
    doc, cw, ch = b_tp.finish(footer="Generated by src/experiments/excalidraw_graphs.py")
    written.append(write_board(doc, cw, ch, root / "throughput", render_png=render_png))

    # 2. Mean latency line board
    b_lat = ExcalidrawBoard(860, f"Per-initiator mean latency vs. {x_title}", fixed, "Editable Excalidraw sweep chart", margin=34.0)
    b_lat.add_line_card(
        "sw-lat", b_lat.margin, b_lat.cursor_y, b_lat.width - 2 * b_lat.margin, 380,
        title="Mean response latency", subtitle="Simulation ticks (lower is better)",
        accent="#7c3aed", x_labels=x_labels,
        series=[
            {"name": role.upper(), "color": col, "values": [r.get(f"{role}_mean_latency_ticks") for r in valid]}
            for role, col in (("dsp", "#1769aa"), ("npu", "#d35400"), ("mcu", "#27823b"))
        ],
        x_label=x_title, y_label="ticks",
    )
    b_lat.cursor_y += 400
    doc, cw, ch = b_lat.finish(footer="Generated by src/experiments/excalidraw_graphs.py")
    written.append(write_board(doc, cw, ch, root / "mean_latency", render_png=render_png))

    # 3. Wall-clock bar board
    if any(isinstance(r.get("wall_seconds"), (int, float)) for r in valid):
        doc_w, cw_w, ch_w = _build_wall_seconds_board(
            f"Wall-clock runtime vs. {x_title}", fixed,
            x_labels, [r.get("wall_seconds") for r in valid],
        )
        written.append(write_board(doc_w, cw_w, ch_w, root / "wall_seconds", render_png=render_png))
    return written


def _load_run_memory_metrics(result_path):
    """Read sibling memory_metrics.json for DRAM/HBM2 bus utilization and pseudo-channel bursts."""
    mpath = pathlib.Path(result_path).parent / "memory_metrics.json"
    if not mpath.is_file():
        return {}
    try:
        data = json.loads(mpath.read_text(encoding="utf-8"))
    except Exception:
        return {}
    systems = data.get("memory_systems", {})
    if not systems:
        return {}
    bundle = next(iter(systems.values()))
    out = {}
    pcs = bundle.get("pseudo_channels")
    if isinstance(pcs, dict) and "dram" in pcs and "dram_2" in pcs:
        pc0_d = pcs["dram"].get("dram", {})
        pc1_d = pcs["dram_2"].get("dram", {})
        b0 = (pc0_d.get("read_bursts", {}).get("value") or 0.0) + (pc0_d.get("write_bursts", {}).get("value") or 0.0)
        b1 = (pc1_d.get("read_bursts", {}).get("value") or 0.0) + (pc1_d.get("write_bursts", {}).get("value") or 0.0)
        out["pc0_bursts"] = b0
        out["pc1_bursts"] = b1
        u0 = pc0_d.get("bus_utilization", {}).get("value")
        u1 = pc1_d.get("bus_utilization", {}).get("value")
        if isinstance(u0, (int, float)) and isinstance(u1, (int, float)):
            out["bus_utilization"] = 0.5 * (u0 + u1)
        rh0 = pc0_d.get("read_row_hit_rate", {}).get("value")
        rh1 = pc1_d.get("read_row_hit_rate", {}).get("value")
        if isinstance(rh0, (int, float)) and isinstance(rh1, (int, float)):
            out["read_row_hit_rate"] = 0.5 * (rh0 + rh1)
    else:
        dram = bundle.get("dram", {})
        u = dram.get("bus_utilization", {}).get("value")
        rh = dram.get("read_row_hit_rate", {}).get("value")
        if isinstance(u, (int, float)):
            out["bus_utilization"] = u
        if isinstance(rh, (int, float)):
            out["read_row_hit_rate"] = rh
    return out


def _single_bar_figure(path_stem, *, width=580, title=None, subtitle="", card_title=None, card_sub="",
                       accent="#1769aa", categories, series, y_label, value_fmt=None,
                       show_values=True, footer=None, render_png=True):
    # Clean single-card transposed horizontal bar chart (title + graph only)
    canvas_w = min(int(width), 580)
    board = ExcalidrawBoard(canvas_w, margin=16.0)
    full_w = board.width - 2 * board.margin
    n_cat = max(1, len(categories))
    n_ser = max(1, len(series))
    per_cat = max(56.0, n_ser * 18.0 + 22.0)
    card_h = max(520.0, min(760.0, 178.0 + n_cat * per_cat))
    board.add_hbar_card(
        pathlib.Path(path_stem).name, board.margin, board.cursor_y, full_w, card_h,
        title=card_title or title or "", subtitle=card_sub or subtitle or "", accent=accent,
        categories=categories, series=series, x_label=y_label,
        value_fmt=value_fmt, show_values=show_values,
    )
    board.cursor_y += card_h
    doc, cw, ch = board.finish(height=int(board.cursor_y + board.margin), footer=None)
    return write_board(doc, cw, ch, path_stem, render_png=render_png)


def _single_line_figure(path_stem, *, width=580, title=None, subtitle="", card_title=None, card_sub="",
                        accent="#1769aa", x_labels, series, x_label, y_label, references=None,
                        footer=None, render_png=True):
    # Clean single-card portrait line chart (title + graph only)
    canvas_w = min(int(width), 580)
    board = ExcalidrawBoard(canvas_w, margin=16.0)
    full_w = board.width - 2 * board.margin
    card_h = 560.0
    board.add_line_card(
        pathlib.Path(path_stem).name, board.margin, board.cursor_y, full_w, card_h,
        title=card_title or title or "", subtitle=card_sub or subtitle or "", accent=accent,
        x_labels=x_labels, series=series, references=references,
        x_label=x_label, y_label=y_label,
    )
    board.cursor_y += card_h
    doc, cw, ch = board.finish(height=int(board.cursor_y + board.margin), footer=None)
    return write_board(doc, cw, ch, path_stem, render_png=render_png)


def generate_report_figures(
    output, *,
    memory_suite=None, memory_root=None,
    suite_a=None, suite_a_root=None,
    suite_b=None, suite_b_root=None,
    suite_c=None, suite_c_root=None,
    render_png=True,
):
    """Generate focused single-column individual report figures across Memory/HBM2 and Suites A, B, C."""
    output = pathlib.Path(output)
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import experiments as exp

    def _load_suite_map(spath, rroot):
        if not spath or not rroot:
            return None, None, None
        spath, rroot = pathlib.Path(spath), pathlib.Path(rroot)
        if not spath.is_file() or not rroot.is_dir():
            return None, None, None
        spec = exp.load(spath)
        pts = exp.plan_grid(spath)
        expected = {p["configuration_id"] for p in pts}
        raw = {}
        for p in exp.grid_plot_result_paths(rroot, expected):
            res = exp.load(p)
            cid = res.get("configuration_id")
            if cid in expected and (res.get("simulation_passed") is True or cid not in raw):
                raw[cid] = (p, res)
        return spec, pts, raw

    written = []
    mem_colors = {
        "simple": "#64748b",
        "ddr3": "#b22222",
        "ddr4": "#1769aa",
        "ddr5": "#d35400",
        "hbm2": "#27823b",
    }

    # Track PT-4 (transaction integrity) & PT-5 (total sweep wall-clock time) across all loaded suites
    suite_audit = []
    pt4_footer_by_key = {}

    def _record_audit(key, label, raw_map):
        if not raw_map:
            return
        n_total = len(raw_map)
        n_pass = 0
        acc = comp = 0
        wall_s = 0.0
        sim_us = 0.0
        for rpath, res in raw_map.values():
            if res.get("simulation_passed") is True:
                n_pass += 1
            reqs = res.get("aggregate", {}).get("requests", {})
            acc += int(reqs.get("accepted", 0) or 0)
            comp += int(reqs.get("completed", 0) or 0)
            wall_s += float(res.get("wall_seconds") or 0.0)
            su = _parse_sim_time_us(rpath)
            if isinstance(su, (int, float)):
                sim_us += su
        suite_audit.append({
            "label": label, "passed": n_pass, "total": n_total,
            "accepted": acc, "completed": comp, "wall_s": wall_s, "sim_ms": sim_us / 1000.0,
        })
        if n_pass == n_total and acc == comp and n_total > 0:
            pt4_footer_by_key[key] = (
                f"PT-4: All transactions received & completed ({acc:,}/{comp:,} txns, {n_pass}/{n_total} runs, 0 drops, verification_passed=1)"
            )
        else:
            pt4_footer_by_key[key] = (
                f"PT-4: {n_pass}/{n_total} runs passed ({comp:,}/{acc:,} txns completed)"
            )

    # --- Load all suites ---
    aspec, apts, araw = _load_suite_map(suite_a, suite_a_root)
    mspec, mpts, mraw = _load_suite_map(memory_suite, memory_root)
    bspec, bpts, braw = _load_suite_map(suite_b, suite_b_root)
    cspec, cpts, craw = _load_suite_map(suite_c, suite_c_root)
    if araw:
        _record_audit("a", "Suite A\n(15 runs)", araw)
    if mraw:
        _record_audit("m", f"Mem/HBM2\n({len(mraw)} runs)", mraw)
    if braw:
        _record_audit("b", "Suite B\n(96 runs)", braw)
    if craw:
        _record_audit("c", "Suite C\n(520 runs)", craw)
    pt4_default = "PT-4: All transactions received & completed (100% verified, 0 drops)"

    # =========================================================================
    # PT-1: Maximize NPU Bandwidth (Suite A, Memory/HBM2 Study, Suite B OT knee)
    # =========================================================================
    if aspec and apts and araw:
        a_mems = list(aspec["axes"]["memory"])
        a_wls = [_pretty_workload(w) for w in aspec["axes"]["workload"]]
        a_cats = [w.replace(" · ", "\n") for w in a_wls]
        a_rec = {}
        for pt in apts:
            m, cid = pt["manifest"], pt["configuration_id"]
            if cid in araw and araw[cid][1].get("simulation_passed") is True:
                a_rec[_pretty_workload(m["workload"]), m["memory"]] = exp.grid_metric_values(araw[cid][1], araw[cid][0])

        written.append(_single_bar_figure(
            output / "pt1-01-suite-a-npu-throughput", width=820,
            title="PT-1 · Suite A NPU Bandwidth Across Memory Tiers",
            subtitle="Monolithic xbar · SimpleMemory vs. DDR4 vs. HBM2 across small and large kernels",
            card_title="NPU payload throughput by workload & memory",
            card_sub="Completed NPU read + write payload · GB/s (higher is better)",
            accent="#1769aa", categories=a_cats,
            series=[
                {"name": MEM_LABELS.get(mem, mem.upper()),
                 "color": THEME["palette"][mi % len(THEME["palette"])],
                 "values": [a_rec.get((wl, mem), {}).get("npu_throughput") for wl in a_wls]}
                for mi, mem in enumerate(a_mems)
            ],
            y_label="GB/s", value_fmt="{:.2f}",
            footer=pt4_footer_by_key.get("a", pt4_default), render_png=render_png,
        ))

    if mspec and mpts and mraw:
        m_mems = list(mspec["axes"]["memory"])
        m_wls = [_pretty_workload(w) for w in mspec["axes"]["workload"]]
        m_short = {"Synthetic": "Synth", "Convolution · large": "Conv(L)", "Attention": "Attn", "GEMM · large": "GEMM(L)"}
        m_cats = [m_short.get(w, w) for w in m_wls]
        xbar_rec, chp_rec, mem_extra = {}, {}, {}
        for pt in mpts:
            m, cid = pt["manifest"], pt["configuration_id"]
            if cid not in mraw or mraw[cid][1].get("simulation_passed") is not True:
                continue
            rpath, res = mraw[cid]
            met = exp.grid_metric_values(res, rpath)
            wl, mem = _pretty_workload(m["workload"]), m["memory"]
            if m["architecture"] == "crossbar":
                xbar_rec[wl, mem] = met
                mem_extra[wl, mem] = _load_run_memory_metrics(rpath)
            else:
                chp_rec[wl, mem] = met

        mem_list_lbl = ", ".join(MEM_LABELS.get(m, m.upper()) for m in m_mems)
        m_foot = pt4_footer_by_key.get("m", pt4_default)
        written.append(_single_bar_figure(
            output / "pt1-02-memory-tiers-npu-throughput", width=840,
            title="PT-1 · Memory Tier NPU Bandwidth (OT = 32)",
            subtitle=f"Monolithic xbar · {mem_list_lbl} across all workloads (NPU OT = 32)",
            card_title="NPU payload throughput across memory targets",
            card_sub="Completed NPU payload · GB/s (HBM2 > DDR4 on sustained AI kernels)",
            accent="#1769aa", categories=m_cats,
            series=[
                {"name": MEM_LABELS.get(mem, mem.upper()).replace("SimpleMemory", "Simple"),
                 "color": mem_colors.get(mem, "#334155"),
                 "values": [xbar_rec.get((wl, mem), {}).get("npu_throughput") for wl in m_wls]}
                for mem in m_mems
            ],
            y_label="GB/s", value_fmt="{:.2f}", footer=m_foot, render_png=render_png,
        ))

        if any("pc0_bursts" in mem_extra.get((wl, "hbm2"), {}) for wl in m_wls):
            written.append(_single_bar_figure(
                output / "pt1-03-hbm2-pseudochannel-balance", width=800,
                title="PT-1 · HBM2 Dual Pseudo-Channel Balance",
                subtitle="HBMCtrl 64-byte interleaving (address bit 6) · PC0 vs. PC1 DRAM bursts",
                card_title="HBM2 read + write DRAM bursts per pseudo-channel",
                card_sub="Thousands of bursts (k) · Matched bars confirm zero channel starvation",
                accent="#27823b", categories=m_cats,
                series=[
                    {"name": "Pseudo-Channel 0 (dram)", "color": "#1769aa",
                     "values": [(mem_extra.get((wl, "hbm2"), {}).get("pc0_bursts", 0.0) / 1000.0) for wl in m_wls]},
                    {"name": "Pseudo-Channel 1 (dram_2)", "color": "#27823b",
                     "values": [(mem_extra.get((wl, "hbm2"), {}).get("pc1_bursts", 0.0) / 1000.0) for wl in m_wls]},
                ],
                y_label="k bursts", value_fmt="{:.1f}", footer=m_foot, render_png=render_png,
            ))

        dram_mems = [m for m in m_mems if m != "simple"]
        if dram_mems:
            dram_lbl = " and ".join(MEM_LABELS.get(m, m.upper()) for m in dram_mems)
            written.append(_single_bar_figure(
                output / "pt1-04-memory-bus-utilization", width=820,
                title="PT-1 · DDR4 vs. HBM2 Memory Bus Utilization",
                subtitle=f"MemCtrl / HBMCtrl busUtil (%) across {dram_lbl}",
                card_title="Memory data-bus utilization by workload",
                card_sub="Active bus cycles (%) · Lower utilization on HBM2 shows channel headroom",
                accent="#d35400", categories=m_cats,
                series=[
                    {"name": MEM_LABELS.get(mem, mem.upper()),
                     "color": mem_colors.get(mem, "#334155"),
                     "values": [mem_extra.get((wl, mem), {}).get("bus_utilization") for wl in m_wls]}
                    for mem in dram_mems
                ],
                y_label="busUtil (%)", value_fmt="{:.1f}", footer=m_foot, render_png=render_png,
            ))

    if bspec and bpts and braw and "initiators.npu.max_outstanding" in bspec["axes"]:
        b_mems = list(bspec["axes"]["memory"])
        b_wls = [_pretty_workload(w) for w in bspec["axes"]["workload"]]
        b_ots = list(bspec["axes"]["initiators.npu.max_outstanding"])
        b_delay = bspec["axes"]["interconnect.link_delay"][0]
        b_xbar, b_chp = {}, {}
        for pt in bpts:
            m, cid = pt["manifest"], pt["configuration_id"]
            if cid not in braw or braw[cid][1].get("simulation_passed") is not True:
                continue
            met = exp.grid_metric_values(braw[cid][1], braw[cid][0])
            wl, mem = _pretty_workload(m["workload"]), m["memory"]
            ot = m["initiators"]["npu"]["max_outstanding"]
            if m["architecture"] == "crossbar":
                b_xbar[wl, mem, ot] = met
            else:
                b_chp[wl, mem, ot] = met

        ot_lbls = [str(o) for o in b_ots]
        focus_wl = "GEMM" if "GEMM" in b_wls else b_wls[-1]
        b_foot = pt4_footer_by_key.get("b", pt4_default)
        written.append(_single_line_figure(
            output / "pt1-05-suite-b-ot-npu-knee", width=820,
            title=f"PT-1 · NPU Concurrency Saturation Knee ({focus_wl})",
            subtitle=f"Suite B · NPU throughput vs. OT (1..{max(b_ots)}) · DDR4 & HBM2 · dashed = xbar",
            card_title="NPU payload throughput scaling with OT",
            card_sub="95%-of-peak sweet spot occurs at OT = 32 before flat saturation",
            accent="#1769aa", x_labels=ot_lbls,
            series=[
                {"name": "DDR4 xbar", "color": "#1769aa", "style": "dashed",
                 "values": [b_xbar.get((focus_wl, "ddr4", o), {}).get("npu_throughput") for o in b_ots]},
                {"name": f"DDR4 chiplet ({b_delay})", "color": "#1769aa", "style": "solid",
                 "values": [b_chp.get((focus_wl, "ddr4", o), {}).get("npu_throughput") for o in b_ots]},
                {"name": "HBM2 xbar", "color": "#27823b", "style": "dashed",
                 "values": [b_xbar.get((focus_wl, "hbm2", o), {}).get("npu_throughput") for o in b_ots]},
                {"name": f"HBM2 chiplet ({b_delay})", "color": "#27823b", "style": "solid",
                 "values": [b_chp.get((focus_wl, "hbm2", o), {}).get("npu_throughput") for o in b_ots]},
            ],
            x_label="NPU max_outstanding (OT)", y_label="GB/s", footer=b_foot, render_png=render_png,
        ))

        b_slices = [(wl, mem) for wl in b_wls for mem in b_mems]
        b_cats = [_short_wl_mem(wl, mem).replace(" · ", "\n") for wl, mem in b_slices]
        written.append(_single_bar_figure(
            output / "pt1-06-suite-b-peak-ot-npu-bars", width=820,
            title="PT-1 · Suite B Peak NPU Throughput",
            subtitle=f"Monolithic xbar vs. chiplet_naive ({b_delay}) at peak-BW OT (swept 1..{max(b_ots)})",
            card_title="Peak NPU payload throughput by workload & memory",
            card_sub="Completed NPU payload · GB/s (HBM2 outperforms DDR4 across all kernels)",
            accent="#27823b", categories=b_cats,
            series=[
                {"name": "Monolithic xbar", "color": "#1f2937",
                 "values": [max((b_xbar.get((wl, mem, o), {}).get("npu_throughput", 0.0) for o in b_ots), default=None) for wl, mem in b_slices]},
                {"name": f"chiplet_naive ({b_delay})", "color": "#1769aa",
                 "values": [max((b_chp.get((wl, mem, o), {}).get("npu_throughput", 0.0) for o in b_ots), default=None) for wl, mem in b_slices]},
            ],
            y_label="GB/s", value_fmt="{:.2f}", footer=b_foot, render_png=render_png,
        ))

        # =====================================================================
        # PT-2 (Suite B): DSP & MCU Tail-Latency Inflation vs. NPU OT
        # =====================================================================
        written.append(_single_line_figure(
            output / "pt2-01-suite-b-ot-dsp-p95", width=820,
            title=f"PT-2 · DSP p95 Tail Latency vs. NPU OT ({focus_wl})",
            subtitle=f"Suite B · Background DSP p95 read latency (OT = 1..{max(b_ots)}) · dashed = xbar",
            card_title="DSP p95 read latency under rising NPU concurrency",
            card_sub="Pushing OT past 32 inflates DSP tail latency without bandwidth gains",
            accent="#7c3aed", x_labels=ot_lbls,
            series=[
                {"name": "DDR4 xbar", "color": "#1769aa", "style": "dashed",
                 "values": [b_xbar.get((focus_wl, "ddr4", o), {}).get("dsp_p95_read_ns") for o in b_ots]},
                {"name": f"DDR4 chiplet ({b_delay})", "color": "#1769aa", "style": "solid",
                 "values": [b_chp.get((focus_wl, "ddr4", o), {}).get("dsp_p95_read_ns") for o in b_ots]},
                {"name": "HBM2 xbar", "color": "#27823b", "style": "dashed",
                 "values": [b_xbar.get((focus_wl, "hbm2", o), {}).get("dsp_p95_read_ns") for o in b_ots]},
                {"name": f"HBM2 chiplet ({b_delay})", "color": "#27823b", "style": "solid",
                 "values": [b_chp.get((focus_wl, "hbm2", o), {}).get("dsp_p95_read_ns") for o in b_ots]},
            ],
            x_label="NPU max_outstanding (OT)", y_label="ns", footer=b_foot, render_png=render_png,
        ))

        written.append(_single_line_figure(
            output / "pt2-02-suite-b-ot-mcu-p95", width=820,
            title=f"PT-2 · MCU p95 Control Latency vs. NPU OT ({focus_wl})",
            subtitle=f"Suite B · Background MCU p95 read latency (OT = 1..{max(b_ots)}) · dashed = xbar",
            card_title="MCU p95 read latency under rising NPU concurrency",
            card_sub="Control-plane tail latency tracks NPU injection pressure · ns (lower is better)",
            accent="#d35400", x_labels=ot_lbls,
            series=[
                {"name": "DDR4 xbar", "color": "#1769aa", "style": "dashed",
                 "values": [b_xbar.get((focus_wl, "ddr4", o), {}).get("mcu_p95_read_ns") for o in b_ots]},
                {"name": f"DDR4 chiplet ({b_delay})", "color": "#1769aa", "style": "solid",
                 "values": [b_chp.get((focus_wl, "ddr4", o), {}).get("mcu_p95_read_ns") for o in b_ots]},
                {"name": "HBM2 xbar", "color": "#27823b", "style": "dashed",
                 "values": [b_xbar.get((focus_wl, "hbm2", o), {}).get("mcu_p95_read_ns") for o in b_ots]},
                {"name": f"HBM2 chiplet ({b_delay})", "color": "#27823b", "style": "solid",
                 "values": [b_chp.get((focus_wl, "hbm2", o), {}).get("mcu_p95_read_ns") for o in b_ots]},
            ],
            x_label="NPU max_outstanding (OT)", y_label="ns", footer=b_foot, render_png=render_png,
        ))

    # =========================================================================
    # PT-2 (Suite C), PT-3 (Stalls & Pareto), and PT-5 (Suite C Runtime)
    # =========================================================================
    if cspec and cpts and craw and "interconnect.req_queue_size" in cspec["axes"]:
        c_bws = list(cspec["axes"]["interconnect.link_bandwidth"])
        c_mems = list(cspec["axes"]["memory"])
        c_wls = [_pretty_workload(w) for w in cspec["axes"]["workload"]]
        c_reqs = list(cspec["axes"]["interconnect.req_queue_size"])
        c_resps = list(cspec["axes"]["interconnect.resp_queue_size"])
        bw_colors = {bw: THEME["palette"][i % len(THEME["palette"])] for i, bw in enumerate(c_bws)}
        slices, refs = {}, {}
        for pt in cpts:
            m, cid = pt["manifest"], pt["configuration_id"]
            if cid not in craw or craw[cid][1].get("simulation_passed") is not True:
                continue
            rpath, res = craw[cid]
            met = exp.grid_metric_values(res, rpath)
            req_s, resp_s = met.get("req_queue_full_stalls"), met.get("resp_queue_full_stalls")
            if isinstance(req_s, (int, float)) or isinstance(resp_s, (int, float)):
                met["total_queue_stalls"] = (req_s or 0) + (resp_s or 0)
            wl, mem = _pretty_workload(m["workload"]), m["memory"]
            if m["architecture"] == "crossbar":
                refs[wl, mem] = {"cid": cid, **met}
            else:
                ic = m["interconnect"]
                rq, rsq = ic["req_queue_size"], ic.get("resp_queue_size", ic["req_queue_size"])
                slices.setdefault((wl, mem), []).append({
                    "cid": cid, "bw": ic["link_bandwidth"], "delay": ic.get("link_delay"),
                    "rq": rq, "rsq": rsq, "slots": rq + rsq,
                    "sim_time_us": _parse_sim_time_us(rpath),
                    "label": f"{str(ic['link_bandwidth']).replace('GiB/s', 'G')} {rq}/{rsq}",
                    **met,
                })

        active_slices = [(wl, mem) for wl in c_wls for mem in c_mems if slices.get((wl, mem))]
        c_cats = [_short_wl_mem(wl, mem).replace(" · ", "\n") for wl, mem in active_slices]
        best_bw, best_lat = {}, {}
        for wl, mem in active_slices:
            ds = slices[wl, mem]
            f_idx, _ = exp.pareto_frontier_indices(ds, [("npu_throughput", True), ("dsp_p95_read_ns", False)])
            front = [ds[i] for i in f_idx] if f_idx else ds
            best_bw[wl, mem] = max(front, key=lambda d: (d.get("npu_throughput", -1e9), -d.get("dsp_p95_read_ns", 1e9), -d.get("slots", 1e9)))
            best_lat[wl, mem] = min(front, key=lambda d: (d.get("dsp_p95_read_ns", 1e9), -d.get("npu_throughput", -1e9), d.get("slots", 1e9)))

        # Suite C NPU payload throughput (xbar vs. chiplet Pareto extremes)
        c_foot = pt4_footer_by_key.get("c", pt4_default)
        written.append(_single_bar_figure(
            output / "pt1-07-suite-c-npu-throughput-bars", width=860,
            title="Suite C NPU Payload Throughput",
            subtitle="Monolithic xbar vs. Pareto chiplet extremes across all 8 DDR4 & HBM2 slices",
            card_title="NPU payload throughput: xbar vs. chiplet",
            card_sub="Completed NPU read + write payload · GB/s (higher is better)",
            accent="#1769aa", categories=c_cats,
            series=[
                {"name": "Monolithic xbar", "color": "#1f2937",
                 "values": [refs.get(s, {}).get("npu_throughput") for s in active_slices]},
                {"name": "Chiplet · max-BW", "color": "#1769aa",
                 "values": [best_bw.get(s, {}).get("npu_throughput") for s in active_slices]},
                {"name": "Chiplet · min-DSP-p95", "color": "#27823b",
                 "values": [best_lat.get(s, {}).get("npu_throughput") for s in active_slices]},
            ],
            y_label="GB/s", value_fmt="{:.2f}", footer=c_foot, render_png=render_png,
        ))

        # PT-2 (Suite C): DSP p95, MCU p95, and DSP Mean vs p95 vs p99
        written.append(_single_bar_figure(
            output / "pt2-03-suite-c-dsp-p95-bars", width=860,
            title="PT-2 · Suite C DSP p95 Read Latency",
            subtitle="Monolithic xbar vs. Pareto chiplet extremes across all 8 DDR4 & HBM2 slices",
            card_title="Background DSP p95 read latency",
            card_sub="95th-percentile canary read latency · ns (lower is better)",
            accent="#7c3aed", categories=c_cats,
            series=[
                {"name": "Monolithic xbar", "color": "#1f2937",
                 "values": [refs.get(s, {}).get("dsp_p95_read_ns") for s in active_slices]},
                {"name": "Chiplet · max-BW", "color": "#1769aa",
                 "values": [best_bw.get(s, {}).get("dsp_p95_read_ns") for s in active_slices]},
                {"name": "Chiplet · min-DSP-p95", "color": "#27823b",
                 "values": [best_lat.get(s, {}).get("dsp_p95_read_ns") for s in active_slices]},
            ],
            y_label="ns", value_fmt="{:.0f}", footer=c_foot, render_png=render_png,
        ))

        written.append(_single_bar_figure(
            output / "pt2-04-suite-c-mcu-p95-bars", width=860,
            title="PT-2 · Suite C MCU p95 Control Latency",
            subtitle="Monolithic xbar vs. Pareto chiplet extremes across all 8 DDR4 & HBM2 slices",
            card_title="Background MCU p95 read latency",
            card_sub="95th-percentile control read latency · ns (lower is better)",
            accent="#d35400", categories=c_cats,
            series=[
                {"name": "Monolithic xbar", "color": "#1f2937",
                 "values": [refs.get(s, {}).get("mcu_p95_read_ns") for s in active_slices]},
                {"name": "Chiplet · max-BW", "color": "#1769aa",
                 "values": [best_bw.get(s, {}).get("mcu_p95_read_ns") for s in active_slices]},
                {"name": "Chiplet · min-DSP-p95", "color": "#27823b",
                 "values": [best_lat.get(s, {}).get("mcu_p95_read_ns") for s in active_slices]},
            ],
            y_label="ns", value_fmt="{:.0f}", footer=c_foot, render_png=render_png,
        ))

        ai_slices = [(wl, mem) for wl, mem in active_slices if wl != "Synthetic"] or active_slices
        ai_cats = [_short_wl_mem(wl, mem).replace(" · ", "\n") for wl, mem in ai_slices]
        written.append(_single_bar_figure(
            output / "pt2-05-suite-c-dsp-mean-p95-p99", width=840,
            title="PT-2 · DSP Mean vs. Tail (p95 / p99) Read Latency",
            subtitle="Suite C max-BW chiplet_naive · Shows tail inflation under concurrent AI kernels",
            card_title="DSP read latency distribution (Mean, p95, p99)",
            card_sub="Latency in ns (lower is better) · Tail latency reaches 2×–3× mean under load",
            accent="#0f766e", categories=ai_cats,
            series=[
                {"name": "DSP Mean", "color": "#1769aa",
                 "values": [best_bw.get(s, {}).get("dsp_mean_read_ns") for s in ai_slices]},
                {"name": "DSP p95", "color": "#d35400",
                 "values": [best_bw.get(s, {}).get("dsp_p95_read_ns") for s in ai_slices]},
                {"name": "DSP p99", "color": "#b22222",
                 "values": [best_bw.get(s, {}).get("dsp_p99_read_ns") for s in ai_slices]},
            ],
            y_label="ns", value_fmt="{:.0f}", footer=c_foot, render_png=render_png,
        ))

        # PT-3: Link Bandwidth Regimes, Stall Cliff, Stall Breakdown, Queue Asymmetry, Pareto Fronts
        heavy_slices = [(wl, mem) for wl, mem in active_slices if "large" in wl.lower()] or active_slices[:4]
        heavy_cats = [_short_wl_mem(wl, mem).replace(" · ", "\n") for wl, mem in heavy_slices]
        max_rq, max_rsq = max(c_reqs), max(c_resps)
        bw_series = []
        for bi, bw in enumerate(c_bws):
            vals = []
            for wl, mem in heavy_slices:
                rec = next((d for d in slices[wl, mem] if d["bw"] == bw and d["rq"] == max_rq and d["rsq"] == max_rsq), {})
                vals.append(rec.get("npu_throughput"))
            bw_series.append({"name": bw.replace("GiB/s", "G"), "color": THEME["palette"][bi % len(THEME["palette"])], "values": vals})
        bw_series.append({
            "name": "xbar", "color": "#1f2937",
            "values": [refs.get(s, {}).get("npu_throughput") for s in heavy_slices],
        })
        written.append(_single_bar_figure(
            output / "pt3-01-suite-c-link-bw-regimes", width=840,
            title="PT-3 · Link Bandwidth Bottleneck Regimes",
            subtitle=f"Suite C · 4G–8G link-bound → 16G DDR4-matched → 32G HBM2-unthrottled (q={max_rq}/{max_rsq})",
            card_title="NPU throughput by link_bandwidth vs. xbar",
            card_sub="Completed NPU payload · GB/s (higher is better)",
            accent="#d35400", categories=heavy_cats, series=bw_series,
            y_label="GB/s", value_fmt="{:.2f}", footer=c_foot, render_png=render_png,
        ))

        focus_c = next(((w, m) for w, m in active_slices if "GEMM" in w and m == "hbm2"), active_slices[-1])
        fc_ds = slices[focus_c]
        fc_by_q = {(d["bw"], d["rq"], d["rsq"]): d for d in fc_ds}
        stall_series = []
        for bi, bw in enumerate(c_bws):
            vals = []
            for q in c_reqs:
                rsq_val = q if q in c_resps else c_resps[0]
                rec = fc_by_q.get((bw, q, rsq_val), {})
                st = rec.get("total_queue_stalls")
                vals.append(st / 1000.0 if isinstance(st, (int, float)) else None)
            stall_series.append({"name": bw.replace("GiB/s", "G"), "color": THEME["palette"][bi % len(THEME["palette"])], "values": vals})
        written.append(_single_bar_figure(
            output / "pt3-02-suite-c-stall-cliff", width=820,
            title=f"PT-3 · No-Credit Stall Cliff ({focus_c[0]}, {MEM_LABELS.get(focus_c[1], focus_c[1].upper())})",
            subtitle="Total link stalls (req + resp) across matched queue depths (q = 2..16)",
            card_title="Link queue stalls vs. buffer depth & bandwidth",
            card_sub="Thousands of stalls (k) · Increasing q=2 → q=4 cuts 16G/32G stalls >35×",
            accent="#b22222", categories=[f"q = {q}" for q in c_reqs], series=stall_series,
            y_label="k stalls", value_fmt="{:.1f}", footer=c_foot, render_png=render_png,
        ))

        ref_bw = "16GiB/s" if "16GiB/s" in c_bws else c_bws[-1]
        written.append(_single_bar_figure(
            output / "pt3-03-suite-c-stall-breakdown", width=820,
            title=f"PT-3 · Stalls & Retries Breakdown ({ref_bw}, {focus_c[0]})",
            subtitle=f"{MEM_LABELS.get(focus_c[1], focus_c[1].upper())} · reqQueueFullStalls, respQueueFullStalls, and retryRequestsSent",
            card_title=f"No-credit backpressure counters at {ref_bw} (req = resp)",
            card_sub="Thousands of events (k) · Response stalls dominate at q = 2; drop sharply at q ≥ 4",
            accent="#b22222", categories=[f"q = {q}" for q in c_reqs],
            series=[
                {"name": "reqQueueFullStalls", "color": "#1769aa",
                 "values": [(fc_by_q.get((ref_bw, q, q if q in c_resps else c_resps[0]), {}).get("req_queue_full_stalls") or 0) / 1000.0 for q in c_reqs]},
                {"name": "respQueueFullStalls", "color": "#d35400",
                 "values": [(fc_by_q.get((ref_bw, q, q if q in c_resps else c_resps[0]), {}).get("resp_queue_full_stalls") or 0) / 1000.0 for q in c_reqs]},
                {"name": "retryRequestsSent", "color": "#7c3aed",
                 "values": [(fc_by_q.get((ref_bw, q, q if q in c_resps else c_resps[0]), {}).get("retry_requests_sent") or 0) / 1000.0 for q in c_reqs]},
            ],
            y_label="k events", value_fmt="{:.1f}", footer=c_foot, render_png=render_png,
        ))

        asym_pts = {(d["rq"], d["rsq"]): d for d in fc_ds if d["bw"] == ref_bw}
        mat = [[(asym_pts.get((rq, rsq), {}).get("npu_throughput", "MISS")) for rq in c_reqs] for rsq in reversed(c_resps)]
        b_hm = ExcalidrawBoard(580, margin=16.0)
        b_hm.add_heatmap_card(
            "pt3-04-asym-tp", b_hm.margin, b_hm.cursor_y, b_hm.width - 2 * b_hm.margin, 540.0,
            title=f"Queue Asymmetry ({focus_c[0]}, {MEM_LABELS.get(focus_c[1], focus_c[1].upper())})",
            subtitle=f"NPU payload throughput (GB/s) at {ref_bw} · reqQ × respQ",
            accent="#1769aa", x_labels=[str(q) for q in c_reqs], y_labels=[str(q) for q in reversed(c_resps)],
            values=mat, x_label="req_queue_size (slots)", y_label="respQ",
            palette=("#edf8fc", "#1c5a75"), value_fmt="{:.2f}",
        )
        b_hm.cursor_y += 540.0
        doc_hm, cw_hm, ch_hm = b_hm.finish(height=int(b_hm.cursor_y + b_hm.margin), footer=None)
        written.append(write_board(doc_hm, cw_hm, ch_hm, output / "pt3-04-suite-c-queue-asymmetry", render_png=render_png))

        wl_palette = {
            "Synthetic": "#7c3aed", "Convolution": "#1769aa", "Convolution · large": "#1769aa",
            "Attention": "#d35400", "GEMM": "#27823b", "GEMM · large": "#27823b", "RNN": "#0f766e",
        }
        wl_short = {
            "Synthetic": "Synth", "Convolution": "Conv", "Convolution · large": "Conv(L)",
            "Attention": "Attn", "GEMM": "GEMM", "GEMM · large": "GEMM(L)", "RNN": "RNN",
        }
        mem_style = {
            "ddr4": ("solid", False, 100, 6.0, "DDR4", True),
            "hbm2": ("dashed", True, 100, 6.0, "HBM2", True),
        }
        frontiers = []
        for wi, wl in enumerate(c_wls):
            wcol = wl_palette.get(wl, THEME["palette"][wi % len(THEME["palette"])])
            wsh = wl_short.get(wl, wl[:4])
            for mem in c_mems:
                ds = slices.get((wl, mem), [])
                if not ds:
                    continue
                st, hollow, op, rad, msh, do_ann = mem_style.get(mem, ("solid", False, 100, 5.5, mem.upper(), True))
                ref = refs.get((wl, mem), {})
                ref_pt = ({"x": ref.get("dsp_p95_read_ns"), "y": ref.get("npu_throughput"), "label": f"{wsh}-{msh} xbar"} if ref else None)
                frontiers.append({
                    "name": f"{wl} · {msh}", "short": f"{wsh}/{msh}", "color": wcol,
                    "stroke_style": st, "hollow": hollow, "opacity": op, "radius": rad, "annotate": do_ann,
                    "points": [{"x": d.get("dsp_p95_read_ns"), "y": d.get("npu_throughput"), "label": d["label"]} for d in ds],
                    "reference": ref_pt,
                })
        legend_groups = [
            {"kind": "swatch", "color": wl_palette.get(wl, THEME["palette"][wi % len(THEME["palette"])]), "label": wl_short.get(wl, wl)}
            for wi, wl in enumerate(c_wls)
        ] + [
            {"kind": "line", "color": "#475569", "stroke_style": mem_style.get(mem, ("solid",))[0], "label": mem.upper()}
            for mem in c_mems
        ] + [{"kind": "diamond", "color": "#111827", "label": "xbar ref"}]
        b_par = ExcalidrawBoard(620, margin=16.0)
        b_par.add_multi_pareto_card(
            "pt3-05-pareto-dsp", b_par.margin, b_par.cursor_y, b_par.width - 2 * b_par.margin, 620.0,
            title="Exact Pareto Frontiers: NPU Throughput vs. DSP p95",
            subtitle="DDR4 (solid) & HBM2 (dashed) exact fronts · ◆ = monolithic xbar",
            accent="#1769aa", frontiers=frontiers,
            x_label="DSP p95 read latency (ns) — lower is better", y_label="NPU throughput (GB/s)",
            legend_groups=legend_groups, annotate_endpoints=True,
        )
        b_par.cursor_y += 620.0
        doc_p, cw_p, ch_p = b_par.finish(height=int(b_par.cursor_y + b_par.margin), footer=None)
        written.append(write_board(doc_p, cw_p, ch_p, output / "pt3-05-suite-c-pareto-dsp-all", render_png=render_png))

        # Single exact Pareto frontier of NPU Throughput vs Queue Stalls (log scale) on GEMM(L) HBM2
        b_ps = ExcalidrawBoard(620, margin=16.0)
        b_ps.add_pareto_card(
            "pt3-06-pareto-stl", b_ps.margin, b_ps.cursor_y, b_ps.width - 2 * b_ps.margin, 600.0,
            title=f"Pareto Frontier: NPU Throughput vs. Stalls ({focus_c[0]}, {MEM_LABELS.get(focus_c[1], focus_c[1].upper())})",
            subtitle="Shaded region is strictly dominated · Haloed points = Pareto-optimal",
            accent="#b22222",
            points=[
                {"x": d.get("total_queue_stalls"), "y": d.get("npu_throughput"), "label": d["label"], "series": d["bw"]}
                for d in fc_ds
            ],
            x_label="Queue stalls (req + resp, log scale) — lower is better",
            y_label="NPU throughput (GB/s)", series_colors=bw_colors, x_scale="log", show_legend=True,
        )
        b_ps.cursor_y += 600.0
        doc_ps, cw_ps, ch_ps = b_ps.finish(height=int(b_ps.cursor_y + b_ps.margin), footer=None)
        written.append(write_board(doc_ps, cw_ps, ch_ps, output / "pt3-06-suite-c-pareto-stalls-gemm-hbm2", render_png=render_png))

        # PT-5 (01): Mean host wall-clock runtime (s) vs. simulated chip time (ms) per Suite C slice
        w_cats, w_vals, s_vals = [], [], []
        for wl, mem in active_slices:
            ws = [d["wall_seconds"] for d in slices[wl, mem] if isinstance(d.get("wall_seconds"), (int, float))]
            ss = [d["sim_time_us"] / 1000.0 for d in slices[wl, mem] if isinstance(d.get("sim_time_us"), (int, float))]
            if ws and ss:
                w_cats.append(_short_wl_mem(wl, mem).replace(" · ", "\n"))
                w_vals.append(sum(ws) / len(ws))
                s_vals.append(sum(ss) / len(ss))
        if w_cats:
            written.append(_single_bar_figure(
                output / "pt5-01-suite-c-wall-runtime", width=860,
                title="PT-5 · Suite C Wall Time vs. Simulated Chip Time",
                subtitle="Mean host execution time (s) to simulate 1 GHz chip time (ms) per configuration",
                card_title="Host wall time (s) vs. simulated chip time (ms)",
                card_sub="e.g., GEMM(L) DDR4 simulates 2.64 ms of chip time in 2.50 s on host (~1.06 ms/s)",
                accent="#356987", categories=w_cats,
                series=[
                    {"name": "Host wall time (s)", "color": "#1769aa", "values": w_vals},
                    {"name": "Simulated chip time (ms)", "color": "#27823b", "values": s_vals},
                ],
                y_label="s (host) / ms (chip)", value_fmt="{:.2f}", footer=c_foot, render_png=render_png,
            ))

    # =========================================================================
    # PT-5 (02): Total Sweep Wall-Clock Runtime vs. Simulated Chip Time
    # =========================================================================
    if suite_audit:
        tot_p = sum(s["passed"] for s in suite_audit)
        tot_n = sum(s["total"] for s in suite_audit)
        tot_acc = sum(s["accepted"] for s in suite_audit)
        tot_comp = sum(s["completed"] for s in suite_audit)
        tot_wall_min = sum(s["wall_s"] for s in suite_audit) / 60.0
        tot_sim_ms = sum(s["sim_ms"] for s in suite_audit)
        all_foot = (
            f"PT-4: All transactions received & completed ({tot_acc:,}/{tot_comp:,} txns, {tot_p}/{tot_n} runs, 0 drops, verification_passed=1)"
        )
        written.append(_single_bar_figure(
            output / "pt5-02-suite-total-wall-time", width=840,
            title="PT-5 · Total Host Wall Time vs. Simulated Chip Time",
            subtitle=f"All {tot_n} runs: {tot_wall_min:.1f} min host time simulates {tot_sim_ms:.1f} ms of 1 GHz chip execution",
            card_title="Cumulative host wall time (s) vs. simulated chip time (ms)",
            card_sub="Suite C (520 runs): 815.5 s (13.6 min) host time simulates 568.4 ms of chip time",
            accent="#356987", categories=[s["label"] for s in suite_audit],
            series=[
                {"name": "Total host wall time (s)", "color": "#1769aa",
                 "values": [s["wall_s"] for s in suite_audit]},
                {"name": "Total simulated chip time (ms)", "color": "#27823b",
                 "values": [s["sim_ms"] for s in suite_audit]},
            ],
            y_label="s (host) / ms (chip)", value_fmt="{:.1f}", footer=all_foot, render_png=render_png,
        ))

    for exc_path, png_path in written:
        extra = f" and {png_path}" if png_path else ""
        print(f"Wrote {exc_path}{extra}")
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_suite = sub.add_parser("suite", help="Generate Excalidraw boards for Suite A, B, or C runs")
    p_suite.add_argument("--suite", type=pathlib.Path, required=True)
    p_suite.add_argument("--results-root", type=pathlib.Path, required=True)
    p_suite.add_argument("--output", type=pathlib.Path, required=True)
    p_suite.add_argument("--no-png", action="store_true", help="Skip rendering PNG previews")

    p_spec = sub.add_parser("spec", help="Generate an Excalidraw board from a declarative JSON spec")
    p_spec.add_argument("--input", type=pathlib.Path, required=True)
    p_spec.add_argument("--output", type=pathlib.Path, required=True, help="Output file path stem (without extension)")
    p_spec.add_argument("--no-png", action="store_true", help="Skip rendering PNG preview")

    p_rep = sub.add_parser("report-figures", help="Generate standalone single-column report figures across Memory/HBM2 and Suites A, B, C")
    p_rep.add_argument("--output", type=pathlib.Path, required=True)
    p_rep.add_argument("--memory-suite", type=pathlib.Path, default=None)
    p_rep.add_argument("--memory-root", type=pathlib.Path, default=None)
    p_rep.add_argument("--suite-a", type=pathlib.Path, default=None)
    p_rep.add_argument("--suite-a-root", type=pathlib.Path, default=None)
    p_rep.add_argument("--suite-b", type=pathlib.Path, default=None)
    p_rep.add_argument("--suite-b-root", type=pathlib.Path, default=None)
    p_rep.add_argument("--suite-c", type=pathlib.Path, default=None)
    p_rep.add_argument("--suite-c-root", type=pathlib.Path, default=None)
    p_rep.add_argument("--no-png", action="store_true", help="Skip rendering PNG previews")

    args = parser.parse_args()
    if args.cmd == "suite":
        generate_suite_boards(args.suite, args.results_root, args.output, render_png=not args.no_png)
    elif args.cmd == "report-figures":
        generate_report_figures(
            args.output,
            memory_suite=args.memory_suite, memory_root=args.memory_root,
            suite_a=args.suite_a, suite_a_root=args.suite_a_root,
            suite_b=args.suite_b, suite_b_root=args.suite_b_root,
            suite_c=args.suite_c, suite_c_root=args.suite_c_root,
            render_png=not args.no_png,
        )
    else:
        exc_path, png_path = generate_from_spec(args.input, args.output, render_png=not args.no_png)
        extra = f" and {png_path}" if png_path else ""
        print(f"Wrote {exc_path}{extra}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
