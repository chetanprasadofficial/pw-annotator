"""Phase 8 (bonus): a small coordinate diagram that shows WHY the distance is what it is.

Given two points it draws, one element at a time with the same pen engine:
axes, the two points with labels, the horizontal and vertical legs (with their lengths),
the right-angle mark, and the slanted line with the distance.
Points come from the question image itself ("points": "auto" reads (x, y) pairs from OCR).
"""
import math
import re

import numpy as np

import strokes as S

COORD = re.compile(r"(?<![A-Za-z])(?:([A-Z])\s*)?\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)")


def parse_points(ocr_words):
    """Find coordinate pairs like 'A (1, 2)' in the OCR text. Returns ([(x, y)...], [labels...])."""
    text = " ".join(w["text"] for w in ocr_words)
    pts, labels, used = [], [], set()
    for m in COORD.finditer(text):
        pts.append((float(m.group(2)), float(m.group(3))))
        labels.append(m.group(1))
        if m.group(1):
            used.add(m.group(1))
    spare = [c for c in "ABCDEFGH" if c not in used]
    labels = [l or spare.pop(0) for l in labels]
    return pts, labels


def fmt(v):
    v = round(v, 2)
    return str(int(v)) if abs(v - round(v)) < 1e-9 else f"{v:g}"


class Diagram:
    def __init__(self, rect, points, labels=None, seed=0):
        if len(points) < 2:
            raise ValueError("a diagram needs two points")
        (xa, ya), (xb, yb) = points[:2]
        labels = labels or ["A", "B"]
        x0, y0, x1, y1 = rect
        w, h, pad = x1 - x0, y1 - y0, 40
        xs, ys = [0, xa, xb], [0, ya, yb]
        lo_x, hi_x = min(xs) - 0.7, max(xs) + 1.0
        lo_y, hi_y = min(ys) - 0.7, max(ys) + 1.0
        s = min((w - 2 * pad) / (hi_x - lo_x), (h - 2 * pad) / (hi_y - lo_y))
        ox = x0 + pad + (w - 2 * pad - s * (hi_x - lo_x)) / 2 - lo_x * s
        oy = y1 - pad - (h - 2 * pad - s * (hi_y - lo_y)) / 2 + lo_y * s

        def P(x, y):
            return (ox + x * s, oy - y * s)

        def line(p, q, k):
            return S.wobble(S.densify([p, q], 4), 1.0, seed + k)

        def away(p, q, d):                       # point p moved by d px away from q
            v = np.array(p, float) - np.array(q, float)
            n = np.linalg.norm(v) or 1.0
            return tuple(np.array(p, float) + v / n * d)

        self.els, self.rect = [], (x0, y0, x1, y1)

        axis_x, axis_y = P(0, 0)

        def add_text(txt, size, color, cx, cy, wt, k, clear_axes=False):
            obj = S.render_text(txt, size=size, color=color, seed=seed + k)
            th, tw = obj["layer"].shape[:2]
            if clear_axes:                       # do not let the label sit on top of an axis line
                if abs(cx - axis_x) < tw / 2 + 6:
                    cx = axis_x + 8 + tw / 2
                if abs(cy - axis_y) < th / 2 + 6:
                    cy = axis_y - 8 - th / 2
            cx = min(max(cx, x0 + tw / 2 + 4), x1 - tw / 2 - 4)
            cy = min(max(cy, y0 + th / 2 + 4), y1 - th / 2 - 4)
            self.els.append((wt, "text", obj, int(cx - tw / 2), int(cy - th / 2)))

        A, B, C = P(xa, ya), P(xb, yb), P(xb, ya)
        # axes
        self.els.append((1.0, "stroke", line(P(lo_x + 0.2, 0), P(hi_x, 0), 1), "black", 4))
        self.els.append((1.0, "stroke", line(P(0, lo_y + 0.2), P(0, hi_y), 2), "black", 4))
        add_text("x", 36, "black", P(hi_x, 0)[0] - 8, P(hi_x, 0)[1] + 30, 0.4, 3)
        add_text("y", 36, "black", P(0, hi_y)[0] + 28, P(0, hi_y)[1] + 6, 0.4, 4)
        add_text("O", 30, "black", P(0, 0)[0] - 22, P(0, 0)[1] + 24, 0.3, 5)
        # the two points
        for k, (pt, xy, name) in enumerate(((A, (xa, ya), labels[0]), (B, (xb, yb), labels[1]))):
            other = B if k == 0 else A
            self.els.append((0.4, "dot", pt, "red", 7))
            lc = away(pt, other, 52)
            add_text(f"{name}({fmt(xy[0])}, {fmt(xy[1])})", 34, "red", lc[0], lc[1], 0.9, 10 + k, clear_axes=True)
        dx, dy = abs(xb - xa), abs(yb - ya)
        dist = math.hypot(dx, dy)
        if dx > 0 and dy > 0:
            # legs and the right angle at C
            self.els.append((1.2, "stroke", line(A, C, 20), "blue", 5))
            m1 = ((A[0] + C[0]) / 2, (A[1] + C[1]) / 2)
            lc = away(m1, B, -34)
            add_text(fmt(dx), 40, "blue", lc[0], lc[1], 0.6, 21)
            self.els.append((1.2, "stroke", line(C, B, 22), "blue", 5))
            m2 = ((C[0] + B[0]) / 2, (C[1] + B[1]) / 2)
            lc = away(m2, A, 34)
            add_text(fmt(dy), 40, "blue", lc[0], lc[1], 0.6, 23)
            d = 16
            ua = np.sign([A[0] - C[0], 0.0])
            ub = np.sign([0.0, B[1] - C[1]])
            c_ = np.array(C)
            sq = [c_ + ua * d, c_ + ua * d + ub * d, c_ + ub * d]
            self.els.append((0.5, "stroke", S.wobble(S.densify(sq, 3), 0.5, seed + 30), "black", 3))
        # slanted line with the distance
        self.els.append((1.6, "stroke", line(A, B, 40), "red", 6))
        m3 = ((A[0] + B[0]) / 2, (A[1] + B[1]) / 2)
        far = C if (dx > 0 and dy > 0) else (m3[0], m3[1] + 1)
        lc = away(m3, far, 40)
        add_text(fmt(dist), 44, "red", lc[0], lc[1], 0.7, 41)
        self.total = sum(e[0] for e in self.els)

    def draw(self, frame, p):
        """Draw the first p (0..1) of the diagram. Returns the pen tip."""
        import cv2
        p = S.clamp01(p)
        T, acc, tip, last = p * self.total, 0.0, None, None
        for wt, kind, *d in self.els:
            local = S.clamp01((T - acc) / wt)
            acc += wt
            if local <= 0:
                continue
            t = None
            if kind == "stroke":
                path, color, thick = d
                t = S.draw_stroke(frame, path, local, color, thick)
            elif kind == "dot":
                (cx, cy), color, r = d
                cv2.circle(frame, (int(cx), int(cy)), max(1, int(r * S.ease(local))), S.bgr(color), -1, cv2.LINE_AA)
                t = (cx, cy)
            else:
                obj, x, y = d
                t = S.draw_text(frame, obj, x, y, local, pen=False)
            if t is not None:
                last = t
                if local < 1:
                    tip = t
        return tip if tip is not None else last
