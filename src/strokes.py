"""Phase 4: pen strokes that look hand-drawn.

Two kinds of ink:
  1. Shape strokes (underline, box, circle, arrow): a wobbly polyline drawn point by point.
  2. Handwriting: every letter is rendered separately (slightly different size and tilt)
     on a transparent layer. A "reveal time" map says when the pen reaches each ink
     pixel: letters are written left to right, and inside a letter the ink spreads
     from its top-left along the shape.
Everything takes a progress value p in 0..1, so the renderer just passes
p = (t - start) / duration for each frame.
"""
import glob
import math
import os
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------- colours (RGB) ----------
COLORS = {
    "red": (215, 30, 30), "blue": (20, 60, 150), "green": (30, 140, 50),
    "black": (30, 30, 30), "yellow": (255, 230, 0),
}


def rgb(name):
    return COLORS.get(name, COLORS["blue"])


def bgr(name):
    r, g, b = rgb(name)
    return (b, g, r)


# ---------- small maths helpers ----------
def clamp01(x):
    return max(0.0, min(1.0, x))


def ease(t):                                  # slow start, fast middle, slow end
    t = clamp01(t)
    return t * t * (3 - 2 * t)


def densify(pts, step=4.0):
    """Insert points so neighbours are ~step px apart (needed before wobble)."""
    pts = np.asarray(pts, float)
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    n = max(int(s[-1] / step), 2)
    u = np.linspace(0, s[-1], n)
    return np.stack([np.interp(u, s, pts[:, 0]), np.interp(u, s, pts[:, 1])], axis=1)


def wobble(pts, amp=1.5, seed=0):
    """Smooth low-frequency hand shake (never pure random noise: that looks jittery)."""
    rng = np.random.default_rng(seed)
    k = np.linspace(0, 1, len(pts))
    d = np.zeros_like(pts)
    for axis in (0, 1):
        for _ in range(3):
            d[:, axis] += rng.uniform(.3, 1) * np.sin(2 * np.pi * rng.uniform(.8, 3.5) * k + rng.uniform(0, 6.3))
    return pts + amp * d / 1.5


def partial(pts, p):
    """Points of the path drawn so far, for progress p (0..1)."""
    pts = np.asarray(pts, float)
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    target = ease(p) * s[-1]
    i = int(np.searchsorted(s, target))
    if i <= 0:
        return pts[:1]
    if i >= len(pts):
        return pts
    f = (target - s[i - 1]) / max(s[i] - s[i - 1], 1e-9)
    tip = pts[i - 1] + f * (pts[i] - pts[i - 1])
    return np.vstack([pts[:i], tip])


# ---------- shape paths ----------
def underline_path(box, seed=0):
    x0, y0, x1, y1 = box
    rng = np.random.default_rng(seed)
    slope = rng.uniform(-3, 4)
    pts = [(x0 - 4, y1 + 8), (x1 + 6, y1 + 8 + slope)]
    return wobble(densify(pts), 1.3, seed)


def box_path(box, seed=0, pad=10):
    x0, y0, x1, y1 = box
    pts = [(x0 - pad, y0 - pad + 3), (x1 + pad + 7, y0 - pad - 1),
           (x1 + pad, y1 + pad + 5), (x0 - pad - 6, y1 + pad),
           (x0 - pad + 2, y0 - pad - 9)]
    return wobble(densify(pts), 1.8, seed)


def circle_path(box, seed=0, pad=12):
    x0, y0, x1, y1 = box
    rng = np.random.default_rng(seed)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    rx, ry = (x1 - x0) / 2 + pad * 1.8, (y1 - y0) / 2 + pad
    a0 = rng.uniform(-2.8, -2.2)
    th = np.linspace(a0, a0 + 2 * np.pi * 1.08, 90)
    r = 1 + 0.04 * np.sin(th * 1.5 + seed)            # slightly uneven loop
    pts = np.stack([cx + rx * r * np.cos(th), cy + ry * r * np.sin(th)], axis=1)
    return wobble(pts, 1.5, seed)


def arrow_path(p_from, p_to, seed=0):
    (x0, y0), (x1, y1) = p_from, p_to
    mx, my = (x0 + x1) / 2 + (y1 - y0) * 0.18, (y0 + y1) / 2 - (x1 - x0) * 0.18
    t = np.linspace(0, 1, 40)[:, None]
    body = (1 - t) ** 2 * [x0, y0] + 2 * (1 - t) * t * [mx, my] + t ** 2 * [x1, y1]
    ang = math.atan2(y1 - my, x1 - mx)
    h = 26
    head1 = [(x1, y1), (x1 - h * math.cos(ang - .45), y1 - h * math.sin(ang - .45))]
    head2 = [(x1, y1), (x1 - h * math.cos(ang + .45), y1 - h * math.sin(ang + .45))]
    pts = np.vstack([wobble(body, 1.2, seed), densify(head1, 3), densify(head2, 3)])
    return pts


def draw_stroke(frame, pts, p, color="red", thickness=6, alpha=1.0):
    """Draw the first p of a path on a BGR frame. Returns the pen-tip (x, y)."""
    part = partial(pts, p)
    if len(part) < 2:
        return tuple(part[0])
    layer = frame.copy() if alpha < 1 else frame
    n = len(part) - 1
    col = bgr(color)
    for i in range(n):
        s = i / max(n - 1, 1)
        w = max(1, int(round(thickness * (0.75 + 0.35 * math.sin(math.pi * s)))))   # pressure
        cv2.line(layer, tuple(np.int32(part[i])), tuple(np.int32(part[i + 1])), col, w, cv2.LINE_AA)
    if alpha < 1:
        cv2.addWeighted(layer, alpha, frame, 1 - alpha, 0, frame)
    return tuple(part[-1])


def draw_highlight(frame, box, p, color="yellow", alpha=0.38):
    """Highlighter band revealed left to right, multiplied so text stays readable."""
    x0, y0, x1, y1 = box
    xe = int(x0 - 4 + ease(p) * (x1 - x0 + 8))
    if xe <= x0 - 4:
        return
    roi = frame[y0 - 2:y1 + 4, x0 - 4:xe]
    tint = np.array(bgr(color), float)[None, None, :]
    out = roi * (1 - alpha) + np.minimum(roi, tint) * alpha
    frame[y0 - 2:y1 + 4, x0 - 4:xe] = out.astype(np.uint8)


# ---------- handwriting ----------
def find_font():
    cands = sorted(glob.glob("assets/fonts/*.ttf")) + [
        "/System/Library/Fonts/Supplemental/Bradley Hand Bold.ttf",
        "/System/Library/Fonts/Noteworthy.ttc",
        "/System/Library/Fonts/MarkerFelt.ttc",
        "/System/Library/Fonts/Supplemental/Chalkboard.ttc",
        "/usr/share/fonts/truetype/google-fonts/ofl/comicrelief/ComicRelief-Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for c in cands:
        if os.path.exists(c):
            return c
    raise FileNotFoundError("No font found. Put a handwriting .ttf in assets/fonts/")


_FONTS = {}


def get_font(path, size):
    key = (path, int(size))
    if key not in _FONTS:
        f = ImageFont.truetype(path, int(size))
        try:
            f.set_variation_by_axes([700])          # bold, if it is a variable font
        except Exception:
            pass
        _FONTS[key] = f
    return _FONTS[key]


def _match(s, i):
    """Index of the ')' that closes the '(' at s[i]."""
    depth = 0
    for j in range(i, len(s)):
        depth += s[j] == "("
        depth -= s[j] == ")"
        if depth == 0:
            return j
    return len(s) - 1


def parse(s):
    """'d = sqrt(x_2^2)' -> nodes: ('text',..) ('sup',[..]) ('sub',[..]) ('sqrt',[..])"""
    nodes, buf, i = [], "", 0

    def flush():
        nonlocal buf
        if buf:
            nodes.append(("text", buf))
            buf = ""

    while i < len(s):
        if s.startswith("sqrt(", i):
            j = _match(s, i + 4)
            flush()
            nodes.append(("sqrt", parse(s[i + 5:j])))
            i = j + 1
        elif s[i] in "^_":
            kind = "sup" if s[i] == "^" else "sub"
            i += 1
            if i < len(s) and s[i] == "(":
                j = _match(s, i)
                tok, i = s[i + 1:j], j + 1
            else:
                m = re.match(r"[A-Za-z0-9]+", s[i:])
                tok = m.group(0) if m else ""
                i += len(tok)
            flush()
            nodes.append((kind, parse(tok)))
        else:
            buf += s[i]
            i += 1
    flush()
    return nodes


class _Ctx:
    def __init__(self, font_path, color, img, rng):
        self.fp, self.color, self.img, self.rng = font_path, color, img, rng
        self.draw = ImageDraw.Draw(img) if img is not None else None
        self.phase = 0.0 if img is None else float(rng.uniform(0, 6.3))


def _lay(nodes, x, base, size, c):
    """Lay out nodes; draws when c.img is set. Returns the x after the last node."""
    for kind, val in nodes:
        if kind == "text":
            f0 = get_font(c.fp, size)
            for ch in val:
                adv = f0.getlength(ch)                      # same advance in measure and draw
                if c.img is not None and ch != " ":
                    s = size * c.rng.uniform(0.96, 1.05)    # size varies a little
                    f = get_font(c.fp, s)
                    drift = 0.03 * size * math.sin(x / (size * 5) + c.phase)   # slow baseline drift
                    ox, oy = size * 0.4, s * 1.5
                    tile = Image.new("RGBA", (int(adv + size * 0.8), int(s * 2.2)), (0, 0, 0, 0))
                    ImageDraw.Draw(tile).text((ox, oy), ch, font=f, fill=c.color + (255,), anchor="ls")
                    tile = tile.rotate(c.rng.uniform(-3, 3), resample=Image.BICUBIC, center=(ox, oy))
                    dx = max(0, int(x - ox + c.rng.uniform(-1, 1)))
                    dy = max(0, int(base + drift - oy))
                    c.img.alpha_composite(tile, (dx, dy))
                x += adv + 0.03 * size
        elif kind in ("sup", "sub"):
            dy = -0.42 * size if kind == "sup" else 0.2 * size
            x = _lay(val, x, base + dy, size * 0.62, c)
        elif kind == "sqrt":
            rw = size * 0.55
            x_in = x + rw
            x_end = _lay(val, x_in, base, size, _Ctx(c.fp, c.color, None, c.rng))   # measure
            if c.img is not None:
                top = base - size * 1.0
                pts = [(x + .02 * rw, base - .34 * size), (x + .22 * rw, base - .42 * size),
                       (x + .52 * rw, base + .06 * size), (x + rw, top), (x_end + size * .12, top - 1)]
                pts = wobble(densify(pts, 3), size * 0.015, int(x))
                wd = max(2, int(size * 0.07))
                c.draw.line([tuple(p) for p in pts], fill=c.color + (255,), width=wd, joint="curve")
                _lay(val, x_in, base, size, c)
            x = x_end + size * 0.14
    return x


def _reveal_times(layer):
    """For every ink pixel, the moment (0..1) the pen reaches it.
    Ink is split into connected pieces (a letter, or a joined word). Pieces are written
    left to right, each getting time in proportion to its amount of ink, with a small
    pen-lift pause between pieces. Inside a piece, the ink spreads from its top-left
    along the shape, like a pen following the stroke."""
    a = layer[:, :, 3]
    T = np.ones(a.shape, np.float32)
    n, lab = cv2.connectedComponents((a > 0).astype(np.uint8), connectivity=8)
    comps = []
    for k in range(1, n):
        ys, xs = np.where(lab == k)
        comps.append((int(xs.min()), k, int(ys.min()), int(ys.max()) + 1, int(xs.max()) + 1))
    if not comps:
        return T
    comps.sort()
    counts = np.array([(lab == c[1]).sum() for c in comps], float)
    pause = 0.15 * np.median(counts)                 # pen lift between letters
    w_all = counts + pause
    cum = np.concatenate([[0], np.cumsum(w_all)]) / w_all.sum()
    gap = pause / w_all.sum()
    kern = np.ones((3, 3), np.uint8)
    for i, (x0, k, cy0, cy1, cx1) in enumerate(comps):
        m = (lab[cy0:cy1, x0:cx1] == k).astype(np.uint8)
        yy, xx = np.nonzero(m)
        s = int(np.argmin(xx + 0.6 * yy))            # start: top-left of the piece
        reached = np.zeros_like(m)
        reached[yy[s], xx[s]] = 1
        d = np.zeros(m.shape, np.float32)
        it = 0
        while True:
            nxt = cv2.dilate(reached, kern) & m
            new = nxt & (1 - reached)
            if not new.any():
                break
            it += 1
            d[new.astype(bool)] = it
            reached = nxt
        d[(m == 1) & (reached == 0)] = it
        t0, t1 = cum[i], max(cum[i + 1] - gap, cum[i] + 1e-4)
        sub = T[cy0:cy1, x0:cx1]
        sub[m == 1] = t0 + (t1 - t0) * (d[m == 1] / max(it, 1))
    return T


def render_text(markup, size=64, color="blue", seed=0, font_path=None):
    """Render handwritten math. Returns dict(layer=RGBA array, T=reveal-time map)."""
    fp = font_path or find_font()
    nodes = parse(markup)
    M = int(size * 0.7)
    width = int(_lay(nodes, 0, 0, size, _Ctx(fp, rgb(color), None, np.random.default_rng(seed))) + size * 2 + M)
    img = Image.new("RGBA", (width, int(size * 2.7)), (0, 0, 0, 0))
    c = _Ctx(fp, rgb(color), img, np.random.default_rng(seed))
    _lay(nodes, M, int(size * 1.7), size, c)
    arr = np.array(img)
    ys, xs = np.where(arr[:, :, 3] > 0)
    layer = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy()
    return {"layer": layer, "T": _reveal_times(layer)}


def draw_text(frame, text_obj, x, y, p, pen=True, pen_color=(60, 60, 60), edge=0.012):
    """Blit the first p (0..1) of the handwriting onto frame at (x, y). Returns pen tip."""
    layer, T = text_obj["layer"], text_obj["T"]
    h, w = layer.shape[:2]
    if p <= 0:
        return None
    p = clamp01(p)
    mask = np.ones_like(T) if p >= 1 else np.clip((p - T) / edge, 0, 1)
    a = (layer[:, :, 3] / 255.0) * mask
    x, y = int(x), int(y)
    fh, fw = frame.shape[:2]
    cx0, cy0, cx1, cy1 = max(x, 0), max(y, 0), min(x + w, fw), min(y + h, fh)
    if cx1 <= cx0 or cy1 <= cy0:
        return None
    sub = layer[cy0 - y:cy1 - y, cx0 - x:cx1 - x]
    al = a[cy0 - y:cy1 - y, cx0 - x:cx1 - x][:, :, None]
    roi = frame[cy0:cy1, cx0:cx1].astype(float)
    ink = sub[:, :, [2, 1, 0]].astype(float)          # RGB -> BGR
    frame[cy0:cy1, cx0:cx1] = (roi * (1 - al) + ink * al).astype(np.uint8)
    # pen tip = centre of the ink drawn in the last moment
    band = (T <= p) & (T > p - 0.03) & (layer[:, :, 3] > 0)
    if band.any():
        by, bx = np.nonzero(band)
        text_obj["_tip"] = (x + bx.mean(), y + by.mean())
    tip = text_obj.get("_tip", (x, y + h / 2))
    if pen and p < 1:
        draw_pen(frame, tip, pen_color)
    return tip


def draw_pen(frame, tip, color=(60, 60, 60)):
    """A small pen: tip dot + angled barrel, so the viewer sees where the hand is."""
    x, y = int(tip[0]), int(tip[1])
    cv2.line(frame, (x, y), (x + 34, y - 58), color, 7, cv2.LINE_AA)
    cv2.line(frame, (x, y), (x + 8, y - 14), (20, 20, 20), 7, cv2.LINE_AA)
    cv2.circle(frame, (x, y), 3, (20, 20, 20), -1, cv2.LINE_AA)