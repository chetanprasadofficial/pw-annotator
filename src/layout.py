"""Phase 5: place the handwritten lines in the free region.

- line pitch and font size adapt to the free space and the number of lines
- continuation lines that start with '=' line up under the first '=' of the main line
- a line that is too wide is shrunk by 10% until it fits
"""
import strokes as S


def _eq_offset(text, size, font_path):
    """x distance from the start of a line to its first '=' (plain text before it only)."""
    k = text.find("=")
    if k <= 0:
        return None
    prefix = text[:k]
    if any(ch in prefix for ch in "^_()"):
        return None
    f = S.get_font(font_path, size)
    return sum(f.getlength(ch) + 0.03 * size for ch in prefix)


def plan_layout(sched, region, size_max=100, pitch_max=150):
    """Returns ({step index: {obj, x, y}}, [warnings])."""
    fp = S.find_font()
    idxs = [i for i, s in enumerate(sched) if s["type"] == "write"]
    if not idxs:
        return {}, []
    line_of = {i: sched[i].get("line", n) for n, i in enumerate(idxs)}
    n_lines = max(line_of.values()) + 1
    avail = region["y1"] - region["y0"]
    pitch = min(pitch_max, avail / n_lines)
    size = int(min(size_max, pitch * 0.58))
    warnings = []
    if size < 40:
        warnings.append(f"writing area is small ({avail}px for {n_lines} lines): font size {size}")
    x_base = region["x0"] + 20

    anchor = None
    for i in idxs:
        off = _eq_offset(sched[i]["text"], size, fp)
        if off is not None:
            anchor = x_base + off
            break

    out = {}
    for n, i in enumerate(idxs):
        s = sched[i]
        x = anchor if (anchor and s["text"].lstrip().startswith("=")) else x_base
        sz = size
        for _ in range(6):
            obj = S.render_text(s["text"], size=sz, color=s.get("color", "blue"), seed=n + 1, font_path=fp)
            if x + obj["layer"].shape[1] <= region["x1"]:
                break
            sz = int(sz * 0.9)
        else:
            warnings.append(f"line {line_of[i]} is still too wide")
        baseline = region["y0"] + line_of[i] * pitch + size * 1.1
        y = int(baseline - obj["base"])
        if y + obj["layer"].shape[0] > region["y1"] + 20:
            warnings.append(f"line {line_of[i]} goes below the free region")
        out[i] = {"obj": obj, "x": int(x), "y": y}
    return out, warnings