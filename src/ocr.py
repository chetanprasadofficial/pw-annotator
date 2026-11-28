import json
import cv2
import numpy as np

IMG = "inputs/question.png"
OUT = "cache/ocr.json"
DEBUG = "cache/ocr_debug.png"
REGION = "cache/free_region.json"
INK = 150  # pixels darker than this count as text ink (watermark is lighter)


def split_line(gray, box, tokens):
    """Split one OCR line box into word boxes using real gaps between letters."""
    x0, y0, x1, y1 = box
    x0, y0 = max(x0, 0), max(y0, 0)
    ink = gray[y0:y1, x0:x1] < INK
    rows = np.where(ink.any(axis=1))[0]
    cols = np.where(ink.any(axis=0))[0]
    if len(rows) == 0 or len(cols) == 0:
        return []
    ty0, ty1 = y0 + rows[0], y0 + rows[-1] + 1          # tight top/bottom
    # runs of consecutive ink columns
    runs, start, prev = [], cols[0], cols[0]
    for c in cols[1:]:
        if c - prev > 1:
            runs.append((start, prev))
            start = c
        prev = c
    runs.append((start, prev))
    n = len(tokens)
    if n > len(runs):                                     # cannot split that far
        n = len(runs)
        tokens = tokens[:n]
    gaps = sorted(((runs[i + 1][0] - runs[i][1], i) for i in range(len(runs) - 1)), reverse=True)
    cuts = sorted(i for _, i in gaps[: n - 1])            # the n-1 biggest gaps = spaces
    out, first = [], 0
    for k, tok in enumerate(tokens):
        last = cuts[k] if k < len(cuts) else len(runs) - 1
        out.append({"text": tok,
                    "x0": int(x0 + runs[first][0]), "x1": int(x0 + runs[last][1] + 1),
                    "y0": int(ty0), "y1": int(ty1)})
        first = last + 1
    return out


def build_words(gray, results):
    """results: [(box, text, conf)] from OCR -> clean word list."""
    heights = [max(p[1] for p in b) - min(p[1] for p in b) for b, _, _ in results]
    median_h = float(np.median(heights)) if heights else 0
    words = []
    for (box, text, conf), h in zip(results, heights):
        xs, ys = [p[0] for p in box], [p[1] for p in box]
        bx0, bx1, by0, by1 = int(min(xs)), int(max(xs)), int(min(ys)), int(max(ys))
        if conf < 0.3 or h > 2.5 * median_h:               # watermark letters, junk
            continue
        if bx0 > 1600 and by0 < 320:                       # PW logo, top right
            continue
        for w in split_line(gray, (bx0, by0, bx1, by1), text.split()):
            w["id"] = len(words)
            words.append(w)
    return words


def draw_debug(img, words, region):
    dbg = img.copy()
    for w in words:
        cv2.rectangle(dbg, (w["x0"], w["y0"]), (w["x1"], w["y1"]), (0, 0, 255), 2)
        cv2.putText(dbg, str(w["id"]), (w["x0"], w["y0"] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    r = region
    cv2.rectangle(dbg, (r["x0"], r["y0"]), (r["x1"], r["y1"]), (0, 160, 0), 3)
    return dbg


if __name__ == "__main__":
    import easyocr
    img = cv2.imread(IMG)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    print(f"Image size: {W}x{H}")
    print("Loading OCR...")
    reader = easyocr.Reader(["en"], gpu=False)
    results = reader.readtext(IMG)
    words = build_words(gray, results)
    json.dump(words, open(OUT, "w"), indent=1)

    ymax = max(w["y1"] for w in words)
    region = {"x0": 60, "y0": int(ymax + 70), "x1": W - 120, "y1": H - 60}
    json.dump(region, open(REGION, "w"), indent=1)
    cv2.imwrite(DEBUG, draw_debug(img, words, region))

    for w in words:
        print(w["id"], w["text"], (w["x0"], w["y0"], w["x1"], w["y1"]))
    print(f"\n{len(words)} words saved. Free writing region: {region}")
    print(f"Open {DEBUG} to check the boxes.")