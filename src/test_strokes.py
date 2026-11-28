"""Quick visual test of Phase 4: draws a few annotations on the question image."""
import json
import subprocess

import cv2

import strokes as S

IMG, OUT, FPS = "inputs/question.png", "outputs/test_strokes.mp4", 30
bg = cv2.imread(IMG)
H, W = bg.shape[:2]
ocr = {w["id"]: w for w in json.load(open("cache/ocr.json"))}
region = json.load(open("cache/free_region.json"))


def span(ids):
    ws = [ocr[i] for i in ids]
    return (min(w["x0"] for w in ws), min(w["y0"] for w in ws),
            max(w["x1"] for w in ws), max(w["y1"] for w in ws))


print("font:", S.find_font())
print("preparing handwriting (can take 30-60 s the first time)...")
line0 = S.render_text("d = sqrt((x_2 - x_1)^2 + (y_2 - y_1)^2)", size=70, color="blue", seed=1)
line1 = S.render_text("= sqrt(3^2 + 4^2) = sqrt(9 + 16) = sqrt(25) = 5", size=70, color="blue", seed=2)
rx, ry = region["x0"] + 20, region["y0"] + 10

# (start, duration, kind, data)
timeline = [
    (0.5, 0.8, "underline", S.underline_path(span([2]), 1)),
    (1.6, 1.0, "underline", S.underline_path(span([6, 7, 8]), 2)),
    (2.8, 1.0, "underline", S.underline_path(span([10, 11]), 3)),
    (4.0, 9.0, "text", (line0, rx, ry)),
    (14.0, 10.0, "text", (line1, rx, ry + 130)),
    (25.0, 1.2, "box", S.box_path(span([18, 19, 20]), 4)),
    (26.4, 1.0, "circle", S.circle_path(span([18]), 5)),
]
total = 28.0
ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                       "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                       "-pix_fmt", "yuv420p", "-crf", "18", OUT], stdin=subprocess.PIPE)
last = None
for f in range(int(total * FPS)):
    t = f / FPS
    frame = bg.copy()
    for start, dur, kind, data in timeline:
        p = (t - start) / dur
        if p <= 0:
            continue
        p = min(p, 1.0)
        if kind == "underline":
            S.draw_stroke(frame, data, p, "red", 6)
        elif kind == "box":
            S.draw_stroke(frame, data, p, "green", 6)
        elif kind == "circle":
            S.draw_stroke(frame, data, p, "red", 5)
        elif kind == "text":
            S.draw_text(frame, data[0], data[1], data[2], p)
    ff.stdin.write(frame.tobytes())
    last = frame
ff.stdin.close()
ff.wait()
cv2.imwrite("outputs/test_strokes_last.png", last)
print("wrote", OUT, "and outputs/test_strokes_last.png")