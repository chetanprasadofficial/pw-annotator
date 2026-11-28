"""Phase 7: draw every frame and encode the video together with the original audio.

Usage:  python src/render.py --preview     (fast, half size, 15 fps)
        python src/render.py               (full quality -> outputs/final.mp4)
"""
import argparse
import json
import subprocess
import sys

import cv2

import strokes as S
from layout import plan_layout
from schedule import audio_duration, build_schedule, find_audio

STYLE = {"underline": ("red", 6), "box": ("green", 6), "circle": ("red", 5), "highlight": ("yellow", 0)}


def draw(frame, it, p, pen):
    k = it["type"]
    if k == "write":
        S.draw_text(frame, it["obj"], it["x"], it["y"], p, pen=pen)
    elif k == "highlight":
        S.draw_highlight(frame, it["box"], p, it["color"])
    else:
        tip = S.draw_stroke(frame, it["path"], p, it["color"], it["thick"])
        if pen and p < 1:
            S.draw_pen(frame, tip)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="inputs/question.png")
    ap.add_argument("--audio", default=None)
    ap.add_argument("--script", default="cache/script.json")
    ap.add_argument("--out", default=None)
    ap.add_argument("--preview", action="store_true")
    a = ap.parse_args()

    audio = a.audio or find_audio()
    out = a.out or ("outputs/preview.mp4" if a.preview else "outputs/final.mp4")
    fps, scale = (15, 0.5) if a.preview else (30, 1.0)

    bg = cv2.imread(a.image)
    H, W = bg.shape[:2]
    ocr = {w["id"]: w for w in json.load(open("cache/ocr.json"))}
    region = json.load(open("cache/free_region.json"))
    script = json.load(open(a.script))

    dur = audio_duration(audio)
    sched, notes = build_schedule(script, dur)
    for n in notes:
        print("schedule:", n)
    print("preparing handwriting (first time can take a minute)...")
    place, warns = plan_layout(sched, region)
    for w in warns:
        print("layout warning:", w)

    def span(ids):
        ws = [ocr[i] for i in ids]
        return (min(w["x0"] for w in ws), min(w["y0"] for w in ws),
                max(w["x1"] for w in ws), max(w["y1"] for w in ws))

    items = []
    for i, s in enumerate(sched):
        k = s["type"]
        it = {"type": k, "start": s["start"], "end": s["end"]}
        if k == "write":
            it.update(place[i])
        elif k in STYLE:
            col, thick = STYLE[k]
            it["color"], it["thick"] = s.get("color", col), thick
            box = span(s["words"])
            if k == "underline":
                it["path"] = S.underline_path(box, i + 1)
            elif k == "box":
                it["path"] = S.box_path(box, i + 1)
            elif k == "circle":
                it["path"] = S.circle_path(box, i + 1)
            else:
                it["box"] = box
        else:
            print(f"skipping unsupported type {k!r}")
            continue
        items.append(it)

    ow, oh = int(W * scale), int(H * scale)
    crf = "28" if a.preview else "18"
    ff = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{ow}x{oh}", "-r", str(fps), "-i", "-", "-i", audio,
         "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", crf,
         "-c:a", "aac", "-b:a", "192k", out],
        stdin=subprocess.PIPE)

    total = int((dur + 0.6) * fps)          # small calm pause at the end
    ink = bg.copy()                          # finished annotations live here
    done = [False] * len(items)
    for f in range(total):
        t = f / fps
        frame = None
        for j, it in enumerate(items):
            if t < it["start"]:
                continue
            p = (t - it["start"]) / (it["end"] - it["start"])
            if p >= 1:
                if not done[j]:
                    draw(ink, it, 1.0, False)
                    done[j] = True
                continue
            if frame is None:
                frame = ink.copy()
            draw(frame, it, p, True)
        if frame is None:
            frame = ink
        if scale != 1.0:
            frame = cv2.resize(frame, (ow, oh), interpolation=cv2.INTER_AREA)
        ff.stdin.write(frame.tobytes())
        if f % 150 == 0:
            print(f"frame {f}/{total}")
    ff.stdin.close()
    if ff.wait() != 0:
        sys.exit("ffmpeg failed")
    print(f"wrote {out}  (audio {dur:.1f}s, video {total / fps:.1f}s)")


if __name__ == "__main__":
    main()