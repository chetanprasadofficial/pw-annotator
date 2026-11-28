"""Phase 9: Auto Annotation Studio (Gradio UI).

Run from the project folder:   python src/app.py
Upload a question image + the teacher's audio, click Generate. The app runs the same
scripts you ran by hand (transcribe, ocr, autoplan, render) and shows the plan as an
editable table, so one wrong cue can be fixed and re-rendered in seconds.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
PY = sys.executable
COLS = ["type", "text", "cue", "until", "words", "color"]
TYPES = {"underline", "highlight", "circle", "box", "arrow", "write"}
OUT_FULL, OUT_PREVIEW = "outputs/app_output.mp4", "outputs/app_preview.mp4"


class UserError(Exception):
    """A problem we can explain to the user in one sentence."""


# ---------- helpers (no gradio needed, so they can be tested alone) ----------
def sha(*paths, extra=""):
    h = hashlib.sha1(extra.encode())
    for p in paths:
        h.update(Path(p).read_bytes())
    return h.hexdigest()


def run(cmd, what):
    """Run a script; on failure raise a short, friendly error (never a trace)."""
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        tail = (r.stderr or r.stdout).strip().splitlines()[-1:] or ["unknown error"]
        raise UserError(f"{what} failed: {tail[0][:200]}")
    return r.stdout


def prepare_image(path):
    img = cv2.imread(path)
    if img is None:
        raise UserError("The image could not be read. Please upload a PNG or JPG.")
    h, w = img.shape[:2]
    if (w, h) != (1920, 1080):                       # fit onto a white 16:9 canvas, no stretching
        s = min(1920 / w, 1080 / h)
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        canvas = np.full((1080, 1920, 3), 255, np.uint8)
        y, x = (1080 - img.shape[0]) // 2, (1920 - img.shape[1]) // 2
        canvas[y:y + img.shape[0], x:x + img.shape[1]] = img
        img = canvas
    os.makedirs("inputs", exist_ok=True)
    cv2.imwrite("inputs/question.png", img)


def prepare_audio(path):
    if Path(path).stat().st_size < 1000:
        raise UserError("The audio file is empty or too short.")
    ext = Path(path).suffix or ".mp3"
    orig = f"inputs/audio_upload{ext}"
    shutil.copy(path, orig)
    run(["ffmpeg", "-y", "-loglevel", "error", "-i", orig, "-ar", "16000", "-ac", "1", "inputs/audio.wav"],
        "Reading the audio")
    return orig


def plan_to_table(plan):
    rows = []
    for s in plan:
        rows.append([s.get("type", ""), s.get("text", ""), s.get("cue", ""), s.get("until", ""),
                     ",".join(str(i) for i in s.get("words", [])), s.get("color", "")])
    return rows


def table_to_plan(rows):
    """Editable table rows -> plan list. Raises UserError with the row number if a row is bad."""
    plan, line = [], 0
    for n, r in enumerate(rows, start=1):
        r = ["" if v is None or (isinstance(v, float) and v != v) else str(v).strip() for v in r]
        if not any(r):
            continue
        typ, text, cue, until, words, color = (r + [""] * 6)[:6]
        if typ not in TYPES:
            raise UserError(f"Row {n}: type must be one of {', '.join(sorted(TYPES))}.")
        if not cue:
            raise UserError(f"Row {n}: cue (the words the teacher says) is empty.")
        step = {"type": typ, "cue": cue}
        if color:
            step["color"] = color
        if typ == "write":
            if not text:
                raise UserError(f"Row {n}: a write step needs text.")
            step.update(text=text, line=line)
            line += 1
            if until:
                step["until"] = until
        else:
            try:
                ids = [int(x) for x in re.split(r"[,\s]+", words) if x]
            except ValueError:
                raise UserError(f"Row {n}: words must be OCR ids like 6,7,8.")
            if not ids:
                raise UserError(f"Row {n}: {typ} needs OCR word ids.")
            step["words"] = ids
        plan.append(step)
    if not plan:
        raise UserError("The plan is empty.")
    return plan


def render_video(preview, progress):
    out = OUT_PREVIEW if preview else OUT_FULL
    audio = sorted(Path("inputs").glob("audio_upload.*"))
    if not audio:
        raise UserError("No audio found. Upload the files and click Generate first.")
    cmd = [PY, "src/render.py", "--audio", str(audio[0]), "--out", out] + (["--preview"] if preview else [])
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    last = ""
    for line in p.stdout:
        last = line.strip() or last
        m = re.match(r"frame (\d+)/(\d+)", line)
        if m:
            progress(0.75 + 0.24 * int(m.group(1)) / int(m.group(2)), desc="Drawing and encoding")
    if p.wait() != 0:
        raise UserError(f"Rendering failed: {last[:200]}")
    return out


def backup_samples():
    """Keep the original sample inputs so the one-click example keeps working."""
    os.makedirs("samples", exist_ok=True)
    if Path("inputs/question.png").exists() and not Path("samples/question.png").exists():
        shutil.copy("inputs/question.png", "samples/question.png")
    if not list(Path("samples").glob("audio.*")):
        for ext in ("mp3", "mpeg", "m4a", "wav"):
            if Path(f"inputs/audio.{ext}").exists():
                shutil.copy(f"inputs/audio.{ext}", f"samples/audio.{ext}")
                break


# ---------- the app ----------
def build_ui():
    import gradio as gr

    def generate(image, audio, lang, preview, progress=gr.Progress()):
        try:
            if not image:
                raise UserError("Please upload the question image.")
            if not audio:
                raise UserError("Please upload the teacher's audio.")
            progress(0.02, desc="Checking files")
            prepare_image(image)
            prepare_audio(audio)
            key = sha("inputs/question.png", "inputs/audio.wav", extra=lang)
            cached = Path("cache/last_inputs.txt").exists() and Path("cache/last_inputs.txt").read_text() == key \
                and Path("cache/transcript.json").exists() and Path("cache/ocr.json").exists()
            if cached:
                progress(0.3, desc="Using saved transcript and image reading")
            else:
                progress(0.05, desc="Transcribing the audio (first time takes a minute)")
                cmd = [PY, "src/transcribe.py"] + ([] if lang == "auto" else [lang])
                run(cmd, "Transcribing")
                progress(0.35, desc="Reading the image")
                run([PY, "src/ocr.py"], "Reading the image")
                Path("cache/last_inputs.txt").write_text(key)
            progress(0.55, desc="Planning the annotations")
            run([PY, "src/autoplan.py"], "Planning")
            plan = json.load(open("plans/auto_plan.json"))
            rows = plan_to_table(plan)
            video = render_video(preview, progress)
            progress(1.0, desc="Done")
            return "Done. Check the plan table below; edit any row and press Re-render.", rows, video
        except UserError as e:
            return f"Problem: {e}", gr.update(), None
        except Exception as e:                           # last safety net, still no trace for the user
            return f"Something went wrong: {str(e)[:200]}", gr.update(), None

    def rerender(rows, preview, progress=gr.Progress()):
        try:
            rows = rows.values.tolist() if hasattr(rows, "values") else rows
            plan = table_to_plan(rows)
            json.dump(plan, open("plans/edited_plan.json", "w"), indent=1)
            progress(0.1, desc="Checking the plan against the transcript")
            out = run([PY, "src/planner.py", "plans/edited_plan.json"], "Checking the plan")
            if "PROBLEMS:" in out:
                raise UserError("the plan has problems: " + out.split("PROBLEMS:")[1].strip().replace("\n", " "))
            video = render_video(preview, progress)
            progress(1.0, desc="Done")
            return "Re-rendered with your edits.", video
        except UserError as e:
            return f"Problem: {e}", None
        except Exception as e:
            return f"Something went wrong: {str(e)[:200]}", None

    backup_samples()
    with gr.Blocks(title="Auto Annotation Studio") as demo:
        gr.Markdown("# Auto Annotation Studio\nUpload a question image and the teacher's audio. "
                    "You get a video where pen strokes and handwritten steps appear in time with the voice.")
        with gr.Row():
            with gr.Column(scale=1):
                image = gr.Image(type="filepath", label="Question image", sources=["upload"])
                audio = gr.Audio(type="filepath", label="Teacher's audio", sources=["upload"])
                lang = gr.Dropdown(["auto", "en", "hi"], value="auto", label="Audio language")
                preview = gr.Checkbox(value=False, label="Quick preview (half size, faster)")
                go = gr.Button("Generate video", variant="primary", size="lg")
            with gr.Column(scale=1):
                status = gr.Textbox(label="Status", interactive=False)
                video = gr.Video(label="Result")
        gr.Markdown("### Annotation plan (editable)\nEach row is one thing the pen does. `cue` is what the teacher says "
                    "when it starts. `words` are OCR ids for underline / box / circle / highlight.")
        table = gr.Dataframe(headers=COLS, interactive=True, wrap=True, label="Plan")
        redo = gr.Button("Re-render with my edits")
        with gr.Accordion("How it works", open=False):
            gr.Markdown(
                "1. **Transcribe** the audio with word timestamps (faster-whisper).\n"
                "2. **Read the image** to get the position of every word (EasyOCR).\n"
                "3. **Plan** what to draw: an AI model if a key is set, otherwise rules. "
                "The plan holds cue words, never times.\n"
                "4. **Sync:** each cue is found in the transcript, so the pen starts when the word is spoken.\n"
                "5. **Draw** hand-like strokes and handwriting, then **encode** with the original audio (ffmpeg).")
        ex = [[f"samples/{n}", a] for n in ("question.png",) for a in map(str, sorted(Path("samples").glob("audio.*")))
              if Path(f"samples/{n}").exists()]
        if ex:
            gr.Examples(examples=ex, inputs=[image, audio], label="Try the sample")
        go.click(generate, [image, audio, lang, preview], [status, table, video])
        redo.click(rerender, [table, preview], [status, video])
    return demo


if __name__ == "__main__":
    import gradio as gr
    build_ui().queue().launch(theme=gr.themes.Soft())
