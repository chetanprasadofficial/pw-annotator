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
for _d in ("inputs", "cache", "outputs", "plans", "samples"):
    os.makedirs(_d, exist_ok=True)
for _d in ("inputs", "cache", "outputs", "plans", "samples"):
    os.makedirs(_d, exist_ok=True)
PY = sys.executable
COLS = ["type", "text", "cue", "until", "words", "color"]
TYPES = {"underline", "highlight", "circle", "box", "arrow", "write", "diagram"}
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
        rows.append([s.get("type", ""), s.get("text", "") or s.get("kind", ""), s.get("cue", ""),
                     s.get("until", ""), ",".join(str(i) for i in s.get("words", [])), s.get("color", "")])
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
        elif typ == "diagram":
            # the diagram reads its points from the question image; 'text' holds its kind
            step.update(kind=text or "distance", points="auto")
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


# ---------- look and feel: "ink on a dark notebook" ----------
HERO = """
<div id="hero">
  <div class="eyebrow"><span class="dot"></span>AUTO ANNOTATION STUDIO / 01</div>
  <h1>Voice in.<br><span class="hl">Ink out.</span></h1>
  <p class="lede">Upload a question and the teacher's audio. The pen underlines, writes and boxes
  in time with the voice, like a teacher working live.</p>
  <svg class="squiggle" viewBox="0 0 320 26" fill="none" xmlns="http://www.w3.org/2000/svg">
    <path d="M4 15 C 30 2, 52 26, 82 13 S 134 2, 164 15 S 224 26, 254 11 S 302 7, 316 15"/>
  </svg>
  <div class="steps"><span>01 UPLOAD</span><span>02 PLAN</span><span>03 EDIT</span><span>04 RENDER</span></div>
</div>
"""

FOOT = ('<div class="foot">Built for the Physics Wallah AI Intern assignment &nbsp;/&nbsp; '
        'faster-whisper &middot; EasyOCR &middot; Gemini &middot; OpenCV &middot; ffmpeg</div>')

CSS = """
body, gradio-app {
  background:
    radial-gradient(900px 500px at 8% -10%, rgba(94,234,212,.16), transparent 60%),
    radial-gradient(800px 520px at 100% 0%, rgba(109,139,255,.20), transparent 60%),
    radial-gradient(rgba(255,255,255,.06) 1px, transparent 1px),
    #070914 !important;
  background-size: auto, auto, 24px 24px, auto !important;
  background-attachment: fixed !important;
}
.gradio-container { background: transparent !important; max-width: 1240px !important; margin: 0 auto !important; }
#hero { padding: 38px 6px 10px; }
#hero .eyebrow { font-family: var(--font-mono); font-size: 12px; letter-spacing: .22em; color: #8a93b8; }
#hero .dot { display:inline-block; width:8px; height:8px; border-radius:50%; background:#ffe14d;
             margin-right:10px; box-shadow:0 0 12px #ffe14d; }
#hero h1 { font-size: clamp(44px, 7vw, 84px); line-height: 1.02; letter-spacing: -.03em;
           font-weight: 700; margin: 18px 0 14px; color: #f4f6ff; }
#hero .hl { color:#0a0d1c; padding: 0 .12em; border-radius: 6px;
            background: linear-gradient(100deg, #ffe14d, #ffd21f) no-repeat left center / 0% 88%;
            animation: swipe 1.1s .35s cubic-bezier(.65,0,.2,1) forwards; }
#hero .lede { max-width: 620px; color:#aab2d6; font-size: 17px; line-height: 1.6; margin: 0 0 6px; }
#hero .squiggle { width: 220px; height: 22px; margin: 4px 0 18px; overflow: visible; }
#hero .squiggle path { stroke: #5eead4; stroke-width: 3; stroke-linecap: round; fill: none;
                       stroke-dasharray: 420; stroke-dashoffset: 420; animation: draw 1.8s .9s ease forwards; }
#hero .steps { display:flex; gap:10px; flex-wrap:wrap; }
#hero .steps span { font-family: var(--font-mono); font-size: 11px; letter-spacing:.16em; color:#9fa8d0;
                    border:1px solid rgba(255,255,255,.14); padding:6px 12px; border-radius:999px;
                    background: rgba(255,255,255,.03); }
@keyframes swipe { to { background-size: 100% 88%; } }
@keyframes draw  { to { stroke-dashoffset: 0; } }

.glass { background: rgba(255,255,255,.04) !important; border: 1px solid rgba(255,255,255,.10) !important;
         border-radius: 22px !important; padding: 18px !important; backdrop-filter: blur(14px);
         box-shadow: 0 20px 60px rgba(0,0,0,.35); }
.mono-label p { font-family: var(--font-mono); font-size: 12px !important; letter-spacing: .2em;
                text-transform: uppercase; color:#8a93b8 !important; margin: 18px 0 6px; }
.note p { color:#9aa3c8 !important; font-size: 14px; }

#go-btn { background: linear-gradient(135deg,#5eead4,#6d8bff) !important; color:#06101a !important;
          font-weight: 700 !important; border: 0 !important; border-radius: 14px !important;
          box-shadow: 0 10px 30px rgba(109,139,255,.35); transition: transform .15s, box-shadow .15s; }
#go-btn:hover { transform: translateY(-2px); box-shadow: 0 14px 38px rgba(94,234,212,.35); }
#redo-btn { background: transparent !important; color:#dfe5ff !important; border-radius: 14px !important;
            border: 1px solid rgba(255,225,77,.6) !important; font-weight: 600 !important; }
#redo-btn:hover { background: rgba(255,225,77,.12) !important; }

#status-box textarea { font-family: var(--font-mono) !important; font-size: 13px !important; color:#5eead4 !important; }
.foot { text-align:center; font-family: var(--font-mono); font-size: 11px; letter-spacing:.12em;
        color:#6f78a0; padding: 28px 0 10px; }
footer { opacity: .5; }
"""


def make_theme():
    import gradio as gr
    try:
        t = gr.themes.Base(
            primary_hue="indigo", secondary_hue="teal", neutral_hue="slate",
            font=[gr.themes.GoogleFont("Space Grotesk"), "ui-sans-serif", "system-ui", "sans-serif"],
            font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
        )
        both = dict(
            body_background_fill="#070914", body_text_color="#e8ecff", body_text_color_subdued="#8a93b8",
            background_fill_primary="#0d1020", background_fill_secondary="#0b0e1c",
            block_background_fill="rgba(255,255,255,0.03)", block_border_color="rgba(255,255,255,0.10)",
            block_label_background_fill="transparent", block_label_text_color="#8a93b8",
            block_title_text_color="#c9d1ff", border_color_primary="rgba(255,255,255,0.12)",
            input_background_fill="rgba(255,255,255,0.05)", input_border_color="rgba(255,255,255,0.12)",
            button_primary_background_fill="linear-gradient(135deg,#5eead4,#6d8bff)",
            button_primary_background_fill_hover="linear-gradient(135deg,#7ff3df,#8aa2ff)",
            button_primary_text_color="#06101a",
        )
        kw = {}
        for k, v in both.items():                       # same look in light and dark mode
            kw[k] = v
            kw[k + "_dark"] = v
        return t.set(**kw)
    except Exception:
        return gr.themes.Soft()


# ---------- the app ----------
def build_ui(legacy=False):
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
    kwargs = {"title": "Auto Annotation Studio"}
    if legacy:                                           # older Gradio takes theme/css here
        kwargs.update(theme=make_theme(), css=CSS)
    with gr.Blocks(**kwargs) as demo:
        gr.HTML(HERO)
        with gr.Row():
            with gr.Column(scale=1, elem_classes=["glass"]):
                gr.Markdown("01 / Inputs", elem_classes=["mono-label"])
                image = gr.Image(type="filepath", label="Question image", sources=["upload"])
                audio = gr.Audio(type="filepath", label="Teacher's audio", sources=["upload"])
                lang = gr.Dropdown(["auto", "en", "hi"], value="auto", label="Audio language")
                preview = gr.Checkbox(value=bool(os.environ.get("SPACE_ID")), label="Quick preview (half size, faster)")
                go = gr.Button("Generate video", variant="primary", size="lg", elem_id="go-btn")
            with gr.Column(scale=1, elem_classes=["glass"]):
                gr.Markdown("02 / Result", elem_classes=["mono-label"])
                status = gr.Textbox(label="Status", interactive=False, elem_id="status-box")
                video = gr.Video(label="Result")
        gr.Markdown("03 / Annotation plan, editable", elem_classes=["mono-label"])
        gr.Markdown("Each row is one thing the pen does. `cue` is what the teacher says when it starts; "
                    "`until` is where the writing should end; `words` are OCR ids for underline / box / "
                    "circle / highlight. A `diagram` row draws a coordinate diagram from the question's points "
                    "(put `distance` in the text column). Fix a row, then press Re-render.",
                    elem_classes=["note"])
        with gr.Column(elem_classes=["glass"]):
            table = gr.Dataframe(headers=COLS, interactive=True, wrap=True, label="Plan")
            redo = gr.Button("Re-render with my edits", elem_id="redo-btn")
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
            gr.Markdown("04 / Try the sample", elem_classes=["mono-label"])
            gr.Examples(examples=ex, inputs=[image, audio], label="Sample question and audio")
        gr.HTML(FOOT)
        go.click(generate, [image, audio, lang, preview], [status, table, video])
        redo.click(rerender, [table, preview], [status, video])
    return demo


if __name__ == "__main__":
    try:
        build_ui().queue().launch(theme=make_theme(), css=CSS)
    except TypeError:                                    # Gradio older than 6
        build_ui(legacy=True).queue().launch()