# pw-annotator: Auto Annotation Studio

Takes a **question image** and a **teacher's audio narration** and produces an **MP4** in which
underlines, boxes, handwritten steps and a small diagram appear on the image, in time with the
voice, like a teacher writing live.

Built for the Physics Wallah AI Intern assignment.

## Sample output videos

- Question 1 (distance between two points, with the coordinate diagram): https://drive.google.com/file/d/1GiAVDx3V72dyZZXf4eRc3h93KXpyOcDA/view?usp=share_link
- Question 2 (solve 2x + 3 = 11, a different question and audio, same code, no changes): https://drive.google.com/file/d/1ajc1_APwlKGeER7ifugAx3e7oYa4lY-a/view?usp=sharing

## Pipeline

| Stage | Input | Output | Tool |
|---|---|---|---|
| Transcribe | audio | every spoken word with start/end time | faster-whisper |
| OCR | question image | every word with a pixel box and an id | EasyOCR |
| Plan | OCR words + transcript | list of annotations (what to draw, plus cue words) | AI model, or rules, or a hand-written file |
| Sync | plan + transcript | start/end time for every annotation | Python (`planner.py`, `schedule.py`) |
| Layout | write lines + free area | position and size of each line | Python (`layout.py`) |
| Strokes | one annotation | a hand-drawn path or handwriting reveal | Python, numpy, OpenCV, Pillow (`strokes.py`) |
| Diagram (bonus) | the question's two points + a cue | a coordinate diagram drawn step by step: axes, points, legs, right angle, distance | Python (`diagram.py`) |
| Render | everything | frames at 30 fps, encoded with the original audio | OpenCV + ffmpeg (`render.py`) |
| UI | upload | preview, editable plan table, download | Gradio (`app.py`) |

### Key design choices

- **The plan never contains times or pixels.** Each step has a *cue*: words the teacher says.
  Code finds that phrase in the transcript and takes the time from it, so the AI chooses
  *what* to draw and the code decides *when*.
- **OCR gives the positions.** Underlines and boxes refer to OCR word ids, not coordinates.
- **Handwriting** is a handwriting font drawn letter by letter (small size and tilt changes,
  pen pauses, ink spreading along each letter), with a pen that follows the ink.
- **One pen:** two annotations never draw at once. A step may be delayed up to 0.5 s.
- **Diagram:** a `diagram` step reads the two `(x, y)` points from the question image (OCR),
  then draws the axes, the points, the legs with their lengths, the right-angle mark and the
  distance, one element at a time with the same pen. It is placed in an idle gap of the audio,
  by cue words like any other step, and takes the right side of the free writing area.
- **Checks in code:** the plan is validated before rendering (known types, valid word ids, cues
  that really exist in the transcript, writing speed). A bad AI answer is retried once with the
  errors, then replaced by the fallbacks.
- **Fallbacks:** AI planner, then rule planner, then `plans/manual_plan.json`.

## Setup

```
python -m venv .venv
source .venv/bin/activate
pip install faster-whisper easyocr opencv-python pillow numpy gradio certifi
brew install ffmpeg
```

Put one handwriting `.ttf` font (for example Caveat) in `assets/fonts/`.
Put the inputs in `inputs/`: `question.png` (1920x1080) and `audio.wav` (16 kHz mono, for
transcription) plus the original audio file (`audio.mp3`) for the final video.

## Run

Step by step:

```
python src/transcribe.py            # cache/transcript.json
python src/ocr.py                   # cache/ocr.json, cache/free_region.json
python src/planner.py plans/manual_plan.json     # hand-written plan -> cache/script.json
# or: python src/autoplan.py        # AI planner if a key is set, else rule planner
python src/render.py --preview      # outputs/preview.mp4 (half size, fast)
python src/render.py                # outputs/final.mp4
```

With the UI:

```
python src/app.py
```

Upload an image and an audio file and click **Generate video**. The plan is shown as an
editable table: change a cue or a word id and click **Re-render**. Transcript and image reading
are cached, so a re-render takes seconds. A `diagram` row (put `distance` in the text column)
adds the coordinate diagram.

### Optional: AI planner

Put one key in a `.env` file (it is in `.gitignore`, never commit it):

```
GEMINI_API_KEY=...      # or ANTHROPIC_API_KEY / OPENAI_API_KEY
# optional: LLM_PROVIDER=gemini|anthropic|openai   LLM_MODEL=<model name>
```

Without a key, or if the call fails, the tool uses the rule planner.

## Project layout

```
inputs/     question image and audio
samples/    the original sample question and audio (used by the UI's one-click example)
cache/      transcript.json, ocr.json, script.json (re-created by the scripts)
plans/      manual_plan.json (hand-written), auto_plan.json (generated)
src/        transcribe, ocr, planner, rule_planner, llm_planner, autoplan,
            strokes, layout, schedule, diagram, render, app
assets/     handwriting font
outputs/    videos
```

## Sample

Question 1: "Find the distance between the points A(1, 2) and (4, 6)", options 3, 4, 5, 6 units,
with a 70 s explanation. In the output the key phrases are underlined, the distance formula and
the working are written line by line while the teacher speaks, a small 3-4-5 diagram is drawn
while the teacher talks about the formula, and option (C) is boxed at the end.

Question 2: "Solve for x: 2x + 3 = 11", with a different 36 s recording. Same code, no changes.

## Limitations

- The handwriting is generated. Fractions, long roots and matrices are only approximated.
- The rule planner makes a draft from spoken maths. It cannot know maths the teacher does not
  say aloud (for example a root sign that is never mentioned), so review the plan table.
- The AI planner sees the OCR words and the transcript, not the image itself. The diagram step
  is added through the plan or the table; the AI does not add one by itself.
- The diagram supports one kind: the distance between two points. Other diagrams are not generated.
- OCR skips the top-right logo area of a 1920x1080 image; other layouts may need that rule changed.
  Option lines packed very tightly can be merged by the OCR, so leave a little space between them.
- The AI planner depends on an API key and a model name. If the key is missing or the call fails,
  the tool falls back to the rule planner, then to a hand-written plan file.
- Tested on two English questions (a distance formula and a linear equation), both with the same code.
