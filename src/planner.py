"""Phase 3: turn a plan (what to draw + a cue phrase) into a timed script.

The plan never contains times. Each entry has a 'cue': words the teacher says.
We find that phrase in the transcript and use ITS timestamps. This is the
sync trick: the AI (or a human) chooses WHAT; code decides WHEN.
"""
import json
import re
import sys

TRANSCRIPT = "cache/transcript.json"
OCR = "cache/ocr.json"
OUT = "cache/script.json"
TYPES = {"underline", "highlight", "circle", "box", "arrow", "write", "diagram"}


def norm(word):
    return re.sub(r"[^a-z0-9]", "", word.lower())


def find_cue(cue, toks, start):
    """Find cue words in toks at/after index start. Returns (i, j, score), j inclusive."""
    cw = [norm(w) for w in cue.split() if norm(w)]
    n = len(cw)
    best = None
    for i in range(start, len(toks) - n + 1):
        score = sum(toks[i + k] == cw[k] for k in range(n)) / n
        if score == 1.0:
            return i, i + n - 1, 1.0                  # exact match: take the first
        if score >= 0.7 and (best is None or score > best[2]):
            best = (i, i + n - 1, score)              # fuzzy match (Whisper typo)
    return best


def build_script(plan, words, ocr_ids):
    toks = [norm(w["w"]) for w in words]
    script, cursor, problems = [], 0, []
    for k, step in enumerate(plan):
        if step.get("type") not in TYPES:
            problems.append(f"step {k}: unknown type {step.get('type')!r}")
            continue
        bad = [i for i in step.get("words", []) if i not in ocr_ids]
        if bad:
            problems.append(f"step {k}: word ids {bad} not in OCR")
        hit = find_cue(step["cue"], toks, cursor)
        if hit is None:
            problems.append(f"step {k}: cue not found: {step['cue']!r}")
            continue
        i, j, score = hit
        out = dict(step)
        out["t"] = words[i]["start"]
        out["matched"] = " ".join(w["w"] for w in words[i:j + 1])
        out["score"] = round(score, 2)
        cursor = i + 1                                  # keep steps in speaking order
        if step.get("until"):
            u = find_cue(step["until"], toks, i)
            if u is None:
                problems.append(f"step {k}: until-cue not found: {step['until']!r}")
            else:
                out["t_end"] = words[u[1]]["end"]
        script.append(out)
        # checks
    for a, b in zip(script, script[1:]):
        if b["t"] < a["t"]:
            problems.append(f"order: {b['cue']!r} starts before {a['cue']!r}")
    for s in script:
        if "t_end" in s and s["t_end"] <= s["t"]:
            problems.append(f"{s['cue']!r}: t_end <= t")
    for s_ in script:
        if s_["type"] == "write" and "t_end" in s_ and s_["t_end"] > s_["t"]:
            n_ = len(s_["text"].replace(" ", ""))
            dur_ = s_["t_end"] - s_["t"]
            if n_ / dur_ > 5.5:
                problems.append(f"{s_['cue']!r}: {n_} characters in {dur_:.1f}s is too fast; "
                                f"the 'until' phrase probably matched too early, make it longer")
    return script, problems


if __name__ == "__main__":
    plan_path = sys.argv[1] if len(sys.argv) > 1 else "plans/manual_plan.json"
    words = json.load(open(TRANSCRIPT))
    ocr_ids = {w["id"] for w in json.load(open(OCR))}
    plan = json.load(open(plan_path))
    script, problems = build_script(plan, words, ocr_ids)
    json.dump(script, open(OUT, "w"), indent=1)

    print(f"{'t':>6} {'end':>6}  {'type':<9} what")
    for s in script:
        what = s.get("text") or f"words {s.get('words')}"
        end = f"{s['t_end']:.1f}" if "t_end" in s else "-"
        print(f"{s['t']:6.1f} {end:>6}  {s['type']:<9} {what}   <- heard: '{s['matched']}'")
    print(f"\n{len(script)} steps saved to {OUT}")
    if problems:
        print("\nPROBLEMS:")
        for p in problems:
            print(" -", p)
    else:
        print("No problems found.")