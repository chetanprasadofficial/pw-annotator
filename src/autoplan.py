"""Make the plan automatically: LLM -> (retry once with the errors) -> rule planner -> manual plan.

Usage:  python src/autoplan.py                (auto: tries LLM if a key exists)
        python src/autoplan.py --mode rules   (no AI)
        python src/autoplan.py --mode llm     (AI only, fail if it cannot)
Writes plans/auto_plan.json and cache/script.json (timed). Then run render.py as usual.
"""
import argparse
import json
import sys

import planner
import rule_planner
from llm_planner import plan_with_llm, pick_provider

MAX_WRITES = 6


def check(plan, words, ocr_ids):
    """Validate a plan. Returns (script, problems)."""
    if not isinstance(plan, list) or not plan:
        return [], ["plan is empty or not a list"]
    plan = [s for s in plan if isinstance(s, dict) and "cue" in s]
    script, problems = planner.build_script(plan, words, ocr_ids)
    if sum(s.get("type") == "write" for s in plan) > MAX_WRITES:
        problems.append(f"more than {MAX_WRITES} write lines")
    for s in script:
        if s["type"] not in ("write", "diagram") and not s.get("words"):
            problems.append(f"{s['type']} without words")
        if s["type"] == "write" and not s.get("text"):
            problems.append("write without text")
    dur = words[-1]["end"] if words else 0
    for s in script:
        if s["t"] > dur + 0.5:
            problems.append(f"time {s['t']} after the end of the audio")
    return script, problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["auto", "llm", "rules"], default="auto")
    ap.add_argument("--fallback", default="plans/manual_plan.json")
    a = ap.parse_args()
    words = json.load(open("cache/transcript.json"))
    ocr = json.load(open("cache/ocr.json"))
    ids = {w["id"] for w in ocr}

    plan = script = None
    source = None
    if a.mode in ("auto", "llm") and pick_provider():
        feedback = None
        for attempt in (1, 2):
            try:
                cand = plan_with_llm(words, ocr, feedback)
                sc, prob = check(cand, words, ids)
            except Exception as e:                      # network, bad JSON, bad key...
                print(f"LLM attempt {attempt} failed: {e}")
                feedback, sc, prob = [str(e)], [], ["failed"]
            if not prob:
                plan, script, source = cand, sc, f"LLM ({pick_provider()})"
                break
            print(f"LLM attempt {attempt}: {len(prob)} problem(s): {prob[:3]}")
            feedback = prob
    elif a.mode == "llm":
        sys.exit("No API key found. Set ANTHROPIC_API_KEY, OPENAI_API_KEY or GEMINI_API_KEY.")

    if plan is None and a.mode != "llm":
        cand = rule_planner.plan(words, ocr)
        sc, prob = check(cand, words, ids)
        if not prob:
            plan, script, source = cand, sc, "rule planner (draft)"
        else:
            print("rule planner problems:", prob)
    if plan is None and a.mode != "llm":
        try:
            cand = json.load(open(a.fallback))
            sc, prob = check(cand, words, ids)
            plan, script, source = cand, sc, f"fallback file {a.fallback}"
            if prob:
                print("fallback file problems:", prob)
        except FileNotFoundError:
            pass
    if plan is None:
        sys.exit("Could not make a plan.")

    json.dump(plan, open("plans/auto_plan.json", "w"), indent=1)
    json.dump(script, open("cache/script.json", "w"), indent=1)
    print(f"\nPlan source: {source}")
    print(f"{'t':>6} {'end':>6}  {'type':<9} what")
    for s in script:
        end = f"{s['t_end']:.1f}" if "t_end" in s else "-"
        print(f"{s['t']:6.1f} {end:>6}  {s['type']:<9} {s.get('text') or s.get('words')}   <- '{s['matched']}'")
    print("\nSaved plans/auto_plan.json and cache/script.json. Review, then: python src/render.py --preview")


if __name__ == "__main__":
    main()
