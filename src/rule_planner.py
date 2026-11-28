"""Fallback planner (no AI, no internet): spoken math -> written math, by rules.

It writes a DRAFT plan in the same format as plans/manual_plan.json (cues, no times).
Works for clean solution-style speech. It cannot know maths the teacher does not say
aloud, so review the table in the UI.
"""
import re

from planner import norm

NUMW = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
        "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
OPS = {"plus": "+", "minus": "-", "times": "*", "into": "*", "multiplied": "*", "divided": "/"}
UNITS = {"unit", "units", "cm", "m", "meter", "meters", "kg", "s", "seconds", "degrees"}
VARWORDS = {"distance": "d", "area": "A", "perimeter": "P", "volume": "V", "speed": "v",
            "velocity": "v", "force": "F", "time": "t"}
EQ = re.compile(r"(which )?((will be|comes? out to be|is) )?equals?( to)?|comes? out to be|is given as|given as")
OPT = re.compile(r"^\(?[a-d]\)$", re.I)


def sentences(words):
    cur, out = [], []
    for k, w in enumerate(words):
        cur.append(k)
        if re.search(r"[.?!]$", w["w"]):
            out.append(cur); cur = []
    if cur:
        out.append(cur)
    return out


def to_items(toks):
    """tokens -> list of ('m', text) math items and ('w', word) other words."""
    s = " ".join(toks)
    s = re.sub(r"\b[a-z]\d? (is|as) \d+(\.\d+)?\b", " ", s)     # assignments: "x2 as 4"
    s = EQ.sub(" = ", s)
    s = re.sub(r"\b(write|get|got) as\b", " | ", s)
    t = s.split()
    out, i = [], 0
    while i < len(t):
        w = t[i]
        if w == "=":
            out.append(("=", "="))
        elif w == "|":
            out.append(("|", "|"))
        elif w in ("under", "square") and i + 1 < len(t) and t[i + 1] == "root" or w == "root":
            if w == "under" or w == "square":
                i += 1
            if i + 1 < len(t) and t[i + 1] == "of":
                i += 1
            out.append(("m", "ROOT"))
        elif w == "whole" and i + 1 < len(t) and t[i + 1] == "square":
            out.append(("m", "WSQ")); i += 1
        elif w == "square":
            out.append(("m", "SQ"))
        elif w in OPS:
            out.append(("m", OPS[w]))
        elif re.fullmatch(r"\d+(\.\d+)?", w):
            out.append(("m", w))
        elif w in NUMW:
            out.append(("m", NUMW[w]))
        elif re.fullmatch(r"[a-z]\d", w):
            out.append(("m", f"{w[0]}_{w[1]}"))
        elif w in UNITS:
            out.append(("m", w))
        elif w in VARWORDS:
            out.append(("v", VARWORDS[w]))
        elif len(w) == 1 and w.isalpha() and w not in ("a", "i"):
            out.append(("m", w))
        else:
            out.append(("w", w))
        i += 1
    return out


def render(run, keep_plus=False):
    """list of math tokens -> text like (x_2 - x_1)^2 + ... with sqrt( )."""
    terms, cur, root = [], [], False
    toks = list(run)
    if toks and toks[0] == "ROOT":
        root = True; toks = toks[1:]
    for tk in toks:
        if tk == "+":
            terms.append(cur); terms.append(["+"]); cur = []
        else:
            cur.append(tk)
    terms.append(cur)
    parts = []
    for tm in terms:
        if tm == ["+"]:
            parts.append("+"); continue
        s = " ".join(x for x in tm if x not in ("WSQ", "SQ"))
        if tm and tm[-1] == "WSQ":
            s = f"({s})^2"
        elif tm and tm[-1] == "SQ":
            s = f"{s}^2"
        parts.append(s)
    body = " ".join(p for p in parts if p).strip()
    if not keep_plus:
        body = re.sub(r"\s+\+\s*$", "", body)
    return f"sqrt({body})" if root else body


def trailing_run(items):
    run = []
    for kind, v in reversed(items):
        if kind == "m":
            run.append(v)
        else:
            break
    return list(reversed(run))


def math_runs(items):
    runs, cur = [], []
    for kind, v in items:
        if kind == "m":
            cur.append(v)
        else:
            if cur: runs.append(cur)
            cur = []
    if cur: runs.append(cur)
    return runs


def has_operator(run):
    return any(x in ("ROOT", "WSQ", "SQ", "+", "-", "*", "/") for x in run)


def option_group(ocr, letter):
    """OCR ids of option `letter`: its marker word and the words up to the next marker."""
    ids = [w["id"] for w in ocr]
    marks = [w["id"] for w in ocr if OPT.match(w["text"])]
    for n, m in enumerate(marks):
        if norm(ocr[m]["text"]) == letter.lower():
            end = marks[n + 1] if n + 1 < len(marks) else ids[-1] + 1
            return list(range(m, end))
    return []


def plan_visuals(ocr, words):
    toks = [norm(w["w"]) for w in words]
    steps = []
    marks = [w["id"] for w in ocr if OPT.match(w["text"])]
    qend = marks[0] if marks else len(ocr)
    q = [w for w in ocr if w["id"] < qend]
    # key word: the longest word of the question
    if q:
        key = max(q, key=lambda w: len(norm(w["text"])))
        steps.append({"type": "underline", "words": [key["id"]], "cue": norm(key["text"]), "color": "red"})
    # groups of OCR words that hold digits (coordinates, values), plus a leading capital letter
    k = 0
    while k < len(q):
        if re.search(r"\d", q[k]["text"]):
            a = k
            while k + 1 < len(q) and re.search(r"\d", q[k + 1]["text"]):
                k += 1
            if a > 0 and re.fullmatch(r"[A-Z]", q[a - 1]["text"].strip("(),")):
                a -= 1
            grp = q[a:k + 1]
            steps.append({"type": "underline", "words": [w["id"] for w in grp],
                          "cue": " ".join(norm(w["text"]) for w in grp), "color": "red"})
        k += 1
    return steps


def plan(words, ocr):
    """Returns a draft plan list (same format as plans/manual_plan.json)."""
    toks = [norm(w["w"]) for w in words]
    visuals = plan_visuals(ocr, words)
    writes, last_lhs, pend, pend_cue = [], None, None, None
    for sent in sentences(words):
        raw = [norm(words[i]["w"]) for i in sent]
        sw = [words[i]["w"] for i in sent]
        if raw and raw[0] in ("if", "suppose", "assume"):
            continue
        s = " ".join(raw)
        eq_at = [len(s[:m.start()].split()) for m in EQ.finditer(s)]
        wr_at = [len(s[:m.start()].split()) for m in re.finditer(r"\b(write|get|got) as\b", s)]
        items = to_items(raw)
        if not any(k in ("m", "=") for k, _ in items):
            continue
        parts, cur = [], []
        for it in items:
            if it[0] == "=":
                parts.append(cur); cur = []
            else:
                cur.append(it)
        parts.append(cur)
        chunks = []
        for pi, p in enumerate(parts):
            runs = math_runs(p) if pi > 0 else [trailing_run(p)]
            run = max(runs, key=len) if runs else []
            if pi == 0 and not run:
                v = [x for k, x in p if k == "v"]
                run = [v[-1]] if v else []
            chunks.append(run)
        if len(chunks) > 1:
            lhs = chunks[0]
            runs_ = chunks[1:]
            starts = eq_at[:len(runs_)]
        else:
            lhs = None
            r = [x for x in math_runs(items) if has_operator(x)]
            runs_ = r[-1:]
            starts = [wr_at[-1] if wr_at else 0]
        lhs_txt = render(lhs) if lhs else None
        for n, run in enumerate(runs_):
            if not run:
                continue
            e = render(run)
            carry = bool(run and run[-1] == "+")
            st = starts[n] if n < len(starts) else 0
            cue_txt = " ".join(sw[st:st + 3])
            if pend:
                e = pend + " " + e
                cue_txt, pend = pend_cue, None
            if carry:
                pend = render(run, keep_plus=True) if not e.endswith("+") else e
                pend_cue = cue_txt
                continue
            en = (starts[n + 1] - 1) if n + 1 < len(starts) else len(sw) - 1
            if len(runs_) > 1 and lhs_txt == last_lhs and n == 0:
                pass
            if n == 0 and lhs_txt and not (len(runs_) > 1 and lhs_txt == last_lhs):
                text = f"{lhs_txt} = {e}"
            else:
                text = f"= {e}"
            writes.append({"type": "write", "line": len(writes), "color": "blue", "text": text,
                           "cue": cue_txt,
                           "until": " ".join(sw[max(en - 3, st):en + 1])})
        if lhs_txt:
            last_lhs = lhs_txt
    out = visuals + writes
    for i in range(len(toks) - 1):
        j = i + 1 + (toks[i + 1] == "number")
        if toks[i] == "option" and j < len(toks) and toks[j] in ("a", "b", "c", "d"):
            ids = option_group(ocr, toks[j])
            if ids:
                out.append({"type": "box", "words": ids, "cue": " ".join(toks[i:j + 1]), "color": "green"})
            break
    return out
