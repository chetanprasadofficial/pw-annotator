"""LLM planner: asks an AI model to write the annotation plan (what to draw + cue phrases).

The model never gives times or pixels. It quotes the words the teacher says (cue) and
refers to question words by OCR id. Code finds the times and positions.
Key is read from the environment (or a .env file): ANTHROPIC_API_KEY, OPENAI_API_KEY
or GEMINI_API_KEY. Optional: LLM_PROVIDER, LLM_MODEL.
"""
import json
import os
import re
import ssl
import urllib.request

DEFAULT_MODEL = {"anthropic": "claude-sonnet-4-6", "openai": "gpt-4o", "gemini": "gemini-2.5-flash"}
KEYS = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY"}

SYSTEM = """You are a maths teacher planning pen annotations for a solution video.
You get the question as OCR words (each with an id) and the teacher's transcript.
Output ONLY a JSON list, no other text. Each item is one of:
 {"type":"underline","words":[ids],"cue":"words the teacher says","color":"red"}
 {"type":"box","words":[ids],"cue":"...","color":"green"}      (final answer option)
 {"type":"circle","words":[ids],"cue":"...","color":"red"}
 {"type":"highlight","words":[ids],"cue":"...","color":"yellow"}
 {"type":"write","line":0,"text":"d = sqrt((x_2 - x_1)^2 + (y_2 - y_1)^2)","cue":"...","until":"...","color":"blue"}
Rules:
- Refer to question words by id only. Never use pixels. Never use times.
- "cue" = 2 to 5 consecutive words copied EXACTLY from the transcript, at the moment the pen should start.
- For "write", "until" = the last 1 to 3 words the teacher says about that line (copied exactly).
- Items must follow the order the teacher speaks them.
- Write short maths, not sentences. Max 6 write lines, line = 0,1,2,... in order.
- Math markup: ^2 = squared, _1 = subscript, sqrt(...) = square root, continuation lines start with "= ".
- Underline only key phrases from the question (what is asked, the given values). Box the final option the teacher picks.
- Do not draw things the teacher never mentions."""


def load_env(path=".env"):
    if os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def pick_provider():
    load_env()
    want = os.environ.get("LLM_PROVIDER")
    if want:
        return want if os.environ.get(KEYS.get(want, ""), "") else None
    for p, k in KEYS.items():
        if os.environ.get(k):
            return p
    return None


def _post(url, headers, body):
    try:
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except Exception:
        ctx = ssl.create_default_context()
    req = urllib.request.Request(url, json.dumps(body).encode(), headers={"content-type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=120, context=ctx) as r:
        return json.loads(r.read())


def call_llm(user_text, provider):
    key = os.environ[KEYS[provider]]
    model = os.environ.get("LLM_MODEL", DEFAULT_MODEL[provider])
    if provider == "anthropic":
        d = _post("https://api.anthropic.com/v1/messages",
                  {"x-api-key": key, "anthropic-version": "2023-06-01"},
                  {"model": model, "max_tokens": 2000, "system": SYSTEM,
                   "messages": [{"role": "user", "content": user_text}]})
        return "".join(b.get("text", "") for b in d["content"])
    if provider == "openai":
        d = _post("https://api.openai.com/v1/chat/completions", {"authorization": f"Bearer {key}"},
                  {"model": model, "messages": [{"role": "system", "content": SYSTEM},
                                                {"role": "user", "content": user_text}]})
        return d["choices"][0]["message"]["content"]
    d = _post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}", {},
              {"system_instruction": {"parts": [{"text": SYSTEM}]},
               "contents": [{"parts": [{"text": user_text}]}]})
    return d["candidates"][0]["content"]["parts"][0]["text"]


def extract_json(text):
    text = re.sub(r"```(?:json)?", "", text)
    a, b = text.find("["), text.rfind("]")
    if a < 0 or b < 0:
        raise ValueError("no JSON list in the reply")
    return json.loads(text[a:b + 1])


def make_prompt(words, ocr, feedback=None):
    q = " ".join(f"[{w['id']}]{w['text']}" for w in ocr)
    t = " ".join(w["w"] for w in words)
    msg = f"QUESTION WORDS (id in brackets):\n{q}\n\nTRANSCRIPT:\n{t}\n\nReturn the JSON list now."
    if feedback:
        msg += "\n\nYour previous answer had these problems, fix them:\n- " + "\n- ".join(feedback)
    return msg


def plan_with_llm(words, ocr, feedback=None):
    provider = pick_provider()
    if provider is None:
        raise RuntimeError("no API key found (set ANTHROPIC_API_KEY, OPENAI_API_KEY or GEMINI_API_KEY)")
    return extract_json(call_llm(make_prompt(words, ocr, feedback), provider))
