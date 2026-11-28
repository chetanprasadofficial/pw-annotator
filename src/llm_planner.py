"""LLM planner: asks an AI model to write the annotation plan (what to draw + cue phrases).

The model never gives times or pixels. It quotes the words the teacher says (cue) and
refers to question words by OCR id. Code finds the times and positions.
Key is read from the environment (or a .env file): ANTHROPIC_API_KEY, OPENAI_API_KEY
or GEMINI_API_KEY. Optional: LLM_PROVIDER, LLM_MODEL.

Reliability: busy servers (HTTP 429/503) and slow replies are retried with a wait, and for
Gemini a list of fallback models is tried if the chosen one is retired or overloaded.
"""
import json
import os
import re
import socket
import ssl
import time
import urllib.error
import urllib.request

DEFAULT_MODEL = {"anthropic": "claude-sonnet-4-6", "openai": "gpt-4o", "gemini": "gemini-3.5-flash-lite"}
GEMINI_FALLBACKS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-flash-lite-latest",
                    "gemini-3.5-flash", "gemini-3.8-flash"]
KEYS = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY"}
RETRY_CODES = (429, 500, 502, 503, 504)
MAX_UNDERLINE_WORDS = 5     # an underline longer than this is a mistake (a whole sentence)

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
  For an underline, the cue is the words the teacher says while reading those question words.
- For "write", "until" = the last 2 to 4 words the teacher says about that line (copied exactly,
  and specific enough to appear only once in the transcript).
- Items must follow the order the teacher speaks them.
- Write short maths, not sentences. Max 6 write lines, line = 0,1,2,... in order.
- Math markup: ^2 = squared, _1 = subscript, sqrt(...) = square root, continuation lines start with "= ".
- Use the maths, not only the spoken words: if a square root is needed, write sqrt(...) even if the
  teacher does not say "root" for that line.
- Underline ONLY short key phrases from the question: the quantity asked (1-2 words) and each given
  value or point (1-4 consecutive words). NEVER underline a whole sentence or more than 5 words.
  Use separate underline items for separate phrases, in the order the teacher reads them.
- Write one line for every result the teacher states (for example each root or sum). Never write a result before the teacher says it.
- The last write line must state the final answer with its units, for example "d = 5 units".
- Box the final option the teacher picks (all the ids of that option line).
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


def _post(url, headers, body, tries=3, timeout=90):
    """POST json. Retries busy servers (429/5xx) and timeouts with a growing wait."""
    try:
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except Exception:
        ctx = ssl.create_default_context()
    req = urllib.request.Request(url, json.dumps(body).encode(),
                                 headers={"content-type": "application/json", **headers})
    last = None
    for i in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code not in RETRY_CODES:
                raise                      # e.g. 404 model retired, 400/403 key problem
            last = e
        except (socket.timeout, TimeoutError, urllib.error.URLError) as e:
            last = e
        if i < tries - 1:
            wait = 6 * (i + 1)
            why = getattr(last, "code", type(last).__name__)
            print(f"  server busy or slow ({why}), retrying in {wait}s...", flush=True)
            time.sleep(wait)
    raise last


def _gemini_models():
    first = os.environ.get("LLM_MODEL")
    out = ([first] if first else []) + GEMINI_FALLBACKS
    seen, uniq = set(), []
    for m in out:
        if m not in seen:
            seen.add(m)
            uniq.append(m)
    return uniq


def call_llm(user_text, provider):
    key = os.environ[KEYS[provider]]
    model = os.environ.get("LLM_MODEL", DEFAULT_MODEL[provider])
    if provider == "anthropic":
        print(f"Asking {model}...", flush=True)
        d = _post("https://api.anthropic.com/v1/messages",
                  {"x-api-key": key, "anthropic-version": "2023-06-01"},
                  {"model": model, "max_tokens": 2000, "system": SYSTEM,
                   "messages": [{"role": "user", "content": user_text}]})
        return "".join(b.get("text", "") for b in d["content"])
    if provider == "openai":
        print(f"Asking {model}...", flush=True)
        d = _post("https://api.openai.com/v1/chat/completions", {"authorization": f"Bearer {key}"},
                  {"model": model, "messages": [{"role": "system", "content": SYSTEM},
                                                {"role": "user", "content": user_text}]})
        return d["choices"][0]["message"]["content"]
    # Gemini: try the chosen model, then the fallbacks
    body = {"system_instruction": {"parts": [{"text": SYSTEM}]},
            "contents": [{"parts": [{"text": user_text}]}],
            "generationConfig": {"temperature": 0.2}}
    last = None
    for m in _gemini_models():
        print(f"Asking {m}...", flush=True)
        try:
            d = _post(f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={key}",
                      {}, body)
            parts = d["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts if not p.get("thought"))
        except urllib.error.HTTPError as e:
            if e.code in (400, 401, 403):
                raise                      # key or request problem: another model will not help
            last = e
            print(f"  {m} not usable (HTTP {e.code}), trying the next model", flush=True)
        except (socket.timeout, TimeoutError, urllib.error.URLError, KeyError, IndexError) as e:
            last = e
            print(f"  {m} failed ({type(e).__name__}), trying the next model", flush=True)
    raise last if last else RuntimeError("no Gemini model could be used")


def extract_json(text):
    text = re.sub(r"```(?:json)?", "", text)
    a, b = text.find("["), text.rfind("]")
    if a < 0 or b < 0:
        raise ValueError("no JSON list in the reply")
    return json.loads(text[a:b + 1])


def clean_plan(plan):
    """Drop obvious model mistakes (an underline over a whole sentence)."""
    out = []
    for step in plan:
        if step.get("type") in ("underline", "highlight") and len(step.get("words", [])) > MAX_UNDERLINE_WORDS:
            print(f"  dropped a {step['type']} over {len(step['words'])} words (too long)", flush=True)
            continue
        out.append(step)
    return out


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
    return clean_plan(extract_json(call_llm(make_prompt(words, ocr, feedback), provider)))
