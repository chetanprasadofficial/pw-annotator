import json
import sys
import wave

import numpy as np
from faster_whisper import WhisperModel

AUDIO = "inputs/audio.wav"
OUT = "cache/transcript.json"

# Optional: python src/transcribe.py en   (or hi). No argument = auto-detect.
lang = sys.argv[1] if len(sys.argv) > 1 else None

# Load the wav ourselves (avoids the PyAV problem)
with wave.open(AUDIO, "rb") as wf:
    assert wf.getframerate() == 16000 and wf.getnchannels() == 1, "need 16kHz mono wav"
    raw = wf.readframes(wf.getnframes())
audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
print(f"Audio loaded: {len(audio) / 16000:.1f} seconds")

print("Loading model...")
model = WhisperModel("small", device="cpu", compute_type="int8")

segments, info = model.transcribe(audio, word_timestamps=True, language=lang)
print(f"Detected language: {info.language} (confidence {info.language_probability:.2f})")

words = []
for seg in segments:
    for w in seg.words:
        words.append({
            "i": len(words),
            "w": w.word.strip(),
            "start": round(w.start, 2),
            "end": round(w.end, 2),
        })

with open(OUT, "w") as f:
    json.dump(words, f, indent=1, ensure_ascii=False)

# Readable print: one line per ~6 seconds
line, t0 = [], 0.0
for w in words:
    if w["start"] - t0 > 6 and line:
        print(f"[{t0:5.1f}s] " + " ".join(line))
        line, t0 = [], w["start"]
    if not line:
        t0 = w["start"]
    line.append(w["w"])
if line:
    print(f"[{t0:5.1f}s] " + " ".join(line))
print(f"\nSaved {len(words)} words to {OUT}")