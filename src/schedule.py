"""Phase 6: give every annotation a start and end time. One pen: never two at once."""
import glob
import json
import subprocess

DUR = {"underline": 0.7, "highlight": 0.8, "circle": 1.0, "box": 1.1, "arrow": 0.7}


def find_audio():
    for pat in ("inputs/audio.mp3", "inputs/audio.mpeg", "inputs/audio.m4a", "inputs/audio.wav"):
        hit = glob.glob(pat)
        if hit:
            return hit[0]
    raise FileNotFoundError("No audio found in inputs/ (audio.mp3 / .mpeg / .m4a / .wav)")


def audio_duration(path):
    out = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                   "-of", "csv=p=0", path], text=True)
    return float(out.strip())


def build_schedule(script, audio_dur, lead=0.15, per_char=0.1, min_dur=0.4, max_delay=0.5):
    """script (with 't' and optional 't_end') -> same steps with 'start' and 'end'."""
    out, notes = [], []
    for s in script:
        s = dict(s)
        start = max(s["t"] - lead, 0.0)
        if s["type"] == "write":
            n = len(s["text"].replace(" ", ""))
            end = s["t_end"] if "t_end" in s else start + max(n * per_char, 1.0)
            floor = max(min_dur, 0.07 * n)            # never faster than ~14 chars/second
        else:
            end = start + DUR.get(s["type"], 0.8)
            floor = min_dur
        if out and start < out[-1]["end"]:            # pen still busy
            delay = out[-1]["end"] - start
            if delay <= max_delay:
                start += delay
                notes.append(f"delayed {s.get('cue')!r} by {delay:.2f}s")
            else:                                     # too long a wait: cut the previous one short
                prev = out[-1]
                prev["end"] = max(prev["start"] + min_dur, start - 0.05)
                start = max(start, prev["end"])
                notes.append(f"shortened the step before {s.get('cue')!r}")
        end = max(end, start + floor)
        end = min(end, audio_dur + 0.5)
        s["start"], s["end"] = round(start, 2), round(end, 2)
        out.append(s)
    return out, notes


if __name__ == "__main__":
    script = json.load(open("cache/script.json"))
    dur = audio_duration(find_audio())
    sched, notes = build_schedule(script, dur)
    print(f"audio: {dur:.1f}s")
    print(f"{'start':>6} {'end':>6}  {'type':<9} what")
    for s in sched:
        print(f"{s['start']:6.1f} {s['end']:6.1f}  {s['type']:<9} {s.get('text') or s.get('words')}")
    for n in notes:
        print(" -", n)