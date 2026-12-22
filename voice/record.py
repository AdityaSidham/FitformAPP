#!/usr/bin/env python3
"""Records the coach's short lines with Gemini TTS, so the browser can play them with no wait.

    python3 voice/record.py              record whatever is new or changed
    python3 voice/record.py --list       show what would be recorded
    python3 voice/record.py --try Kore   hear one line in another voice first

Reads GEMINI_API_KEY from the environment, or from web/.env.local. Edit lines.json to change the words,
the voice or the mood. Needs ffmpeg, and nothing from pip.
"""
import argparse, base64, hashlib, json, os, re, subprocess, sys, tempfile, time, urllib.error, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "web" / "public" / "voice"
API = os.environ.get("GEMINI_API_URL", "https://generativelanguage.googleapis.com") + "/v1beta/interactions"


def api_key():
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"]
    env = HERE.parent / "web" / ".env.local"
    found = re.search(r"^GEMINI_API_KEY=[\"']?([^\"'\s]+)", env.read_text(), re.M) if env.exists() else None
    return found and found[1]


def request_body(text, model, voice, style):
    part = {"type": "text", "text": text}
    if style:
        part["annotations"] = [{"type": "speech_metadata", "style": style}]
    return {
        "model": model,
        "input": [{"type": "user_input", "content": [part]}],
        "response_format": {"type": "audio"},
        "generation_config": {"speech_config": [{"voice": voice}]},
    }


def speak(text, model, voice, style, key, tries=6):
    """Returns the line as WAV bytes. Waits and tries again when the API is busy."""
    data = json.dumps(request_body(text, model, voice, style)).encode()
    for attempt in range(tries):
        req = urllib.request.Request(API, data, {"Content-Type": "application/json", "x-goog-api-key": key})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return audio_in(json.load(r))
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:400]
            if e.code not in (429, 500, 502, 503, 504) or attempt == tries - 1:
                raise SystemExit(f"Gemini refused the request ({e.code}): {detail}")
            wait = float(e.headers.get("Retry-After") or min(60, 5 * 2**attempt))
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt == tries - 1:
                raise SystemExit(f"Could not reach Gemini: {e}")
            wait = 3
        print(f"   busy, waiting {wait:.0f}s", flush=True)
        time.sleep(wait)


def audio_in(reply):
    for step in reply.get("steps", []):
        for part in step.get("content", []) if step.get("type") == "model_output" else []:
            if part.get("type") == "audio":
                return base64.b64decode(part["data"])
    raise SystemExit("Gemini replied without any audio: " + json.dumps(reply)[:400])


def save_mp3(wav, path):
    """Evens out the loudness so no line jumps out. The player trims silence, because mp3 adds a little of its own."""
    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        f.write(wav)
        f.flush()
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", f.name, "-af", "speechnorm=e=8:c=4,alimiter=limit=0.9", "-ar", "44100", "-ac", "1", "-b:a", "80k", str(path)],
            check=True,
        )


def wanted(script):
    """Every clip the script calls for. The file name changes when anything about how it sounds changes."""
    for key, texts in script["lines"].items():
        for text in texts:
            recipe = "\n".join([script["model"], script["voice"], script["style"], text])
            yield key, text, f"{key}-{hashlib.sha256(recipe.encode()).hexdigest()[:8]}.mp3"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", action="store_true", help="show what would be recorded, and stop")
    p.add_argument("--try", dest="audition", metavar="VOICE", help="save one line in VOICE to try-VOICE.mp3")
    p.add_argument("--line", default="Let's start with your squats. <short pause> Whenever you're ready.", help="the words for --try")
    args = p.parse_args()

    script = json.loads((HERE / "lines.json").read_text())
    clips = list(wanted(script))
    missing = [c for c in clips if not (OUT / c[2]).exists()]
    if args.list:
        for key, text, _ in missing:
            print(f"{key:14} {text}")
        print(f"{len(missing)} of {len(clips)} clips to record, {sum(len(c[1]) for c in missing)} characters")
        return
    key = api_key() or sys.exit("Put GEMINI_API_KEY in web/.env.local first. Get a key at https://aistudio.google.com/apikey")
    if args.audition:
        path = HERE / f"try-{re.sub(r'[^A-Za-z0-9_-]', '', args.audition)}.mp3"
        save_mp3(speak(args.line, script["model"], args.audition, script["style"], key), path)
        return print(f"Saved {path}")

    OUT.mkdir(parents=True, exist_ok=True)
    try:
        for i, (line, text, name) in enumerate(missing, 1):
            print(f"{i}/{len(missing)} {line}: {text}", flush=True)
            save_mp3(speak(text, script["model"], script["voice"], script["style"], key), OUT / name)
        for old in set(OUT.glob("*.mp3")) - {OUT / c[2] for c in clips}:
            old.unlink()
    finally:  # so a stopped run still leaves a list of what's there
        write_manifest(script, [c for c in clips if (OUT / c[2]).exists()])


def write_manifest(script, clips):
    manifest = {"voice": script["voice"], "model": script["model"], "clips": {}}
    for line, text, name in clips:
        manifest["clips"].setdefault(line, []).append({"file": name, "text": plain(text)})
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"{len(clips)} clips ready in {OUT.relative_to(HERE.parent)}")


def plain(text):
    return re.sub(r"\s*<[^>]+>\s*", " ", text).strip()


if __name__ == "__main__":
    main()
