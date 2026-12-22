#!/usr/bin/env python3
"""Records everything the coach can say, with Kokoro. It's free, runs on this computer and needs no account.

    pip install -r voice/requirements.txt
    python voice/record.py                    record whatever is new or changed
    python voice/record.py --list             show what would be recorded
    python voice/record.py --try am_michael   hear a few lines in another voice first

Edit lines.json to change the words, the voice or the speed. The first run downloads two models (about 840 MB).

Kokoro sometimes garbles very short lines: one take of "Six." came out as something else entirely. So a speech
recogniser listens to every take, and only a take it hears correctly is kept.
"""
import argparse, difflib, hashlib, json, re, sys, tarfile, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT, MODELS = HERE.parent / "web" / "public" / "voice", HERE / "models"
RATE = 24000
ASR = "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
DOWNLOADS = {
    "kokoro-v1.0.onnx": ("https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx", "7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5"),
    "voices-v1.0.bin": ("https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin", "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d"),
    ASR + ".tar.bz2": (f"https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/{ASR}.tar.bz2", "6fc4426b54aa549a0019b8a75b8dea59164e71790a37ac56a045ad57f915f714"),
}
WORDS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
WORDS += [f"{tens}{f'-{one}' if one != 'zero' else ''}" for tens in ("twenty", "thirty", "forty") for one in WORDS[:10]][1:] + ["fifty"]


def script():
    """Every line as (key, words), with the numbered ones written out."""
    data = json.loads((HERE / "lines.json").read_text())
    lines = [(key, text) for key, texts in data["lines"].items() for text in texts]
    for key, t in data["numbers"].items():
        for n in range(t["from"], t["to"] + 1):
            text = t["text"].replace("{n}", WORDS[n])
            lines.append((key.replace("{n}", str(n)), text[0].upper() + text[1:]))
    return data["voice"], data["speed"], lines


def file_name(key, text, voice, speed):
    """Changes when the words or the voice change, so only those lines are recorded again."""
    return f"{key}-{hashlib.sha256(f'{voice} {speed} {text}'.encode()).hexdigest()[:8]}.mp3"


def fetch_models():
    MODELS.mkdir(exist_ok=True)
    for name, (url, digest) in DOWNLOADS.items():
        path, archive = MODELS / name, name.endswith(".tar.bz2")
        if path.exists() or (archive and (MODELS / ASR).exists()):
            continue
        print(f"Downloading {name}", flush=True)
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(url, part)
        with part.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                sys.exit(f"{name} is not the file this script expects. Delete {part} and try again.")
        part.rename(path)
        if archive:
            with tarfile.open(path) as t:
                t.extractall(MODELS, filter="data")
            path.unlink()


class Studio:
    def __init__(self):
        import numpy, sherpa_onnx
        from kokoro_onnx import Kokoro

        self.np = numpy
        self.kokoro = Kokoro(str(MODELS / "kokoro-v1.0.onnx"), str(MODELS / "voices-v1.0.bin"))
        at = lambda f: str(MODELS / ASR / f)
        self.ears = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=at("encoder.int8.onnx"), decoder=at("decoder.int8.onnx"), joiner=at("joiner.int8.onnx"), tokens=at("tokens.txt"),
            num_threads=4, model_type="nemo_transducer")

    def say(self, text, voice, speed):
        np = self.np
        a, _ = self.kokoro.create(text, voice=voice, speed=speed, lang="en-us")
        loud = np.flatnonzero(np.abs(a) > 0.01)
        a = a[max(0, loud[0] - RATE // 100) : loud[-1] + RATE // 16].astype(np.float32)
        speech = a[np.abs(a) > 0.02]
        a = a * min(0.13 / np.sqrt(np.mean(speech**2)), 0.95 / np.abs(a).max())  # the same loudness for every line
        fade = np.linspace(1, 0, RATE // 33, dtype=np.float32)
        a[-len(fade) :] *= fade
        return a

    def hear(self, a):
        gap = self.np.zeros(RATE // 3, dtype=self.np.float32)
        s = self.ears.create_stream()
        s.accept_waveform(RATE, self.np.concatenate([gap, a, gap]))
        self.ears.decode_stream(s)
        return s.result.text.strip()

    def record(self, text, voice, speed):
        """Tries a few deliveries and returns the first that is heard as written, with what was heard."""
        end = text.rstrip(".!?")
        tried = []
        for words in dict.fromkeys([text, end + "!", end, end + ","]):
            for pace in (speed, speed - 0.1, speed + 0.08, speed - 0.18):
                a = self.say(words, voice, pace)
                heard = self.hear(a)
                tried.append((alike(text, heard), heard, a))
                if tried[-1][0] == 1:
                    return a, heard, len(tried)
            if len(text.split()) > 4 and max(tried, key=lambda t: t[0])[0] > 0.85:
                break  # a long line with one word heard differently is the recogniser's spelling, not a bad take
        best = max(tried, key=lambda t: t[0])
        return best[2], best[1], len(tried)


def plain(text):
    text = re.sub(r"\b\d+\b", lambda m: WORDS[int(m[0])] if int(m[0]) <= 20 else m[0], text.lower().replace("’", "'"))
    return re.sub(r"[^a-z' ]", " ", text).replace("all right", "alright").replace("okay", "ok").split()


def alike(wanted, heard):
    a, b = plain(wanted), plain(heard)
    return 1 if a == b else min(0.99, difflib.SequenceMatcher(None, a, b).ratio())


def save(path, a):
    import soundfile

    soundfile.write(path, a, RATE, format="MP3", subtype="MPEG_LAYER_III")


def write_manifest(lines, voice, speed):
    clips = {}
    for key, text in lines:
        name = file_name(key, text, voice, speed)
        if (OUT / name).exists():
            clips.setdefault(key, []).append({"file": name, "text": text})
    (OUT / "manifest.json").write_text(json.dumps({"voice": voice, "clips": clips}, indent=1) + "\n")
    print(f"{sum(map(len, clips.values()))} of {len(lines)} clips ready in {OUT.relative_to(HERE.parent)}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", action="store_true", help="show what would be recorded, and stop")
    p.add_argument("--try", dest="audition", metavar="VOICE", help="save a few lines in VOICE to try-VOICE.mp3")
    args = p.parse_args()
    voice, speed, lines = script()
    missing = [(k, t, file_name(k, t, voice, speed)) for k, t in lines if not (OUT / file_name(k, t, voice, speed)).exists()]
    if args.list:
        print("\n".join(f"{k:22} {t}" for k, t, _ in missing))
        return print(f"{len(missing)} of {len(lines)} clips to record")
    fetch_models()
    studio = Studio()
    if args.audition:
        gap = studio.np.zeros(RATE // 2, dtype=studio.np.float32)
        parts = [studio.say(t, args.audition, speed) for t in ("Let's start with your squats.", "One.", "A little deeper.", "Two.", "There it is.", "Last one. Drive!", "Nice set. Rest up.")]
        save(HERE / f"try-{args.audition}.mp3", studio.np.concatenate([x for part in parts for x in (part, gap)]))
        return print(f"Saved voice/try-{args.audition}.mp3")

    OUT.mkdir(parents=True, exist_ok=True)
    wrong = []
    try:
        for i, (key, text, name) in enumerate(missing, 1):
            a, heard, takes = studio.record(text, voice, speed)
            save(OUT / name, a)
            if alike(text, heard) < 1:
                wrong.append((key, text, heard))
            if takes > 1 or i % 20 == 0:
                print(f"{i}/{len(missing)} {key}: {text}  [{takes} takes, heard: {heard}]", flush=True)
        for old in set(OUT.glob("*.mp3")) - {OUT / file_name(k, t, voice, speed) for k, t in lines}:
            old.unlink()
    finally:  # so a stopped run still leaves a list of what's there
        write_manifest(lines, voice, speed)
    if wrong:
        print(f"\n{len(wrong)} lines were never heard exactly as written. Listen to these:")
        print("\n".join(f"  {k:22} {t}  [heard: {h}]" for k, t, h in wrong))


if __name__ == "__main__":
    main()
