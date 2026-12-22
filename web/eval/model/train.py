"""Trains the small network that says how far into a rep somebody is, from recorded sets with marked reps.

    pip install jax numpy
    python3 eval/model/train.py out.json training-folder [folder...] [--steps=6000] [--hold=5]

Make the folders with eval/track.py, run looks.mjs --turned=3 on them, and give each clip's .json "marks": [start, end, start, end, ...]
in seconds. For each exercise the network has one output that's near 0 at the start of a rep and near 1 at its far end, and one that
says whether they're doing that exercise at all. --hold=5 leaves out every fifth clip, to choose settings on.
"""
import json
import sys
import zlib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

EXERCISES = ["squat", "pushup", "jack", "situp", "raise", "pullup", "bench"]
NAMES = {"squat": "squat", "squant": "squat", "pushup": "pushup", "pushups": "pushup", "jumpjack": "jack", "jumpjacks": "jack", "situp": "situp",
         "frontraise": "raise", "pullup": "pullup", "pullups": "pullup", "benchpressing": "bench"}
RATE, LAG, DENSE, MEMORY = 15, 3, 40, 48  # readings a second, readings the answer runs behind, and the two layers' sizes
LONG, WARM = 150, 20  # readings in one training piece, and how many at its start don't count


def steady(t, x):
    """One row every 1/15 s, the way the app does it, with a last column for "no clear view"."""
    at = np.arange(t[0], t[-1] + 1e-9, 1 / RATE)
    i = np.clip(np.searchsorted(t, at, "left"), 1, len(t) - 1)
    gap = t[i] - t[i - 1]
    k = np.clip((at - t[i - 1]) / gap, 0, 1)[:, None]
    return at, np.concatenate([x[i - 1] * (1 - k) + x[i] * k, (gap > 0.25)[:, None]], 1).astype(np.float32)


def clips(folders):
    out = []
    for folder in map(Path, folders):
        about = json.loads((folder / "looks.txt").read_text())
        for f in sorted(folder.glob("*.looks")):
            info = json.loads(f.with_suffix(".json").read_text())
            kind = NAMES.get(info["action"].replace("_", "").replace(" ", "").lower())
            marks = np.array(info.get("marks") or [], float).reshape(-1, 2)
            seen = []
            for v in range(about.get("turned", 0) + 1):
                raw = np.fromfile(f"{f}{v or ''}", "<f4").reshape(-1, about["looks"] + 1)
                if len(raw) > 20:
                    t, x = steady(raw[:, 0].astype(float), raw[:, 1:])
                    seen.append(x)
            if seen and (kind is None or len(marks)):
                out.append({"id": f.stem, "kind": EXERCISES.index(kind) if kind else -1, "t": t, "x": seen, "marks": marks})
    return out, about


def target(clip, guess=None):
    """How far into its rep each reading is, how much that says, and whether it's inside the set. The far end is halfway, or where the network first put it."""
    t = clip["t"]
    y, w, on = np.zeros(len(t)), np.full(len(t), 0.4), np.zeros(len(t))
    for a, b in clip["marks"] if clip["kind"] >= 0 else []:
        inside = (t >= a) & (t <= b)
        if inside.sum() < 4 or b - a < 0.25:
            continue
        k, far = (t[inside] - a) / (b - a), 0.5
        if guess is not None:
            g = np.convolve(np.pad(guess[inside], 1, "edge"), [0.25, 0.5, 0.25], "valid") * ((k > 0.2) & (k < 0.8))
            if g.max() > 0.3:
                far = float(np.clip(k[g > g.max() * 0.93].mean(), 0.25, 0.75))
        phase = np.where(k < far, 0.5 * k / far, 0.5 + 0.5 * (k - far) / (1 - far))
        y[inside] = 0.5 - 0.5 * np.cos(2 * np.pi * phase)
        w[inside] = 0.25 + np.abs(2 * y[inside] - 1)
        on[inside] = 1
    return y, w, on


def start(key, size):
    keys = iter(jax.random.split(key, 5))
    layer = lambda a, b, gain, bias=0.0: {"w": jax.random.normal(next(keys), (b, a)) * gain / np.sqrt(a), "b": jnp.full(b, bias)}
    both = DENSE + MEMORY
    return {"dense": layer(size, DENSE, 1.4), "update": layer(both, MEMORY, 1.0, -1.0), "reset": layer(both, MEMORY, 1.0, 1.0), "fresh": layer(both, MEMORY, 1.0), "out": layer(MEMORY, 2 * len(EXERCISES), 1.0)}


def run(p, x):
    """x is pieces, readings, numbers. Returns the raw outputs."""
    f = lambda l, v: v @ l["w"].T + l["b"]
    u = f(p["dense"], x)
    u = jnp.where(u > 0, u, 0.05 * u)

    def step(h, u):
        both = jnp.concatenate([u, h], -1)
        z, r = jax.nn.sigmoid(f(p["update"], both)), jax.nn.sigmoid(f(p["reset"], both))
        h = h + z * (jnp.tanh(f(p["fresh"], jnp.concatenate([u, r * h], -1))) - h)
        return h, h

    _, h = jax.lax.scan(step, jnp.zeros((x.shape[0], MEMORY)), u.swapaxes(0, 1))
    return f(p["out"], h.swapaxes(0, 1))


def loss(p, x, kind, y, w, on, decay):
    z = run(p, x)
    n, rows = len(EXERCISES), jnp.arange(x.shape[0])
    miss = lambda z, y: jnp.maximum(z, 0) - z * y + jnp.log1p(jnp.exp(-jnp.abs(z)))
    far, doing = z[rows, :, jnp.maximum(kind, 0)], z[:, :, n:]
    known = (kind >= 0)[:, None]
    wrong = 1 - jax.nn.one_hot(kind, n)[:, None, :]
    # How the number moves matters as much as its value: a spike is a rep that never happened.
    q = jax.nn.sigmoid(far)
    shake = jnp.abs((q[:, 1:] - q[:, :-1]) - (y[:, 1:] - y[:, :-1])) * known * (w[:, 1:] > 0)
    own = miss(z[rows, :, n + jnp.maximum(kind, 0)], on) * known * (w > 0)
    return ((miss(far, y) * w * known).mean() + 0.6 * shake.mean() + 0.25 * own.mean() + 0.1 * (miss(doing, 0.0) * wrong * (w > 0)[..., None]).mean()
            + decay * sum((l["w"] ** 2).sum() for l in p.values()))


def fit(train, mirrored, steps, seed=1, log=print):
    rng = np.random.default_rng(seed)
    every = np.concatenate([c["x"][0] for c in train])
    mean, spread = every.mean(0), every.std(0) + 0.05
    mean[-1], spread[-1] = 0, 1
    mirrored = np.append(mirrored, len(mirrored))
    size = every.shape[1]
    p = start(jax.random.key(seed), size)
    m = jax.tree.map(jnp.zeros_like, p)
    v = jax.tree.map(jnp.zeros_like, p)
    calm = p

    @jax.jit
    def learn(p, m, v, calm, n, rate, *batch):
        g = jax.grad(loss)(p, *batch, 3e-5)
        norm = jnp.sqrt(sum((a**2).sum() for a in jax.tree.leaves(g)))
        g = jax.tree.map(lambda a: a * jnp.minimum(1, 1 / (norm + 1e-9)), g)
        m = jax.tree.map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
        v = jax.tree.map(lambda a, b: 0.999 * a + 0.001 * b * b, v, g)
        p = jax.tree.map(lambda p, a, b: p - rate * (a / (1 - 0.9**n)) / (jnp.sqrt(b / (1 - 0.999**n)) + 1e-8), p, m, v)
        # The average of the last few hundred steps generalises better than the last step alone.
        keep = jnp.minimum(0.997, n / (n + 20))
        return p, m, v, jax.tree.map(lambda a, b: keep * a + (1 - keep) * b, calm, p)

    look = jax.jit(run)
    goal = [target(c) for c in train]
    share = np.bincount([c["kind"] + 1 for c in train], minlength=len(EXERCISES) + 1)
    odds = np.array([(0.5 if c["kind"] < 0 else 1) * share[c["kind"] + 1] ** -0.6 for c in train])
    odds /= odds.sum()

    def piece():
        i = rng.choice(len(train), p=odds)
        c, (y, w, on) = train[i], goal[i]
        x, pace = c["x"][rng.integers(len(c["x"])) if rng.random() < 0.6 else 0], 0.7 * 2.4 ** rng.random()
        n = len(x)
        at = rng.uniform(-WARM * pace, max(1, n - LONG * pace * 0.6)) + np.arange(LONG) * pace
        k = np.clip(at, 0, n - 1)
        a = np.minimum(k.astype(int), n - 2) if n > 1 else np.zeros(LONG, int)
        f = (k - a)[:, None]
        x = (x[a] * (1 - f) + x[a + 1] * f - mean) / spread
        if rng.random() < 0.5:
            x = (x * spread + mean)[:, mirrored]
            x = (x - mean) / spread
        if rng.random() < 0.3:  # the tracker loses them for a moment
            s, long = rng.integers(LONG), rng.integers(3, 12)
            e = min(LONG - 1, s + long)
            x[s:e] = np.linspace(x[s], x[e], e - s, endpoint=False)
            x[s:e, -1] = 1
        x[:, :-1] += rng.normal(0, 0.12, size - 1) + rng.normal(0, 0.12, (LONG, size - 1)) + (rng.normal(0, 0.8, size - 1) * (rng.random((LONG, 1)) < 0.03))
        near = np.clip(np.round(at).astype(int), 0, n - 1)
        use = ((at >= 0) & (at <= n - 1) & (np.arange(LONG) >= WARM)).astype(float)
        late = lambda z: np.concatenate([np.repeat(z[:1], LAG), z[:-LAG]])
        return x, c["kind"], late(y[near]), late(w[near]) * use, late(on[near])

    for n in range(1, steps + 1):
        x, kind, y, w, on = (np.array(a, np.float32) for a in zip(*[piece() for _ in range(48)]))
        rate = 0.004 * min(1, n / 200) * 0.5 * (1 + np.cos(np.pi * n / steps)) + 2e-5
        p, m, v, calm = learn(p, m, v, calm, n, rate, x, kind.astype(int), y, w, on)
        if n in (steps // 3, 2 * steps // 3):  # now that it has seen them all, let it say where each rep's far end is
            for i, c in enumerate(train):
                if c["kind"] >= 0:
                    pad = -len(c["t"]) % 150
                    z = np.asarray(look(calm, np.pad((c["x"][0] - mean) / spread, ((0, pad), (0, 0)), "edge")[None]))[0, : len(c["t"]), c["kind"]]
                    goal[i] = target(c, np.concatenate([1 / (1 + np.exp(-z[LAG:])), np.zeros(LAG)]))
        if n % (steps // 6) == 0:
            log(f"step {n}: loss {float(loss(p, x, kind.astype(int), y, w, on, 0)):.3f}", flush=True)
    # Put the input scaling into the first layer, so the app only has to multiply and add.
    p = jax.tree.map(np.asarray, calm)
    w = p["dense"]["w"] / spread
    p["dense"] = {"w": w, "b": p["dense"]["b"] - w @ mean}
    return p


def save(p, path):
    short = lambda a: [float(f"{v:.3g}") for v in np.ravel(a)]
    Path(path).write_text(json.dumps({"exercises": EXERCISES, "rate": RATE, "lag": LAG, **{k: {"w": short(p[k]["w"]), "b": short(p[k]["b"])} for k in ("dense", "update", "reset", "fresh", "out")}}, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    given = dict(a[2:].split("=") for a in sys.argv[1:] if a.startswith("--"))
    names = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(names) < 2:
        sys.exit(__doc__)
    train, about = clips(names[1:])
    if "hold" in given:
        train = [c for c in train if zlib.crc32(c["id"].encode()) % int(given["hold"])]
    print(f"{len(train)} clips, {sum(len(c['t']) for c in train)} readings", flush=True)
    save(fit(train, about["mirrored"], int(given.get("steps", 6000)), int(given.get("seed", 1))), names[0])
