#!/usr/bin/env python3
"""A fuller, cinema-like voice from a cleaned recording, plus soft piano that moves with the scenes.

Used by make_cartoon_reel.py. The voice keeps its own pitch, speed and way of speaking.
"""
import subprocess
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfilt, fftconvolve

RATE = 48000


def tone(x, kind, f, gain, q=0.8):
    """One band of an equaliser (RBJ biquad)."""
    a, w = 10 ** (gain / 40), 2 * np.pi * f / RATE
    al, c = np.sin(w) / (2 * q), np.cos(w)
    if kind == "peak":
        b = [1 + al * a, -2 * c, 1 - al * a]; d = [1 + al / a, -2 * c, 1 - al / a]
    else:
        s, r = (1 if kind == "low" else -1), 2 * np.sqrt(a) * al
        b = [a * ((a + 1) - s * (a - 1) * c + r), s * 2 * a * ((a - 1) - s * (a + 1) * c), a * ((a + 1) - s * (a - 1) * c - r)]
        d = [(a + 1) + s * (a - 1) * c + r, -s * 2 * ((a - 1) + s * (a + 1) * c), (a + 1) + s * (a - 1) * c - r]
    return sosfilt(np.array([[*b, *d]]) / d[0], x)


def band(x, lo, hi):
    return sosfilt(butter(2, [lo, hi], "band", fs=RATE, output="sos"), x)


def level(x, attack, release):
    """How loud it is, following quickly up and slowly down."""
    step, e = 48, 0.0
    p = np.sqrt(np.convolve(x ** 2, np.ones(240) / 240, "same") + 1e-12)[::step]
    out = np.empty_like(p); ka, kr = np.exp(-step / RATE / attack), np.exp(-step / RATE / release)
    for i, v in enumerate(p):
        k = ka if v > e else kr
        e = k * e + (1 - k) * v; out[i] = e
    return np.interp(np.arange(len(x)), np.arange(len(out)) * step, out)


def squeeze(x, over, ratio, attack=.008, release=.14):
    db = 20 * np.log10(level(x, attack, release) + 1e-9)
    return x * 10 ** (-np.maximum(0, db - over) * (1 - 1 / ratio) / 20)


def hall(seconds, seed):
    rng = np.random.default_rng(seed)
    n = int(seconds * RATE); t = np.arange(n) / RATE
    r = rng.normal(0, 1, n) * 10 ** (-3 * t / seconds) * np.clip(t / .012, 0, 1)
    r = .75 * band(r, 250, 5200) + .5 * band(r, 250, 1800)
    return np.concatenate([np.zeros(int(.034 * RATE)), r / np.sqrt((r ** 2).sum())])


def polish(x, echo=1.0):
    """Mono voice in, stereo voice with depth and echo out."""
    x = x / max(1e-6, np.sqrt((x[np.abs(x) > .01] ** 2).mean())) * .11
    x = sosfilt(butter(3, 72, "high", fs=RATE, output="sos"), x)
    x = tone(x, "low", 170, 3.5); x = tone(x, "peak", 330, -2.5, 1.0)
    x = tone(x, "peak", 3000, 2.8, .7); x = tone(x, "high", 8500, 2.5)
    hiss = band(x, 5200, 10500)                                      # tame sharp s sounds
    x = x - hiss * (1 - np.clip(.028 / (level(hiss, .002, .05) + 1e-6), .35, 1))
    x = squeeze(squeeze(x, -22, 2.6), -14, 3.0, .003, .08)
    x = np.tanh(x * 2.1) / 2.1 * .8 + x * .3                        # a little warmth
    n = len(x); wide = np.zeros((n, 2))
    send = band(x, 220, 5000)
    for ch in (0, 1):
        for d, g in ((.013, .10), (.021, .08)):                     # slight width
            k = int((d + ch * .005) * RATE); wide[k:, ch] += x[:n - k] * g * (1 if ch else -1)
        wide[:, ch] += fftconvolve(send, hall(1.9, 5 + ch))[:n] * .24 * echo
    rep = band(x, 300, 3400)
    for i, (d, g) in enumerate(((.27, .30), (.54, .19), (.81, .11), (1.08, .06))):   # the echo, left then right
        k = int(d * RATE); side = i % 2
        wide[k:, side] += rep[:n - k] * g * echo; wide[k:, 1 - side] += rep[:n - k] * g * echo * .45
    duck = 1 - .35 * np.clip(level(x, .01, .2) / .1, 0, 1)            # echo steps back while speaking
    return x[:, None] + wide * duck[:, None]


# ---------- piano ----------

NOTE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
midi = lambda s: NOTE[s[0]] + 12 * (int(s[-1]) + 1) + (s[1] == "#")


def piano(folder, sections, total):
    """sections: [start, end, bass notes, notes played one after another, loudness]."""
    files = {}
    for f in Path(folder).glob("*v5.ogg"):
        files[midi(f.stem[:-2])] = f
    cache, out = {}, np.zeros((int((total + 6) * RATE), 2), np.float32)

    def play(name, t, g, pan=0.0):
        m = midi(name); near = min(files, key=lambda k: abs(k - m))
        if m not in cache:
            r = RATE * 2 ** ((m - near) / 12)
            raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(files[near]), "-af", f"aresample={RATE},asetrate={r:.2f},aresample={RATE}",
                                  "-ac", "2", "-f", "f32le", "-"], stdout=subprocess.PIPE, check=True).stdout
            s = np.frombuffer(raw, np.float32).reshape(-1, 2).copy()
            on = np.argmax(np.abs(s).max(1) > .02 * np.abs(s).max()); cache[m] = s[max(0, on - 200):on + 7 * RATE] / np.abs(s).max()
        s = cache[m]; p = int(t * RATE); k = min(len(s), len(out) - p)
        if k > 0:
            out[p:p + k] += s[:k] * g * np.float32([1 - pan, 1 + pan])

    rng = np.random.default_rng(2)
    for a, b, bass, notes, g in sections:
        for i, n in enumerate(bass):
            play(n, a + i * .03, g * .9, -.2)
        gap = (b - a) / len(notes)
        for i, n in enumerate(notes):
            if n != "-":
                play(n, max(0, a + i * gap + rng.normal(0, .008)), g * (1 if i % 4 == 0 else .72) * rng.uniform(.9, 1.05), .2)
    wet = np.stack([fftconvolve(out[:, c], hall(2.6, 11 + c))[:len(out)] for c in (0, 1)], 1)
    out = out + wet * .5
    pad = np.zeros_like(out)                                          # soft strings underneath
    t = np.arange(len(out)) / RATE
    for a, b, bass, notes, g in sections:
        env = np.clip((t - a) / .9, 0, 1) * np.clip((b + .7 - t) / .9, 0, 1)
        live = env > 0
        for n in dict.fromkeys([*bass, *[q for q in notes if q != "-"][:3]]):
            f = 440 * 2 ** ((midi(n) - 69) / 12)
            for c, det in ((0, .997), (1, 1.003)):
                w = sum(np.sin(2 * np.pi * f * det * h * t[live] + c + h) / h ** 2.2 for h in range(1, 6))
                pad[live, c] += w * env[live] * .012 * g
    return out / np.abs(out).max() * .6 + pad


def mix(voice, music, under=.30):
    """Music under the voice, stepping back while someone speaks and rising at the end."""
    n = len(voice); music = music[:n]
    talk = np.clip(level(voice.mean(1), .05, .5) / .06, 0, 1)
    talk = np.convolve(talk, np.ones(9600) / 9600, "same")
    return voice + music * (under * (1.9 - .95 * talk))[:, None]
