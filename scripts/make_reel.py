#!/usr/bin/env python3
"""Turn a storyboard JSON file into a finished, narrated vertical reel.

    python scripts/make_reel.py storyboards/page-001_part-1.json

Storyboard:
    {
      "output": "reels/page-001_part-1.mp4",
      "scenes": [
        {"text": "exact words from the book", "image": "assets/photos/x.jpg",
         "focus": [0.5, 0.4], "move": "in"}
      ]
    }

The scene texts, joined together, are the exact words of the page. A scene may
end in the middle of a sentence. "\n" in a text marks a paragraph break.
"captions": false leaves captions off a scene, for pictures that already show the words.
move: in, out, left, right, up or down. focus: the point of the picture to keep.
"video": "assets/footage/x.mp4" in place of "image" shows real moving footage, from "start"
seconds in, cropped around "focus". Footage shorter than its scene is slowed down to fit, to half
speed at most. scripts/cut_footage.py makes these files.
"recording": "recordings/page-001_part-1.m4a" uses a person's own reading, cleaned up and
with a light echo, in place of the generated voice. Captions and scenes follow the recording,
and words that could not be heard in it are listed. "clips": [[0.4, 25.6], [98.0, 121.5]] uses
only those seconds of a long recording, joined in that order. The words of a recording are
worked out once and kept beside it in a .words.json file.
The voice, its speed, pronunciations ("say") and the colour look come from bible.json.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
import unicodedata
import urllib.request
import wave
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".cache"
MODEL_URL = "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX-timestamped/resolve/main/"
W, H, FPS = 1080, 1920, 30
RATE = 24000
FADE = 0.6           # crossfade between scenes, seconds
LEAD, TAIL = 0.35, 0.9   # silence before the first word and after the last
SENTENCE_GAP, PARAGRAPH_GAP = 0.30, 0.65
VOICE_VERSION = 2    # raise this when the way words are spoken changes, so old audio is not reused
MAX_TOKENS = 500     # model limit is 510
SENTENCE_END = re.compile(r"[।॥?!.…][\"'”’)]*$")


# ---------- voice ----------

def download(name):
    path = CACHE / "kokoro" / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        with urllib.request.urlopen(MODEL_URL + name) as src, open(part, "wb") as dst:
            while block := src.read(1 << 20):
                dst.write(block)
        part.rename(path)
    return path


class Voice:
    def __init__(self, voice_id, speed, say):
        import espeakng_loader
        import onnxruntime
        from phonemizer.backend import EspeakBackend
        from phonemizer.backend.espeak.wrapper import EspeakWrapper

        EspeakWrapper.set_library(espeakng_loader.get_library_path())
        EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
        self.espeak = EspeakBackend("hi", preserve_punctuation=True, with_stress=True,
                                    tie="^", language_switch="remove-flags")
        self.vocab = json.loads(download("tokenizer.json").read_text())["model"]["vocab"]
        self.style = np.fromfile(download(f"voices/{voice_id}.bin"), np.float32).reshape(-1, 1, 256)
        self.model = onnxruntime.InferenceSession(str(download("onnx/model.onnx")),
                                                  providers=["CPUExecutionProvider"])
        self.speed, self.say = speed, say

    def phonemes(self, text):
        for a, b in (("“", ""), ("”", ""), ('"', ""), ("।", "."), ("॥", "."), ("–", "—"), (" - ", " — ")):
            text = text.replace(a, b)
        ps = (self.espeak.phonemize([text]) or [""])[0].strip()
        for a, b in (("a^ɪ", "I"), ("a^ʊ", "W"), ("d^z", "ʣ"), ("d^ʒ", "ʤ"), ("e^ɪ", "A"), ("o^ʊ", "O"),
                     ("ə^ʊ", "Q"), ("s^s", "S"), ("t^s", "ʦ"), ("t^ʃ", "ʧ"), ("ɔ^ɪ", "Y"), ("^", ""), ("-", "")):
            ps = ps.replace(a, b)
        return ps

    def word_phonemes(self, words):
        """One phoneme string per written word."""
        spoken = []
        for word in words:
            core = re.sub(r"[^\w\u0900-\u097f]", "", word)
            spoken.append(word.replace(core, self.say[core]) if core in self.say else word)
        parts = self.phonemes(" ".join(spoken)).split()
        counts = [len(w.split()) for w in spoken]    # a respelling can be several words
        if len(parts) != sum(counts):
            return [self.phonemes(w) or "—" for w in spoken]
        parts = iter(parts)
        return [" ".join(next(parts) for _ in range(n)) for n in counts]

    def speak(self, words):
        """Return the audio of one passage and the (start, end) time of each word."""
        ids, owner = [0], [-1]
        for n, ps in enumerate(self.word_phonemes(words)):
            if n:
                ids.append(self.vocab[" "]); owner.append(-1)
            for c in ps:
                if c in self.vocab:
                    ids.append(self.vocab[c]); owner.append(n)
        ids.append(0); owner.append(-1)
        if len(ids) > MAX_TOKENS + 2:
            raise ValueError("passage too long: " + " ".join(words)[:60])
        names = [i.name for i in self.model.get_inputs()]
        feed = dict(zip(names, (np.array([ids], np.int64), self.style[min(len(ids) - 2, len(self.style) - 1)],
                                np.array([self.speed], np.float32))))
        audio, durations = self.model.run(None, feed)[:2]
        audio, durations = audio.squeeze(), durations.squeeze().astype(float)
        edges = np.concatenate([[0], np.cumsum(durations)]) * (len(audio) / RATE / durations.sum())
        times = []
        for n in range(len(words)):
            mine = [k for k, o in enumerate(owner) if o == n]
            at = (edges[mine[0]], edges[mine[-1] + 1]) if mine else (times[-1][1],) * 2 if times else (0.0, 0.0)
            times.append((float(at[0]), float(at[1])))
        return audio, times


def passages(words):
    """Split [(word, paragraph_break_after)] into sentences short enough for the model."""
    out, cur = [], []
    for word, para in words:
        cur.append(word)
        length = sum(len(w) + 1 for w in cur)
        end = bool(SENTENCE_END.search(word))
        if para or end or (length > 260 and word.endswith((",", ";", "—", "-"))) or length > 380:
            out.append((cur, PARAGRAPH_GAP if para else SENTENCE_GAP if end else 0.05))
            cur = []
    if cur:
        out.append((cur, 0))
    # The voice slurs one- and two-word sentences on their own, so join them to a neighbour.
    joined = []
    for text, gap in out:
        if joined and (len(text) < 3 and joined[-1][1] != PARAGRAPH_GAP or len(joined[-1][0]) < 3):
            joined[-1] = (joined[-1][0] + text, gap)
        else:
            joined.append((text, gap))
    return joined


def trim(audio, times):
    """Drop the model's own silence at both ends; the gaps are set here instead."""
    loud = np.flatnonzero(np.abs(audio) > 0.01)
    if not len(loud):
        return audio, times
    a = max(0, loud[0] - int(0.04 * RATE))
    b = min(len(audio), loud[-1] + int(0.12 * RATE))
    d = (b - a) / RATE
    return audio[a:b], [(min(max(s - a / RATE, 0), d), min(max(e - a / RATE, 0), d)) for s, e in times]


def narrate(words, settings):
    """Voice the whole reel once; later runs reuse the saved audio."""
    key = hashlib.sha1(json.dumps([VOICE_VERSION, passages(words), settings, LEAD, TAIL],
                                  ensure_ascii=False).encode()).hexdigest()[:16]
    wav, meta = CACHE / "voice" / f"{key}.wav", CACHE / "voice" / f"{key}.json"
    if not meta.exists():
        voice = Voice(settings["id"], settings["speed"], settings["say"])
        pieces, times, now = [np.zeros(int(LEAD * RATE), np.float32)], [], LEAD
        for text, gap in passages(words):
            audio, spans = trim(*voice.speak(text))
            times += [(now + s, now + e) for s, e in spans]
            pieces += [audio.astype(np.float32), np.zeros(int(gap * RATE), np.float32)]
            now += (len(pieces[-2]) + len(pieces[-1])) / RATE
        pieces.append(np.zeros(int(TAIL * RATE), np.float32))
        audio = np.concatenate(pieces)
        wav.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(wav), "wb") as f:
            f.setnchannels(1); f.setsampwidth(2); f.setframerate(RATE)
            f.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
        meta.write_text(json.dumps({"times": times, "length": len(audio) / RATE}))
    saved = json.loads(meta.read_text())
    return wav, saved["times"], saved["length"]


# ---------- a person's own recording ----------

SAME_SOUND = str.maketrans({"ी": "ि", "ू": "ु", "ै": "े", "ौ": "ो", "ई": "इ", "ऊ": "उ", "ऐ": "ए", "औ": "ओ", "आ": "अ",
                            "ा": None, "ँ": None, "ं": None, "़": None, "्": None, "ष": "श", "ण": "न", "ख": "क",
                            "घ": "ग", "छ": "च", "झ": "ज", "ठ": "ट", "ढ": "ड", "थ": "त", "ध": "द", "फ": "प",
                            "भ": "ब", "ृ": "र"})


def sounds(word, say):
    """A rough sound spelling, so small spelling differences do not matter."""
    core = re.sub(r"[^\w\u0900-\u097f]", "", word)
    text = unicodedata.normalize("NFD", say.get(core, core)).lower().translate(SAME_SOUND)
    return re.sub(r"[^\w\u0900-\u097f]", "", text) or "-"


def align(words, heard, say):
    """Match the book's words to the heard (word, start, end) list. Returns times and doubtful words."""
    a = [(c, n) for n, w in enumerate(words) for c in sounds(w, say)]
    b = []
    for word, start, end in heard:
        letters = sounds(word, say)
        step = (end - start) / len(letters)
        b += [(c, start + k * step, start + (k + 1) * step) for k, c in enumerate(letters)]
    score = np.zeros((len(a) + 1, len(b) + 1))
    score[:, 0], score[0] = -np.arange(len(a) + 1) * 0.6, -np.arange(len(b) + 1) * 0.6
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            hit = 1 if a[i - 1][0] == b[j - 1][0] else -0.7
            score[i, j] = max(score[i - 1, j - 1] + hit, score[i - 1, j] - 0.6, score[i, j - 1] - 0.6)
    spans, hits = [[] for _ in words], [0] * len(words)
    i, j = len(a), len(b)
    while i and j:
        same = a[i - 1][0] == b[j - 1][0]
        if np.isclose(score[i, j], score[i - 1, j - 1] + (1 if same else -0.7)):
            spans[a[i - 1][1]].append(b[j - 1][1:])
            hits[a[i - 1][1]] += same
            i, j = i - 1, j - 1
        elif np.isclose(score[i, j], score[i - 1, j] - 0.6):
            i -= 1
        else:
            j -= 1
    known = [n for n in range(len(words)) if spans[n]]
    if not known:
        raise SystemExit("the recording does not match the text")
    starts = np.interp(range(len(words)), known, [min(s for s, _ in spans[n]) for n in known])
    ends = np.interp(range(len(words)), known, [max(e for _, e in spans[n]) for n in known])
    starts = np.maximum.accumulate(starts)
    doubtful = [w for n, w in enumerate(words) if hits[n] < 0.4 * len(sounds(w, say))]
    return [(float(s), float(max(e, s + 0.05))) for s, e in zip(starts, ends)], doubtful


def listen(source):
    """Every heard word with its times. Slow, so the answer is kept beside the recording."""
    kept = source.with_suffix(".words.json")
    if not kept.exists():
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        from faster_whisper import WhisperModel

        raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(source), "-vn", "-f", "f32le", "-ac", "1",
                                       "-ar", "16000", "-"])
        segments, _ = WhisperModel("medium", device="cpu", compute_type="int8").transcribe(
            np.frombuffer(raw, np.float32), language="hi", beam_size=1, temperature=0.0, word_timestamps=True,
            condition_on_previous_text=False, vad_filter=True)
        kept.write_text(json.dumps([(w.word.strip(), round(w.start, 2), round(w.end, 2))
                                    for s in segments for w in s.words], ensure_ascii=False), encoding="utf-8")
    return [w[:3] for w in json.loads(kept.read_text(encoding="utf-8"))]


CLIP_GAP = 0.45   # silence between two joined clips


def recorded(path, clips, words, settings):
    """Cut the clips from a recording, clean them, add the echo, and time the words."""
    source = ROOT / path
    heard = listen(source)
    if not clips:
        clips = [[max(0, heard[0][1] - 0.1), heard[-1][2] + 0.4]]
    said, now = [], LEAD
    for a, b in clips:
        said += [(w, now + s - a, now + min(e, b) - a) for w, s, e in heard if a <= (s + e) / 2 <= b]
        now += b - a + CLIP_GAP
    length = now - CLIP_GAP + TAIL
    times, doubtful = align([w for w, _ in words], said, settings["say"])
    print("heard:", " ".join(w for w, _, _ in said))
    print("check these words:", " ".join(doubtful) or "none")

    key = hashlib.sha1(json.dumps([str(path), source.stat().st_size, clips, settings, LEAD, TAIL, CLIP_GAP]
                                  ).encode()).hexdigest()[:16]
    wav = CACHE / "voice" / f"{key}.wav"
    if not wav.exists():
        wav.parent.mkdir(parents=True, exist_ok=True)
        cut = "".join(f"[0:a]atrim={a}:{b},asetpts=PTS-STARTPTS,afade=t=in:d=0.04,"
                      f"afade=t=out:st={b - a - 0.08:.3f}:d=0.08,apad=pad_dur={CLIP_GAP}[c{n}];"
                      for n, (a, b) in enumerate(clips))
        joined = "".join(f"[c{n}]" for n in range(len(clips)))
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(source), "-filter_complex",
                        f"{cut}{joined}concat=n={len(clips)}:v=0:a=1,aresample=48000,"
                        f"aformat=channel_layouts=mono,adelay={int(LEAD * 1000)},{settings['recording']},apad[o]",
                        "-map", "[o]", "-t", f"{length:.3f}", str(wav)], check=True)
    return wav, times, length


# ---------- captions ----------

def stamp(t):
    c = round(t * 100)
    return f"{c // 360000}:{c // 6000 % 60:02}:{c // 100 % 60:02}.{c % 100:02}"


def captions(words, times, length, hidden, path):
    groups, cur = [], []
    for n, (word, para) in enumerate(words):
        if n in hidden:
            continue
        cur.append(n)
        chars = sum(len(words[k][0]) + 1 for k in cur)
        following = len(words[n + 1][0]) if n + 1 < len(words) else 0
        if para or len(cur) == 4 or chars + following > 25 or word.endswith((",", ";", "—", "-")) \
                or SENTENCE_END.search(word):
            groups.append(cur); cur = []
    if cur:
        groups.append(cur)
    lines = [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {H}", "WrapStyle: 0",
        "ScaledBorderAndShadow: yes", "", "[V4+ Styles]",
        "Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,"
        "Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,"
        "MarginV,Encoding",
        # Bottom of the caption sits at 70% of the height, clear of the bottom 25%.
        "Style: Shadow,Noto Sans Devanagari SemiBold,124,&H40000000,&H0,&H50000000,&H0,0,0,0,0,100,100,0,0,1,9,0,2,80,80,576,1",
        "Style: Text,Noto Sans Devanagari SemiBold,124,&H00FFFFFF,&H0,&H90000000,&H0,0,0,0,0,100,100,0,0,1,1.5,0,2,80,80,576,1",
        "", "[Events]", "Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text",
    ]
    for g, group in enumerate(groups):
        start = max(0, times[group[0]][0] - 0.05)
        end = times[group[-1]][1] + 0.5
        end = min(end, times[groups[g + 1][0]][0] - 0.05) if g + 1 < len(groups) else min(end, length)
        text = " ".join(words[k][0] for k in group).replace("{", "(").replace("}", ")")
        for layer, style, extra in ((0, "Shadow", r"\blur12"), (1, "Text", "")):
            lines.append(f"Dialogue: {layer},{stamp(start)},{stamp(end)},{style},,0,0,0,,"
                         f"{{\\fad(90,60){extra}}}{text}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------- pictures ----------

class Look:
    """The one colour look shared by every reel."""

    def __init__(self, contrast, saturation, warmth, vignette):
        x = np.arange(256) / 255
        curve = np.clip((x - 0.5) * contrast + 0.5, 0, 1)
        gains = (1 + warmth, 1, 1 - warmth)
        self.lut = np.stack([np.clip(curve * g * 255, 0, 255) for g in gains], -1).astype(np.uint8)[None]
        self.saturation = saturation
        y, x = np.mgrid[-1:1:H * 1j, -1:1:W * 1j]
        edge = np.clip((np.hypot(x, y) - 0.6) / 0.82, 0, 1) ** 2
        self.mask = np.repeat(((1 - vignette * edge) * 255).astype(np.uint8)[..., None], 3, 2)

    def colour(self, img):
        grey = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
        return cv2.LUT(cv2.addWeighted(img, self.saturation, grey, 1 - self.saturation, 0), self.lut)

    def darken_edges(self, frame):
        return cv2.multiply(frame, self.mask, scale=1 / 255)


class Shot:
    ZOOM = 0.10

    def __init__(self, scene, look):
        img = cv2.imread(str(ROOT / scene["image"]))
        if img is None:
            raise FileNotFoundError(scene["image"])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        fit = max(W / img.shape[1], H / img.shape[0])
        # Shrink large photos to the biggest size ever shown, so movement stays clean.
        k = fit * (1 + self.ZOOM)
        if k < 1:
            img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
            fit /= k
        self.img, self.fit = look.colour(img), fit
        self.focus = scene.get("focus", [0.5, 0.5])
        self.move = scene.get("move", "in")

    def frame(self, p):
        """p runs from 0 at the start of the shot to 1 at the end."""
        h, w = self.img.shape[:2]
        zoom = 1 + self.ZOOM * {"in": p, "out": 1 - p}.get(self.move, 0.75)
        s = self.fit * zoom
        vw, vh = W / s, H / s
        x, y = self.focus[0] * w, self.focus[1] * h
        shift = (p - 0.5) * 0.07
        x += {"left": -shift, "right": shift}.get(self.move, 0) * vw
        y += {"up": -shift, "down": shift}.get(self.move, 0) * vh
        x = min(max(x, vw / 2), w - vw / 2)
        y = min(max(y, vh / 2), h - vh / 2)
        m = np.float32([[s, 0, W / 2 - x * s], [0, s, H / 2 - y * s]])
        return cv2.warpAffine(self.img, m, (W, H), flags=cv2.INTER_LINEAR if s <= 1 else cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REPLICATE)


def duration(path):
    return float(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)]))


class Footage:
    """A moving scene, read frame by frame from a video file."""

    @staticmethod
    def speed(scene, seconds):
        return min(1, (duration(ROOT / scene["video"]) - scene.get("start", 0) - 0.1) / seconds)

    def __init__(self, scene, look, seconds):
        self.look, self.name = look, scene["video"]
        start = scene.get("start", 0)
        speed = self.speed(scene, seconds)
        x, y = scene.get("focus", [0.5, 0.5])
        self.reader = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-ss", str(start), "-i", str(ROOT / self.name), "-an", "-vf",
             f"setpts=PTS/{speed:.4f},fps={FPS},scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,"
             f"crop={W}:{H}:'min(max(iw*{x}-ow/2,0),iw-ow)':'min(max(ih*{y}-oh/2,0),ih-oh)'",
             "-pix_fmt", "rgb24", "-f", "rawvideo", "-"], stdout=subprocess.PIPE)

    def frame(self, p):
        data = self.reader.stdout.read(W * H * 3)
        if len(data) < W * H * 3:
            raise SystemExit(f"{self.name} ended at {p:.0%} of its scene")
        return self.look.colour(np.frombuffer(data, np.uint8).reshape(H, W, 3))

    def close(self):
        self.reader.kill()
        self.reader.wait()


def frames(scenes, cuts, total, look):
    """cuts[i] is the time scene i starts; neighbours overlap by FADE around each cut."""
    shots = {}
    for n in range(total):
        t = n / FPS
        layers = []
        for i, scene in enumerate(scenes):
            a = cuts[i] - (FADE / 2 if i else 0)
            b = (cuts[i + 1] + FADE / 2) if i + 1 < len(scenes) else total / FPS
            if a <= t < b:
                shot = shots.get(i) or shots.setdefault(i, Footage(scene, look, b - a) if "video" in scene
                                                         else Shot(scene, look))
                layers.append((shot.frame((t - a) / (b - a)), min(1, (t - a) / FADE) if i else 1))
            elif t >= b:
                shot = shots.pop(i, None)
                if isinstance(shot, Footage):
                    shot.close()
        out = layers[0][0]
        for img, alpha in layers[1:]:
            alpha = alpha * alpha * (3 - 2 * alpha)
            out = cv2.addWeighted(out, 1 - alpha, img, alpha, 0)
        yield look.darken_edges(out)
    for shot in shots.values():
        if isinstance(shot, Footage):
            shot.close()


# ---------- main ----------

def build(board_path):
    board = json.loads(Path(board_path).read_text(encoding="utf-8"))
    bible = json.loads((ROOT / "bible.json").read_text(encoding="utf-8"))
    scenes, words, first = board["scenes"], [], []
    for scene in scenes:
        first.append(len(words))
        paragraphs = scene["text"].split("\n")
        for k, paragraph in enumerate(paragraphs):
            for token in paragraph.split():
                if words and not re.search(r"\w", token):   # a lone dash belongs to the word before it
                    words[-1][0] += " " + token
                else:
                    words.append([token, False])
            if k + 1 < len(paragraphs) and words:
                words[-1][1] = True
    ends = first[1:] + [len(words)]
    hidden = {n for scene, a, b in zip(scenes, first, ends) if not scene.get("captions", True) for n in range(a, b)}
    voice = bible["voice"]
    if "recording" in board:
        wav, times, length = recorded(board["recording"], board.get("clips"), words, {k: voice[k] for k in ("recording", "say")})
    else:
        wav, times, length = narrate(words, {k: voice[k] for k in ("id", "speed", "say")})
    cuts = [0.0] + [max(0, times[n][0] - 0.1) for n in first[1:]]
    total = round(length * FPS)
    short = [f"{scene['video']} is too short for a scene of {b - a:.1f}s: {scene['text'].strip()}"
             for scene, a, b in zip(scenes, cuts, cuts[1:] + [length])
             if "video" in scene and Footage.speed(scene, b - a + FADE) < 0.5]
    if short:
        raise SystemExit("\n".join(short))

    out = ROOT / board["output"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        subs = Path(tmp) / "captions.ass"
        captions(words, times, length, hidden, subs)
        ff = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
             "-i", "-", "-i", str(wav),
             "-vf", f"ass={subs}:fontsdir={ROOT / 'fonts'},scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
             "-af", "loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000",
             "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-colorspace", "bt709", "-color_primaries", "bt709",
             "-color_trc", "bt709", "-c:a", "aac", "-b:a", "160k", "-ac", "2", "-t", f"{total / FPS:.3f}",
             "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
        for frame in frames(scenes, cuts, total, Look(**bible["look"])):
            ff.stdin.write(frame.tobytes())
        ff.stdin.close()
        if ff.wait():
            raise SystemExit("ffmpeg failed")
    print(f"{board['output']}: {length:.1f}s, {len(words)} words, {len(scenes)} scenes")
    return out


def contact_sheet(video, count=12):
    length = duration(video)
    sheet = CACHE / "sheets" / (Path(video).stem + ".jpg")
    sheet.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vf",
                    f"fps={count / length:.6f},scale=360:-2,tile=6x{-(-count // 6)}", "-frames:v", "1", str(sheet)],
                   check=True)
    print(sheet)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("storyboard")
    parser.add_argument("--sheet", action="store_true", help="also save a contact sheet of stills")
    args = parser.parse_args()
    video = build(args.storyboard)
    if args.sheet:
        contact_sheet(video)
