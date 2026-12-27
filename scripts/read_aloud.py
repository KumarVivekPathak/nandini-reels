#!/usr/bin/env python3
"""Read a storyboard aloud in the author's voice, when there is no recording of it.

    python scripts/read_aloud.py storyboards/part-2_reel-1.json

Writes the file the storyboard names under "recording", and the time of each word beside it. The voice is copied from a short clean
piece of the author's own recording, recordings/author.wav, with Chatterbox Multilingual (MIT
licence, runs locally, about 6 seconds of work per second of voice). Every passage is listened to
again, and read again when words were lost. Look through what was heard: to read a passage once
more, add --again "some words of it". Needs: pip install -r requirements-voice.txt
"""
import argparse
import difflib
import hashlib
import json
import re
import unicodedata
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from chatterbox import mtl_tts
from faster_whisper import WhisperModel
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".cache" / "voice" / "author"
SAMPLE = ROOT / "recordings" / "author.wav"
FILES = ("t3_mtl23ls_v2.safetensors", "s3gen.pt", "grapheme_mtl_merged_expanded_v1.json", "conds.pt",
         "Cangjie5_TC.json", "ve.pt")
LONGEST = 170          # characters read in one breath
PAUSE, PARAGRAPH = 0.4, 0.8
TAKES, GOOD = 4, 0.9


def passages(text):
    """(passage, ends a paragraph): whole sentences, joined while they stay short."""
    for paragraph in filter(None, (p.strip() for p in text.split("\n"))):
        parts = [""]
        for sentence in re.findall(r".+?(?:[।?!.…]+[”\"]?(?=\s|$)|$)", paragraph):
            if parts[-1] and len(parts[-1]) + len(sentence) > LONGEST:
                parts.append("")
            parts[-1] += sentence
        for n, part in enumerate(parts, 1):
            yield part.strip(), n == len(parts)


def spoken(text, say):
    for word in sorted(say, key=len, reverse=True):
        text = re.sub(rf"(?<!\w){re.escape(word)}(?!\w)", say[word], text)
    return re.sub(r"[“”‘’\"]", "", text).replace("–", " ").replace("…", ",")


def letters(text):
    text = unicodedata.normalize("NFD", text)
    return re.sub(r"[^क-हअ-औा-ौ]", "", text.translate({0x93C: None, 0x901: None, 0x902: None}))


def main(path, again):
    board = json.loads(Path(path).read_text(encoding="utf-8"))
    say = json.loads((ROOT / "bible.json").read_text(encoding="utf-8"))["voice"]["say"]
    text = "".join(s["text"] if s["text"].endswith("\n") else s["text"] + " " for s in board["scenes"])

    folder = [Path(hf_hub_download("ResembleAI/chatterbox", f)) for f in FILES][0].parent
    load = torch.load
    torch.load = lambda *a, **k: load(*a, **{**k, "map_location": "cpu"})
    voice = mtl_tts.ChatterboxMultilingualTTS.from_local(folder, "cpu")
    voice.prepare_conditionals(str(SAMPLE))
    ear = WhisperModel("medium", device="cpu", compute_type="int8")

    def silence(last):
        return np.zeros(int(voice.sr * (PARAGRAPH if last else PAUSE)), np.float32)

    def listen(audio):
        found = ear.transcribe(librosa.resample(audio, orig_sr=voice.sr, target_sr=16000), language="hi",
                               temperature=0, word_timestamps=True)[0]
        return [[w.word.strip(), w.start, w.end] for part in found for w in part.words]

    def add(audio, last):
        at = sum(map(len, out)) / voice.sr
        timed.extend([w, round(at + a, 2), round(at + b, 2)] for w, a, b in listen(audio))
        out.extend([audio, silence(last)])

    out, timed = [], []
    for passage, last in passages(text):
        words, best = spoken(passage, say), (0, None, "")
        kept = CACHE / (hashlib.sha1((words + str(SAMPLE.stat().st_size)).encode()).hexdigest() + ".wav")
        redo = again and again in passage
        if kept.exists() and not redo:
            add(sf.read(kept, dtype="float32")[0], last)
            continue
        for take in range(TAKES):
            torch.manual_seed(take + (101 if redo else 1))
            audio = voice.generate(words, "hi", temperature=0.7)[0].numpy()
            audio = librosa.effects.trim(audio, top_db=38)[0]
            heard = " ".join(w for w, _, _ in listen(audio))
            score = difflib.SequenceMatcher(None, letters(words), letters(heard), autojunk=False).ratio()
            if score > best[0]:
                best = score, audio, heard
            if score >= (0.96 if redo else GOOD):
                break
        print(f"{best[0]:.2f} | {passage}\n     | {best[2]}", flush=True)
        kept.parent.mkdir(parents=True, exist_ok=True)
        sf.write(kept, best[1], voice.sr)
        add(best[1], last)
    target = ROOT / board["recording"]
    target.parent.mkdir(exist_ok=True)
    sf.write(target, np.concatenate(out[:-1]), voice.sr)
    target.with_suffix(".words.json").write_text(json.dumps(timed, ensure_ascii=False), encoding="utf-8")
    print(target, f"{sum(map(len, out)) / voice.sr:.1f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("storyboard")
    parser.add_argument("--again")
    args = parser.parse_args()
    main(args.storyboard, args.again)
