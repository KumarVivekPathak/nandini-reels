#!/usr/bin/env python3
"""Cut one shot out of a free video and save it, cropped to 9:16, with its credit.

    python scripts/cut_footage.py film.webm red-fort --start 42.0 --end 43.4 --speed 0.4 --focus 0.4 \
        --title "File:Destination - Delhi - India.webm" --author "Incredible India" --licence "CC BY 3.0"

--focus is the point across the width to keep. --rows 22:960 keeps 960 rows from row 22, to drop
black bars and burnt-in labels. --speed below 1 slows the shot down with in-between frames made
from its neighbours, so short shots last and stay smooth.
"""
import argparse
import json
import subprocess
import urllib.parse
from pathlib import Path

FOLDER = Path(__file__).resolve().parent.parent / "assets" / "footage"

p = argparse.ArgumentParser()
p.add_argument("film")
p.add_argument("name")
p.add_argument("--start", type=float, required=True)
p.add_argument("--end", type=float, required=True)
p.add_argument("--speed", type=float, default=1)
p.add_argument("--focus", type=float, default=0.5)
p.add_argument("--rows")
p.add_argument("--title", required=True)
p.add_argument("--author", required=True)
p.add_argument("--licence", required=True)
a = p.parse_args()

rows = "crop=iw:{1}:0:{0},".format(*a.rows.split(":")) if a.rows else ""
FOLDER.mkdir(parents=True, exist_ok=True)
subprocess.run(
    ["ffmpeg", "-v", "error", "-y", "-ss", str(a.start), "-t", str(a.end - a.start), "-i", a.film, "-an", "-vf",
     f"{rows}crop='2*trunc(ih*9/32)':ih:'min(max(iw*{a.focus}-ow/2,0),iw-ow)':0,scale='-2':'min(1920,ih)',"
     f"setpts=(PTS-STARTPTS)/{a.speed},minterpolate=fps=30:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:scd=none,"
     "scale=1080:1920:flags=lanczos,unsharp=5:5:0.6,format=yuv420p",
     "-c:v", "libx264", "-preset", "medium", "-crf", "19", str(FOLDER / f"{a.name}.mp4")], check=True)
book = FOLDER / "credits.json"
credits = json.loads(book.read_text(encoding="utf-8")) if book.exists() else {}
credits[f"{a.name}.mp4"] = {"title": a.title, "author": a.author, "licence": a.licence,
                            "source": "https://commons.wikimedia.org/wiki/" + urllib.parse.quote(a.title.replace(" ", "_"), safe=":,'()")}
book.write_text(json.dumps(credits, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(a.name, subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                       str(FOLDER / f"{a.name}.mp4")], text=True).strip() + "s")
