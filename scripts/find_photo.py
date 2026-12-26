#!/usr/bin/env python3
"""Find free real photos on Wikimedia Commons and save them with their credits.

    python scripts/find_photo.py search "India Gate evening" "Red Fort"   # a numbered preview sheet each
    python scripts/find_photo.py search "Category:India Gate"             # everything in one category
    python scripts/find_photo.py search "File:A.jpg|File:B.jpg"           # check named files
    python scripts/find_photo.py save "File:Name.jpg" india-gate          # saves to assets/photos/

Only CC0, public domain and CC BY photos are offered: all allow commercial use and cropping.
"""
import hashlib
import html
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
API = "https://commons.wikimedia.org/w/api.php?"
AGENT = {"User-Agent": "reel-photo-finder/1.0"}
FREE = re.compile(r"^(cc0|pd|public domain|cc[ -]by[ -]\d)", re.I)


def fetch(url):
    """Wait as long as the site asks when it is busy."""
    for attempt in range(8):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=60) as r:
                body = r.read()
            if not body.startswith(b'{"error"'):
                return body
            wait = 5
        except urllib.error.HTTPError as e:
            if e.code not in (429, 503):
                raise
            wait = min(int(e.headers.get("Retry-After") or 1), 60) + 0.3
        time.sleep(wait)
    raise SystemExit("Wikimedia Commons is too busy, try again later")


def photos(width, **params):
    params |= {"action": "query", "format": "json", "prop": "imageinfo", "iiprop": "url|size|extmetadata",
               "iiurlwidth": width}
    url = API + urllib.parse.urlencode(params)
    saved = ROOT / ".cache" / "commons" / (hashlib.sha1(url.encode()).hexdigest() + ".json")
    if not saved.exists():
        body = fetch(url)
        saved.parent.mkdir(parents=True, exist_ok=True)
        saved.write_bytes(body)
    pages = json.loads(saved.read_bytes()).get("query", {}).get("pages", {}).values()
    for page in sorted(pages, key=lambda p: p.get("index", 0)):
        if "imageinfo" in page:
            info = page["imageinfo"][0]
            meta = {k: html.unescape(re.sub(r"<[^>]+>", "", str(v["value"]))).strip()
                    for k, v in info.get("extmetadata", {}).items()}
            yield page["title"], info, meta


def picture(info):
    """Originals and their thumbnails are both served by upload.wikimedia.org."""
    for url in (info["thumburl"].replace("//thumb.wikimedia.org/", "//upload.wikimedia.org/"), info["url"]):
        try:
            return cv2.imdecode(np.frombuffer(fetch(url), np.uint8), cv2.IMREAD_COLOR)
        except urllib.error.HTTPError:
            continue
    raise SystemExit("could not download " + info["url"])


def search(*wanted):
    for words in wanted:
        if words.startswith("File:"):
            query = {"titles": words}
        elif words.startswith("Category:"):
            query = {"generator": "categorymembers", "gcmtitle": words, "gcmtype": "file", "gcmlimit": 50}
        else:
            query = {"generator": "search", "gsrnamespace": 6, "gsrlimit": 50, "gsrsearch": f"{words} filetype:bitmap"}
        found = [(t, i, m) for t, i, m in photos(330, **query)
                 if FREE.match(m.get("LicenseShortName", "")) and i["width"] >= 1000 and i["height"] >= 1400][:25]
        print(f"== {words[:60]}: {len(found)}")
        if not found:
            continue
        with ThreadPoolExecutor(3) as pool:
            previews = list(pool.map(lambda f: picture(f[1]), found))
        tiles = []
        for (title, info, meta), img in zip(found, previews):
            k = 320 / max(img.shape[:2])
            img = cv2.resize(img, None, fx=k, fy=k)[:320, :320]
            tile = np.zeros((320, 320, 3), np.uint8)
            tile[:img.shape[0], :img.shape[1]] = img
            for colour, weight in (((0, 0, 0), 6), ((255, 255, 255), 2)):
                cv2.putText(tile, str(len(tiles)), (8, 34), 0, 1.1, colour, weight)
            print(len(tiles), title, f"{info['width']}x{info['height']}", meta["LicenseShortName"], sep=" | ")
            tiles.append(tile)
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 5)
        sheet = ROOT / ".cache" / "sheets" / f"search-{re.sub(r'[^a-z0-9]+', '-', words.lower())[:60]}.jpg"
        sheet.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(sheet), np.vstack([np.hstack(tiles[i:i + 5]) for i in range(0, len(tiles), 5)]))
        print(sheet)


def save(title, name):
    title, info, meta = next(photos(3840, titles=title))
    if not FREE.match(meta.get("LicenseShortName", "")):
        raise SystemExit("licence not allowed: " + meta.get("LicenseShortName", "unknown"))
    img = picture(info)
    k = min(1, max(1300 / img.shape[1], 2300 / img.shape[0]))   # plenty for a 1080x1920 crop with movement
    img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    folder = ROOT / "assets" / "photos"
    folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(folder / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    book = folder / "credits.json"
    credits = json.loads(book.read_text(encoding="utf-8")) if book.exists() else {}
    credits[f"{name}.jpg"] = {"title": title, "author": meta.get("Artist", ""), "licence": meta["LicenseShortName"],
                              "source": info["descriptionurl"]}
    book.write_text(json.dumps(credits, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(name, f"{img.shape[1]}x{img.shape[0]}", meta["LicenseShortName"], meta.get("Artist", ""))


if __name__ == "__main__":
    {"search": search, "save": save}[sys.argv[1]](*sys.argv[2:])
