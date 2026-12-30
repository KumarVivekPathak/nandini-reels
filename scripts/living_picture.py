#!/usr/bin/env python3
"""Bring a drawing to life without redrawing it, for close looks where the face must not change:
breathing, a small head movement, a blink, wind in the hair, moving water and mist.

    python scripts/living_picture.py assets/cartoon/scene5.living.json

All places are in pixels of the drawing. person: a box around the person. head: the neck, around which
the head tilts. eyes: middle x, y, half width, half height. blinks: seconds.
"""
import json, subprocess, sys
from pathlib import Path
import cv2, numpy as np

ROOT = Path(__file__).resolve().parent.parent
FPS, S = 30, 1080 / 704
c = json.loads(Path(sys.argv[1]).read_text())
img = cv2.imread(str(ROOT / c["image"]))
for x, y, r in c.get("clean", []):
    m = np.zeros(img.shape[:2], np.uint8); cv2.circle(m, (x, y), r, 255, -1)
    img = cv2.inpaint(img, m, 3, cv2.INPAINT_TELEA)
h, w = img.shape[:2]
x0, y0, x1, y1 = c["person"]
mask = np.zeros((h, w), np.uint8)
cv2.grabCut(img, mask, (x0, y0, x1 - x0, y1 - y0), np.zeros((1, 65)), np.zeros((1, 65)), 6, cv2.GC_INIT_WITH_RECT)
who = ((mask == 1) | (mask == 3)).astype(np.uint8)
who = cv2.morphologyEx(who, cv2.MORPH_CLOSE, np.ones((9, 9)))
n, lab, st, _ = cv2.connectedComponentsWithStats(who)
who = (lab == 1 + np.argmax(st[1:, 4])).astype(np.uint8)

W, H = 1080, int(round(h * S)) // 2 * 2
big = cv2.resize(img, (W, H), interpolation=cv2.INTER_LANCZOS4).astype(np.float32)
who = cv2.resize(who, (W, H), interpolation=cv2.INTER_NEAREST)
away = cv2.distanceTransform(1 - who, cv2.DIST_L2, 5)
near = np.clip(1 - away / (45 * S), 0, 1) ** 2 * (3 - 2 * np.clip(1 - away / (45 * S), 0, 1))
near = cv2.GaussianBlur(near.astype(np.float32), (0, 0), 6)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
Y = yy / S
step = lambda a, b, v: (lambda q: q * q * (3 - 2 * q))(np.clip((v - a) / (b - a), 0, 1))
w0, w1 = c["water"]
wet = step(w0, w0 + 45, Y) * step(w1, w1 - 10, Y) * np.clip((away - 3 * S) / (16 * S), 0, 1)
deep = np.clip((Y - w0) / (w1 - w0), 0, 1)
chest = 1 - step(c["shoulders"], c["hips"], Y)
px, py = c["head"][0] * S, c["head"][1] * S
head = 1 - step(c["head"][1] - 45, c["head"][1] + 5, Y)
hair = np.clip((400 - Y) / 60, 0, 1.2)
rng = np.random.default_rng(3)
def cloud(sx, sy):
    a = rng.normal(0, 1, (H, W + 600)).astype(np.float32)
    a = cv2.GaussianBlur(a, (0, 0), sigmaX=sx, sigmaY=sy); a -= a.min(); return a / a.max()
fog, spark = cloud(110, 22), cloud(9, 2.2)
spark = (spark - spark.mean()) / spark.std()
glint = np.clip((big.mean(2) - 215) / 40, 0, 1) * wet
m0, m1 = c["mist"]
band = step(m0, (m0 + m1) / 2, Y) * step(m1, (m0 + m1) / 2, Y) * (1 - cv2.GaussianBlur(who.astype(np.float32), (0, 0), 2))
P = 2 * np.pi

def lids(f, shut):
    for ex, ey, rx, ry in c["eyes"]:
        ex, ey, rx, ry = ex * S, ey * S, rx * S, ry * S
        a, b = int(ex - rx - 3), int(ex + rx + 4)
        for x in range(a, b):
            q = 1 - ((x - ex) / (rx + 1.5)) ** 2
            if q <= 0:
                continue
            top, low = ey - ry * q ** .5 - 1.5, ey + ry * 0.75 * q ** .5
            edge = top + (low - top) * shut
            skin = f[int(top) - 5:int(top) - 1, x].mean(0) * 0.97
            for y in range(int(top), int(np.ceil(edge)) + 3):
                cover = np.clip(edge - y + .5, 0, 1); line = np.exp(-((y - edge) / 1.25) ** 2) * min(1, q * 3)
                f[y, x] = f[y, x] * (1 - cover) + skin * cover
                f[y, x] = f[y, x] * (1 - .9 * line) + np.float32([22, 22, 30]) * .9 * line
    return f

out = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                        "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(ROOT / c["output"])], stdin=subprocess.PIPE)
for k in range(int(c["seconds"] * FPS)):
    t = k / FPS
    src = big.copy()
    shut = max([max(0, 1 - abs(t - b) / 0.10) if t < b else max(0, 1 - (t - b) / 0.16) for b in c["blinks"]] + [0])
    if shut > 0.02:
        lids(src, min(1, shut * 1.25))
    br = 0.5 - 0.5 * np.cos(P * t / 3.4)
    ang = np.deg2rad(0.9 * np.sin(P * t / 5.2) + 0.35 * np.sin(P * t / 2.3))
    dy = -br * 4.2 * chest * near
    dx = 0.8 * np.sin(P * t / 3.4) * chest * near
    dx = dx - (yy - py) * np.sin(ang) * head * near + hair * near * (2.6 * np.sin(P * (t / 1.5 + xx / 260)) + 1.4 * np.sin(P * (t / 0.8 + xx / 120)))
    dy = dy + (xx - px) * np.sin(ang) * head * near
    lam = 16 + 34 * deep
    dx = dx + wet * (1.0 + 4.2 * deep) * (np.sin(P * (Y / lam - t * .55) + xx / 95) + .6 * np.sin(P * (Y / (lam * .55) + t * .8) - xx / 60))
    dy = dy + wet * (0.4 + 1.8 * deep) * np.sin(P * (Y / lam * .8 - t * .6) + xx / 140)
    f = cv2.remap(src, xx - dx.astype(np.float32), yy - dy.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    o = int(t * 34); s1 = int(t * 40) % 500
    f += (np.clip(spark[:, s1:s1 + W] * spark[:, 500 - s1:500 - s1 + W], -1, 1.6) * glint * 46)[..., None]
    a = (np.clip(fog[:, o:o + W] - .32, 0, 1) * band * 1.1)[..., None]
    f = f * (1 - a) + np.float32([246, 238, 232]) * a
    out.stdin.write(np.clip(f, 0, 255).astype(np.uint8).tobytes())
out.stdin.close(); out.wait()
cv2.imwrite(str(ROOT / ".cache/sheets/mask.png"), who * 255)
print(c["output"])
