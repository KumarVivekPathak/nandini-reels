#!/usr/bin/env python3
"""Turn animated cartoon clips, a voice and a small storyboard into a finished vertical reel.

    python scripts/make_cartoon_reel.py storyboards/thank-you.json [--sheet]

The storyboard lists the spoken "lines" and the "shots" shown with each line. Shots follow the
voice: with a "recording", each line lasts as long as it is spoken; without one, "seconds" is used.
All text is drawn by the browser, so Hindi matras and joined letters stay whole.
"""
import argparse, json, re, subprocess, tempfile, wave
from pathlib import Path
import cv2, numpy as np
import polish_voice

ROOT = Path(__file__).resolve().parent.parent
W, H, FPS, RATE = 1080, 1920, 30, 48000
FADE, GOLD = 0.35, "#F2C14E"
MAX_VOICE, MAX_SPEED = 17.5, 1.08


# ---------- text, drawn in the browser ----------

CSS = """
@font-face{font-family:Serif;src:url(%(f)s/NotoSerifDevanagari-SemiBold.woff2);unicode-range:U+0900-097F,U+200C-200D,U+25CC}
@font-face{font-family:Serif;src:url(%(f)s/NotoSerifDevanagari-Latin-SemiBold.woff2);unicode-range:U+0000-00FF,U+2000-206F}
@font-face{font-family:Clock;src:url(%(f)s/Rajdhani-Devanagari-SemiBold.woff2);unicode-range:U+0900-097F,U+200C-200D}
@font-face{font-family:Clock;src:url(%(f)s/Rajdhani-Latin-SemiBold.woff2);unicode-range:U+0000-00FF}
*{box-sizing:border-box;margin:0}
body{width:1080px;height:1920px;background:transparent;font-family:Serif;color:#fff;overflow:hidden}
b{color:%(g)s;font-weight:inherit}
.t{position:absolute;left:60px;right:60px;text-align:center;transform:translateY(-50%%);
text-shadow:0 2px 5px rgba(0,0,0,.95),0 0 10px rgba(0,0,0,.7),0 0 30px rgba(0,0,0,.65)}
.caption{font-size:58px;line-height:1.45}.big{font-size:98px;line-height:1.4}
"""


def gold(text):
    return re.sub(r"(thank you|नंदिनी|2026)", r"<b>\1</b>", text, flags=re.I)


def clock_html(time):
    return f"""<div style="width:1000px;height:890px;display:flex;flex-direction:column;align-items:center;justify-content:center;
    font-family:Clock;color:#d9efff;text-shadow:0 0 26px rgba(120,195,255,.75)">
    <div style="font-size:330px;line-height:300px;letter-spacing:-4px">{time}</div>
    <div style="font-size:112px;line-height:130px;letter-spacing:10px">PM</div>
    <div style="font-size:122px;line-height:170px;margin-top:22px">31 दिसंबर 2026</div></div>"""


def chat_html(typed, sent):
    keys = "".join('<div style="display:flex;gap:14px;justify-content:center;margin-bottom:20px">'
                   + '<i style="width:%dpx;height:96px;border-radius:16px;background:#2b3b58"></i>' % (76 if n > 3 else 230) * n + "</div>"
                   for n in (10, 9, 8, 3))
    bubble = f"""<div style="position:absolute;right:44px;top:640px;background:#2f6fb7;border-radius:52px 52px 12px 52px;
      padding:26px 48px 30px;font-size:88px;line-height:1.35">{sent}<div style="font-size:36px;text-align:right;opacity:.75;line-height:1">11:53 PM</div></div>""" if sent else ""
    return f"""<div style="position:relative;width:1000px;height:2080px;background:#0f1a2e;overflow:hidden">
    <div style="position:absolute;top:0;left:0;right:0;height:320px;background:#1a2942;padding:140px 50px 0;display:flex;gap:34px;align-items:center">
      <div style="width:128px;height:128px;border-radius:50%;background:#c79a3a;display:flex;align-items:center;justify-content:center;font-size:62px">नं</div>
      <div style="font-size:80px">नंदिनी</div></div>{bubble}
    <div style="position:absolute;left:36px;right:36px;top:1215px;height:172px;display:flex;gap:26px;align-items:center">
      <div style="flex:1;height:160px;border-radius:80px;background:#25344f;padding:0 52px;font-size:84px;line-height:152px;white-space:nowrap">{typed}<span style="color:#7db8ff">|</span></div>
      <div style="width:150px;height:150px;border-radius:50%;background:#2f6fb7;display:flex;align-items:center;justify-content:center">
        <svg width="74" height="74" viewBox="0 0 24 24"><path d="M3 11.5 21 3l-7 18-3.2-7.2z" fill="#fff"/></svg></div></div>
    <div style="position:absolute;left:0;right:0;top:1430px;bottom:0;background:#16233a;padding-top:34px">{keys}</div></div>"""


def draw_text(items):
    """items: {name: (html, transparent page or element size)} -> {name: RGBA float array}"""
    page = {n: CSS % {"f": (ROOT / "fonts").as_uri(), "g": GOLD} for n in items}
    with tempfile.TemporaryDirectory() as d:
        jobs = []
        for n, (html, (w, h)) in items.items():
            f = Path(d) / f"{n}.html"
            f.write_text(f"<meta charset=utf-8><style>{page[n]}</style><body>{html}", encoding="utf-8")
            jobs.append([f.as_uri(), str(Path(d) / f"{n}.png"), w, h])
        js = """const{chromium}=require('playwright');(async()=>{const b=await chromium.launch();const p=await b.newPage();
        for(const[u,o,w,h]of JSON.parse(process.argv[1])){await p.setViewportSize({width:w,height:h});await p.goto(u);
        await p.evaluate(()=>document.fonts.ready);await p.screenshot({path:o,omitBackground:true})}await b.close()})()"""
        subprocess.run(["node", "-e", js, json.dumps(jobs)], check=True)
        out = {}
        for n in items:
            a = cv2.imread(str(Path(d) / f"{n}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32)
            if a.shape[2] == 3:
                a = np.dstack([a, np.full(a.shape[:2], 255, np.float32)])
            a[..., 3] /= 255
            out[n] = a
        return out


def lay(frame, art, alpha=1.0, dy=0):
    if alpha <= 0:
        return
    ys = np.where(art[..., 3].max(1) > 0)[0]
    if not len(ys):
        return
    y0, y1 = ys[0], ys[-1] + 1
    dy = int(round(dy))
    a = art[y0:y1, :, 3:] * alpha
    part = frame[y0 + dy:y1 + dy]
    part[:] = part * (1 - a) + art[y0:y1, :, :3] * a


# ---------- moving pictures ----------

class Clip:
    """An animated shot, or a still. Colours are pulled back to the original drawing."""

    def __init__(self, shot):
        self.shot = shot
        still = cv2.imread(str(ROOT / shot["image"]))
        self.frames = [still]
        if shot.get("clip"):
            cap = cv2.VideoCapture(str(ROOT / shot["clip"]))
            self.frames = []
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                self.frames.append(f)
            a, b = shot.get("use", [1, len(self.frames) - 1])
            self.frames = self.frames[a:b + 1]
            if shot.get("match", 1):                # smooth away the fine canvas pattern of the animation model
                self.frames = [cv2.bilateralFilter(f, 7, 16, 3) for f in self.frames]
            self.raw = [f.copy() for f in self.frames] if shot.get("types") else None
            k = shot.get("match", 0.7)
            ref = cv2.cvtColor(still, cv2.COLOR_BGR2LAB)
            labs = [cv2.cvtColor(f, cv2.COLOR_BGR2LAB) for f in self.frames]
            some = np.stack(labs[::6])
            count = lambda x: np.cumsum(np.histogram(x, 256, (0, 256))[0]) / x.size
            light = np.interp(count(some[..., 0]), count(ref[..., 0]), np.arange(256)).astype(np.float32)
            light = cv2.GaussianBlur(light[None], (0, 0), 6, borderType=cv2.BORDER_REPLICATE)[0] * k + np.arange(256) * (1 - k)
            tables = [light]
            for c in (1, 2):
                m, r = some[..., c].mean(), ref[..., c].mean()
                g = np.clip(ref[..., c].std() / max(some[..., c].std(), 1), 0.7, 1.0)
                tables.append((np.arange(256) - m) * (g * k + 1 - k) + r * k + m * (1 - k))
            tables = [np.clip(x, 0, 255).astype(np.uint8) for x in tables]
            self.frames = [cv2.cvtColor(np.dstack([tables[c][f[..., c]] for c in range(3)]), cv2.COLOR_LAB2BGR) for f in labs]
            if shot.get("still_camera"):            # bring light and colour back area by area
                soft = lambda x: cv2.GaussianBlur(x.astype(np.float32), (0, 0), 45) + 3
                want = soft(cv2.resize(still, self.frames[0].shape[1::-1], interpolation=cv2.INTER_AREA))
                once = shot["still_camera"] == "first"   # when something moves across, as a thumb does
                for i, f in enumerate(self.frames):
                    if not once or i == 0:
                        gain = np.clip(want / soft(f), 0.25, 3.0) ** 0.85
                    self.frames[i] = np.clip(f * gain, 0, 255).astype(np.uint8)
        self.flow = {}

    def at(self, u):
        """The picture at u (0 to 1) of the shot; in-between pictures are worked out from the motion."""
        x = float(np.clip(u, 0, 1)) * (len(self.frames) - 1)
        i = min(int(x), max(len(self.frames) - 2, 0))
        t = float(x - i)
        if len(self.frames) == 1 or t < 0.02:
            return self.frames[i]
        a, b = self.frames[i], self.frames[i + 1]
        if t > 0.98:
            return b
        if i not in self.flow:
            g = [cv2.cvtColor(q, cv2.COLOR_BGR2GRAY) for q in (a, b)]
            d = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
            self.flow = {i: (d.calc(g[0], g[1], None), d.calc(g[1], g[0], None))}
        ab, ba = self.flow[i]
        yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]].astype(np.float32)
        wa = cv2.remap(a, xx - t * ab[..., 0], yy - t * ab[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        wb = cv2.remap(b, xx - (1 - t) * ba[..., 0], yy - (1 - t) * ba[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return cv2.addWeighted(wa, 1 - t, wb, t, 0)

    def frame(self, u, paint=None):
        img = self.at(u)
        h, w = img.shape[:2]
        z0, z1 = self.shot.get("zoom", [1.0, 1.06])
        (x0, y0), (x1, y1) = self.shot.get("focus", [[0.5, 0.45], [0.5, 0.45]])
        e = u * u * (3 - 2 * u) * 0.5 + u * 0.5
        z = max(W / w, H / h) * (z0 + (z1 - z0) * e)
        fx, fy = (x0 + (x1 - x0) * e) * w, (y0 + (y1 - y0) * e) * h
        # the focus point keeps its place on the screen, without showing an edge
        tx = np.clip(W * (x0 + (x1 - x0) * e) - z * fx, W - z * w, 0)
        ty = np.clip(H * (y0 + (y1 - y0) * e) - z * fy, H - z * h, 0)
        M = np.float32([[z, 0, tx], [0, z, ty]])
        out = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        out = cv2.addWeighted(out, 1.35, cv2.GaussianBlur(out, (0, 0), 1.6), -0.35, 0).astype(np.float32)
        if not paint:
            return out
        raw = self.raw[int(round(float(np.clip(u, 0, 1)) * (len(self.raw) - 1)))] if getattr(self, "raw", None) else img
        return paint(out, M, raw)


def onto_screen(art, quad, skin=False, glow=0.0, opaque=False):
    """Put art on a screen in the drawing. quad: its corners, as parts of the picture's width and height."""
    def paint(out, M, img):
        h, w = img.shape[:2]
        q = np.float32([[x * w, y * h] for x, y in quad])
        q = q @ M[:, :2].T + M[:, 2]
        ah, aw = art.shape[:2]
        P = cv2.getPerspectiveTransform(np.float32([[0, 0], [aw, 0], [aw, ah], [0, ah]]), q.astype(np.float32))
        a = art.copy()
        if opaque:                                  # rounded corners, like the phone's glass
            m = np.zeros((ah, aw), np.float32)
            r = int(aw * 0.12)
            cv2.rectangle(m, (r, 0), (aw - r, ah), 1, -1); cv2.rectangle(m, (0, r), (aw, ah - r), 1, -1)
            for c in ((r, r), (aw - r, r), (r, ah - r), (aw - r, ah - r)):
                cv2.circle(m, c, r, 1, -1)
            a[..., 3] = m
        a[..., :3] *= a[..., 3:]
        scale = np.linalg.norm(q[1] - q[0]) / aw
        if scale < 1:
            a = cv2.GaussianBlur(a, (0, 0), 0.45 / scale)
        warp = cv2.warpPerspective(a, P, (W, H), flags=cv2.INTER_LINEAR)
        alpha = warp[..., 3:]
        if skin:                                    # the thumb and the notch stay in front of the screen
            lab = cv2.cvtColor(cv2.GaussianBlur(img, (0, 0), 0.8), cv2.COLOR_BGR2LAB).astype(np.float32)
            x0, y0, x1, y1 = int(quad[0][0] * w), int(quad[0][1] * h), int(quad[2][0] * w), int(quad[2][1] * h)
            glass = np.median(lab[y0 + 60:y1 - 200, x0 + 20:x1 - 20].reshape(-1, 3), 0)
            front = (np.linalg.norm((lab - glass) * [0.7, 1.6, 1.6], axis=2) > 17).astype(np.uint8)
            front = cv2.morphologyEx(front, cv2.MORPH_OPEN, np.ones((5, 5)))
            inner = front[y0 + 40:y1, x0 + 3:x1 - 3].copy()   # fill holes in the thumb, not the screen itself
            holes, tree = cv2.findContours(inner, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
            for c, t in zip(holes, tree[0] if tree is not None else []):
                if t[3] >= 0 and cv2.contourArea(c) < 4000:
                    cv2.drawContours(inner, [c], -1, 1, -1)
            n, mark = cv2.connectedComponents(inner)        # the thumb comes in from the right edge
            inner = np.isin(mark, np.unique(mark[:, -4:])).astype(np.uint8) * (mark > 0)
            front[y0 + 40:y1, x0 + 3:x1 - 3] = inner.astype(np.uint8)
            front = cv2.GaussianBlur(cv2.dilate(front, np.ones((3, 3))).astype(np.float32), (0, 0), 0.8)
            keep = 1 - cv2.warpAffine(front, M, (W, H), flags=cv2.INTER_LINEAR)[..., None]
            alpha = alpha * keep
            warp = warp * keep
        out = out * (1 - alpha) + warp[..., :3]
        if glow:
            out += cv2.GaussianBlur(warp[..., :3], (0, 0), 38) * glow
        return out
    return paint


# ---------- voice ----------

def run(cmd):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, cmd)], check=True)


def pcm(path, filters="anull"):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-af", filters, "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"],
                         check=True, stdout=subprocess.PIPE).stdout
    return np.frombuffer(raw, np.float32).copy()


def fit(board):
    """When each line starts and how long it lasts, inside the time allowed for the voice."""
    lead = board.get("lead", 0.15)
    if not board.get("recording"):
        t, out = 0.0, []
        for l in board["lines"]:
            out.append((t + lead, l["seconds"] - 0.3)); t += l["seconds"]
        return out, t, 1.0
    d = [b - a for a, b in board["parts"]]
    n = len(d) - 1
    gap = min(0.45, max(0.12, (MAX_VOICE - lead - 0.2 - sum(d)) / n))
    speed = max(1.0, sum(d) / (MAX_VOICE - lead - 0.2 - gap * n))
    if speed > MAX_SPEED + 1e-3:
        raise SystemExit(f"The voice is too long: {sum(d):.1f}s of speech needs {speed:.2f}x speed, over {MAX_SPEED}x.")
    t, out = lead, []
    for x in d:
        out.append((t, x / speed)); t += x / speed + gap
    return out, t - gap + 0.2, speed


def tick():
    t = np.arange(int(RATE * 0.05)) / RATE
    return (np.sin(2 * np.pi * 2600 * t) * np.exp(-t * 190) + 0.5 * np.sin(2 * np.pi * 1250 * t) * np.exp(-t * 130)).astype(np.float32)


def sent_sound():
    t = np.arange(int(RATE * 0.16)) / RATE
    f = 620 + 520 * t / 0.16
    return (np.sin(2 * np.pi * np.cumsum(f) / RATE) * np.sin(np.pi * t / 0.16) ** 2).astype(np.float32)


def sound(board, lines, speed, total, events, silent, out, n):
    """Voice on the timeline, polished, with music and small effects, joined to the pictures."""
    size = int(total * RATE)
    x = np.zeros(size + RATE)
    if board.get("recording"):
        for (t, d), (a, b) in zip(lines, board["parts"]):
            part = pcm(ROOT / board["recording"], f"atrim={max(0, a - .06)}:{b + .12},asetpts=N/SR/TB" + (f",atempo={speed:.4f}" if speed > 1 else ""))
            m = int(RATE * .02); part[:m] *= np.linspace(0, 1, m); part[-2 * m:] *= np.linspace(1, 0, 2 * m)
            part = part * (.09 / max(1e-4, np.sqrt((part[np.abs(part) > 0.01] ** 2).mean())))
            p = max(0, int((t - .06 / speed) * RATE)); x[p:p + len(part)] += part
    mixed = polish_voice.polish(x, board.get("echo", 1.0)) if board.get("recording") else np.zeros((len(x), 2))
    if board.get("music"):
        m = board["music"]
        if isinstance(m, str):
            music = np.repeat(pcm(ROOT / m)[:, None], 2, 1)
        else:                                       # "scenes": the piano follows the shots
            at = {"start": 0, "end": total + .8, "cover": lines[-1][0] + lines[-1][1] + .2, **{f"line{i + 1}": max(0, l[0] - .12) for i, l in enumerate(lines)}}
            music = polish_voice.piano(ROOT / m["samples"], [[at.get(a, a), at.get(b, b), *rest] for a, b, *rest in m["scenes"]], total)
        fade = np.clip((total - np.arange(len(music)) / RATE) / 1.1, 0, 1)[:, None]
        mixed = polish_voice.mix(mixed, (music * fade)[:len(mixed)], board.get("music_level", .3))
    for name, snd, g in (("tick", tick(), 0.05), ("sent", sent_sound(), 0.03)):
        if name in events:
            p = int(events[name] * RATE); mixed[p:p + len(snd)] += (snd * g)[:, None]
    mixed = mixed[:size]; mixed = mixed / max(1.0, np.abs(mixed).max() * 1.02)
    with tempfile.TemporaryDirectory() as d:
        w = Path(d) / "v.wav"
        with wave.open(str(w), "wb") as o:
            o.setnchannels(2); o.setsampwidth(2); o.setframerate(RATE)
            o.writeframes((np.clip(mixed, -1, 1) * 32767).astype("<i2").tobytes())
        gain = 0.0
        if board.get("recording"):                  # one steady gain, so loud and soft stay as spoken
            said = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(w), "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True).stderr
            gain = -14 - float(re.findall(r"I:\s+(-?[\d.]+) LUFS", said)[-1])
        run(["-i", silent, "-i", w, "-map", "0:v", "-map", "1:a", "-af", f"volume={gain:.2f}dB,alimiter=limit=0.84:level=false:attack=4:release=90",
             "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-t", f"{n / FPS:.3f}", "-movflags", "+faststart", out])


# ---------- the reel ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("storyboard")
    ap.add_argument("--sheet", action="store_true")
    ap.add_argument("--sound", action="store_true", help="keep the pictures of the finished reel and only make the sound again")
    ap.add_argument("--stills", help="only save the frames at these seconds, e.g. 0.5,2.1")
    args = ap.parse_args()
    board = json.loads(Path(args.storyboard).read_text(encoding="utf-8"))
    lines, voice_end, speed = fit(board)
    total = voice_end + board["cover"]["seconds"]

    # shots: each line's time is shared between its shots
    starts = [0.0] + [lines[i][0] - 0.12 for i in range(1, len(lines))] + [voice_end]
    shots = []
    for i, l in enumerate(board["lines"]):
        t, span = starts[i], starts[i + 1] - starts[i]
        for s in l["shots"]:
            d = span * s.get("share", 1.0)
            shots.append(dict(s, t0=t, t1=t + d)); t += d

    events = {}
    for s in shots:
        if s.get("clock"):
            events["tick"] = s["t0"] + 0.45
        if s.get("types"):
            events["sent"] = s["t0"] + (s["t1"] - s["t0"]) * 0.66
    if args.sound:
        out = ROOT / board["output"]; old = out.with_suffix(".old.mp4"); out.rename(old)
        sound(board, lines, speed, total, events, old, out, int(round(total * FPS))); old.unlink()
        return

    # text
    items, captions, bigs = {}, [], []
    for i, l in enumerate(board["lines"]):
        a, d = lines[i]
        words = l.get("times")
        pos = 0
        size = sum(len(c["text"]) for c in l["captions"])
        for k, c in enumerate(l["captions"]):
            if words:
                t0, t1 = a + words[k][0] / speed, a + words[k][1] / speed
            else:
                t0 = a + d * pos / size; pos += len(c["text"]); t1 = a + d * pos / size
            if c.get("show", True):
                items[f"c{i}{k}"] = (f'<div class="t caption" style="top:{board["caption_y"]}px">{gold(c["text"])}</div>', (W, H))
                captions.append((f"c{i}{k}", t0, t1))
    for i, s in enumerate(shots):
        if s.get("big"):
            items[f"b{i}"] = (f'<div class="t big" style="top:{s["big_y"]}px">{gold(s["big"])}</div>', (W, H))
            bigs.append((f"b{i}", s))
        if s.get("clock"):
            for c in s["clock"]:
                items["k" + c.replace(":", "")] = (clock_html(c), (1000, 890))
        if s.get("types"):
            for n in range(len(s["types"]) + 1):
                items[f"m{n}"] = (chat_html(s["types"][:n], ""), (1000, 2080))
            items["sent"] = (chat_html("", s["types"]), (1000, 2080))
    cov = board["cover"]
    ty, rows = cov["text_y"], ""
    for text, size, step in cov["text"]:
        rows += f'<div class="t" style="top:{ty}px;font-size:{size}px;text-shadow:none">{gold(text)}</div>'; ty += step
    items["cover"] = (rows, (W, H))
    art = draw_text(items)

    clips = {}
    pic = cv2.imread(str(ROOT / cov["image"]))
    ch = cov["height"]; cw = round(pic.shape[1] * ch / pic.shape[0])
    pic = cv2.resize(pic, (cw, ch), interpolation=cv2.INTER_AREA).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dark = np.float32([58, 30, 14]) * (1.25 - 0.75 * np.clip(np.hypot((xx - W / 2) / W, (yy - H * .4) / H), 0, 1))[..., None]
    end = dark.copy()
    sh = np.zeros((H, W), np.float32); x0 = (W - cw) // 2
    cv2.rectangle(sh, (x0, cov["y"] + 14), (x0 + cw, cov["y"] + ch + 14), 1, -1)
    end *= 1 - 0.6 * cv2.GaussianBlur(sh, (0, 0), 26)[..., None]
    end[cov["y"]:cov["y"] + ch, x0:x0 + cw] = pic
    lay(end, art["cover"])
    rng = np.random.default_rng(7)
    grains = [cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 0.9)[..., None] * 5.0 for _ in range(6)]

    def shot_frame(i, t):
        s = shots[i]
        last = shots[i + 1]["t0"] + FADE if i + 1 < len(shots) else s["t1"] + FADE
        u = np.clip((t - s["t0"]) / (last - s["t0"]), 0, 1)
        lt, d = t - s["t0"], s["t1"] - s["t0"]
        paint = None
        if s.get("clock"):
            flip = 0.45; events["tick"] = s["t0"] + flip
            now = s["clock"][0 if lt < flip else 1].replace(":", "")
            paint = onto_screen(art["k" + now], s["screen"], glow=0.55)
        if s.get("types"):
            n, send = len(s["types"]), d * 0.66
            events["sent"] = s["t0"] + send
            k = int(np.clip((lt - d * 0.10) / (d * 0.40) * n, 0, n))
            paint = onto_screen(art["sent"] if lt >= send else art[f"m{k}"], s["screen"], skin=True, glow=0.10, opaque=True)
        if i not in clips:
            clips[i] = Clip(s)
        f = clips[i].frame(u, paint)
        left = s["t1"] - t
        if s.get("out") == "sunlight":             # the clock's light grows into daylight
            g = np.clip(1 - left / 0.55, 0, 1.4)
            r = np.hypot(xx - W * .5, (yy - H * .56)) / (H * (0.10 + 0.75 * g))
            f += np.float32([120, 205, 255]) * (np.exp(-r * r) * g * 0.75)[..., None]
        if s.get("in") == "sunlight":
            f += np.float32([110, 175, 215]) * max(0, 1 - lt / 0.7) ** 1.5 * 0.45
        if s.get("out") == "fade_colour":
            g = float(np.clip(1 - left / 0.7, 0, 1)) * 0.85
            grey = f.mean(2, keepdims=True) * np.float32([0.95, 0.78, 0.68])
            f = f * (1 - g) + grey * g
        return f

    def frame(t):
        i = max(k for k, s in enumerate(shots) if s["t0"] <= t + 1e-6)
        if t >= voice_end:
            g = min(1, (t - voice_end) / 0.4)
            return np.clip(end * g + shot_frame(len(shots) - 1, t) * (1 - g), 0, 255).astype(np.uint8) if g < 1 else np.clip(end, 0, 255).astype(np.uint8)
        f = shot_frame(i, t)
        s = shots[i]
        fade = s.get("fade", FADE)
        if i and t - s["t0"] < fade:
            g = (t - s["t0"]) / fade
            f = f * g + shot_frame(i - 1, t) * (1 - g)
        f = f + grains[int(t * FPS) % 6]
        for name, s in bigs:
            a = 1.0 if s["t0"] == 0 else np.clip((t - s["t0"] - 0.1) / 0.3, 0, 1)
            lay(f, art[name], min(a, np.clip((s["t1"] + 0.05 - t) / 0.2, 0, 1)))
        for name, t0, t1 in captions:
            if t0 <= t < t1:
                a = min(1, (t - t0) / 0.12, (t1 - t) / 0.08)
                lay(f, art[name], a, (1 - a) * 8)
        return np.clip(f, 0, 255).astype(np.uint8)

    n = int(round(total * FPS))
    if args.stills:
        times = [float(x) for x in args.stills.split(",")]
        row = [cv2.resize(frame(t), (W // 2, H // 2), interpolation=cv2.INTER_AREA) for t in times]
        (ROOT / ".cache/sheets").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(ROOT / ".cache/sheets/stills.jpg"), np.hstack(row))
        return
    out = ROOT / board["output"]
    silent = out.with_suffix(".silent.mp4")
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                            "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", str(silent)], stdin=subprocess.PIPE)
    picks = []
    for k in range(n):
        f = frame(k / FPS)
        enc.stdin.write(f.tobytes())
        if k % (n // 12) == n // 24 and len(picks) < 12:
            picks.append(cv2.resize(f, (360, 640), interpolation=cv2.INTER_AREA))
    enc.stdin.close(); enc.wait()

    # sound
    sound(board, lines, speed, total, events, silent, out, n)
    silent.unlink()
    print(f"{board['output']}: {n / FPS:.1f}s, voice {voice_end:.1f}s at {speed:.2f}x")
    if args.sheet:
        (ROOT / ".cache/sheets").mkdir(parents=True, exist_ok=True)
        sheet = ROOT / ".cache/sheets" / (out.stem + ".jpg")
        cv2.imwrite(str(sheet), np.vstack([np.hstack(picks[:6]), np.hstack(picks[6:])]))
        print(sheet)


if __name__ == "__main__":
    main()
