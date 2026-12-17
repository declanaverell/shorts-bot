"""Turns scene images + voiceover into a finished vertical MP4."""
import subprocess
import wave

import cv2
import numpy as np

from . import captions, music
from .config import FPS, H, W

SR = 48000
OVERSCAN = 1.18     # extra resolution so Ken Burns zooms never upscale past the source
TRANSITION = 0.32   # seconds of crossfade between scenes
CAPTION_Y = 1180    # keeps captions clear of TikTok / Shorts buttons at the bottom and right
HOOK_Y = 360


def write_wav(path, audio, sr=SR):
    a = np.clip(audio, -1, 1)
    pcm = (a * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def resample(audio, src_sr, dst_sr=SR):
    if src_sr == dst_sr:
        return audio
    n = int(len(audio) * dst_sr / src_sr)
    return np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)


class Encoder:
    def __init__(self, path, audio_wav, fps=FPS):
        self.p = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error",
             "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
             "-i", str(audio_wav),
             "-map", "0:v", "-map", "1:a",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
             "-profile:v", "high", "-g", str(fps * 2),
             "-af", "loudnorm=I=-14:TP=-1.5:LRA=11", "-ar", "48000",
             "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", "-shortest", str(path)],
            stdin=subprocess.PIPE)

    def write(self, frame):
        self.p.stdin.write(frame.tobytes())

    def close(self):
        self.p.stdin.close()
        if self.p.wait() != 0:
            raise RuntimeError("ffmpeg failed")


def _grade_lut(rng):
    x = np.arange(256) / 255.0
    s = x - 0.05 * np.sin(2 * np.pi * x)   # gentle S-curve
    s = np.clip(0.5 + (s - 0.5) * 1.08, 0, 1)
    warm = rng.uniform(-0.04, 0.05)
    b = np.clip(s - warm * 0.6, 0, 1)
    r = np.clip(s + warm, 0, 1)
    return [np.round(c * 255).astype(np.uint8) for c in (b, s, r)]


def prepare_image(img, lut):
    h, w = img.shape[:2]
    cover = max(W / w, H / h) * OVERSCAN
    big = cv2.resize(img, (int(round(w * cover)), int(round(h * cover))), interpolation=cv2.INTER_LANCZOS4)
    blur = cv2.GaussianBlur(big, (0, 0), 2.2)
    big = cv2.addWeighted(big, 1.55, blur, -0.55, 0)
    chans = [cv2.LUT(c, l) for c, l in zip(cv2.split(big), lut)]
    return cv2.merge(chans)


def _vignette():
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.sqrt(((x - W / 2) / (W * 0.75)) ** 2 + ((y - H / 2) / (H * 0.7)) ** 2)
    v = np.clip(1.08 - 0.55 * d ** 2.2, 0.45, 1.0)
    return cv2.merge([(v * 255).astype(np.uint8)] * 3)


def _smooth(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


class KenBurns:
    def __init__(self, img, rng):
        self.img = img
        self.h, self.w = img.shape[:2]
        zoom_in = rng.random() < 0.6
        self.z0, self.z1 = (1.0, 1.13) if zoom_in else (1.13, 1.0)
        axis = rng.choice(["x", "y", "xy"])
        a, b = rng.uniform(-0.7, 0.7), rng.uniform(-0.7, 0.7)
        self.p0 = (a if "x" in axis else 0, b if "y" in axis else 0)
        self.p1 = (-a * 0.6 if "x" in axis else 0, -b * 0.6 if "y" in axis else 0)

    def frame(self, u):
        e = _smooth(u)
        z = self.z0 + (self.z1 - self.z0) * e
        k = z / OVERSCAN
        slack_x = max(0.0, self.w / 2 - (W / 2) / k)
        slack_y = max(0.0, self.h / 2 - (H / 2) / k)
        px = self.p0[0] + (self.p1[0] - self.p0[0]) * e
        py = self.p0[1] + (self.p1[1] - self.p0[1]) * e
        cx = self.w / 2 + px * slack_x
        cy = self.h / 2 + py * slack_y
        M = np.float32([[k, 0, W / 2 - k * cx], [0, k, H / 2 - k * cy]])
        return cv2.warpAffine(self.img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def render_story(script, images, clips, out_path, mood, seed, tmp_dir):
    """images: BGR arrays per scene. clips: [(audio@24k, [(word,s,e)])] per scene."""
    rng = np.random.default_rng(seed)
    lut = _grade_lut(rng)

    # --- timeline
    starts, durs, t = [], [], 0.15
    for audio, _ in clips:
        d = len(audio) / 24000 + 0.18
        starts.append(t)
        durs.append(d)
        t += d
    total = t + 0.6

    # --- audio
    n = int(total * SR)
    voice = np.zeros(n, np.float32)
    timed = []
    for (audio, words), s in zip(clips, starts):
        a = resample(audio, 24000)
        i = int(s * SR)
        voice[i : i + len(a)] += a[: max(0, n - i)]
        timed += [(w, s + ws, s + we) for w, ws, we in words]
    peak = np.abs(voice).max()
    if peak > 0:
        voice *= 0.9 / peak
    bed = music.synth(total, mood, SR, bpm=int(rng.integers(68, 84)), beat=False, seed=seed)
    win = int(0.2 * SR)
    env = np.convolve(np.abs(voice), np.ones(win) / win, mode="same")
    duck = 1 - 0.55 * np.clip(env / 0.05, 0, 1)
    mix = voice + bed * 0.2 * duck
    sfx = music.whoosh(SR, seed=seed)
    for s in starts[1:]:
        i = int((s - 0.3) * SR)
        mix[i : i + len(sfx)] += sfx[: max(0, n - i)] * 0.1
    wav = tmp_dir / f"{out_path.stem}.wav"
    write_wav(wav, mix / max(1.0, np.abs(mix).max()))

    # --- visuals
    shots = [KenBurns(prepare_image(img, lut), rng) for img in images]
    vig = _vignette()
    groups = captions.group_words(timed)
    cap_cache = {}
    hook = captions.render_block(script.get("hook") or script["title"]) if (script.get("hook") or script["title"]) else None

    enc = Encoder(out_path, wav)
    n_frames = int(total * FPS)
    gi = 0
    for f in range(n_frames):
        t = f / FPS
        # which scenes are visible
        idx = max(0, min(len(starts) - 1, int(np.searchsorted(starts, t, side="right") - 1)))
        frame = shots[idx].frame((t - starts[idx] + TRANSITION) / (durs[idx] + TRANSITION))
        nxt = idx + 1
        if nxt < len(starts) and t > starts[nxt] - TRANSITION:
            alpha = (t - (starts[nxt] - TRANSITION)) / TRANSITION
            other = shots[nxt].frame((t - starts[nxt] + TRANSITION) / (durs[nxt] + TRANSITION))
            frame = cv2.addWeighted(frame, 1 - alpha, other, alpha, 0)
        frame = cv2.multiply(frame, vig, scale=1 / 255)

        # captions
        while gi + 1 < len(groups) and t >= groups[gi + 1][1][0]:
            gi += 1
        if groups and t >= groups[gi][1][0] - 0.05 and t <= groups[gi][2][-1] + 0.35:
            words, ws, _ = groups[gi]
            active = max(0, int(np.searchsorted(ws, t, side="right") - 1))
            key = (gi, active)
            if key not in cap_cache:
                cap_cache.clear() if len(cap_cache) > 64 else None
                cap_cache[key] = captions.render_words(words, active)
            img = cap_cache[key]
            since = t - ws[active]
            if since < 0.12:
                sc = 1 + 0.14 * (1 - since / 0.12)
                img = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_LINEAR)
            captions.overlay(frame, img, W / 2, CAPTION_Y)

        # opening hook (also makes a good thumbnail)
        if hook is not None and t < 2.8:
            a = 1.0 if t < 2.4 else (2.8 - t) / 0.4
            captions.overlay(frame, hook, W / 2, HOOK_Y + hook.shape[0] / 2, a)
        enc.write(frame)
    enc.close()
    return total
