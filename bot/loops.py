"""Seamless 'oddly satisfying' loops. Every motion is periodic in the loop length,
so the last frame flows straight into the first when TikTok/Shorts repeats it."""
import cv2
import numpy as np

from . import music
from .config import FPS, H, W
from .render import SR, Encoder, write_wav

PALETTES = [
    ["#0b0221", "#ff2e97", "#ffd319"], ["#05080f", "#00e5ff", "#7b2ff7"], ["#0d0a1a", "#ff7a18", "#af002d"],
    ["#020b10", "#00f5a0", "#00d9f5"], ["#120018", "#f72585", "#4cc9f0"], ["#0a0a0a", "#fdc830", "#f37335"],
]


def _bgr(hexs):
    h = hexs.lstrip("#")
    return np.array([int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)], np.float32)


def _lut(pal):
    bg, a, b = (_bgr(c) for c in pal)
    f = np.linspace(0, 3, 256)
    lut = np.zeros((256, 3), np.float32)
    for i, v in enumerate(f):
        if v < 0.85:
            g = (v / 0.85) ** 3
            lut[i] = bg + (a - bg) * g * 0.45
        elif v < 1.0:
            g = (v - 0.85) / 0.15
            lut[i] = (bg + (a - bg) * 0.45) * (1 - g) + np.minimum(255, a * 1.25) * g
        else:
            g = min(1, (v - 1) / 1.6)
            lut[i] = a * (1 - g) + b * g
    return np.clip(lut, 0, 255).astype(np.uint8)


def metaballs(T, rng):
    pal = PALETTES[rng.integers(len(PALETTES))]
    lut = _lut(pal)
    sw, sh = 360, 640
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    xx, yy = xx / sw, yy / sh * (H / W)
    n = 8
    fx, fy = rng.integers(1, 3, n), rng.integers(1, 3, n)
    phx, phy = rng.uniform(0, 2 * np.pi, n), rng.uniform(0, 2 * np.pi, n)
    ax, ay = rng.uniform(0.18, 0.38, n), rng.uniform(0.35, 0.7, n)
    r = rng.uniform(0.07, 0.13, n)
    frames = int(T * FPS)
    for f in range(frames):
        ph = 2 * np.pi * f / frames
        field = np.zeros((sh, sw), np.float32)
        for i in range(n):
            cx = 0.5 + ax[i] * np.sin(fx[i] * ph + phx[i])
            cy = (H / W) / 2 + ay[i] * np.sin(fy[i] * ph + phy[i])
            field += r[i] ** 2 / ((xx - cx) ** 2 + (yy - cy) ** 2 + 1e-4)
        idx = np.clip(field * 85, 0, 255).astype(np.uint8)
        small = lut[idx]
        yield cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC)


def rings(T, rng):
    frames = int(T * FPS)
    n_rings = 20
    hue0 = rng.uniform(0, 180)
    canvas = np.zeros((H, W, 3), np.uint8)
    cx, cy = W // 2, H // 2

    def draw(f):
        nonlocal canvas
        ph = 2 * np.pi * f / frames
        canvas = cv2.addWeighted(canvas, 0.80, canvas, 0, 0)
        for j in range(1, n_rings + 1):
            rad = 28 + j * 22
            m = 6 + 3 * j
            spin = (1 if j % 2 else -1) * (2 * np.pi / m) * (1 + j % 3)
            hue = int((hue0 + j * 7 + 30 * np.sin(ph)) % 180)
            col = cv2.cvtColor(np.uint8([[[hue, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
            ang = np.arange(m) * 2 * np.pi / m + spin * f / frames
            wobble = 1 + 0.12 * np.sin(3 * ang + ph * 2 + j * 0.4)
            xs = cx + rad * wobble * np.cos(ang) * 0.95
            ys = cy + rad * wobble * np.sin(ang) * 1.7
            dot = max(3, int(5 + 4 * np.sin(ph + j * 0.5)))
            for x, y in zip(xs, ys):
                cv2.circle(canvas, (int(x * 16), int(y * 16)), dot * 16, col, -1, cv2.LINE_AA, shift=4)
        return canvas

    for f in range(frames):  # warm up the trails for one full cycle, so the loop is seamless
        draw(f)
    for f in range(frames):
        frame = draw(f)
        glow = cv2.GaussianBlur(cv2.resize(frame, (W // 4, H // 4)), (0, 0), 6)
        yield cv2.add(frame, cv2.resize(glow, (W, H)))


def kaleidoscope(T, rng, texture):
    tex = cv2.resize(texture, (texture.shape[1] * 2, texture.shape[0] * 2), interpolation=cv2.INTER_CUBIC)
    th, tw = tex.shape[:2]
    R = min(th, tw) / 2 * 0.95
    sw, sh = W // 2, H // 2
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    xx -= sw / 2
    yy -= sh / 2
    r = np.sqrt(xx ** 2 + yy ** 2) * (R / (sh / 2)) * 1.1
    a = np.arctan2(yy, xx)
    seg = int(rng.choice([6, 8, 10]))
    wedge = 2 * np.pi / seg
    frames = int(T * FPS)
    P = 2 * R
    for f in range(frames):
        u = f / frames
        a2 = np.mod(a + wedge * u, wedge)
        a2 = np.abs(a2 - wedge / 2)
        rr = np.mod(r + P * u, P)
        rr = R - np.abs(rr - R)   # mirror so the radial scroll has no seam
        mx = (tw / 2 + rr * np.cos(a2 + 0.3)).astype(np.float32)
        my = (th / 2 + rr * np.sin(a2 + 0.3)).astype(np.float32)
        small = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        big = cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC)
        glow = cv2.GaussianBlur(cv2.resize(big, (W // 4, H // 4)), (0, 0), 5)
        yield cv2.addWeighted(big, 0.9, cv2.resize(glow, (W, H)), 0.35, 0)


STYLES = ["metaballs", "rings", "kaleidoscope"]


def render_loop(style, out_path, seed, tmp_dir, texture=None, mood="dreamy"):
    rng = np.random.default_rng(seed)
    bpm = 80
    T = 4 * 4 * 60 / bpm  # 4 bars = 12 s, so the music loops exactly with the picture
    audio = music.synth(T, mood, SR, bpm=bpm, beat=True, loop=True, seed=seed) * 0.8
    wav = tmp_dir / f"{out_path.stem}.wav"
    write_wav(wav, audio)
    gen = {"metaballs": lambda: metaballs(T, rng), "rings": lambda: rings(T, rng),
           "kaleidoscope": lambda: kaleidoscope(T, rng, texture)}[style]()
    enc = Encoder(out_path, wav)
    for frame in gen:
        enc.write(frame)
    enc.close()
    return T
