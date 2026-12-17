"""Bold word-by-word captions and hook text, drawn with Pillow and blended with numpy."""
import re
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import config

WHITE = (255, 255, 255)
YELLOW = (255, 217, 61)


@lru_cache(maxsize=8)
def font(size):
    return ImageFont.truetype(config.font_path(), size)


def clean_word(w):
    w = w.strip()
    w = re.sub(r"[\"“”()\[\]]", "", w)
    w = re.sub(r"[,;:.]+$", "", w)
    return w.upper()


def text_width(text, size):
    return font(size).getbbox(text, stroke_width=max(4, size // 10))[2]


def render_words(words, active, size=104):
    """RGBA image (numpy, RGB order) of a caption line with one highlighted word."""
    f = font(size)
    stroke = max(4, size // 10)
    space = size * 0.28
    widths = [f.getbbox(w, stroke_width=stroke)[2] for w in words]
    total = int(sum(widths) + space * (len(words) - 1) + stroke * 2 + 8)
    asc, desc = f.getmetrics()
    h = asc + desc + stroke * 2 + 10
    img = Image.new("RGBA", (max(1, total), h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    x = stroke + 4
    for i, w in enumerate(words):
        d.text((x, stroke + 4), w, font=f, fill=YELLOW if i == active else WHITE,
               stroke_width=stroke, stroke_fill=(0, 0, 0))
        x += widths[i] + space
    return np.array(img)


def render_block(text, size=112, max_width=940):
    """Wrapped, centered multi-line text (for the opening hook)."""
    f = font(size)
    stroke = max(5, size // 11)
    words, lines, cur = text.upper().split(), [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if f.getbbox(trial, stroke_width=stroke)[2] <= max_width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    asc, desc = f.getmetrics()
    lh = asc + desc + 6
    W = max_width + stroke * 2 + 20
    img = Image.new("RGBA", (W, lh * len(lines) + stroke * 2 + 10), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for i, line in enumerate(lines):
        lw = f.getbbox(line, stroke_width=stroke)[2]
        d.text(((W - lw) // 2, stroke + i * lh), line, font=f, fill=WHITE, stroke_width=stroke, stroke_fill=(0, 0, 0))
    return np.array(img)


def overlay(frame_bgr, rgba, cx, cy, alpha=1.0):
    """Alpha-blend an RGBA (RGB order) image centered at (cx, cy) onto a BGR frame, in place."""
    h, w = rgba.shape[:2]
    x0, y0 = int(cx - w / 2), int(cy - h / 2)
    fx0, fy0 = max(0, x0), max(0, y0)
    fx1, fy1 = min(frame_bgr.shape[1], x0 + w), min(frame_bgr.shape[0], y0 + h)
    if fx1 <= fx0 or fy1 <= fy0:
        return
    src = rgba[fy0 - y0 : fy1 - y0, fx0 - x0 : fx1 - x0]
    a = src[..., 3:4].astype(np.uint16)
    if alpha < 1.0:
        a = (a * int(alpha * 255)) // 255
    roi = frame_bgr[fy0:fy1, fx0:fx1]
    rgb_as_bgr = src[..., 2::-1].astype(np.uint16)
    roi[:] = ((roi.astype(np.uint16) * (255 - a) + rgb_as_bgr * a + 127) // 255).astype(np.uint8)


def group_words(timed, size=104, max_width=880, max_words=3):
    """[(word, start, end)] -> [(words[], starts[], ends[])] caption groups."""
    groups, cur = [], []
    for raw, s, e in timed:
        w = clean_word(raw)
        if not w:
            continue
        trial = [x[0] for x in cur] + [w]
        if cur and (len(trial) > max_words or text_width(" ".join(trial), size) > max_width):
            groups.append(cur)
            cur = []
        cur.append((w, s, e))
        if re.search(r"[.!?]$", raw.strip()):
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    return [([w for w, _, _ in g], [s for _, s, _ in g], [e for _, _, e in g]) for g in groups]
