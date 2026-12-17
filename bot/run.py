"""Makes N videos of one format.  Usage: python -m bot.run --format facts --count 3 --out out"""
import argparse
import datetime as dt
import json
import random
import tempfile
import time
from pathlib import Path

from . import config, scripts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", required=True, choices=config.FORMATS)
    ap.add_argument("--count", type=int, default=3)
    ap.add_argument("--out", default="out")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp())
    seed = args.seed if args.seed is not None else int(time.time()) ^ hash(args.format) & 0xFFFF
    rng = random.Random(seed)
    today = dt.date.today().isoformat()
    history = [h["title"] for h in scripts.load_history()]
    fmt = args.format
    t0 = time.time()

    if fmt == "loop":
        from . import images, loops

        styles = loops.STYLES[:]
        rng.shuffle(styles)
        gen = None
        for i in range(args.count):
            style = styles[i % len(styles)]
            meta = scripts.write_loop(rng, history)
            history.append(meta["title"])
            texture = None
            if style == "kaleidoscope":
                gen = gen or images.ImageGen()
                texture = gen.generate(rng.choice(images.LOOP_TEXTURES), "loop", seed + i)
            path = out / f"{today}_{fmt}_{i + 1}.mp4"
            loops.render_loop(style, path, seed + i, tmp, texture, rng.choice(config.MOODS["loop"]))
            meta.update(file=path.name, format=fmt, style=style)
            (out / f"{path.stem}.json").write_text(json.dumps(meta, indent=2))
            print(f"[{time.time() - t0:5.0f}s] made {path.name} ({style})")
        return

    # 1) write all scripts first, then free the language model's memory
    from .llm import LLM

    llm = LLM()
    stories = []
    try:
        for i in range(args.count):
            s = scripts.write_story(llm, fmt, rng, history)
            history.append(s["title"])
            stories.append(s)
            print(f"[{time.time() - t0:5.0f}s] script {i + 1}: {s['title']}")
    finally:
        llm.close()

    # 2) all images, then free the image model
    from .images import ImageGen

    gen = ImageGen()
    all_imgs = []
    for i, s in enumerate(stories):
        imgs = [gen.generate(sc["visual"], fmt, seed * 31 + i * 100 + j) for j, sc in enumerate(s["scenes"])]
        all_imgs.append(imgs)
        print(f"[{time.time() - t0:5.0f}s] images for video {i + 1} done")
    gen.close()

    # 3) voice + render
    from . import render
    from .tts import TTS

    tts = TTS()
    for i, (s, imgs) in enumerate(zip(stories, all_imgs)):
        voice = rng.choice(config.VOICES[fmt])
        clips = [tts.say(sc["narration"], voice) for sc in s["scenes"]]
        path = out / f"{today}_{fmt}_{i + 1}.mp4"
        dur = render.render_story(s, imgs, clips, path, rng.choice(config.MOODS[fmt]), seed + i, tmp)
        meta = {k: s[k] for k in ("title", "description", "hashtags")}
        meta.update(file=path.name, format=fmt, duration=round(dur, 1),
                    narration=" ".join(sc["narration"] for sc in s["scenes"]))
        (out / f"{path.stem}.json").write_text(json.dumps(meta, indent=2))
        print(f"[{time.time() - t0:5.0f}s] made {path.name} ({dur:.0f}s)")


if __name__ == "__main__":
    main()
