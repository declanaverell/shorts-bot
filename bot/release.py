"""Collects the day's videos, splits them 6 YouTube / 6 TikTok, writes the posting sheet,
updates history, and (only if switched on) uploads the YouTube ones."""
import argparse
import datetime as dt
import json
import os
import shutil
from pathlib import Path

from . import config, scripts

ORDER = {f: i for i, f in enumerate(config.FORMATS)}
LABEL = {"facts": "Facts", "pov": "POV story", "whatif": "What if", "loop": "Satisfying loop"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="dist")
    ap.add_argument("--out", default="release")
    args = ap.parse_args()
    src, out = Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    today = dt.date.today().isoformat()

    metas = []
    for j in sorted(src.rglob("*.json")):
        m = json.loads(j.read_text())
        mp4 = j.with_suffix(".mp4")
        if mp4.exists():
            m["_path"] = mp4
            metas.append(m)
    metas.sort(key=lambda m: (ORDER.get(m["format"], 9), m["file"]))

    # alternate platforms within each format so each gets a mix and the totals stay even
    counters = {}
    yt, tt = [], []
    for m in metas:
        k = counters.get(m["format"], 0)
        counters[m["format"]] = k + 1
        (yt if (k + ORDER.get(m["format"], 0)) % 2 == 0 else tt).append(m)
    while len(yt) - len(tt) > 1:
        tt.append(yt.pop())
    while len(tt) - len(yt) > 1:
        yt.append(tt.pop())

    lines = [f"# Videos for {today}", "",
             "Tap a file name under **Assets** to download it, then post it in the app.",
             "Turn on the **AI-generated content** label when you post (TikTok: More options > AI-generated content; "
             "YouTube: 'Altered or synthetic content' = Yes).", ""]
    n = 0
    for platform, items in (("YouTube", yt), ("TikTok", tt)):
        lines += [f"## {platform} ({len(items)})", ""]
        for m in items:
            n += 1
            name = f"{n:02d}-{platform.lower()}-{m['format']}.mp4"
            shutil.copy(m["_path"], out / name)
            m["platform"], m["release_file"] = platform, name
            tags = " ".join(m.get("hashtags", []))
            if platform == "YouTube":
                caption = f"{m.get('description', '')}\n\n{tags}"
            else:
                caption = f"{m['title']} {tags}"
            lines += [f"### {n}. {LABEL.get(m['format'], m['format'])}: `{name}`",
                      f"**Title:** {m['title']}", "", "**Caption (copy this):**", "```", caption.strip(), "```", ""]
    (out / "posts.md").write_text("\n".join(lines))

    hist = scripts.load_history()
    hist += [{"date": today, "title": m["title"], "format": m["format"], "platform": m.get("platform")} for m in metas]
    config.HISTORY_FILE.write_text(json.dumps(hist[-600:], indent=1))
    print(f"{len(metas)} videos: {len(yt)} YouTube, {len(tt)} TikTok")

    if os.environ.get("YT_UPLOAD") == "1" and os.environ.get("YT_REFRESH_TOKEN"):
        from .upload_youtube import upload_all

        upload_all([(out / m["release_file"], m) for m in yt])


if __name__ == "__main__":
    main()
