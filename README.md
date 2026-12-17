# shorts-bot

Makes 12 vertical AI shorts every day for free on GitHub Actions:

| Format | Per day | What it is |
|---|---|---|
| Facts | 3 | "3 facts about X that sound fake", AI scenes, voiceover, captions |
| POV | 3 | Second-person mini-story with a twist |
| What if | 3 | Science "what if…?" escalation |
| Satisfying loop | 3 | Seamless hypnotic loop with original music |

6 are marked for YouTube and 6 for TikTok.

## Daily use (from your phone)

1. Open **github.com/declanaverell/shorts-bot/releases**
2. Open today's release. The notes show each video's title and a caption to copy
3. Tap a file under **Assets** to download it, then post it in the TikTok or YouTube app
4. Turn on the AI-generated label when you post (required by both apps)

Releases older than 7 days are deleted automatically.

## Run it now

**Actions** tab → **Daily shorts** → **Run workflow**. It takes 30–60 minutes.

## What it uses (all free, open source)

- Scripts: Qwen2.5-3B run locally with llama.cpp
- Images: LCM Dreamshaper v7 (few-step Stable Diffusion, runs on CPU)
- Voice: Kokoro-82M
- Music: synthesised from code (no copyright claims)
- Video: OpenCV + FFmpeg

## YouTube auto-upload (later)

YouTube keeps API uploads private until Google audits your API project. Once approved,
add repo secrets `YT_CLIENT_ID`, `YT_CLIENT_SECRET`, `YT_REFRESH_TOKEN` and `YT_UPLOAD` = `1`,
and the 6 YouTube videos will upload themselves, spaced 2 hours apart, labelled as AI content.

## Notes

- Fact videos are written by a small AI model. Skim them before posting; it can get things wrong.
- GitHub may pause scheduled runs if the repo has no activity for 60 days. The daily history commit should keep it active; if runs stop, re-enable the workflow in the Actions tab.
