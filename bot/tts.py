"""Voiceover with Kokoro (free, open, runs on CPU) plus word timings for captions."""
import re

import numpy as np

from . import config

SR = 24000


def _chunks(text):
    parts = re.split(r"(?<=[.!?;:,])\s+", text.strip())
    return [p for p in parts if p.strip()]


def _proportional(words, offset, dur, lead=0.05):
    total = sum(len(w) + 1 for w in words) or 1
    t, out = offset + lead, []
    span = max(0.1, dur - lead - 0.05)
    for w in words:
        d = span * (len(w) + 1) / total
        out.append((w, t, t + d))
        t += d
    return out


class TTS:
    def __init__(self):
        self.pipe = None
        if config.STUB:
            return
        from kokoro import KPipeline

        self.pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")

    def say(self, text, voice, speed=1.07):
        """Returns (audio float32 @24kHz, [(word, start, end), ...])."""
        audio_parts, words, t = [], [], 0.0
        for chunk in _chunks(text):
            chunk_words = chunk.split()
            if self.pipe is None:
                a = np.zeros(int(SR * 0.33 * len(chunk_words)), np.float32)
                timed = None
            else:
                pieces, timed = [], []
                for res in self.pipe(chunk, voice=voice, speed=speed):
                    audio = res.audio if hasattr(res, "audio") else res[2]
                    if audio is None:
                        continue
                    audio = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio)
                    base = sum(len(p) for p in pieces) / SR
                    for tok in getattr(res, "tokens", None) or []:
                        st, en = getattr(tok, "start_ts", None), getattr(tok, "end_ts", None)
                        if st is None or en is None or not re.search(r"\w", tok.text or ""):
                            continue
                        timed.append((tok.text, base + st, base + en))
                    pieces.append(audio.astype(np.float32))
                a = np.concatenate(pieces) if pieces else np.zeros(int(SR * 0.3), np.float32)
            dur = len(a) / SR
            if timed and len(timed) >= max(1, len(chunk_words) // 2):
                # keep the punctuation from the script so captions read naturally
                words += [(w, t + s, t + e) for w, s, e in timed]
            else:
                words += _proportional(chunk_words, t, dur)
            pause = 0.28 if chunk.rstrip()[-1:] in ".!?" else 0.1
            audio_parts += [a, np.zeros(int(SR * pause), np.float32)]
            t += dur + pause
        return np.concatenate(audio_parts), words
