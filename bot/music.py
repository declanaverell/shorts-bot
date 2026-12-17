"""Original background music synthesised from code, so there are no copyright claims."""
import numpy as np

NOTE_INDEX = {"C": 0, "C#": 1, "D": 2, "D#": 3, "E": 4, "F": 5, "F#": 6, "G": 7, "G#": 8, "A": 9, "A#": 10, "B": 11}


def hz(name):
    n, octave = name[:-1], int(name[-1])
    return 440.0 * 2 ** ((NOTE_INDEX[n] + 12 * (octave + 1) - 69) / 12)


PROGRESSIONS = {
    "mysterious": [["A3", "C4", "E4", "G4"], ["F3", "A3", "C4", "E4"], ["D3", "F3", "A3", "C4"], ["E3", "G#3", "B3", "D4"]],
    "uplifting": [["C4", "E4", "G4", "B4"], ["G3", "B3", "D4", "F#4"], ["A3", "C4", "E4", "G4"], ["F3", "A3", "C4", "E4"]],
    "dreamy": [["D4", "F#4", "A4", "C#5"], ["B3", "D4", "F#4", "A4"], ["G3", "B3", "D4", "F#4"], ["A3", "C#4", "E4", "G4"]],
    "epic": [["D3", "A3", "D4", "F4"], ["A#2", "F3", "A#3", "D4"], ["F3", "C4", "F4", "A4"], ["C3", "G3", "C4", "E4"]],
}


class Buffer:
    def __init__(self, n, wrap):
        self.x = np.zeros(n, np.float32)
        self.wrap = wrap

    def add(self, start, sig):
        n = len(self.x)
        if start >= n and not self.wrap:
            return
        start %= n if self.wrap else n + 1
        end = start + len(sig)
        if end <= n:
            self.x[start:end] += sig
        else:
            k = n - start
            self.x[start:] += sig[:k]
            if self.wrap:
                rest = sig[k:]
                while len(rest):
                    m = min(n, len(rest))
                    self.x[:m] += rest[:m]
                    rest = rest[m:]


def _pad_note(f, dur, sr, rng):
    t = np.arange(int(dur * sr)) / sr
    sig = np.zeros_like(t)
    for detune in (-0.0018, 0.0, 0.0021):
        ph = rng.uniform(0, 2 * np.pi)
        for h in range(1, 6):
            sig += np.sin(2 * np.pi * f * (1 + detune) * h * t + ph * h) / h ** 1.6
    trem = 1 + 0.08 * np.sin(2 * np.pi * 0.25 * t + rng.uniform(0, 6))
    return (sig * trem).astype(np.float32)


def _env(n, sr, attack, release):
    e = np.ones(n, np.float32)
    a, r = int(attack * sr), int(release * sr)
    if a:
        e[:a] = np.linspace(0, 1, a) ** 2
    if r:
        e[-r:] *= np.linspace(1, 0, r) ** 1.5
    return e


def _pluck(f, sr, decay=0.5):
    t = np.arange(int(sr * decay * 2.5)) / sr
    s = np.sin(2 * np.pi * f * t) + 0.3 * np.sin(4 * np.pi * f * t) + 0.1 * np.sin(6 * np.pi * f * t)
    return (s * np.exp(-t / decay) * np.minimum(1, t * 400)).astype(np.float32)


def _kick(sr):
    t = np.arange(int(sr * 0.35)) / sr
    f = 45 + 75 * np.exp(-t * 30)
    return (np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-t * 9)).astype(np.float32)


def _noise_hit(sr, dur, decay, rng, high=True):
    n = rng.standard_normal(int(sr * dur)).astype(np.float32)
    if high:
        n = np.diff(n, prepend=0)
    t = np.arange(len(n)) / sr
    return n * np.exp(-t / decay)


def synth(duration, mood="dreamy", sr=48000, bpm=72, beat=False, loop=False, seed=0):
    rng = np.random.default_rng(seed)
    prog = PROGRESSIONS.get(mood, PROGRESSIONS["dreamy"])
    if rng.random() < 0.5:
        prog = prog[1:] + prog[:1]
    beat_s = 60 / bpm
    bar = beat_s * 4
    n = int(duration * sr)
    pad, bass, arp, drums = (Buffer(n, loop) for _ in range(4))
    bars = int(np.ceil(duration / bar)) + (0 if loop else 1)
    for b in range(bars):
        chord = [hz(x) for x in prog[b % len(prog)]]
        s = int(b * bar * sr)
        L = bar + 1.6
        for f in chord:
            note = _pad_note(f, L, sr, rng) * _env(int(L * sr), sr, 0.5, 1.8)
            pad.add(s, note * 0.09)
        root = chord[0] / 2
        for beat_i in range(4):
            bl = beat_s * 0.95
            t = np.arange(int(bl * sr)) / sr
            sig = np.sin(2 * np.pi * root * t) * _env(len(t), sr, 0.02, bl * 0.6)
            bass.add(s + int(beat_i * beat_s * sr), (sig * 0.22).astype(np.float32))
        pattern = [0, 2, 1, 3, 2, 1, 3, 2]
        for k in range(8):
            f = chord[pattern[k] % len(chord)] * 2
            arp.add(s + int(k * beat_s / 2 * sr), _pluck(f, sr) * 0.05)
        if beat:
            for beat_i in range(4):
                p = s + int(beat_i * beat_s * sr)
                drums.add(p, _kick(sr) * (0.5 if beat_i in (0, 2) else 0.0))
                if beat_i in (1, 3):
                    drums.add(p, _noise_hit(sr, 0.25, 0.06, rng) * 0.12)
                for half in (0, 1):
                    drums.add(p + int(half * beat_s / 2 * sr), _noise_hit(sr, 0.06, 0.012, rng) * 0.05)
    mix = pad.x + bass.x + arp.x + drums.x
    # gentle low-pass via FFT for warmth
    spec = np.fft.rfft(mix)
    freqs = np.fft.rfftfreq(len(mix), 1 / sr)
    spec *= 1 / (1 + (freqs / 5000) ** 4)
    mix = np.fft.irfft(spec, len(mix)).astype(np.float32)
    mix /= max(1e-6, np.abs(mix).max()) / 0.8
    if not loop:
        mix *= _env(len(mix), sr, 1.0, 2.0)
    return mix


def whoosh(sr=48000, dur=0.6, seed=0):
    rng = np.random.default_rng(seed)
    n = int(sr * dur)
    noise = rng.standard_normal(n)
    spec = np.fft.rfft(noise)
    f = np.fft.rfftfreq(n, 1 / sr)
    spec *= np.exp(-((np.log(f + 1) - np.log(1800)) ** 2) / 1.2)
    s = np.fft.irfft(spec, n)
    t = np.linspace(0, 1, n)
    env = np.sin(np.pi * t ** 0.7) ** 2
    s = s * env
    return (s / np.abs(s).max()).astype(np.float32)
