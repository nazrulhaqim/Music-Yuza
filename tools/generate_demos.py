"""Jana demo instrumental (tanpa vokal) untuk 3 lagu Yuza Dunia Kabinet.

Guna: python3 tools/generate_demos.py   -> audio/*.mp3 (perlu numpy + ffmpeg)
Chord, tempo dan key sama seperti dalam lagu-kabinet.md.
"""
import os
import subprocess
import wave

import numpy as np

SR = 44100
rng = np.random.default_rng(7)


# ---------- asas bunyi ----------
def mf(n):
    return 440.0 * 2 ** ((n - 69) / 12)


def tt(d):
    return np.arange(int(SR * d)) / SR


def shape(x, a=0.005, decay=3.0):
    t = np.arange(len(x)) / SR
    return x * np.minimum(1, t / a) * np.exp(-decay * t)


def harm(f, d, amps, decay, a=0.004):
    t = tt(d)
    s = sum(g * np.sin(2 * np.pi * f * (k + 1) * t) for k, g in enumerate(amps))
    return shape(s, a, decay)


def pluck(f, d=0.6):
    return harm(f, d, [1, .5, .3, .2, .1], 5)


def pad(f, d):
    return harm(f, d, [1, .3, .15], 0.6, a=0.12)


def saw(f, d):
    return harm(f, d, [1 / k for k in range(1, 9)], 3.0)


def bell(f, d=0.5):
    t = tt(d)
    s = sum(g * np.sin(2 * np.pi * f * m * t) for m, g in [(1, 1), (2.76, .4), (5.4, .2)])
    return shape(s, 0.002, 6)


def bass808(f, d):
    t = tt(d)
    fr = f * (1 + 0.5 * np.exp(-30 * t))
    s = np.sin(2 * np.pi * np.cumsum(fr) / SR) * np.exp(-1.6 * t)
    return np.tanh(s * 2.2)


def kick(d=0.3):
    t = tt(d)
    fr = 45 + 120 * np.exp(-25 * t)
    return np.sin(2 * np.pi * np.cumsum(fr) / SR) * np.exp(-11 * t)


def snare(d=0.2):
    t = tt(d)
    return rng.standard_normal(len(t)) * np.exp(-18 * t) * .5 + np.sin(2 * np.pi * 190 * t) * np.exp(-25 * t) * .5


def clap(d=0.15):
    t = tt(d)
    return rng.standard_normal(len(t)) * np.exp(-28 * t) * .6


def hat(d=0.06):
    n = np.diff(rng.standard_normal(int(SR * d) + 1))
    return n * np.exp(-70 * tt(d)) * .3


def tom(f, d=0.2):
    t = tt(d)
    return np.sin(2 * np.pi * np.cumsum(f * (1 + .3 * np.exp(-40 * t))) / SR) * np.exp(-14 * t)


def cajon(d=0.2):
    t = tt(d)
    return np.sin(2 * np.pi * 95 * t) * np.exp(-20 * t) * .8 + rng.standard_normal(len(t)) * np.exp(-40 * t) * .15


class Mix:
    def __init__(self, seconds):
        self.buf = np.zeros(int((seconds + 2) * SR))

    def add(self, at, sig, gain=1.0):
        i = int(at * SR)
        if i < len(self.buf):
            j = min(len(self.buf), i + len(sig))
            self.buf[i:j] += sig[: j - i] * gain

    def save(self, path, seconds):
        x = self.buf[: int(seconds * SR)].copy()
        n = int(2 * SR)
        x[-n:] *= np.linspace(1, 0, n)
        x = np.tanh(x * 0.9)
        x = x / np.max(np.abs(x)) * 0.9
        wav = path.replace(".mp3", ".wav")
        with wave.open(wav, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes((x * 32767).astype(np.int16).tobytes())
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", wav, "-b:a", "192k", path], check=True)
        os.remove(wav)


# ---------- Lagu 1: Acoustic Indie Pop, 82 BPM, G major ----------
def lagu1(path):
    beat = 60 / 82
    bar = 4 * beat
    G = [43, 55, 59, 62, 67]
    D = [50, 57, 62, 66, 69]
    Em = [40, 55, 59, 64, 67]
    C = [48, 55, 60, 64, 67]
    chords = [G, D, Em, C]
    chorus_mel = [[74, 79, 74, 71], [74, 78, 74, 69], [71, 76, 71, 67], [72, 76, 79, 76]]
    n = 16
    m = Mix(n * bar)
    for b in range(n):
        c = chords[b % 4]
        t0 = b * bar
        sec = "intro" if b < 2 else "verse" if b < 6 else "chorus" if b < 10 else "bridge" if b < 12 else "chorus"
        for i, k in enumerate([1, 2, 3, 4, 3, 2, 3, 4]):
            m.add(t0 + i * beat / 2, pluck(mf(c[k])), .35)
        if sec in ("verse", "chorus"):
            for beat_i in (0, 2):
                m.add(t0 + beat_i * beat, harm(mf(c[0]), beat * 2, [1, .3], 2), .5)
            m.add(t0, cajon(), .5)
            m.add(t0 + 2 * beat, cajon(), .4)
            m.add(t0 + beat, snare(), .25)
            m.add(t0 + 3 * beat, snare(), .25)
        if sec in ("chorus", "bridge"):
            for k in c[1:4]:
                m.add(t0, pad(mf(k), bar), .12)
        if sec in ("verse", "chorus"):
            mel = chorus_mel[b % 4]
            off = 0 if sec == "chorus" else -12
            for i, nn in enumerate(mel):
                m.add(t0 + i * beat, harm(mf(nn + off), beat, [1, .2], 2.5), .4 if sec == "chorus" else .22)
    m.save(path, n * bar)


# ---------- Lagu 2: Melodic Trap, 140 BPM (half-time), F minor ----------
def lagu2(path):
    step = 60 / 140 / 4
    bar = 16 * step
    bass = [29, 25, 32, 27]                       # F, Db, Ab, Eb
    padn = [[53, 56, 60], [49, 53, 56], [56, 60, 63], [51, 55, 58]]
    belln = [[77, 80, 84, 80], [73, 77, 80, 77], [80, 84, 87, 84], [79, 82, 87, 82]]
    n = 32
    m = Mix(n * bar)
    for b in range(n):
        ci = b % 4
        t0 = b * bar
        sec = "intro" if b < 4 else "hook" if b < 12 else "verse" if b < 20 else "hook" if b < 28 else "outro"
        for k in padn[ci]:
            m.add(t0, pad(mf(k), bar), .09)
        if sec in ("intro", "hook", "outro"):
            for i, idx in enumerate([0, 1, 2, 1, 0, 1, 2, 3]):
                m.add(t0 + i * 2 * step, bell(mf(belln[ci][idx % 4])), .22)
        if sec in ("hook", "verse"):
            m.add(t0, bass808(mf(bass[ci]), bar * .5), .8)
            m.add(t0 + 10 * step, bass808(mf(bass[ci]), bar * .3), .6)
            for s in (0, 7, 10):
                m.add(t0 + s * step, kick(), .8)
            m.add(t0 + 8 * step, snare(), .6)
            m.add(t0 + 8 * step, clap(), .4)
        if sec != "outro" or b < 30:
            for s in range(0, 16, 2):
                m.add(t0 + s * step, hat(), 1.0 if s % 4 == 0 else .6)
            if sec in ("hook", "verse") and b % 4 == 3:   # roll hi-hat hujung frasa
                for s in range(12, 16):
                    m.add(t0 + s * step, hat(), .8)
                    m.add(t0 + (s + .5) * step, hat(), .6)
    m.save(path, n * bar)


# ---------- Lagu 3: Dance-Pop + Koplo, 128 BPM, Am -> C ----------
def lagu3(path):
    beat = 60 / 128
    bar = 4 * beat
    bass_v = [45, 43, 41, 40]                     # Am G F E
    bass_c = [48, 43, 45, 41]                     # C G Am F
    riff_v = [[69, 72, 76, 72], [67, 71, 74, 71], [65, 69, 72, 69], [64, 68, 71, 68]]
    riff_c = [[72, 76, 79, 76], [71, 74, 79, 74], [72, 76, 81, 76], [72, 77, 81, 77]]
    n = 32
    m = Mix(n * bar)
    for b in range(n):
        ci = b % 4
        t0 = b * bar
        sec = "intro" if b < 4 else "verse" if b < 12 else "chorus" if b < 20 else "break" if b < 24 else "chorus"
        chorus = sec == "chorus"
        bass = bass_c if chorus else bass_v
        riff = riff_c if chorus else riff_v
        # kendang koplo (sentiasa ada)
        for s, (kind, g) in {0: ("d", .9), 3: ("t", .5), 4: ("t", .6), 6: ("d", .7), 8: ("d", .9), 11: ("t", .5), 12: ("t", .6), 14: ("t", .5)}.items():
            sig = tom(110) if kind == "d" else tom(230, .1)
            m.add(t0 + s * beat / 4, sig, g * .7)
        if sec != "break":
            for i, idx in enumerate([0, 1, 2, 1, 0, 1, 2, 1]):
                m.add(t0 + i * beat / 2, saw(mf(riff[ci][idx % 4]), beat / 2 + .05), .16 if sec != "intro" else .12)
        if sec in ("verse", "chorus"):
            for i in range(4):
                m.add(t0 + i * beat, kick(), .75)
                m.add(t0 + (i + .5) * beat, hat(), .9)
            m.add(t0 + beat, clap(), .5)
            m.add(t0 + 3 * beat, clap(), .5)
            for i in range(8):
                m.add(t0 + i * beat / 2, harm(mf(bass[ci]), beat / 2, [1, .4], 6), .45)
        if sec == "break":
            for i in range(4):
                m.add(t0 + i * beat, clap(), .5)
    m.save(path, n * bar)


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "audio")
    os.makedirs(out, exist_ok=True)
    lagu1(os.path.join(out, "lagu1-rumah-impian-demo.mp3"))
    lagu2(os.path.join(out, "lagu2-siap-tepat-kemas-padu-demo.mp3"))
    lagu3(os.path.join(out, "lagu3-jom-tukar-dapur-demo.mp3"))
    print("siap:", sorted(os.listdir(out)))
