"""Phase 4a: deciding when you have stopped talking.

Why the old recorder stayed on "Listening..." for seconds
---------------------------------------------------------
It declared silence only after 1.6 s in which EVERY 30 ms block was below one
fixed number (150) that sat just 1.4x above the room noise (~105). Any blip
(fan, keyboard, chair, breath) reset the timer. With sensitivity 0.6 the number
fell *below* the noise, so silence was never detected at all and it recorded
until the 20 s cap.

What this does instead (all pure numpy, no new dependencies)
-------------------------------------------------------------
1. Band-limited level: measure energy only in 300-3400 Hz, where speech lives.
   Fan/AC rumble and mains hum sit below that and stop counting as "loud".
2. Hysteresis: starting speech needs a higher level than continuing it.
3. Relative end threshold: speech has ended when the level falls well below
   how loud YOU were speaking (and clearly above the noise), not below a
   hard-coded number.
4. Blip debounce: one or two stray loud blocks neither extend nor restart the
   silence countdown; only sustained sound does.
5. Sensitivity (<1 = more sensitive, used for quiet yes/no replies) only moves the START
   threshold, and never below 1.5x the noise, so it can no longer fall under the noise floor.
"""
import os
from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 16000
BAND = (300.0, 3400.0)


def _env(name, default):
    try:
        return type(default)(os.environ.get(name, default))
    except ValueError:
        return default


_window_cache = {}


def band_level(block, sample_rate=SAMPLE_RATE, band=BAND):
    """RMS of the 300-3400 Hz part of an int16/float block (same units as RMS)."""
    x = np.asarray(block, dtype=np.float32).reshape(-1)
    n = len(x)
    if n == 0:
        return 0.0
    if n not in _window_cache:
        w = np.hanning(n).astype(np.float32)
        freqs = np.fft.rfftfreq(n, 1.0 / sample_rate)
        _window_cache[n] = (w, float(np.sum(w * w)), (freqs >= band[0]) & (freqs <= band[1]))
    w, wsum, mask = _window_cache[n]
    spec = np.fft.rfft(x * w)
    # mean-square of the in-band component (Parseval, windowed): sine of
    # amplitude A inside the band gives A^2/2, i.e. RMS A/sqrt(2).
    ms = 2.0 * float(np.sum(np.abs(spec[mask]) ** 2)) / (n * wsum)
    return float(np.sqrt(ms))


@dataclass
class EndpointResult:
    heard_speech: bool
    reason: str            # "silence" | "max" | "no_speech"
    waited_s: float        # time before speech began
    speech_s: float        # first loud block -> last loud block
    tail_s: float          # last loud block -> stop (what the user waits for)
    noise: float
    start_thr: float
    end_thr: float
    speech_level: float


class Endpointer:
    """Feed it one band level per 30 ms block. update() returns what to do."""

    def __init__(self, noise, silence_ms=900, block_ms=30, sensitivity=1.0,
                 wait_s=6.0, max_s=15.0, min_speech_ms=240):
        self.block_s = block_ms / 1000.0
        self.noise = max(float(noise), 1.0)
        start_ratio = max(_env("VAD_START_RATIO", 3.0) * sensitivity, 1.5)   # <1 = more sensitive
        self.start_thr = max(self.noise * start_ratio, _env("VAD_MIN_START", 120.0))
        self.end_ratio = _env("VAD_END_RATIO", 2.0)
        self.rel_end = _env("VAD_REL_END", 0.15)
        self.silence_blocks = int(_env("VAD_SILENCE_MS", silence_ms) / block_ms)
        self.min_loud = int(min_speech_ms / block_ms)
        self.wait_blocks = int(wait_s / self.block_s)
        self.max_blocks = int(max_s / self.block_s)

        self.started = False
        self.consec = 0           # consecutive loud blocks before speech starts
        self.loud_blocks = 0
        self.loud_sum = 0.0
        self.silent = 0           # confirmed-quiet blocks since speech
        self.run = 0              # consecutive "not quiet" blocks (debounce)
        self.i = 0
        self.start_i = 0
        self.last_loud_i = 0
        self.reason = ""

    # ---- derived thresholds
    @property
    def speech_level(self):
        return self.loud_sum / self.loud_blocks if self.loud_blocks else 0.0

    @property
    def end_thr(self):
        # above the noise, and well below how loud the speaker actually is;
        # never above the start threshold (that would end speech instantly)
        thr = max(self.noise * self.end_ratio, self.rel_end * self.speech_level)
        return min(thr, self.start_thr * 0.95)

    def update(self, level):
        """Returns 'continue', or 'stop'. After 'stop', read .reason / .result()."""
        self.i += 1
        if not self.started:
            if level > self.start_thr:
                self.consec += 1
            else:
                self.consec = 0
            if self.consec >= 3:                      # ~90 ms sustained = speech
                self.started = True
                self.start_i = self.i - self.consec + 1
                self.loud_blocks = self.consec
                self.loud_sum = self.consec * level
                self.last_loud_i = self.i
            elif self.i >= self.wait_blocks:
                self.reason = "no_speech"
                return "stop"
            return "continue"

        quiet = level < self.end_thr
        if not quiet:
            self.run += 1
            if level > self.start_thr:
                self.loud_blocks += 1
                self.loud_sum += level
                self.last_loud_i = self.i
            if self.run >= 2:                         # sustained sound: still talking
                self.silent = 0
        else:
            self.run = 0
            self.silent += 1
            if self.silent >= self.silence_blocks:
                self.reason = "silence"
                return "stop"
        if self.i >= self.max_blocks:
            self.reason = "max"
            return "stop"
        return "continue"

    def result(self):
        heard = self.started and self.loud_blocks >= self.min_loud
        return EndpointResult(
            heard_speech=heard,
            reason=self.reason or "max",
            waited_s=(self.start_i - 1) * self.block_s if self.started else self.i * self.block_s,
            speech_s=max(0, self.last_loud_i - self.start_i + 1) * self.block_s if self.started else 0.0,
            tail_s=max(0, self.i - self.last_loud_i) * self.block_s if self.started else 0.0,
            noise=self.noise, start_thr=self.start_thr, end_thr=self.end_thr,
            speech_level=self.speech_level,
        )

    def trace(self):
        r = self.result()
        return (f"[vad: {r.reason}; waited {r.waited_s:.1f}s, spoke {r.speech_s:.1f}s, "
                f"tail {r.tail_s:.1f}s | noise={r.noise:.0f} start>{r.start_thr:.0f} "
                f"end<{r.end_thr:.0f} speech~{r.speech_level:.0f}]")