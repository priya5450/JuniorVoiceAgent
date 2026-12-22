"""Run: python -m pytest -q test_vad.py   (or: python test_vad.py)
Synthetic audio only: checks the endpointing LOGIC. Real-mic tuning uses the
[vad: ...] trace line printed after every recording."""
import numpy as np
from vad import Endpointer, band_level, SAMPLE_RATE

N = 480                     # 30 ms
RNG = np.random.default_rng(7)
T = np.arange(N) / SAMPLE_RATE


def noise_block(std=70):
    return (RNG.normal(0, std, N)).astype(np.float32)


def speech_block(amp=1800, t0=0):
    t = T + t0
    sig = sum(np.sin(2 * np.pi * f * t + p) for f, p in ((220, 0.3), (700, 1.1), (1400, 2.0), (2300, 0.7)))
    return (sig / 4 * amp * 1.8 + noise_block(70)).astype(np.float32)


def hum_block(amp=1500, f=100):
    return (amp * np.sin(2 * np.pi * f * T) + noise_block(70)).astype(np.float32)


def run(blocks, **kw):
    noise = np.median([band_level(noise_block()) for _ in range(40)])
    ep = Endpointer(noise, **kw)
    for b in blocks:
        if ep.update(band_level(b)) == "stop":
            break
    return ep


def seq(parts):
    out = []
    for kind, secs in parts:
        for i in range(int(secs / 0.03)):
            out.append({"n": noise_block, "s": lambda: speech_block(t0=i * 0.03), "h": hum_block}[kind]())
    return out


def test_band_level_calibration_and_band_limiting():
    t = np.arange(N) / SAMPLE_RATE
    mid = band_level(1000 * np.sin(2 * np.pi * 1000 * t))
    assert 600 < mid < 800                                   # ~ 1000/sqrt(2)
    assert band_level(1000 * np.sin(2 * np.pi * 80 * t)) < 0.1 * mid    # rumble ignored


def test_speech_then_silence_stops_quickly():
    ep = run(seq([("n", 0.6), ("s", 1.5), ("n", 3.0)]))
    r = ep.result()
    assert r.heard_speech and r.reason == "silence"
    assert 0.8 <= r.tail_s <= 1.3, r                          # ~900 ms, not seconds
    assert 1.2 <= r.speech_s <= 1.7


def test_isolated_blips_do_not_extend_the_tail():
    blocks = seq([("n", 0.5), ("s", 1.2), ("n", 0.3)])
    blocks += [speech_block(amp=700)] + seq([("n", 0.2)]) + [speech_block(amp=700)] + seq([("n", 3.0)])
    r = run(blocks).result()
    assert r.reason == "silence" and r.tail_s < 1.8, r


def test_continuous_low_frequency_hum_does_not_block_endpointing():
    r = run(seq([("n", 0.5), ("s", 1.2), ("h", 3.0)])).result()
    assert r.reason == "silence" and r.tail_s < 1.3, r


def test_low_sensitivity_no_longer_runs_to_the_cap():
    # old code: threshold = 0.6*150 = 90 < noise 105 -> 20 s recordings
    r = run(seq([("n", 0.5), ("s", 1.0), ("n", 4.0)]), sensitivity=0.6, max_s=20).result()
    assert r.reason == "silence" and r.tail_s < 1.5, r
    assert r.start_thr >= 1.5 * r.noise


def test_no_speech_times_out():
    r = run(seq([("n", 3.0)]), wait_s=2.0).result()
    assert r.reason == "no_speech" and not r.heard_speech


def test_very_short_click_is_not_speech():
    blocks = seq([("n", 0.5)]) + [speech_block(), speech_block()] + seq([("n", 3.0)])
    assert not run(blocks, wait_s=2.0).result().heard_speech


def test_dictation_tolerates_a_long_pause_with_longer_silence_setting():
    blocks = seq([("n", 0.3), ("s", 1.0), ("n", 1.2), ("s", 1.0), ("n", 3.0)])
    r = run(blocks, silence_ms=1800).result()
    assert r.speech_s > 2.0 and r.reason == "silence", r


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("pass", n)