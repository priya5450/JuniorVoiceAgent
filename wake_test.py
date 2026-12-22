"""Run with Junior CLOSED.   python wake_test.py tts    |    python wake_test.py mic
tts: macOS voices say "Hey Jarvis" straight into the model (no mic involved).
mic: records 6 s from your mic, then scores it offline."""
import subprocess
import sys
import tempfile
import wave

import numpy as np

from wake import WakeDetector

SR = 16000
det = WakeDetector()


def scores_for(samples):
    """Per-80ms scores for a clip (flushes the model's history first)."""
    silence = np.zeros(1280, dtype=np.int16)
    for _ in range(30):
        det.score(silence)
    samples = np.concatenate([samples, np.zeros(SR, dtype=np.int16)])
    out = []
    for i in range(0, len(samples) - 1279, 1280):
        out.append(det.score(samples[i:i + 1280]))
    return np.array(out)


def report(name, samples):
    s = scores_for(samples)
    rms = float(np.sqrt(np.mean(samples.astype(np.float32) ** 2)))
    print(f"{name:12s} peak score={s.max():.3f} at {s.argmax() * 0.08:.1f}s | clip rms={rms:.0f}")


if sys.argv[1:] == ["tts"]:
    for voice in ("Daniel", "Samantha", "Karen", "Moira", "Fred"):
        with tempfile.NamedTemporaryFile(suffix=".wav") as f:
            r = subprocess.run(["say", "-v", voice, "-o", f.name, "--file-format=WAVE",
                                "--data-format=LEI16@16000", "Hey Jarvis"])
            if r.returncode:
                print(f"{voice:12s} (voice not installed)")
                continue
            with wave.open(f.name) as w:
                x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        report(voice, np.concatenate([np.zeros(SR, dtype=np.int16), x]))
elif sys.argv[1:] == ["mic"]:
    import sounddevice as sd
    print("Say 'Hey Jarvis' 3 times, about 1 second apart, starting NOW...")
    rec = sd.rec(6 * SR, samplerate=SR, channels=1, dtype="int16")
    sd.wait()
    x = rec[:, 0]
    report("mic", x)
    loud = x.astype(np.float32)
    gain = min(20000 / max(float(np.abs(loud).max()), 1.0), 20.0)
    report("mic (louder)", (loud * gain).clip(-32768, 32767).astype(np.int16))
else:
    print(__doc__)
    