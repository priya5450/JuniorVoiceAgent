import os
import time

import numpy as np


class WakeDetector:
    """Thin openWakeWord adapter. Standby feeds 1280-sample (80 ms) chunks."""

    def __init__(self, threshold=None, cooldown_s=1.5):
        try:
            from openwakeword.model import Model
        except ImportError as exc:
            raise RuntimeError(
                "openWakeWord is not installed. Install openwakeword and "
                "onnxruntime, then restart Junior."
            ) from exc

        import openwakeword
        import openwakeword.utils

        resources = os.path.join(
            os.path.dirname(openwakeword.__file__), "resources", "models"
        )
        required = [
            "embedding_model.onnx",
            "melspectrogram.onnx",
            "hey_jarvis_v0.1.onnx",
        ]
        missing = [name for name in required if not os.path.isfile(os.path.join(resources, name))]
        if missing:
            openwakeword.utils.download_models(model_names=["hey_jarvis"])

        still_missing = [name for name in required if not os.path.isfile(os.path.join(resources, name))]
        if still_missing:
            raise RuntimeError(
                "openWakeWord models are missing after download: "
                + ", ".join(still_missing)
            )

        self.threshold = float(
            threshold if threshold is not None
            else os.environ.get("WAKE_THRESHOLD", "0.35")
        )
        print(f"[wake: Hey Jarvis threshold={self.threshold:.3f}]")
        self.cooldown_s = cooldown_s
        self.model_name = "hey_jarvis"
        self._last_debug_s = 0.0
        self._peak = 0.0
        self._peak_rms = 0.0
        try:
            self.model = Model(wakeword_models=[self.model_name],
                               inference_framework="onnx")
        except TypeError:
            self.model = Model(wakeword_models=[self.model_name])
        self._cooldown_until = 0.0

    def score(self, samples):
        samples = np.asarray(samples, dtype=np.int16).reshape(-1)
        if len(samples) != 1280:
            raise ValueError("openWakeWord expects 1280 samples (80 ms at 16 kHz)")
        predictions = self.model.predict(samples)
        if not isinstance(predictions, dict):
            raise RuntimeError("Unexpected openWakeWord prediction result")

        matching = [
            score for name, score in predictions.items()
            if "jarvis" in name.lower() or "wake" in name.lower()
        ]
        if matching:
            score = float(max(matching))
        else:
            score = float(max(predictions.values(), default=0.0))

        # ---- debug: remember the best score and loudest level since the last print
        rms = float(np.sqrt(np.mean(samples.astype(np.float32) ** 2)))
        self._peak = max(self._peak, score)
        self._peak_rms = max(self._peak_rms, rms)
        if os.environ.get("WAKE_DEBUG"):
            now = time.monotonic()
            if score >= 0.05 or now - self._last_debug_s >= 1.0:
                print(f"[wake peak={self._peak:.3f} now={score:.3f} rms_peak={self._peak_rms:.0f}]")
                self._peak = 0.0
                self._peak_rms = 0.0
                self._last_debug_s = now
        return score

    def reset(self):
        """Flush the model's audio history. Model.reset() alone only clears the
        prediction buffer, so the old 'Hey Jarvis' would still sit in the
        feature window and re-trigger when listening resumes."""
        silence = np.zeros(1280, dtype=np.int16)
        for _ in range(30):                      # ~2.4 s of silence
            self.model.predict(silence)
        self.model.reset()
        self._cooldown_until = time.monotonic() + 0.5

    def detect(self, samples, now):
        score = self.score(samples)
        if now < self._cooldown_until:
            return False
        if score >= self.threshold:
            self._cooldown_until = now + self.cooldown_s
            return True
        return False
