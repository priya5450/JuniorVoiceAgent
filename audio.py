import queue
import threading

import numpy as np
import sounddevice as sd


SAMPLE_RATE = 16000
BLOCK_SIZE = 480  # 30 ms


class MicrophoneStream:
    def __init__(self, sample_rate=SAMPLE_RATE, block_size=BLOCK_SIZE):
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.queue = queue.Queue(maxsize=300)
        self.paused = False
        self._lock = threading.Lock()
        self.stream = None

    def start(self):
        if self.stream is not None:
            return

        def callback(indata, frames, _time, status):
            del frames
            if status:
                print(f"[audio status: {status}]")
            if self.paused:
                return
            block = np.array(indata[:, 0], dtype=np.int16, copy=True)
            try:
                self.queue.put_nowait(block)
            except queue.Full:
                try:
                    self.queue.get_nowait()
                    self.queue.put_nowait(block)
                except queue.Empty:
                    pass

        try:
            self.stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="int16",
                blocksize=self.block_size,
                callback=callback,
                latency="high",
            )
            self.stream.start()
            print(f"[audio: mic stream started at {self.sample_rate} Hz]")
        except Exception as exc:
            self.stream = None
            raise RuntimeError(f"Could not start microphone stream: {exc}") from exc

    def stop(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None

    def read(self, timeout=1.0):
        return self.queue.get(timeout=timeout)

    def flush(self):
        while True:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                return

    def pause(self):
        with self._lock:
            self.paused = True
        self.flush()

    def resume(self):
        self.flush()
        with self._lock:
            self.paused = False


microphone = MicrophoneStream()


def start():
    microphone.start()


def read(timeout=1.0):
    return microphone.read(timeout=timeout)


def flush():
    microphone.flush()


def pause():
    microphone.pause()


def resume():
    microphone.resume()


def stop():
    microphone.stop()
