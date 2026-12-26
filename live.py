import os
import signal
import subprocess
from threading import Condition, Thread
from time import monotonic

import av


class Live:
    """持续解码，只保留最近一帧，不落盘录像。"""

    def __init__(self, adb):
        self.ready = Condition()
        self.frame = None
        self.closed = False
        self.process = subprocess.Popen(
            adb
            + [
                "exec-out",
                "screenrecord",
                "--output-format=h264",
                "--bit-rate",
                "16M",
                "--time-limit",
                "0",
                "-",
            ],
            stdout=subprocess.PIPE,
            start_new_session=True,
        )
        self.reader = Thread(target=self.read, daemon=True)
        self.reader.start()

    def read(self):
        codec = av.CodecContext.create("h264", "r")
        codec.thread_count = 1
        try:
            while data := self.process.stdout.read1(262144):
                for packet in codec.parse(data):
                    for frame in codec.decode(packet):
                        with self.ready:
                            self.frame = frame
                            self.ready.notify_all()
        except (av.FFmpegError, OSError):
            pass
        finally:
            with self.ready:
                self.closed = True
                self.ready.notify_all()

    def next(self, stop):
        limit = monotonic() + 1.6
        with self.ready:
            old = self.frame
            while self.frame is old and not self.closed and monotonic() < limit:
                if stop.is_set():
                    raise InterruptedError("已停止")
                self.ready.wait(0.08)
            if self.closed or self.frame is old:
                return None
            frame = self.frame
        return frame.to_ndarray(format="bgr24")

    def close(self):
        if self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        self.process.wait(timeout=2)
        self.reader.join(timeout=2)
        self.process.stdout.close()
