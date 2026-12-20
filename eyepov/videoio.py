"""Video decoding (with the phone's rotation flag applied) and H.264 encoding, both through PyAV."""
from fractions import Fraction

import av
import cv2
import numpy as np


def probe(path):
    """Return basic facts about the first video stream: upright size, fps, frame count, rotation."""
    with av.open(path) as c:
        s = c.streams.video[0]
        rotation = 0
        for f in c.decode(s):
            rotation = int(getattr(f, "rotation", 0) or 0)
            break
        fps = s.average_rate or s.guessed_rate or Fraction(30)
        n = s.frames or 0
        w, h = s.codec_context.width, s.codec_context.height
        model = None
        for k, v in (c.metadata or {}).items():
            if "model" in k.lower():
                model = v
    if rotation % 180:
        w, h = h, w
    return {"width": w, "height": h, "fps": Fraction(fps), "frames": n, "rotation": rotation, "model": model}


def frames(path, rotation=0, start=0, stop=None):
    """Yield (index, upright RGB uint8 frame) for frames start..stop-1."""
    k = (rotation // 90) % 4          # PyAV gives the display rotation counter-clockwise, as np.rot90 does
    with av.open(path) as c:
        s = c.streams.video[0]
        s.codec_context.thread_type = "AUTO"
        for i, f in enumerate(c.decode(s)):
            if i < start:
                continue
            if stop is not None and i >= stop:
                break
            img = f.to_ndarray(format="rgb24")
            if k:
                img = cv2.rotate(img, (None, cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_CLOCKWISE)[k])
            yield i, np.ascontiguousarray(img)


class Writer:
    """Minimal H.264 (yuv420p) MP4 writer."""

    def __init__(self, path, width, height, fps, crf=16, preset="medium"):
        self.c = av.open(path, "w", options={"movflags": "faststart"})
        self.s = self.c.add_stream("libx264", rate=Fraction(fps).limit_denominator(1001))
        self.s.codec_context.width, self.s.codec_context.height = int(width), int(height)
        self.s.codec_context.pix_fmt = "yuv420p"
        self.s.codec_context.options = {"crf": str(crf), "preset": preset}
        self.tb = 1 / Fraction(fps).limit_denominator(1001)
        self.count = 0

    def write(self, rgb, repeat=1):
        rgb = np.ascontiguousarray(rgb)
        for _ in range(repeat):
            fr = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            fr.pts, fr.time_base = self.count, self.tb
            for p in self.s.encode(fr):
                self.c.mux(p)
            self.count += 1

    def close(self):
        for p in self.s.encode():
            self.c.mux(p)
        self.c.close()
