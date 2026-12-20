"""Two-speed temporal smoothing of the eye views.

Each output frame mixes a short average (Gaussian, sigma ~4 frames) with a long one (sigma ~15 frames, up to
+-30 frames). Brightness takes 60% short / 40% long; colour mostly comes from the long average, so colour noise
settles while edges stay responsive. Neighbouring views are aligned to the current one with dense optical flow
(the eye keeps moving), weighted down where they disagree (so moving things do not ghost), and never taken
across a blink.

The smoother is a sliding buffer: store frames in order; frame t can be made (on any thread) once frame t + lag
is stored.
"""
import threading

import cv2
import numpy as np

LUMA = np.array([0.299, 0.587, 0.114], np.float32)


def _bp(img):
    g = img @ LUMA
    b = cv2.GaussianBlur(g, (0, 0), 1.0) - cv2.GaussianBlur(g, (0, 0), 8.0)
    return np.clip(128 + 40 * b / (b.std() + 1e-6), 0, 255).astype(np.uint8)


class Smoother:
    def __init__(self, fast=4.0, slow=15.0, lag=30, fast_half=8, low=2, luma_fast=0.6, chroma_fast=0.3):
        self.fast, self.slow, self.lag, self.fast_half, self.low = fast, slow, lag, fast_half, low
        self.luma_fast, self.chroma_fast = luma_fast, chroma_fast
        self.buf = {}
        self._local = threading.local()

    @property
    def dis(self):
        if not hasattr(self._local, "dis"):
            self._local.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        return self._local.dis

    def store(self, t, view, valid, seg):
        """Add frame t (frames must be stored in order). Frame t - lag can be made once this returns."""
        h, w = view.shape[:2]
        small = cv2.resize(view, (w // self.low, h // self.low), interpolation=cv2.INTER_AREA)
        self.buf[t] = dict(view=view.astype(np.float16), small=small, bp=_bp(small), valid=valid, seg=seg)

    def evict_before(self, t):
        """Forget frames that no frame >= t can use."""
        for k in [k for k in list(self.buf) if k < t - self.lag]:
            self.buf.pop(k, None)

    def make(self, t):
        """Smoothed view of frame t (thread-safe; needs frames t-lag..t+lag stored, or all that exist)."""
        cur = self.buf[t]
        view = cur["view"].astype(np.float32)
        if not cur["valid"]:
            return view
        H, W = view.shape[:2]
        h, w = cur["small"].shape[:2]
        accF = np.zeros_like(view); wF = np.zeros((H, W, 1), np.float32)
        accS = np.zeros_like(cur["small"]); wS = np.zeros((h, w, 1), np.float32)
        gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
        Gy, Gx = np.mgrid[0:H, 0:W].astype(np.float32)
        ref_small = cur["small"]
        lo, hi = np.percentile(ref_small @ LUMA, [1, 99])
        sig2 = (0.2 * max(hi - lo, 0.01)) ** 2               # agreement scale relative to the view's own contrast
        ref_b = cv2.GaussianBlur(ref_small, (0, 0), 1.5)
        for j in range(t - self.lag, t + self.lag + 1):
            b = self.buf.get(j)
            if b is None:
                continue
            d = j - t
            if abs(d) > self.lag or not b["valid"] or b["seg"] != cur["seg"]:
                continue
            if abs(d) > self.fast_half and d % 3:
                continue                                     # the long average only needs every third frame
            if d == 0:
                fl = np.zeros((h, w, 2), np.float32)
            else:
                fl = self.dis.calc(cur["bp"], b["bp"], None)
                fl = cv2.GaussianBlur(fl, (0, 0), 3.0)
            ws = np.exp(-0.5 * (d / self.slow) ** 2)
            sm = cv2.remap(b["small"], gx + fl[..., 0], gy + fl[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            err = cv2.GaussianBlur(((cv2.GaussianBlur(sm, (0, 0), 1.5) - ref_b) ** 2).sum(-1), (0, 0), 3)
            agree = np.exp(-err / (2 * sig2))[..., None].astype(np.float32)
            accS += ws * agree * sm; wS += ws * agree
            if abs(d) <= self.fast_half:
                wf = np.exp(-0.5 * (d / self.fast) ** 2)
                up = cv2.resize(fl, (W, H), interpolation=cv2.INTER_LINEAR) * self.low
                a_up = cv2.resize(agree, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
                fv = view if d == 0 else cv2.remap(b["view"].astype(np.float32), Gx + up[..., 0], Gy + up[..., 1],
                                                   cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                accF += wf * a_up * fv; wF += wf * a_up
        fast = accF / np.maximum(wF, 1e-6)
        slow = cv2.resize(accS / np.maximum(wS, 1e-6), (W, H), interpolation=cv2.INTER_CUBIC)
        Yf, Ys = fast @ LUMA, slow @ LUMA
        Cf, Cs = fast - Yf[..., None], slow - Ys[..., None]
        Y = self.luma_fast * Yf + (1 - self.luma_fast) * Ys
        C = self.chroma_fast * Cf + (1 - self.chroma_fast) * Cs
        return Y[..., None] + C


class Stabilizer(Smoother):
    """Sparse second pass on the small projection, after motion-compensated fusion.

    Flow is estimated on the half-sized view. Only a handful of distinct time
    offsets are needed because these tiles are already individually denoised.
    """
    def __init__(self, projector, fast, lag):
        super().__init__(fast=fast, lag=lag)
        y, x = np.indices((projector.h, projector.w), dtype=np.float32)
        self.grid = cv2.merge((x, y))
        self.steps = sorted({min(lag, d) for d in (1, 3, 6)}-{0})

    def store(self, t, view, valid, seg):
        small = cv2.resize(view, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
        self.buf[t] = (view, _bp(small), valid, seg)

    def make(self, t):
        view, edges, valid, seg = self.buf[t]
        if not valid or not self.steps:
            return view
        h, w = view.shape[:2]
        ref = cv2.GaussianBlur(cv2.cvtColor(view, cv2.COLOR_RGB2GRAY), (0, 0), 1.6)
        total = view.copy()
        weights = np.ones((h, w), np.float32)
        for d in self.steps:
            wt = float(np.exp(-.5*(d/self.fast)**2))
            for j in (t-d, t+d):
                item = self.buf.get(j)
                if item is None or not item[2] or item[3] != seg:
                    continue
                flow = self.dis.calc(edges, item[1], None)
                warp = self.grid + 2.*cv2.resize(cv2.GaussianBlur(flow, (0, 0), 1.6), (w, h))
                warped = cv2.remap(item[0], warp, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                y = cv2.GaussianBlur(cv2.cvtColor(warped, cv2.COLOR_RGB2GRAY), (0, 0), 1.6)
                err = cv2.GaussianBlur((y-ref)**2, (0, 0), 2.)
                a = wt/(1.+err/.0015)
                weights += a
                total += cv2.multiply(warped, cv2.merge((a, a, a)))
        return cv2.divide(total, cv2.merge((weights, weights, weights)))
