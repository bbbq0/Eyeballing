"""Sparse, robust multi-frame fusion before corneal projection."""
import math

import cv2
import numpy as np

from .enhance import Enhancer, _blur
from .phone import correct, gray


class Burst(Enhancer):
    """Work on eye-sized tiles. Each source is sampled directly onto the fusion grid."""

    def __init__(self, tr, options, roi, smooth=True):
        super().__init__(tr, options.scale, options.window, roi, options.sharpen, options.denoise, options.median)
        self.filters = [({}, None, 0.)]*len(tr.valid)
        self.fast = options.smooth_fast
        self.slow = options.smooth_slow
        self.long = options.smooth_window if smooth and options.smooth else 0
        self.reach = max(self.K, self.long)
        self.seg = np.cumsum(~tr.valid)   # never cross even a one-frame tracking gap
        self.displacements = []
        if self.K:
            self.displacements.extend(sorted({1, min(2, self.K), max(1, round(.65*self.K)), self.K}))
        if self.long > self.K:
            self.displacements.extend(sorted({max(self.K+1, round(self.long/2)), self.long}))
        self.taper2d = self.taper[..., 0]
        self.keep = self.reach

    def set_filters(self, edges, models, fps):
        # Blend adjacent corrections just around the boundary to avoid a visible step.
        for i, (lo, hi) in enumerate(zip(edges, edges[1:])):
            self.filters[lo:hi] = [(models[i], None, 0.)]*(hi-lo)
        fade = max(1, round(.15*fps))
        for k, b in enumerate(edges[1:-1]):
            half = min(fade, (b-edges[k])//2, (edges[k+2]-b)//2)
            for t in range(b-half, b+half):
                if self.seg[t] == self.seg[b-1] == self.seg[b]:
                    self.filters[t] = (models[k], models[k+1], (t-b+half+.5)/(2*half))

    def _restore(self, hr, model):
        if self.rl_iter and not model.get("amount"):
            y = gray(hr)
            high = y-_blur(y, .68*self.S)
            hr = hr + np.clip(high*min(.7, .14*self.rl_iter), -.035, .035)[..., None]
        return correct(hr, model, self.S)

    @property
    def dis(self):
        if not hasattr(self._local, "dis"):
            self._local.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        return self._local.dis

    def release_before(self, t):
        for k in list(self._roi):
            if k < t-self.keep:
                self._roi.pop(k, None)
                self._bp.pop(k, None)

    def _sample(self, j, flow=None):
        if flow is None and self.S == 1:
            return self.native(j)
        u, v = self.UH, self.VH
        if flow is not None:
            if self.S != 1:
                flow = cv2.resize(flow, (self.n, self.n), interpolation=cv2.INTER_LINEAR)
            u, v = u+flow[..., 0], v+flow[..., 1]
        mx, my = self._map(j, u, v)
        return cv2.remap(self.tr.crops[j].astype(np.float32)/255, mx, my, cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_REFLECT)

    def frame(self, t):
        tr, n = self.tr, self.n
        ref = self._sample(t)
        if not tr.valid[t]:
            return ref, 0, t
        orig = self.native(t)
        reference = _blur(gray(orig), .65)
        total = ref.copy()
        weight = np.ones((n, n), np.float32)
        nearest = []
        used = 1
        for d in self.displacements:
            long = d > self.K
            temporal = (.9 * math.exp(-.5*(d/self.slow)**2) if long else
                        math.exp(-.5*(d/self.fast)**2) if self.long else 1./(1.+.15*d))
            for j in (t-d, t+d):
                if not (0 <= j < len(tr.valid) and tr.valid[j] and self.seg[j] == self.seg[t]):
                    continue
                self.native(j)
                if min(self._bp[t].shape) < 16:
                    continue
                flow = self.dis.calc(self._bp[t], self._bp[j], None)
                flow = _blur(flow, 1.4)*self.taper
                np.clip(flow, -.25*self.r, .25*self.r, out=flow)
                f = self._sample(j, flow)
                obs = gray(f)
                if self.S > 1:
                    obs = cv2.resize(obs, reference.shape[::-1], interpolation=cv2.INTER_AREA)
                err = cv2.GaussianBlur((_blur(obs, .65)-reference)**2, (0, 0), 1.)
                # Suppress misaligned edges and occlusions locally. A bad distant frame
                # cannot dilute a good current frame just because it was sharp elsewhere.
                q = float(np.clip(tr.sharp[j]/max(tr.sharp[t], 1.e-8), .18, 1.7))
                w = (temporal*q)/(1.+err/(.001 if long else .002))
                if self.S > 1:
                    w = cv2.resize(w, (n, n))
                total += cv2.multiply(f, cv2.merge((w, w, w)))
                weight += w
                if d == 1 and self.median:
                    nearest.append(f)
                used += 1
        hr = cv2.divide(total, cv2.merge((weight, weight, weight)))
        if len(nearest) == 2:
            a, b = nearest
            mid = cv2.max(cv2.min(a, b), cv2.min(ref, cv2.max(a, b)))
            hr = cv2.addWeighted(hr, 1.-self.median, mid, self.median, 0)
        if self.denoise:
            ycc = cv2.cvtColor(hr, cv2.COLOR_RGB2YCrCb)
            ycc[..., 0] = cv2.bilateralFilter(ycc[..., 0], 5, self.denoise/140., self.S*.85)
            ycc[..., 1:] = _blur(ycc[..., 1:], .6*self.S)
            hr = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)
        model, nxt, mix = self.filters[t]
        out = self._restore(hr, model)
        if nxt and (model.get("applied") or nxt.get("applied")):
            out = cv2.addWeighted(out, 1.-mix, self._restore(hr, nxt), mix, 0.)
        return np.clip(out, 0., 1.), used, t
