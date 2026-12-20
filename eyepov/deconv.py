"""Optional Richardson-Lucy deconvolution of luminance.

The bundled kernel is an empirical estimate from a reflected phone screen
after classic fusion at scale 3, sharpening 3 and denoising 4. It describes
one setup. Deconvolution can amplify both noise and fine edges.
"""
import os

import cv2
import numpy as np

BUNDLED = os.path.join(os.path.dirname(__file__), "data", "cornea_kernel.npz")
_Y = np.array([0.299, 0.587, 0.114], np.float32)


class Deconvolver:
    def __init__(self, path=None, iterations=10, scale=3):
        with np.load(path or BUNDLED, allow_pickle=False) as d:
            k = d["kernel"].astype(np.float32)
            ks = int(d["scale"]) if "scale" in d else 3
        if scale != ks:                                   # kernel is in enhancement-grid pixels: resample
            n = max(3, int(round(k.shape[0] * scale / ks)) | 1)
            k = cv2.resize(k, (n, n), interpolation=cv2.INTER_AREA if n < k.shape[0] else cv2.INTER_CUBIC)
            k = np.clip(k, 0, None)
        self.k = k / k.sum()
        self.iterations = iterations
        self._otf = {}

    def _spectra(self, shape):
        if shape not in self._otf:
            H, W = shape
            K = self.k.shape[0]
            pad = np.zeros((H, W), np.float32)
            pad[:K, :K] = self.k
            pad = np.roll(pad, (-(K // 2), -(K // 2)), axis=(0, 1))   # centre the kernel at the origin
            f = cv2.dft(pad, flags=cv2.DFT_COMPLEX_OUTPUT)
            fc = f.copy(); fc[..., 1] *= -1                           # conjugate = flipped kernel
            self._otf[shape] = (f, fc)
        return self._otf[shape]

    @staticmethod
    def _conv(x, f):
        X = cv2.dft(x, flags=cv2.DFT_COMPLEX_OUTPUT)
        return cv2.idft(cv2.mulSpectrums(X, f, 0), flags=cv2.DFT_REAL_OUTPUT | cv2.DFT_SCALE)

    def __call__(self, hr):
        """Deconvolve the luminance of a float RGB image; returns float32 in the input's range."""
        hr = hr.astype(np.float32)
        top = float(hr.max()) if hr.size else 1.0
        y = hr @ _Y
        h, w = y.shape
        m = self.k.shape[0]
        H, W = cv2.getOptimalDFTSize(h + 2 * m), cv2.getOptimalDFTSize(w + 2 * m)
        img = cv2.copyMakeBorder(np.clip(y, 1e-3, None), m, H - h - m, m, W - w - m, cv2.BORDER_REFLECT)
        f, fc = self._spectra((H, W))
        est = img.copy()
        for _ in range(self.iterations):        # the kernel was fitted as a correlation: forward = correlate
            est *= self._conv(img / np.maximum(self._conv(est, fc), 1e-4), f)
        yr = est[m:m + h, m:m + w]
        return np.clip(hr + (yr - y)[..., None], 0, top)
