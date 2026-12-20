"""Colour and contrast grading of the eye view.

A corneal reflection is a faint additive layer on a dark, brown, textured iris. Shown as-is it reads as a muddy
brown disc. The grade consists of three operations.
  * stretches luminance between robust low/high percentiles of the visible cornea,
  * removes the iris colour cast - a smooth, local estimate of it, so patches of iris pigment and eyelid skin do
    not turn into colour blotches - and amplifies what colour remains by the same factor as the luminance,
  * boosts local contrast at a regional and a fine scale.
The statistics are smoothed over time so the video does not flicker. Measuring them (cheap) and updating the
running average happen in frame order; applying the grade (the expensive part) can run on any thread.
"""
import cv2
import numpy as np

LUMA = np.array([0.299, 0.587, 0.114], np.float32)


def _blur(x, s):
    return cv2.GaussianBlur(x, (0, 0), s)


def _masked_blur(x, m, s, f=4):
    """Gaussian blur that ignores pixels outside m; for a wide blur it is done at 1/f resolution (much faster)."""
    H, W = m.shape
    xs = cv2.resize(x.astype(np.float32), (W // f, H // f), interpolation=cv2.INTER_AREA)
    ms = cv2.resize(m.astype(np.float32), (W // f, H // f), interpolation=cv2.INTER_AREA)
    num = _blur(xs * ms[..., None], s / f)
    out = num / np.maximum(_blur(ms, s / f), 1e-4)[..., None]
    return cv2.resize(out, (W, H), interpolation=cv2.INTER_LINEAR)


def measure(img, alpha, stats_mask=None):
    """Brightness range and median colour of the visible cornea: [lo, hi, cR, cG, cB], or None."""
    m = alpha > 0.5
    sm = m if stats_mask is None or stats_mask.sum() < 100 else stats_mask
    sub = sm[::3, ::3]
    if sub.sum() < 20:
        return None
    px = img[::3, ::3][sub]
    Y = px @ LUMA
    lo, hi = np.percentile(Y, [1.0, 99.4])
    cm = np.median(px - Y[:, None], axis=0)
    return np.r_[lo, hi, cm]


class Grader:
    def __init__(self, saturation=1.2, contrast=1.0, detail=1.0, gamma=0.9, cast=0.75, smooth=0.15):
        self.sat, self.contrast, self.detail, self.gamma, self.cast, self.k = saturation, contrast, detail, gamma, cast, smooth
        self.state = None

    def update(self, stats):
        """Fold one frame's statistics into the running average (call in frame order). Returns the state to use."""
        if stats is not None:
            self.state = stats if self.state is None else (1 - self.k) * self.state + self.k * stats
        return None if self.state is None else self.state.copy()

    def apply(self, img, alpha, state, background=(16, 20, 26)):
        if state is None:
            return np.full(img.shape, background, np.uint8)
        m = alpha > 0.5
        size = img.shape[0]
        lo, hi, cm = state[0], state[1], state[2:].astype(np.float32)
        Y = img @ LUMA
        C = img - Y[..., None]
        span = max(hi - lo, 0.02)
        L = (Y - lo) / span
        fill = (np.median(Y[::3, ::3][m[::3, ::3]]) - lo) / span if m.any() else 0.5
        Lf = np.where(m, L, fill).astype(np.float32)
        L = L + 0.45 * self.contrast * (Lf - _blur(Lf, 0.03 * size))
        L = L + 0.5 * self.detail * (Lf - _blur(Lf, 0.004 * size + 0.8))
        L = np.clip(L, 0, 1.05) ** self.gamma
        base = _masked_blur(C, m, 0.1 * size) if m.any() else cm
        Cb = C - (self.cast * base + (1 - self.cast) * cm)
        Cn = _blur((Cb / span).astype(np.float32), 0.006 * size + 0.8) * self.sat
        out = np.clip(L[..., None] + Cn, 0, 1) * 255
        a = alpha[..., None]
        return (out * a + np.array(background, np.float32) * (1 - a)).astype(np.uint8)

    def __call__(self, img, alpha, background=(16, 20, 26), stats_mask=None):
        """Measure, update and apply in one go (sequential use)."""
        return self.apply(img, alpha, self.update(measure(img, alpha, stats_mask)), background)
