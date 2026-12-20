"""Follow both eyes through the video and keep a generous crop of each cornea per frame.

Coarse tracking: normalized template matching of the whole eye region on a reduced frame, with a small bank of
templates added at confident moments (copes with gaze changes). Fine: limbus circle fit at full resolution.
The fitted iris centre is smoothed against the coarse track, the radius with a long running median, and frames
where the eye is closed or the fit fails are flagged so they are not fused.
"""
import cv2
import numpy as np

from .iris import fit_limbus


def _running_median(x, valid, half):
    out = np.empty_like(x)
    idx = np.nonzero(valid)[0]
    for t in range(len(x)):
        sel = idx[(idx >= t - half) & (idx <= t + half)]
        if len(sel) == 0:
            sel = idx[np.argsort(np.abs(idx - t))[:3]]
        out[t] = np.median(x[sel], axis=0)
    return out


class EyeTrack:
    def __init__(self, name, cx, cy, r):
        self.name = name
        self.r0 = r
        self.half = int(np.ceil(1.8 * r)) + 4            # stored crop half-size (full-res pixels)
        self.track = np.array([cx, cy], float)            # coarse track position (eye-region centre)
        self.vel = np.zeros(2)
        self.tmpls = []
        self.last_add = -999
        self.crops, self.origins, self.rows = [], [], []

    # -- per frame -----------------------------------------------------------------------------------------
    def _template(self, small, ds):
        th = int(round(2.0 * self.r0 * ds))
        x, y = self.track * ds
        x, y = int(round(x)), int(round(y))
        t = small[y - th:y + th, x - th:x + th]
        return t.copy() if t.shape == (2 * th, 2 * th) else None

    def step(self, i, rgb, gray, small, ds):
        H, W = gray.shape
        th = int(round(2.0 * self.r0 * ds))
        score = 1.0
        if not self.tmpls:
            t = self._template(small, ds)
            if t is not None:
                self.tmpls.append(t); self.last_add = i
        else:
            pred = (self.track + 0.6 * self.vel) * ds
            sr = int(round(1.6 * self.r0 * ds)) + 2
            x0, y0 = int(max(pred[0] - th - sr, 0)), int(max(pred[1] - th - sr, 0))
            x1, y1 = int(min(pred[0] + th + sr, small.shape[1])), int(min(pred[1] + th + sr, small.shape[0]))
            win = small[y0:y1, x0:x1]
            best = (-2, 0, 0)
            if win.shape[0] > 2 * th and win.shape[1] > 2 * th:
                for tm in self.tmpls:
                    m = cv2.matchTemplate(win, tm, cv2.TM_CCOEFF_NORMED)
                    _, v, _, (u, w) = cv2.minMaxLoc(m)
                    if v > best[0]:
                        dx = dy = 0.0
                        if 0 < u < m.shape[1] - 1 and 0 < w < m.shape[0] - 1:
                            a, b, c = m[w, u - 1:u + 2]; den = a - 2 * b + c
                            dx = 0.5 * (a - c) / den if den < 0 else 0.0
                            a, b, c = m[w - 1:w + 2, u]; den = a - 2 * b + c
                            dy = 0.5 * (a - c) / den if den < 0 else 0.0
                        best = (v, x0 + u + dx + th, y0 + w + dy + th)
            score = best[0]
            if score > 0.35:
                new = np.array([best[1], best[2]]) / ds
                self.vel = 0.5 * self.vel + 0.5 * (new - self.track)
                self.track = new
            if score > 0.8 and i - self.last_add > 30 and len(self.tmpls) < 10:
                t = self._template(small, ds)
                if t is not None:
                    self.tmpls.append(t); self.last_add = i
        # fine: limbus
        guess = self.track.copy()
        if self.rows and self.rows[-1][6] > 0:
            off = np.array(self.rows[-1][2:4]) - np.array(self.rows[-1][0:2])
            if np.linalg.norm(off) < 0.6 * self.r0:
                guess = self.track + off
        fit = fit_limbus(gray, guess[0], guess[1], self.r0)
        if fit is None:
            fx, fy, fr, q = guess[0], guess[1], self.r0, 0.0
        else:
            fx, fy, fr, q = fit
        # store crop around the coarse track
        ox, oy = int(round(self.track[0])) - self.half, int(round(self.track[1])) - self.half
        crop = np.zeros((2 * self.half, 2 * self.half, 3), np.uint8)
        sx0, sy0 = max(ox, 0), max(oy, 0)
        sx1, sy1 = min(ox + 2 * self.half, W), min(oy + 2 * self.half, H)
        if sx1 > sx0 and sy1 > sy0:
            crop[sy0 - oy:sy1 - oy, sx0 - ox:sx1 - ox] = rgb[sy0:sy1, sx0:sx1]
        dark = 255.0
        g = gray[int(max(fy - 0.5 * fr, 0)):int(fy + 0.5 * fr), int(max(fx - 0.5 * fr, 0)):int(fx + 0.5 * fr)]
        if g.size:
            dark = float(np.median(g))
        self.crops.append(crop)
        self.origins.append((ox, oy))
        self.rows.append([self.track[0], self.track[1], fx, fy, fr, score, q, dark])

    # -- after the pass ------------------------------------------------------------------------------------
    def finish(self):
        rows = np.array(self.rows, float)
        self.crops = np.stack(self.crops)
        self.origins = np.array(self.origins, float)
        trk, fit, r, score, q, dark = rows[:, 0:2], rows[:, 2:4], rows[:, 4], rows[:, 5], rows[:, 6], rows[:, 7]
        rmed = np.median(r[q > 0.3]) if (q > 0.3).sum() > 5 else self.r0
        dmed = np.median(dark); dmad = np.median(np.abs(dark - dmed)) + 1.0
        valid = (score > 0.45) & (q > 0.3) & (np.abs(r / rmed - 1) < 0.12) & (dark < dmed + 6 * dmad + 8)
        # frames next to a rejected frame are often half-blinks: drop them too
        strict = valid.copy()
        bad = ~valid
        valid &= ~(np.r_[False, bad[:-1]] | np.r_[bad[1:], False])
        if valid.sum() < 3:
            valid = strict
        # Keep an all-failed eye marked invalid. A finite fallback grid allows
        # the other eye to be rendered, without inventing a valid frame.
        offs = _running_median(fit - trk, valid, 4) if valid.any() else np.zeros_like(trk)
        self.center = trk + offs                               # full-frame iris centre
        self.radius = _running_median(r, valid, 15) if valid.any() else np.full(len(r), self.r0)
        self.r_ref = float(np.median(self.radius[valid])) if valid.any() else float(self.r0)
        self.valid = valid
        self.score, self.quality = score, q
        # sharpness of the cornea in each frame (band-pass energy) for weighting
        sh = []
        for t in range(len(self.crops)):
            c = self.center[t] - self.origins[t]
            rr = int(0.8 * self.radius[t])
            g = cv2.cvtColor(self.crops[t], cv2.COLOR_RGB2GRAY).astype(np.float32)
            p = g[int(c[1]) - rr:int(c[1]) + rr, int(c[0]) - rr:int(c[0]) + rr]
            sh.append(cv2.Laplacian(cv2.GaussianBlur(p, (0, 0), 0.8), cv2.CV_32F).var() if p.size else 0.0)
        self.sharp = np.array(sh)
        return self
