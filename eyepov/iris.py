"""Locating eyes and fitting the iris boundary (limbus).

* find_eyes: Haar eye detector on a reduced frame, then the pair that looks most like two eyes.
* locate_iris: Daugman-style integro-differential search (darker disc inside a brighter ring)
  on the lateral arcs, which eyelids rarely cover.
* fit_limbus: sub-pixel circle fit to the dark-to-bright edge along lateral rays.
"""
import cv2
import numpy as np

LATERAL = np.deg2rad(np.r_[np.arange(-50, 51, 2.5), np.arange(130, 231, 2.5)])


def _gray(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb


def find_eyes(rgb):
    """Return two eye boxes (x, y, w, h) in full-frame coordinates, image-left first, or None."""
    g = _gray(rgb)
    H, W = g.shape
    scale = 720.0 / max(H, W)
    small = cv2.equalizeHist(cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
    if not hasattr(cv2, "CascadeClassifier"):
        raise RuntimeError("this OpenCV build has no Haar detector: install opencv-contrib-python-headless, "
                           "or pass --eyes")
    casc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
    face = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    m = max(small.shape)
    cands = []
    for mn in (4, 3, 2):
        boxes = casc.detectMultiScale(small, 1.05, mn, minSize=(int(0.035 * m),) * 2, maxSize=(int(0.4 * m),) * 2)
        cands = [tuple(int(v) for v in b) for b in boxes]
        if len(cands) >= 2:
            break
    faces = face.detectMultiScale(small, 1.1, 5, minSize=(int(0.2 * m),) * 2)
    best, best_s = None, -1e9
    for i in range(len(cands)):
        for j in range(i + 1, len(cands)):
            a, b = cands[i], cands[j]
            wa, wb = a[2], b[2]
            ca = np.array([a[0] + wa / 2, a[1] + a[3] / 2]); cb = np.array([b[0] + wb / 2, b[1] + b[3] / 2])
            d = np.linalg.norm(ca - cb); wm = (wa + wb) / 2
            if not (1.3 * wm < d < 6 * wm) or max(wa, wb) / min(wa, wb) > 1.7:
                continue
            s = wm - 2.0 * abs(ca[1] - cb[1]) / max(d, 1) * wm - 0.3 * abs(wa - wb)
            if len(faces):
                fx, fy, fw, fh = max(faces, key=lambda f: f[2])
                inside = all(fx <= c[0] <= fx + fw and fy <= c[1] <= fy + 0.65 * fh for c in (ca, cb))
                s += 0.5 * wm if inside else 0
            if s > best_s:
                best, best_s = (a, b), s
    if best is None:
        return None
    out = [tuple(int(round(v / scale)) for v in b) for b in best]
    return sorted(out, key=lambda b: b[0])



def plausible_pair(fits):
    """Reject inconsistent automatic detections before starting the tracker.

    Use deliberately broad bounds for perspective and uncertain limbus fits.
    Manual seeds bypass this heuristic.
    """
    (x1, y1, r1), (x2, y2, r2) = fits
    distance = np.hypot(x2 - x1, y2 - y1)
    radius = (r1 + r2) / 2
    return (min(r1, r2) > 0 and max(r1, r2) <= 1.75 * min(r1, r2)
            and 5 * radius <= distance <= 17 * radius
            and abs(y2 - y1) < .45 * distance)


def locate_iris(g, cx, cy, half):
    """Search a (2*half)^2 window around (cx, cy) for the iris: returns (x, y, r) in full-frame pixels."""
    g = _gray(g).astype(np.float32)
    H, W = g.shape
    x0, y0 = int(max(cx - half, 0)), int(max(cy - half, 0))
    x1, y1 = int(min(cx + half, W)), int(min(cy + half, H))
    crop = g[y0:y1, x0:x1]
    s = 120.0 / max(crop.shape)
    sm = cv2.GaussianBlur(cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), (0, 0), 1.2)
    h, w = sm.shape
    rs = np.arange(0.07, 0.30, 0.01) * max(h, w)
    ys, xs = np.mgrid[int(0.2 * h):int(0.8 * h):2, int(0.2 * w):int(0.8 * w):2]
    xs, ys = xs.ravel().astype(np.float32), ys.ravel().astype(np.float32)
    ca, sa = np.cos(LATERAL).astype(np.float32), np.sin(LATERAL).astype(np.float32)
    prof = np.empty((len(xs), len(rs)), np.float32)
    for k, r in enumerate(rs):
        X = (xs[:, None] + r * ca[None]).astype(np.float32)
        Y = (ys[:, None] + r * sa[None]).astype(np.float32)
        prof[:, k] = cv2.remap(sm, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).mean(1)
    dr = np.diff(prof, axis=1)                                   # outward brightening at the limbus
    dr = cv2.GaussianBlur(dr, (1, 3), 0.8) if dr.shape[1] >= 3 else dr
    inner = np.stack([prof[:, :k + 1].mean(1) for k in range(len(rs) - 1)], 1)
    score = dr - 0.15 * (inner - inner.min())                    # prefer a dark disc
    i, k = np.unravel_index(np.argmax(score), score.shape)
    x, y, r = xs[i] / s + x0, ys[i] / s + y0, (rs[k] + 0.5 * (rs[1] - rs[0])) / s
    for _ in range(3):
        res = fit_limbus(g, x, y, r)
        if res is None:
            break
        x, y, r, q = res
    return float(x), float(y), float(r)


def fit_limbus(g, cx, cy, r0, lo=0.75, hi=1.3, max_dev=0.2):
    """Fit the iris boundary circle near (cx, cy, r0). Returns (cx, cy, r, inlier_fraction) or None."""
    g = _gray(g)
    H, W = g.shape
    pad = int(hi * r0) + 6
    x0, y0 = int(max(cx - pad, 0)), int(max(cy - pad, 0))
    crop = g[y0:int(min(cy + pad, H)), x0:int(min(cx + pad, W))].astype(np.float32)
    if crop.size == 0:
        return None
    crop = cv2.GaussianBlur(crop, (0, 0), max(1.0, r0 / 60))
    rs = np.arange(lo * r0, hi * r0, 0.5, dtype=np.float32)
    X = (cx - x0) + rs[None] * np.cos(LATERAL)[:, None].astype(np.float32)
    Y = (cy - y0) + rs[None] * np.sin(LATERAL)[:, None].astype(np.float32)
    prof = cv2.remap(crop, X.astype(np.float32), Y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    d = np.gradient(cv2.GaussianBlur(prof, (5, 1), 1.0), axis=1)
    k = np.argmax(d, axis=1)
    strength = d[np.arange(len(k)), k]
    ok = strength > max(1.0, 0.35 * np.median(strength))
    if ok.sum() < 8:
        return None
    pts = np.c_[X[np.arange(len(k)), k], Y[np.arange(len(k)), k]][ok] + [x0, y0]
    n0 = len(LATERAL)
    for _ in range(3):
        A = np.c_[2 * pts, np.ones(len(pts))]
        sol = np.linalg.lstsq(A, (pts ** 2).sum(1), rcond=None)[0]
        ccx, ccy = sol[0], sol[1]
        r = np.sqrt(max(sol[2] + ccx ** 2 + ccy ** 2, 1e-6))
        res = np.abs(np.hypot(pts[:, 0] - ccx, pts[:, 1] - ccy) - r)
        keep = res < max(2.5 * np.median(res), 0.02 * r0 + 0.5)
        if keep.sum() < 8:
            return None
        pts = pts[keep]
    if abs(r / r0 - 1) > max_dev or np.hypot(ccx - cx, ccy - cy) > 0.5 * r0:
        return None
    return float(ccx), float(ccy), float(r), len(pts) / n0
