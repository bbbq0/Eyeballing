"""Experimental separation of diffuse iris appearance and corneal highlights.

All arrays are RGB in [0, 1]. Approximate sRGB transfer is assumed. Estimate
one background in registered iris coordinates, independently for each eye.
See docs/separation.md for the assumptions, controls and failure cases.
"""
from dataclasses import dataclass

import cv2
import numpy as np


def linear(x):
    t = np.clip(x, 0., 1.).astype(np.float32)
    return np.where(t <= .04045, t / 12.92, ((t + .055) / 1.055)**2.4)


def encode(x):
    t = np.clip(x, 0., 1.).astype(np.float32)
    return np.where(t <= .0031308, 12.92 * t, 1.055 * t**(1. / 2.4) - .055)


def _gray(x):
    return cv2.cvtColor(x.astype(np.float32), cv2.COLOR_RGB2GRAY)


def _blur(x, s):
    return cv2.GaussianBlur(x, (0, 0), s)


def _weight(v):
    x = np.clip(v, 0., 1.)
    return x * x * (3. - 2. * x)


R = 100
SIDE = 224
C = (SIDE - 1) / 2.
Y, X = np.indices((SIDE, SIDE), dtype=np.float32) - C
DIST = np.hypot(X, Y)


def normalize(image, radius):
    """Sample the tracked iris on a standardized grid with a small margin."""
    h, w = image.shape[:2]
    scale = float(radius) / R
    if scale > 1.3:
        image = _blur(image, .44 * scale)
    return cv2.remap(image, X * scale + (w-1)/2, Y * scale + (h-1)/2,
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def _pupil(gray):
    # Score circular dark-to-light transitions, capping bright sources so
    # a single glint cannot win. Require support on both lateral arcs.
    xy = np.arange(-16, 17, 2, dtype=np.float32)
    dy, dx = (u.reshape(-1, 1, 1) for u in np.meshgrid(xy, xy))
    a = np.linspace(-.98, 1.08, 24, dtype=np.float32)
    cos = np.r_[np.cos(a), -np.cos(a)]
    sin = np.tile(np.sin(a), 2)
    radii = np.arange(8, 66, dtype=np.float32)[None, :, None]
    u = (dx + C + radii * cos).reshape(-1, len(cos))
    v = (dy + C + radii * sin).reshape(-1, len(cos))
    vals = cv2.remap(_blur(gray, 1.4), u, v, cv2.INTER_LINEAR).reshape(len(dx), -1, len(cos))
    dif = vals[:, 10:] - vals[:, :-10]
    arc = np.clip(dif, -.06, .105).reshape(len(dx), -1, 2, len(a)).mean(-1)
    score = .65 * arc.min(-1) + .35 * arc.mean(-1)
    score -= ((dx**2 + dy**2).reshape(-1, 1)) * .000017
    i, j = np.unravel_index(score.argmax(), score.shape)
    return (float(dx[i, 0, 0]), float(dy[i, 0, 0]), float(j+13),
            float(score[i, j]), float((dif[i, j] > .023).mean()))


@dataclass
class Layer:
    background: np.ndarray | None
    report: dict

    def subtract(self, image, radius):
        """Return the reflection estimate on the input grid. No inpainting."""
        if self.background is None:
            return image
        h, w = image.shape[:2]
        scale = R / float(radius)
        transform = np.float32([[scale, 0, C-scale*(w-1)/2],
                                [0, scale, C-scale*(h-1)/2]])
        b = cv2.warpAffine(self.background, transform, (w, h),
                           flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        # Stabilize chroma where the residual is small relative to the
        # subtraction. Independent channel clipping creates spurious colors.
        obs = linear(image)
        delta = obs - .968*b
        y = _gray(delta)
        bg = _gray(b)
        luma = np.maximum(.012*_gray(obs), y)
        weight = luma / np.maximum(luma + .45*bg, 1e-7)
        out = luma[:, :, None] + weight[:, :, None]*(delta-y[:, :, None])
        return np.where((bg > 0)[:, :, None], encode(out), image)


def _uncertain(lo, info, reason):
    # A dark iris may have no identifiable pupil boundary. Estimate only
    # low-frequency shading, using the lower envelope of multiple frames.
    # No pupil circle or fine iris texture is inferred in this branch.
    sector = (DIST < 76) & (np.abs(Y) < 48)
    L = _gray(lo)
    dark, mid, high = np.quantile(L[sector], [.12, .50, .95])
    if info["samples"] < 5 or not (.045 < mid < .29) or high-dark < .033:
        return Layer(None, dict(info, reason=reason))
    smooth = _blur(linear(np.minimum(lo, mid*1.25)), 13.)
    # Limit the impact on a possibly static scene in the center.
    strength = (.46+.25*_weight((DIST-32.)/30.))*_weight((R-DIST)/16.)
    estimate = smooth * strength[:, :, None]
    return Layer(estimate, dict(info, applied=True, reason="shading only", fallback=reason))


def check_closure(tracks):
    """Veto a bilateral loss of the dark centers relative to initial open frames.

    A bright exposure change can look similar. This is an optional reliability
    check, separate from the iris model. Do not bridge any resulting gaps.
    """
    shared = np.flatnonzero(tracks[0].valid & tracks[1].valid)
    if len(shared) < 6:
        return []
    indices = shared[:5]
    levels = []
    grid = np.linspace(-.46, .46, 17, dtype=np.float32)
    x, y = np.meshgrid(grid, grid)
    mask = (x*x+y*y < .46**2)
    for tr in tracks:
        patches = []
        for t, crop in enumerate(tr.crops):
            cx, cy = tr.center[t]-tr.origins[t]
            patch = cv2.remap(crop, (cx+tr.radius[t]*x).astype(np.float32),
                              (cy+tr.radius[t]*y).astype(np.float32), cv2.INTER_LINEAR)
            patches.append(_gray(patch)[mask])
        levels.append(np.percentile(patches, [10, 50], axis=1).T)
    values = np.asarray(levels)
    baseline = np.median(values[:, indices], axis=1, keepdims=True)
    rise = values - baseline
    lost = (rise[:, :, 0] > np.maximum(13., .5*baseline[:, :, 0])).all(axis=0)
    lost &= (rise[:, :, 1] > 32.).any(axis=0)
    lost &= tracks[0].valid | tracks[1].valid
    for tr in tracks:
        tr.valid[lost] = False
    return np.flatnonzero(lost).tolist()


def fit(samples, radius):
    """Fit to one photo or a short run of centered, radius-normalized frames."""
    stack = np.array([normalize(f, radius) for f in samples], dtype=np.float32)
    if not len(stack):
        raise ValueError("At least one eye crop is required")
    if not np.isfinite(stack).all() or stack.ndim != 4 or stack.shape[-1] != 3:
        raise ValueError("Expected finite RGB samples")
    info = dict(samples=len(stack), applied=False)
    if radius < 25:
        return Layer(None, dict(info, reason="iris too small"))
    # Use the same observation for all channels at the lower brightness rank.
    ys = np.array([_gray(x) for x in stack])
    q = (len(stack)-1)//4
    rank = np.argsort(ys, axis=0)
    lo = np.take_along_axis(stack, rank[q:q+1, :, :, None], axis=0)[0]
    a, b, rp, edge, coverage = _pupil(_gray(lo))
    info.update(pupil=[a/R, b/R, rp/R], edge=round(edge, 4), support=round(coverage, 3))
    if rp < 16 or rp > 59:
        return _uncertain(lo, info, "pupil size outside fitted range")
    if edge < .031 or coverage < .52:
        return _uncertain(lo, info, "weak pupil boundary")

    # Combine the radial symmetry prior with local structure along spokes.
    # Robust ring statistics use the sides to reduce lid contamination.
    rho = np.hypot(X-a, Y-b)
    angle = np.arctan2(Y-b, X-a)
    theta = np.arange(384, dtype=np.float32)[:, None] * (2*np.pi/384)
    rr = np.arange(115, dtype=np.float32)
    u = C+a+np.cos(theta)*rr
    v = C+b+np.sin(theta)*rr
    raw = linear(lo)
    polar = cv2.remap(raw, u, v, cv2.INTER_LINEAR)
    visible = (np.sin(theta[:, 0]) > -.55) & (np.sin(theta[:, 0]) < .80)
    rings = np.quantile(polar[visible], .46, axis=0).astype(np.float32)
    rings = _blur(rings[:, None, :], 1.6)[:, 0, :]
    floor = np.quantile(raw[rho < rp*.66], .14, axis=0).astype(np.float32)
    rings[rr < rp-4] = floor
    inside = (rr > rp+5) & (rr < 78)
    iris_y = float(np.median(rings[inside] @ np.float32([.299,.587,.114])))
    if iris_y < .008 or iris_y < 1.25 * float(np.mean(floor)):
        return _uncertain(lo, info, "iris and pupil overlap in brightness")
    lum = _gray(polar)
    ratio = (lum+.003) / (_gray(rings[None, :, :])+.003)
    shade = np.median(ratio[:, inside], axis=1)
    shade = _blur(np.tile(shade, 3)[:, None], 2.2)[384:768, 0]
    shade = np.clip(shade, .28, 1.6)
    base = rings[None, :, :] * shade[:, None, None]
    # Estimate spoke detail from angularly local, radially elongated support.
    # Bound both texture and its extent. A colored reflection should not set
    # the iris color. Refine only where intensity varies between samples.
    motion = np.zeros_like(lum)
    if len(stack) >= 5:
        spread = np.take_along_axis(ys, rank[-q-1:-q], axis=0)[0] - _gray(lo)
        motion = _weight((cv2.remap(_blur(spread, 2.), u, v, cv2.INTER_LINEAR)-.012)/.055)
    info['variation'] = round(float(np.mean(motion[:, inside])), 3)
    colordiff = np.linalg.norm(polar/(polar.sum(-1, keepdims=True)+.002) -
                               base/(base.sum(-1, keepdims=True)+.002), axis=-1)
    affinity = np.exp(-(colordiff/.094)**2)
    factor = np.clip((lum+.001)/(_gray(base)+.001), .44, 1.65)
    local = cv2.GaussianBlur(np.tile(factor, (3, 1)), (0, 0), 5., sigmaY=1.1)[384:768]
    base *= (1.+.56*(local-1.))[:, :, None]
    refine = .52 * affinity * (1.-motion) + .92 * motion
    detail = np.clip(polar-base, -.8*base, .9*base)
    base += refine[:, :, None]*detail
    pupil = _weight((rr-rp+4.)/8.)
    base = floor + pupil[None, :, None]*(base-floor)
    # Convert polar coordinates back to the iris plane, with a soft perimeter.
    pred = cv2.remap(base.astype(np.float32), rho, angle*(384/(2*np.pi)),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    pred *= _weight((R-DIST)/10.)[:, :, None]
    info.update(applied=True, reason="estimated", iris_luminance=round(iris_y, 4))
    return Layer(pred, info)


class IrisLayers:
    """Build local backgrounds on continuous runs, never sharing across a gap."""
    def __init__(self, eye, fps):
        self.frames = [None] * len(eye.tr.valid)
        self.report = []
        self.blends = {}
        step = max(12, round(1.5*fps))
        ids = np.flatnonzero(eye.tr.valid)
        if len(ids) == 0:
            return
        for run in np.split(ids, np.flatnonzero(np.diff(ids) > 1)+1):
            count = max(1, round(len(run)/step))
            prior = None
            for block in np.array_split(run, count):
                start, stop = int(block[0]), int(block[-1]+1)
                use = np.unique(np.linspace(start, stop-1, min(11, len(block))).round().astype(int))
                layer = fit((eye.native(i) for i in use), eye.r)
                eye._roi.clear()
                eye._bp.clear()
                self.report.append(dict(start=start, stop=stop, **layer.report))
                self.frames[start:stop] = [layer]*(stop-start)
                if prior is not None and layer.background is not None and prior.background is not None:
                    fade = min(5, len(block)//3)
                    for j in range(fade):
                        self.blends[start+j] = (prior, (j+1)/(fade+1))
                prior = layer

    def apply(self, image, t, radius):
        layer = self.frames[t]
        if layer is None:
            return image
        out = layer.subtract(image, radius)
        if t in self.blends:
            prior, w = self.blends[t]
            return cv2.addWeighted(prior.subtract(image, radius), 1-w, out, w, 0.)
        return out
