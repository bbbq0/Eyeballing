"""Optional binocular separation on simultaneous corneal observations.

Input order follows the caller. Both camera crops have the same parity.
Registration is independent of the later display flip and magnification.
"""
from functools import lru_cache

import cv2
import numpy as np

from .separation import X, Y, C, R, SIDE, DIST, _gray, _pupil, _weight, _blur, linear, encode


def _sample(image, dx, dy):
    return cv2.remap(image, dx.astype(np.float32), dy.astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


@lru_cache(maxsize=12)
def _grid(h, w, radius):
    y, x = np.indices((h, w), dtype=np.float32)
    return (x-(w-1)*.5)*(R/radius)+C, (y-(h-1)*.5)*(R/radius)+C


def _normalize(rgb, radius):
    h, w = rgb.shape[:2]
    return _sample(rgb, X*(radius/R)+(w-1)*.5, Y*(radius/R)+(h-1)*.5)


def _features(raw, mono):
    # A pupil rim may match more strongly than the scene. Remove the
    # circular profile, and downweight radial bands at the rim.
    y = .6*_gray(raw)+.4*np.min(raw, axis=-1)
    x0, y0, r, score, arc = _pupil(y)
    ring = DIST
    weight = 1.
    if r >= 22 and score > .045 and arc > .58:
        ring = np.hypot(X-x0, Y-y0)
        weight = .23+.77*_weight((np.abs(ring-r)-1.5)/6.)
    index = np.rint(ring).astype(np.int32)
    counts = np.bincount(index.ravel())
    def residual(a):
        profile = np.bincount(index.ravel(), weights=a.ravel())/np.maximum(counts, 1)
        return a-profile.astype(np.float32)[index]
    m = .6*residual(y)+.4*residual(_gray(mono))
    band = _blur(m, 1.1)-_blur(m, 6.)
    fine = _blur(m, .85)-_blur(m, 2.7)
    return np.stack([weight*np.clip(band, -.12, .12),
                     weight*1.6*np.clip(fine, -.072, .072)], axis=-1)


def _peak(src, dst, x, y, half, reach):
    patch = src[y-half:y+half, x-half:x+half]
    if patch.shape[:2] != (half*2, half*2) or np.mean(patch*patch) < .000018:
        return None
    x0, y0 = max(0, x-half-reach), max(0, y-half-reach)
    window = dst[y0:y+half+reach, x0:x+half+reach]
    score = cv2.matchTemplate(window, patch, cv2.TM_CCORR_NORMED)
    _, peak, _, (a, b) = cv2.minMaxLoc(score)
    if peak < .40 or not (0 < a < score.shape[1]-1 and 0 < b < score.shape[0]-1):
        return None

    def refine(l, r):
        return float(.5*(l-r)/min(l+r-2*peak, -1.e-6))

    u = refine(score[b, a-1], score[b, a+1])
    v = refine(score[b-1, a], score[b+1, a])
    score[max(b-6, 0):b+7, max(a-6, 0):a+7] = -1.
    gap = peak - float(score.max())
    return x0+a+half+u, y0+b+half+v, peak, gap


def _votes(left, right):
    # Wide search in iris radii. No image-specific positions or depth labels.
    rows = []
    for y in (80, 112, 144):
        for x in (64, 88, 112, 136, 160):
            hit = _peak(left, right, x, y, 26, 40)
            if hit is None:
                continue
            a, b, score, gap = hit
            if gap < .032 or np.hypot(a-C, b-C) > 78:
                continue
            j, k = round(a), round(b)
            inverse = _peak(right, left, j, k, 26, 40)
            if inverse is None:
                continue
            x1, y1, backward, margin = inverse
            cycle = np.hypot(x1+a-j-x, y1+b-k-y)
            if cycle > 2.5 or margin < .032:
                continue
            dx, dy = .5*(a-x+j-x1), .5*(b-y+k-y1)
            if np.hypot(dx, dy) < 3.:  # near-zero disparity is ambiguous with iris texture
                continue
            q = min(score, backward)*min(1., min(gap, margin)/.12)
            rows.append((x, y, dx, dy, q))
    if len(rows) < 2:
        return []
    data = np.float32(rows)
    # Different spoke frequencies can mimic a radial expansion. Look for
    # several outward (or inward) votes on opposite sides of the pupil.
    # A separate cluster translating across the pupil remains eligible.
    pos = data[:, :2]-C
    motion = data[:, 2:4]
    length = np.linalg.norm(pos, axis=1)
    cosine = np.sum(pos*motion, axis=1)/np.maximum(length*np.linalg.norm(motion, axis=1), 1.)
    discard = np.zeros(len(data), bool)
    for sign in (1., -1.):
        radial = (sign*cosine > .9) & (length > 18.)
        if radial.sum() >= 5:
            directions = pos[radial]/length[radial, None]
            if np.min(directions @ directions.T) < -.55:
                discard |= radial
    data = data[~discard]
    delta = data[:, None, 2:4]-data[None, :, 2:4]
    neighbors = (np.sum(delta**2, axis=-1) < 10.**2).sum(axis=1)
    return data[neighbors >= 2].tolist()


def _field(votes, reverse):
    # A smooth local warp with compact influence, allowing different depths.
    xx = np.arange(0, SIDE, 4, dtype=np.float32)+1.5
    gx, gy = np.meshgrid(xx, xx)
    weight, ux, uy, peak = [np.zeros_like(gx) for _ in range(4)]
    for x, y, dx, dy, s in votes:
        if reverse:
            x, y, dx, dy = x+dx, y+dy, -dx, -dy
        k = np.exp(-((gx-x)**2+(gy-y)**2)/(2.*21.**2)) * s**2
        ux += k*dx
        uy += k*dy
        weight += k
        peak = np.maximum(peak, k)
    def resize(a):
        return cv2.resize(a, (SIDE, SIDE))
    return resize(ux/np.maximum(weight, 1e-9)), resize(uy/np.maximum(weight, 1e-9)), resize(peak)


def _refine(source, target, field):
    """Track small patches from the coarse disparity, rejecting inconsistent flow."""
    dx, dy, peak = field
    grid = np.arange(4, SIDE, 8)
    xx, yy = np.meshgrid(grid, grid)
    sel = peak[yy,xx] > .008
    if not sel.any():
        return field
    x, y = xx[sel], yy[sel]
    a = np.stack([x, y], 1).astype(np.float32)
    prior = a + np.stack([dx[y,x], dy[y,x]], 1)
    def band(z):
        q = z[:, :, 0]
        scale = np.sqrt(_blur(q*q, 6.)+.00016)
        return np.clip(128. + 46.*q/scale, 0, 255).astype(np.uint8)

    lhs, rhs = band(source), band(target)
    kw = dict(winSize=(23, 23), maxLevel=0, flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 14, .03))
    b, ok, error = cv2.calcOpticalFlowPyrLK(lhs, rhs, a, prior.copy(), **kw)
    ret, back, _ = cv2.calcOpticalFlowPyrLK(rhs, lhs, b, a.copy(), **kw)
    weight = _weight((2.2-np.linalg.norm(ret-a, axis=1))/1.6)
    weight *= _weight((9.-np.linalg.norm(b-prior, axis=1))/4.)
    loss = np.where((ok & back).ravel(), error.ravel(), 1.e3)
    weight *= _weight((41.-loss)/20.)
    weight[~np.isfinite(weight)] = 0
    result = []
    def expand(values):
        small = np.zeros(xx.shape, dtype=np.float32)
        small[sel] = values
        return cv2.resize(_blur(small, .8), (SIDE, SIDE))
    denom = expand(weight)
    for k, d in enumerate((dx, dy)):
        correction = expand(weight*np.nan_to_num(np.clip(b[:, k]-prior[:, k], -9, 9)))
        result.append(d+correction/(.04+denom))
    return result[0], result[1], peak


def _confidence(feat, mate, u, v, support):
    def avg(q):
        return cv2.boxFilter(q, -1, (27, 27))
    paired = _sample(mate, u, v)
    left = avg(np.sum(feat*feat, axis=2))
    right = avg(np.sum(paired*paired, axis=2))
    cov = avg(np.sum(feat*paired, axis=2))
    corr = cov / np.maximum(np.sqrt(np.maximum(left*right, 0)), 1e-7)
    mask = _weight((corr-.24)/.45)*_weight((support-.012)/.12)
    mask *= _weight((np.minimum(left, right)-.000012)/.00014)
    mask *= _weight((85.-np.maximum(np.hypot(X,Y), np.hypot(u-C,v-C)))/14.)
    return _blur(mask, 2.)


def _adjust(this, other, u, v, conf):
    raw, mono = this
    raw2, mono2 = [_sample(q, u, v) for q in other]
    # The temporal model may have attributed static detail to the iris.
    # Relax each fine-scale background, then require the resulting signal
    # to fit within both observed RGB values, channel by channel.
    def residual(src, filtered):
        bg = np.maximum(src-filtered, 0.)
        return np.maximum(src-_blur(bg, 10.), 0.)

    relaxed = .5*(residual(raw, mono)+residual(raw2, mono2))
    common = np.minimum(relaxed, np.minimum(raw, raw2))

    # Attenuate fine texture which only one camera saw. Bound the change
    # so a dark or occluded companion cannot erase an entire highlight.
    diff = mono-mono2
    unshared = np.clip(diff-_blur(diff, 2.5), -.35*mono, .42*mono)
    proposal = np.minimum(raw, np.maximum(mono-.35*unshared, common))
    return conf[..., None]*(proposal-mono)


def separate_pair(observed, filtered, radii, debug=None):
    """Return two images and registration diagnostics. Radii are grid pixels."""
    if len(observed) != 2 or len(filtered) != 2 or len(radii) != 2:
        raise ValueError("Two simultaneous eye crops and two radii are required")
    if min(radii) <= 0 or not np.isfinite(radii).all():
        raise ValueError("Radii must be positive and finite")
    cleaned = [(_normalize(x, r), _normalize(y, r)) for x, y, r in zip(observed, filtered, radii)]
    features = [_features(*pair) for pair in cleaned]
    votes = _votes(*features)
    info = dict(applied=False, votes=len(votes))
    if len(votes) < 2:
        return filtered, info
    fields = [_refine(features[k], features[1-k], _field(votes, k)) for k in (0, 1)]
    maps, masks = [], []
    for k, (dx, dy, peak) in enumerate(fields):
        u, v = C+X+dx, C+Y+dy
        rx, ry, _ = fields[1-k]
        error = np.hypot(dx+_sample(rx, u, v), dy+_sample(ry, u, v))
        mask = _confidence(features[k], features[1-k], u, v, peak)
        mask *= _weight((4.-error)/3.)
        masks.append(mask)
        maps.append((u, v))
    if debug is not None:
        debug.update(maps=maps, masks=masks, votes=votes)
    if min(np.count_nonzero(m>.25) for m in masks) < 270:
        return filtered, info
    output = []
    planes = [(linear(x),linear(y)) for x,y in cleaned]
    for k, mono in enumerate(filtered):
        delta = _adjust(planes[k], planes[1-k], *maps[k], masks[k])
        correction = cv2.remap(delta, *_grid(*mono.shape[:2], float(radii[k])),
                               cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        changed = np.minimum(encode(linear(mono)+correction), np.maximum(observed[k], mono))
        output.append(np.where(correction != 0, changed, mono))
    info.update(applied=True,
                coverage=[round(float(np.sum(m>.25)/(np.pi*85**2)),3) for m in masks],
                dx=round(float(np.median([v[2] for v in votes])),2),
                dy=round(float(np.median([v[3] for v in votes])),2))
    return output, info
