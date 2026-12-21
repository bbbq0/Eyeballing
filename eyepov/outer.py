"""Estimate a visible outer iris rim around an existing rough eye location.

The starting radius is only a scale hint. Search lateral arcs over a wider
range than the frame tracker and never sample beyond the original image.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from .iris import fit_limbus, plausible_pair


@dataclass(frozen=True)
class Rim:
    circle: tuple
    status: str
    support: tuple
    reason: str


# Separate the two sides so an upper lid cannot vote for both.
_ANGLE = np.deg2rad(np.arange(-60, 61, 2))
_DIRECTIONS = np.column_stack((np.cos(_ANGLE), np.sin(_ANGLE)))
_DIRECTIONS = np.vstack((_DIRECTIONS, _DIRECTIONS*[-1, 1]))
_R = np.arange(0.18, 2.85, .01)
_GRID = (_DIRECTIONS[:, None, :]*_R[None, :, None]).astype(np.float32)


def _edges(rgb, center, radius):
    coords = _GRID*radius + np.asarray(center, dtype=np.float32)
    h, w = rgb.shape[:2]
    valid = ((coords[..., 0] >= 0) & (coords[..., 0] <= w-1)
             & (coords[..., 1] >= 0) & (coords[..., 1] <= h-1))
    colors = cv2.remap(rgb, coords, None, cv2.INTER_LINEAR)
    colors = cv2.GaussianBlur(colors.astype(np.float32), (11, 1), 2.)
    # Look for a sustained transition into a lighter, relatively neutral
    # exterior. A pupil edge often has a dark or strongly colored exterior.
    light = colors @ np.float32([.20, .55, .25])
    score = np.zeros_like(light)
    middle = np.s_[:, 12:-12]
    near = light[:, 17:-7] - light[:, 7:-17]
    far = light[:, 24:] - light[:, :-24]
    outer = colors[:, 24:]
    neutral = (outer.min(axis=2)+15.) / (outer.max(axis=2)+15.)
    bright = np.clip((light[:, 24:]-22.)/70., 0., 1.)
    contrast = np.clip((np.minimum(near*1.35, far)-7.)/44., 0., 1.)
    score[middle] = (contrast * bright * neutral**1.5
                     * valid[:, 24:] * valid[:, :-24])
    # Keep only local peaks, with one peak per broad edge.
    score = cv2.GaussianBlur(score, (5, 1), 1.)
    peaks = score >= cv2.dilate(score, np.ones((1, 19), np.uint8))
    peaks[:, :19] = False
    peak_rows, peak_cols = np.nonzero(peaks & (score > .16))
    return score, peak_rows, peak_cols


def _circles(points, weights):
    # Sample triples deterministically, including same-side hypotheses for
    # large macros where one side falls outside the image.
    rng = np.random.default_rng(7)
    idx = rng.choice(len(points), (2400, 3), p=weights/weights.sum())
    a, b, c = points[idx].transpose(1, 0, 2)
    u, v = b-a, c-a
    area = u[:, 0]*v[:, 1]-v[:, 0]*u[:, 1]
    keep = np.abs(area) > .08
    u, v, a = u[keep], v[keep], a[keep]
    perp = ((u*u).sum(1)[:, None]*v - (v*v).sum(1)[:, None]*u)
    delta = perp[:, ::-1]*[1., -1.] / (2.*area[keep, None])
    centers = a + delta
    r = np.linalg.norm(delta, axis=1)
    shift = np.linalg.norm(centers, axis=1)
    good = ((r > .70) & (r < 2.45) & (shift < .40) & (shift < .33*r))
    guesses = np.column_stack((centers[good], r[good]))
    if len(guesses):
        _, idx = np.unique(np.round(guesses/.025), return_index=True, axis=0)
        guesses = guesses[idx]
    return np.vstack(([0., 0., 1.], guesses))


def _distance(circles):
    # Distance along each ray to a candidate rim. The seed is inside it.
    proj = circles[:, :2] @ _DIRECTIONS.T
    rr = circles[:, 2]**2 - np.sum(circles[:, :2]**2, axis=1)
    return proj + np.sqrt(np.maximum(0., proj*proj + rr[:, None]))


def _refine(guess, edges, rows, cols):
    for _ in range(5):
        expected = _distance(guess[None])[0]
        err = np.abs(_R[cols]-expected[rows])/guess[2]
        wt = edges[rows, cols] * np.clip(1.-(err/.052)**2, 0., 1.)
        ok = wt > .09
        if ok.sum() < 12:
            break
        pts = _GRID[rows[ok], cols[ok]].astype(float)
        xyr = guess.copy()
        diff = pts - xyr[:2]
        dist = np.linalg.norm(diff, axis=1)
        a = np.column_stack((diff/dist[:, None], np.ones(len(pts))))
        factor = np.sqrt(wt[ok])
        # The center along the lid is less observable on short arcs.
        system = np.vstack((a*factor[:, None], np.diag([.2, .8, 0.])))
        rhs = np.r_[(dist-xyr[2])*factor, -.2*xyr[0], -.8*xyr[1], 0.]
        step = np.linalg.lstsq(system, rhs, rcond=None)[0]
        if np.linalg.norm(step) > .14:
            break
        guess = xyr + step
    return guess


def _arc_fit(guess, edges, rows, cols):
    """Fit a long, one-sided arc with a widening search and robust residuals."""
    near = np.abs(_R[cols] - _distance(guess[None])[0, rows]) < .14*guess[2]
    pts = _GRID[rows[near], cols[near]].astype(float)
    quality = edges[rows[near], cols[near]]
    if len(pts) < 20:
        return None
    # A short arc admits many radii. Reject that case rather than fitting
    # an almost straight line through the visible points.
    a = np.column_stack((2.*pts, np.ones(len(pts))))
    b = np.sum(pts**2, axis=1)
    wt = quality
    for _ in range(6):
        x, y, c = np.linalg.lstsq(a*wt[:, None], b*wt, rcond=None)[0]
        r = np.sqrt(max(0., c+x*x+y*y))
        err = np.abs(np.hypot(pts[:, 0]-x, pts[:, 1]-y)-r)
        limit = max(.025*r, 2.8*np.median(err))
        wt = quality*np.maximum(0., 1.-(err/limit)**2)
    good = (err < .035*r) & (quality > .25)
    if good.sum() < 24 or np.ptp(pts[good, 1]) < .83*r:
        return None
    return np.array([x, y, r])


def fit_outer_iris(rgb, cx, cy, radius, *, allow_partial=True):
    """Refit a rough iris circle on an RGB uint8 frame, retaining it on weak evidence.

    A partial rim can be accepted for still inspection only when the opposing
    arc falls outside the frame. Disable this for two-eye video initialization.
    """
    seed = (float(cx), float(cy), float(radius))
    h, w = rgb.shape[:2]
    if (rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8
            or not (0 <= cx < w and 0 <= cy < h and 0 < radius < np.inf)):
        raise ValueError("Expected RGB uint8 and a valid initial eye circle")

    def keep(reason, support=(0., 0.)):
        return Rim(seed, "kept", support, reason)

    if radius < 12:
        return keep("small iris")
    edges, rows, cols = _edges(rgb, (cx, cy), radius)
    if len(rows) < 20 or len(np.unique(rows)) < 16:
        return keep("weak boundary")
    guesses = _circles(_GRID[rows, cols].astype(float), edges[rows, cols].astype(float)**2)
    dist = _distance(guesses)
    ix = np.rint((dist-_R[0])/.01).astype(int).clip(0, len(_R)-1)
    votes = cv2.dilate(edges, np.ones((1, 7), np.uint8))[np.arange(len(_DIRECTIONS)), ix]
    vote = votes.reshape(len(votes), 2, -1)
    sides = vote.mean(axis=2)
    middle = vote[:, :, np.abs(_ANGLE) <= np.deg2rad(20)].mean(axis=2)
    score = (sides.sum(1) + .55*sides.min(1) + .40*middle.min(1)
             - .38*np.linalg.norm(guesses[:, :2], axis=1) - .06*np.abs(np.log(guesses[:, 2])))
    best = score.argmax()
    guess = _refine(guesses[best], edges, rows, cols)
    status = "bilateral"
    required = .34 if guess[2] > 1.2 else .19
    if (min(sides[best]) < required or min(middle[best]) < .24
            or sides[best].mean() < .30):
        side = sides.max(axis=0).argmax()
        single = (sides[:, side] + .25*middle[:, side]
                  - .03*np.linalg.norm(guesses[:, :2], axis=1))
        best = single.argmax()
        support = tuple(np.round(sides[best].astype(float), 3).tolist())
        if not (allow_partial and sides[best, side] > .50 and middle[best, side] > .52):
            return keep("insufficient opposing arcs", support)
        # For a partial iris, fit the long arc alone. A reflection or lid
        # edge on the opposite side can otherwise be mistaken for the rim.
        same = rows//len(_ANGLE) == side
        guess = _arc_fit(guesses[best], edges, rows[same], cols[same])
        if guess is None:
            return keep("short or noisy arc", support)
        xy = (guess[:2] + np.split(_DIRECTIONS, 2)[1-side]*guess[2])*radius + [cx, cy]
        outside = np.mean((xy[:, 0] < 0) | (xy[:, 0] >= w)
                          | (xy[:, 1] < 0) | (xy[:, 1] >= h))
        if outside < .35 or guess[2] < 1.28:
            return keep("only one visible arc", support)
        status = "partial"
    dx, dy, s = guess
    support = tuple(np.round(sides[best].astype(float), 3).tolist())
    if not (.75 < s < 2.45 and np.hypot(dx, dy) < min(.4, .22*s)):
        return keep("unstable fit", support)
    if status == "bilateral" and s < 1.20 and (np.hypot(dx, dy) > .125 or s < .86):
        return keep("unreliable center", support)
    circle = (float(cx+radius*dx), float(cy+radius*dy), float(radius*s))
    return Rim(circle, status, support, "outer arc")


def refine_video_pair(rgb, initial):
    """Try a one-time correction before sizing the two tracks and their crops.

    Keep small changes out of the video path. The frame tracker will already
    refine within a narrow band. Only use new seeds with two supporting arcs,
    space for the template, and a reproducible local fit.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    result, diagnostics = [], []
    for seed in initial:
        fit = fit_outer_iris(rgb, *seed, allow_partial=False)
        x, y, r = fit.circle
        reason = None
        if fit.status == "kept":
            reason = fit.reason
        elif abs(r/seed[2] - 1.) < .10:
            reason = "within tracking range"
        elif min(fit.support) < .30:
            reason = "weak opposing arcs"
        elif min(x, w-1-x, y, h-1-y) < 2*r+2:
            reason = "tracking template would be clipped"
        else:
            local = fit_limbus(gray, x, y, r)
            if (local is None or local[3] <= .30 or abs(local[2]/r-1.) > .1
                    or np.hypot(local[0]-x, local[1]-y) > .12*r):
                reason = "local tracker disagrees"
        result.append(fit.circle if reason is None else seed)
        diagnostics.append(dict(initial=seed, candidate=fit.circle, support=fit.support,
                                applied=reason is None, reason=reason or "confirmed"))
    if not plausible_pair(result):
        for d in diagnostics:
            if d["applied"]:
                d.update(applied=False, reason="inconsistent pair")
        result = list(initial)
    return result, diagnostics
