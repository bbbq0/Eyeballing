"""Measure an optional reflected selfie preview in the native, unflipped eye crops.

Only low-dimensional filter parameters travel from this module to the renderer.
All offsets and sigmas are in native, radius-normalized pixels. No face is synthesized.
"""
import math

import cv2
import numpy as np


def gray(a):
    return cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)


def blur(a, s):
    return cv2.GaussianBlur(a, (0, 0), s)


def corr(a, b):
    a, b = a.ravel(), b.ravel()
    a = a - a.mean()
    b = b - b.mean()
    return float((a @ b) / max(math.sqrt(float(a @ a) * float(b @ b)), 1e-12))


def thumbnail(rgb):
    h, w = rgb.shape[:2]
    scale = min(160 / max(h, w), 1.)
    return cv2.resize(rgb, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv2.INTER_AREA)


def pattern(preview, length, flip=False):
    h, w = preview.shape[:2]
    shape = tuple(max(1, round(length * d / max(h, w))) for d in (w, h))
    p = cv2.resize(preview, shape, interpolation=cv2.INTER_AREA)
    return cv2.flip(p, 1) if flip else p


def rectify(img, pose, shape):
    x, y, angle, length = pose
    h, w = shape[:2]
    theta = math.radians(angle)
    a, b = math.cos(theta), math.sin(theta)
    M = np.float32([[a, -b, x-a*(w-1)/2+b*(h-1)/2],
                    [b,  a, y-b*(w-1)/2-a*(h-1)/2]])
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def locate(obs, preview, radius, flips=(False, True), prior=None):
    """Search a bank of rotated eye crops. Weight both broad layout and finer features."""
    g = gray(obs)
    pg = gray(preview).astype(np.float32) / 255
    if pg.std() < .035:
        return None
    centre = (len(g) - 1) / 2
    if prior is None:
        lengths = np.unique(np.maximum(18, np.rint(radius*np.geomspace(.255, .86, 10)).astype(int)))
        angles = range(-20, 21, 10)
        cx, cy, reach = centre, centre, .50*radius
    else:
        cx, cy, angle, size = prior
        lengths = np.unique(np.maximum(18, np.rint(size*np.array([.92, 1., 1.08])).astype(int)))
        angles = angle + np.array([-6, 0, 6])
        reach = .17*radius
    templates = []
    for length in lengths:
        for flip in flips:
            p = pattern(pg, length, flip)
            if min(p.shape) < 9:
                continue
            # Slight dark border models the glass surround at the edges.
            target = cv2.GaussianBlur(p, (0, 0), 1., borderType=cv2.BORDER_CONSTANT)
            templates.append((int(length), flip, target, target-blur(target, 2.2)))
    best = None
    for angle in angles:
        side = int(math.ceil(2*reach + max(lengths) + 4))
        mid = (side-1)/2
        M = cv2.getRotationMatrix2D((float(cx), float(cy)), float(angle), 1.)
        M[:, 2] += (mid-cx, mid-cy)
        im = cv2.warpAffine(g, M, (side, side))
        detail = im-blur(im, 2.2)
        inv = cv2.invertAffineTransform(M)
        for length, flip, p, bp in templates:
            h, w = p.shape
            x0, y0 = int(mid-reach-(w-1)/2), int(mid-reach-(h-1)/2)
            n = math.ceil(reach*2)
            s = np.s_[y0:y0+h+n, x0:x0+w+n]
            a = cv2.matchTemplate(im[s], p, cv2.TM_CCOEFF_NORMED)
            b = cv2.matchTemplate(detail[s], bp, cv2.TM_CCOEFF_NORMED)
            score = .58*a+.42*b
            _, peak, _, (i, j) = cv2.minMaxLoc(score)
            def fine(row, k):
                if not 0 < k < len(row)-1:
                    return 0.
                l, m, r = row[k-1:k+2]
                return float(.5*(r-l)/max(2*m-r-l, 1e-6))
            x, y = inv @ (i+x0+(w-1)/2+fine(score[j], i), j+y0+(h-1)/2+fine(score[:, i], j), 1)
            distance = math.hypot(x-cx, y-cy)/radius
            rank = peak - .28*distance - .06*max(0., 1-length/(.45*radius))
            if best is None or rank > best[0]:
                best = (float(rank), (float(x), float(y), float(angle), length), flip, float(peak))
    return best


def _luma_filter(y, strength, sigma):
    if not strength:
        return y
    # Positive values are a bounded first-order inverse. Negative values suppress noise.
    return y + strength*(y-blur(y, sigma))


def correct(rgb, model, scale):
    """No preview, coordinates, or target texture are available during correction."""
    if not model.get("applied"):
        return rgb
    y = gray(rgb)
    new = _luma_filter(y, model["amount"], scale*model["sigma"])
    c = rgb-y[..., None]
    gain = model["chroma_gain"]
    if gain != 1.:
        c += (gain-1.)*(c-blur(c, 5.*scale))
    return np.clip(c+new[..., None], 0., 1.)


def _chroma(x):
    y = gray(x)
    c = x-y[..., None]
    return (c-blur(c, 5.))[2:-2, 2:-2], y[2:-2, 2:-2]


def _color_samples(patch, target):
    # Compare chroma amplitude after scaling by luminance contrast. Discard very weak colour.
    a, ya = _chroma(patch)
    b, yb = _chroma(target)
    if min(a.std(), b.std()) < .003 or min(ya.std(), yb.std()) < .01:
        return None
    return a/ya.std(), b/yb.std()


def _fit(train, test, sharpen):
    """Select one small global correction on earlier raw samples. Check on later raw samples."""
    choices = [(0., 1.)] + [(amp, sig) for amp in (-.5, -.25, .25, .55, .9, 1.25)
                            for sig in (.8, 1.35, 2.0) if amp < 0 or sharpen]
    def score(samples, opt):
        return np.array([corr(_luma_filter(gray(x), *opt)[2:-2, 2:-2], gray(y)[2:-2, 2:-2])
                         for x, y in samples])
    def wins(delta):
        # Adjacent observations are highly correlated. Test the mean gain in
        # chronological blocks, so one brief glint cannot win the decision.
        blocks = np.array_split(delta, min(4, len(delta)))
        return bool(delta.mean() >= .003 and np.median(delta) > 0
                    and np.mean([b.mean() > 0 for b in blocks]) >= .75)
    best = max(choices, key=lambda opt: score(train, opt).mean()-.002*abs(opt[0]))
    raw = score(test, choices[0])
    delta = score(test, best)-raw
    train_gain = score(train, best)-score(train, choices[0])
    passed = wins(delta) and wins(train_gain)
    # The renderer otherwise uses a small high-pass boost at the sampling scale.
    fallback = (min(.7, .14*sharpen), .68)
    default_score = score(test, fallback)
    passed = passed and wins(raw+delta-default_score)
    amp, sig = best if passed else choices[0]
    colors = [[v for x, y in samples if (v := _color_samples(x, y)) is not None] for samples in (train, test)]
    gain = 1.
    color = dict(status="weak or inconsistent chroma")
    if all(len(p) >= 3 and np.median([corr(a, b) for a, b in p]) > .42 for p in colors):
        num = sum(float((x*y).mean()) for x, y in colors[0])
        den = sum(float((x*x).mean()) for x, y in colors[0])
        candidate = float(np.clip(num/max(den, 1e-9), .75, 1.35))
        def change(samples):
            return np.array([1.-np.mean((x*candidate-y)**2)/max(np.mean((x-y)**2), 1.e-8) for x, y in samples])
        improvements = change(colors[1])
        if wins(improvements) and wins(change(colors[0])):
            gain = candidate
            color = dict(status="accepted", mean_relative_error_reduction=float(improvements.mean()))
    return dict(applied=bool(amp or gain != 1.), amount=amp, sigma=sig, chroma_gain=gain, color=color,
                default_ncc=float(default_score.mean()), validation_ncc=float(raw.mean()), corrected_ncc=float((raw+delta).mean() if passed else default_score.mean()),
                training_gain_by_block=[float(b.mean()) for b in np.array_split(train_gain, min(4, len(train_gain)))],
                validation_gain_by_block=[float(b.mean()) for b in np.array_split(delta, min(4, len(delta)))],
                proposed_amount=best[0], proposed_sigma=best[1], proposed_gain_ncc=float(delta.mean()),
                train_count=len(train), validation_count=len(test))


def calibrate(eye, previews, fps, start=0, sharpen=3, bounds=None):
    """Detect on early frames, estimate orientation/lag, test on a disjoint later block.

    Search ranges depend on radius and fps only. A neutral result is normal for a blink,
    a rear camera, a different display app, or an unresolvable screen.
    """
    r = eye.r
    lagmax = max(1, min(12, round(.27*fps)))
    lo, hi = bounds or (0, len(previews))
    good = eye.good[(eye.good >= lo) & (eye.good < hi)]
    if len(good) < 16 or r < 24:
        return dict(applied=False, status="too few valid frames or small iris")
    lagmax = min(lagmax, len(good)//7)
    valid = good[good >= lo+lagmax]
    split = int(valid[round(.59*(len(valid)-1))])
    before, after = valid[valid <= split], valid[valid > split+lagmax]
    report = dict(applied=False, status="insufficient independent samples", train_end=start+split,
                  validation_start=start+split+lagmax+1)
    if min(len(before), len(after)) < 4:
        return report

    def sample(indices, n):
        return [int(t) for t in indices[np.linspace(0, len(indices)-1, min(n, len(indices)), dtype=int)]]

    def search(t, lag, **kw):
        return locate(eye.native(t), previews[t-lag], r, **kw)

    # Multiple times keep the first-frame delay from deciding the orientation.
    seed = lagmax//2
    matches = [(t, search(t, seed)) for t in sample(before, 14)]
    matches = [(t, m) for t, m in matches if m and m[3] > .34]
    if len(matches) < 4:
        return dict(report, status="no repeated preview")
    def consensus(m):
        _, (x, y, a, size), flip, _ = m
        return [(t, n) for t, n in matches if n[2] == flip and abs(n[1][3]/size-1.) < .24
                and abs(n[1][2]-a) <= 20 and math.hypot(n[1][0]-x, n[1][1]-y) < .18*r]
    accepted = max((consensus(m) for t, m in matches), key=lambda c: sum(n[0] for _, n in c))
    report["seed_consensus"] = len(accepted)
    if len(accepted) < max(4, .42*len(matches)):
        return dict(report, status="no stable screen pose")
    prior = np.median([m[1] for t, m in accepted], axis=0)
    flip = accepted[0][1][2]
    def observe(t, pose):
        target = pattern(previews[t], pose[3])
        return rectify(eye.native(t), pose, target.shape)

    def match(patch, p):
        x = gray(patch)
        y = cv2.GaussianBlur(gray(p), (0, 0), 1., borderType=cv2.BORDER_CONSTANT)
        return corr(x, y)

    # Fix each candidate pose while comparing both mirror parities and possible older previews.
    trials = []
    for t, m in accepted:
        pose = m[1]
        obs = observe(t, pose)
        trials.append([[match(obs, pattern(previews[t-d], pose[3], mirror)) for d in range(lagmax+1)]
                       for mirror in (False, True)])
    scores = np.mean(trials, axis=0)
    mirror, lag = map(int, np.unravel_index(scores.argmax(), scores.shape))
    flip = bool(mirror)
    delays = scores[mirror]
    report.update(flip_preview=flip, lag_frames=lag, lag_ncc=delays.round(5).tolist(),
                  lag_resolved=bool(delays.max()-np.partition(delays, -2)[-2] > .008),
                  flip_margin=float(delays.max()-scores[1-mirror].max()))
    # Use the selected lag in both blocks, never re-select it using validation samples.
    def pairs(indices):
        items, poses, ctrl = [], [], []
        for t in indices:
            hit = search(t, lag, flips=(flip,), prior=prior)
            if not hit:
                continue
            rank, pose, _, peak = hit
            obs = observe(t, pose)
            p = pattern(previews[t-lag], pose[3], flip).astype(np.float32)/255
            value = match(obs, p)
            if min(peak, value) < .38 or gray(obs).std() < .008:
                continue
            ctrl.append((value, match(obs, cv2.flip(p, 1)), match(obs, cv2.flip(p, 0))))
            poses.append(dict(frame=start+t, dx=round(pose[0]-eye.Rh+.5, 3), dy=round(pose[1]-eye.Rh+.5, 3),
                              angle=pose[2], long_edge=pose[3], ncc=round(value, 4)))
            items.append((obs, p))
        return items, poses, ctrl

    train_idx, test_idx = sample(before, 24), sample(after, 16)
    train, pt, _ = pairs(train_idx)
    test, pv, controls = pairs(test_idx)
    report.update(samples=pt+pv, train_count=len(train), validation_count=len(test))
    if len(train) < max(4, .42*len(train_idx)) or len(test) < max(3, .42*len(test_idx)):
        return dict(report, status="preview did not persist")
    main, opposite, inverted = map(float, np.mean(controls, axis=0))
    report.update(registration_ncc=main, other_flip_ncc=opposite, upside_down_ncc=inverted)
    if main < .52 or main - max(opposite, inverted) < .09 or report["flip_margin"] < .045:
        return dict(report, status="ambiguous screen match")
    # Do not give the chosen orientation a free alignment advantage over controls.
    # Re-localize reversed and upside-down previews with the same search radius.
    recheck = []
    for t in sample(after, 8):
        scores = []
        for mirror, inv in [(flip, False), (not flip, False), (flip, True)]:
            proxy = previews[t-lag]
            if inv:
                proxy = cv2.flip(proxy, 0)
            result = locate(eye.native(t), proxy, r, flips=(mirror,), prior=prior)
            if result is None:
                break
            scores.append(result[3])
        if len(scores) == 3:
            recheck.append(scores)
    if len(recheck) < 3:
        return dict(report, status="insufficient control frames")
    chosen, reverse, vertical = map(float, np.mean(recheck, axis=0))
    report.update(peak=chosen, other_flip_peak=reverse, upside_down_peak=vertical)
    if chosen-max(reverse, vertical) < .035 or min(np.mean([corr(gray(x)[2:-2, 2:-2], gray(y)[2:-2, 2:-2])
                                                            for x, y in items]) for items in [train, test]) < .40:
        return dict(report, status="ambiguous screen match")
    report.update(_fit(train, test, sharpen))
    report["status"] = "correction accepted" if report["applied"] else "screen found, default filter retained"
    return report



def check_parity(models):
    """The same preview should have the same parity in the two raw eye crops."""
    found = [m for m in models if "validation_ncc" in m]
    if len(found) == 2 and found[0]["flip_preview"] != found[1]["flip_preview"]:
        for model in found:
            model.update(applied=False, status="eye orientations disagree", amount=0., chroma_gain=1.,
                         corrected_ncc=model["default_ncc"])


def calibrate_pair(eyes, previews, fps, start, sharpen, workers):
    """Calibrate disjoint time windows to handle head motion, blinks and exposure changes."""
    from concurrent.futures import ThreadPoolExecutor

    count = min(8, max(1, round(len(previews)/max(36., 2.5*fps))))
    edges = np.linspace(0, len(previews), count+1, dtype=int).tolist()
    records = {e.tr.name: [] for e in eyes}
    with ThreadPoolExecutor(max_workers=min(2, workers)) as pool:
        for lo, hi in zip(edges, edges[1:]):
            futures = [pool.submit(calibrate, e, previews, fps, start, sharpen, (lo, hi)) for e in eyes]
            models = [f.result() for f in futures]
            check_parity(models)
            for e, model in zip(eyes, models):
                model.update(start=start+lo, stop=start+hi)
                records[e.tr.name].append(model)
                e._roi.clear()
                e._bp.clear()
    summary = {}
    for e in eyes:
        segments = records[e.tr.name]
        e.set_filters(edges, segments, fps)
        used = sum(bool(m["applied"]) for m in segments)
        status = segments[0]["status"] if count == 1 else f"correction in {used}/{count} windows"
        summary[e.tr.name] = dict(applied=bool(used), status=status, windows=segments)
    return summary
