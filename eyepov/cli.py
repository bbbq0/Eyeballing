"""eyepov: reconstruct synchronized corneal reflections from a close-up video.

    python -m eyepov INPUT.MOV -o OUTPUT.mp4 [options]
"""
import argparse
import itertools
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from . import iris
from .burst import Burst
from .phone import calibrate_pair, thumbnail
from .deconv import Deconvolver
from .enhance import Enhancer
from .grade import Grader, measure
from .layout import compose, compose_closeup, compose_rect, thumb, text
from .project import Projector, full_iris_fov
from .smooth import Smoother, Stabilizer
from .track import EyeTrack
from .videoio import Writer, frames, probe


def _pair(s):
    a = [float(v) for v in s.split(",")]
    if len(a) != 2:
        raise argparse.ArgumentTypeError("expected two numbers: X,Y")
    return a


def parse(argv):
    p = argparse.ArgumentParser(prog="eyepov", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input")
    p.add_argument("-o", "--output", help="output MP4 (default: results/auto/<input>_eyepov.mp4)")
    p.add_argument("--range", default=None, help="frames to process, START:STOP (0-based, STOP exclusive)")
    p.add_argument("--eyes", default=None,
                   help="skip detection: X1,Y1,X2,Y2 of the two pupils in the first processed frame (upright pixels)")
    p.add_argument("--engine", choices=("auto", "burst", "classic"), default="auto",
                   help="auto selects burst except for legacy deconvolution or --unsmoothed")
    p.add_argument("--calibration", choices=("auto", "off"), default="auto",
                   help="burst only: search for a reflected camera preview and validate a filter per eye")
    p.add_argument("--gaze", action="store_true",
                   help="experimental head-pose and eye-corner gaze estimate on both panels and in JSON")
    p.add_argument("--gaze-model", metavar="TASK", help="local MediaPipe face_landmarker.task for --gaze")
    p.add_argument("--gaze-calibration", metavar="JSON", help="local fitted gaze coefficients for --gaze")
    p.add_argument("--stereo-iris", action="store_true",
                   help="experimental two-eye parallax matching after --separate-iris (implied)")
    p.add_argument("--separate-iris", action="store_true",
                   help="experimental diffuse iris subtraction on continuous tracks before projection")
    p.add_argument("--repeat-frames", action="store_true",
                   help="repeat frames for slow motion instead of changing the encoded frame rate")
    p.add_argument("--scale", type=int, choices=[1, 2, 3, 4], help="fusion grid (burst 1, classic 3)")
    p.add_argument("--window", type=int, default=6, help="fusion radius on each side of every frame (default 6)")
    p.add_argument("--outer-iris", action="store_true",
                   help="check the outer iris boundary before tracking, retaining uncertain initial fits")
    p.add_argument("--full-iris", action="store_true",
                   help="fit the entire tracked iris in a circular fisheye, including off-center reflections")
    p.add_argument("--shape", choices=("rect", "circle"), default=None,
                   help="rect (default): full rectangular wide view, including the warped outer band past the cornea; "
                        "circle: only the cornea, as a disc")
    p.add_argument("--projection", choices=("fisheye", "rectilinear"), default="fisheye",
                   help="equidistant wide view or straight-line perspective (default 110 degrees for rectilinear)")
    p.add_argument("--fov", type=float, default=None,
                   help="field of view across the width, degrees (default 200 for rect, 140 for circle)")
    p.add_argument("--reach", type=float, default=None,
                   help="how far out to sample, in iris radii (default 1.4 for rect = into the sclera, 0.985 for circle)")
    p.add_argument("--saturation", type=float, default=1.2,
                   help="colour gain relative to the contrast stretch (default 1.2; 0 = greyscale, 2 = vivid)")
    p.add_argument("--contrast", type=float, default=None, help="regional contrast boost (burst 0.65, classic 1)")
    p.add_argument("--detail", type=float, default=None, help="fine detail boost (burst 0.4, classic 0.8)")
    p.add_argument("--sharpen", type=int, default=3, help="sharpen strength (classic: Richardson-Lucy iterations) (default 3, 0 = off)")
    p.add_argument("--denoise", type=float, default=4, help="denoise strength (default 4, 0 = off)")
    p.add_argument("--deconv", action="store_true",
                   help="extra deconvolution with the blur kernel measured from a phone screen's reflection "
                        "(crisper edges, more noise; does not recover hidden detail)")
    p.add_argument("--deconv-kernel", default=None, metavar="NPZ",
                   help="use this kernel file instead of the bundled one (implies --deconv)")
    p.add_argument("--deconv-iter", type=int, default=10, help="deconvolution iterations (default 10)")
    p.add_argument("--speed", type=float, default=0.25,
                   help="playback speed (default 0.25, 1 = real time)")
    p.add_argument("--no-smooth", dest="smooth", action="store_false",
                   help="disable longer-range smoothing")
    p.add_argument("--smooth-fast", type=float, default=4.0, help="short smoothing sigma in frames (default 4)")
    p.add_argument("--smooth-slow", type=float, default=15.0, help="long smoothing sigma in frames (default 15)")
    p.add_argument("--smooth-window", type=int, default=30, help="long smoothing reach, frames each side (default 30)")
    p.add_argument("--median", type=float, default=None, help="median share (burst 0, classic 0.5)")
    p.add_argument("--unsmoothed", action="store_true", help="also write the same video without temporal smoothing")
    p.add_argument("--closeup-left", type=_pair, default=None, metavar="X,Y",
                   help="add a close-up panel for the left eye, aimed X,Y degrees right/down of the view centre")
    p.add_argument("--closeup-right", type=_pair, default=None, metavar="X,Y", help="same for the right eye")
    p.add_argument("--closeup-fov", type=float, default=40, help="close-up field of view in degrees (default 40)")
    p.add_argument("--mirrored", action="store_true", help="the video was saved mirrored (selfie mirroring on)")
    p.add_argument("--focal35", type=float, default=26.0, help="35 mm-equivalent focal length of the camera (default 26)")
    p.add_argument("--offset-left", type=_pair, default=(0.0, 0.0), metavar="DX,DY",
                   help="corneal-sphere centre minus iris centre for the left eye, in iris radii (default 0,0)")
    p.add_argument("--offset-right", type=_pair, default=(0.0, 0.0), metavar="DX,DY", help="same for the right eye")
    p.add_argument("--per-eye", action="store_true", help="also write one square video per eye")
    p.add_argument("--stills", type=int, default=0, help="also save every Nth output frame as PNG")
    p.add_argument("--crf", type=int, default=16, help="H.264 quality (lower = better, default 16)")
    p.add_argument("--workers", type=int, default=0, help="parallel worker threads (default: CPU threads - 2)")
    a = p.parse_args(argv)
    if not a.gaze and (a.gaze_model is not None or a.gaze_calibration is not None):
        p.error("--gaze-model and --gaze-calibration require --gaze")
    if a.gaze and (not np.isfinite(a.focal35) or a.focal35 <= 0):
        p.error("--gaze requires a positive finite --focal35")
    if a.full_iris:
        if a.projection != "fisheye" or a.shape == "rect" or a.fov is not None or a.reach is not None:
            p.error("--full-iris sets the circular fisheye view. Omit --shape rect, --projection rectilinear, --fov and --reach")
        a.shape, a.reach = "circle", 1.
        try:
            a.fov = full_iris_fov(a.offset_left, a.offset_right)
        except ValueError as exc:
            p.error(str(exc))
    elif a.shape is None:
        a.shape = "rect"
    if a.stereo_iris:
        a.separate_iris = True
    legacy = a.deconv or a.deconv_kernel or a.unsmoothed
    if a.projection == "rectilinear":
        if a.fov is None:
            a.fov = 110.
        if not 0. < a.fov < 180.:
            p.error("Rectilinear FOV must be between 0 and 180 degrees")
        if any(np.hypot(*off) >= .94 for off in (a.offset_left, a.offset_right)):
            p.error("Choose a mirror center closer to the iris for rectilinear projection")
        if not 0. < a.closeup_fov < 180.:
            p.error("Choose a rectilinear closeup FOV between 0 and 180")
    if a.engine == "auto":
        a.engine = "classic" if legacy else "burst"
    if a.stereo_iris and a.engine != "burst":
        p.error("--stereo-iris requires the burst engine")
    if a.separate_iris and a.engine != "burst":
        p.error("--separate-iris requires the burst engine")
    if a.engine == "burst" and legacy:
        p.error("--deconv, --deconv-kernel and --unsmoothed require --engine classic")
    if a.contrast is None:
        a.contrast = .65 if a.engine == "burst" else 1.
    if a.detail is None:
        a.detail = .4 if a.engine == "burst" else .8
    if a.median is None:
        a.median = 0. if a.engine == "burst" else .5
    if a.scale is None:
        a.scale = 1 if a.engine == "burst" else 3
    if min(a.speed, a.smooth_fast, a.smooth_slow) <= 0 or min(a.workers, a.window, a.smooth_window,
                                                               a.denoise, a.sharpen, a.stills) < 0:
        p.error("speed and smoothing sigmas must be positive, counts and strengths nonnegative")
    if not 0 <= a.median <= 1:
        p.error("--median must be between 0 and 1")
    return a


def log(*a):
    print(*a, flush=True)


def detect(rgb, eyes_arg, out_png, outer_report=None):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    H, W = g.shape
    if eyes_arg:
        try:
            v = [float(x) for x in eyes_arg.split(",")]
        except ValueError:
            raise SystemExit("--eyes expects X1,Y1,X2,Y2 in upright pixels") from None
        if len(v) != 4 or not all(0 <= x < bound for x, bound in zip(v, (W, H, W, H))):
            raise SystemExit("--eyes expects two positions inside the upright video frame")
        pts = [(v[0], v[1]), (v[2], v[3])]
        half = [0.07 * max(H, W)] * 2
    else:
        boxes = iris.find_eyes(rgb)
        if boxes is None:
            sys.exit("Could not find two eyes automatically. Pass --eyes X1,Y1,X2,Y2 (pupil positions in the "
                     "first processed frame, upright) - see the README.")
        pts = [(x + w / 2, y + h / 2) for x, y, w, h in boxes]
        half = [0.75 * max(w, h) for x, y, w, h in boxes]
    found = [iris.locate_iris(g, x, y, h) for (x, y), h in zip(pts, half)]
    found.sort(key=lambda e: e[0])
    if outer_report is not None:
        from .outer import refine_video_pair
        found, decisions = refine_video_pair(rgb, found)
        outer_report[:] = decisions
    if not eyes_arg and not iris.plausible_pair(found):
        sys.exit("Inconsistent iris sizes or spacing. Try a different --range or pass --eyes X1,Y1,X2,Y2.")
    vis = rgb.copy()
    for x, y, r in found:
        cv2.circle(vis, (int(x), int(y)), int(r), (0, 255, 0), max(2, int(r / 25)))
    s = 1280 / max(H, W)
    cv2.imwrite(out_png, cv2.cvtColor(cv2.resize(vis, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR))
    return found


def main(argv=None, *, stereo_observer=None):
    a = parse(argv)
    tic = time.perf_counter()
    burst = a.engine == "burst"
    auto = burst and a.calibration == "auto"
    workers = a.workers or min(8, max(2, (os.cpu_count() or 4) - 2))
    cv2.setNumThreads(min(3, workers))
    info = probe(a.input)
    default_dir = os.path.join(os.getcwd(), "results", "auto")
    stem = os.path.splitext(a.output or os.path.join(default_dir,
                             os.path.splitext(os.path.basename(a.input))[0] + "_eyepov.mp4"))[0]
    if not a.output:
        # A second drag-and-drop run must not overwrite the first one.
        base, number = stem, 1
        while any(os.path.exists(stem+ext) for ext in (".mp4", ".json", "_detect.jpg", "_stills",
                                                       "_left.mp4", "_right.mp4", "_unsmoothed.mp4")):
            number += 1
            stem = f"{base}_{number}"
    out_path = stem + ".mp4"
    W, H, fps = info["width"], info["height"], info["fps"]
    start, stop = 0, None
    if a.range:
        s0, s1 = a.range.split(":")
        start, stop = int(s0 or 0), (int(s1) if s1 else None)
    log(f"input  {a.input}: {W}x{H} upright, {float(fps):.2f} fps, ~{info['frames']} frames, rotation {info['rotation']}")

    # 1. find the eyes ---------------------------------------------------------------------------------------
    if start < 0 or (stop is not None and start >= stop):
        sys.exit("Empty or invalid --range")
    destinations = [out_path, stem+".json", stem+"_detect.jpg"]
    if a.per_eye:
        destinations.extend(stem+tag+".mp4" for tag in ("_left", "_right"))
    if a.unsmoothed:
        destinations.append(stem+"_unsmoothed.mp4")
    if any(os.path.exists(p) and os.path.samefile(p, a.input) for p in destinations):
        sys.exit("Input and output paths must be different")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    stream = frames(a.input, info["rotation"], start, stop)
    first = next(stream, None)
    if first is None:
        sys.exit("No video frames in the requested range")
    skipped = 0
    outer_report = [] if a.outer_iris else None
    while True:
        try:
            found = detect(first[1], a.eyes, stem + "_detect.jpg", outer_report)
            break
        except SystemExit:
            if a.eyes or skipped >= round(float(fps)):
                raise
            # A blink at the start should not abort the entire clip.
            first = next(itertools.islice(stream, 2, 3), None)
            if first is None:
                raise
            skipped = first[0]-start
    if skipped:
        log(f"eye    acquired at frame {first[0]}, marking {skipped} earlier frames unavailable")
        stream.close()
        stream = frames(a.input, info["rotation"], start, stop)
    else:
        stream = itertools.chain([first], stream)
    del first
    for (x, y, r), side in zip(found, ("image-left", "image-right")):
        log(f"eye    {side}: centre ({x:.0f}, {y:.0f}), iris radius {r:.1f} px")
    if min(r for _, _, r in found) < 25:
        log("warning: the irises are small in this video (radius < 25 px); expect a soft result.")

    # 2. track both eyes -------------------------------------------------------------------------------------
    tracks = [EyeTrack(n, x, y, r) for (x, y, r), n in zip(found, ("A", "B"))]
    ds = min(1.0, 22.0 / np.mean([r for _, _, r in found]))
    n = 0
    previews = []
    detector = nullcontext()
    if a.gaze:
        from .autogaze import FaceDetector, analyze, load_weights, overlay
        pose_dir = Path("results/gaze/pose")
        a.gaze_model = a.gaze_model or str(pose_dir / "wide/face_landmarker.task")
        a.gaze_calibration = a.gaze_calibration or str(pose_dir / "benchmark/calibration.json")
        try:
            weights = load_weights(a.gaze_calibration)
            detector = FaceDetector(a.gaze_model)
        except (ImportError, RuntimeError, OSError, ValueError) as exc:
            sys.exit(f"--gaze setup failed. Check --gaze-model and --gaze-calibration. {exc}")
        faces = []
    with detector as face:
        for i, rgb in stream:
            if a.gaze:
                faces.append(face.measure(cv2.flip(rgb, 1) if a.mirrored else rgb))
            if auto:
                previews.append(thumbnail(rgb))
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            small = cv2.GaussianBlur(cv2.resize(gray, None, fx=ds, fy=ds, interpolation=cv2.INTER_AREA), (0, 0), 1.0)
            for tr in tracks:
                tr.step(n, rgb, gray, small, ds)
                if n < skipped:
                    tr.rows[-1][6] = 0.
                    tr.tmpls.clear()
                    tr.last_add = -999
            n += 1
            if n % 60 == 0:
                log(f"track  {n} frames  ({time.perf_counter() - tic:.0f} s)")
    del rgb, small, gray
    for tr in tracks:
        tr.finish()
        if not tr.valid.any() and not burst:
            sys.exit("Classic mode needs at least one tracked frame per eye. Try --engine burst.")
        log(f"track  eye {tr.name}: {int(tr.valid.sum())}/{n} usable frames, iris radius {tr.r_ref:.1f} px")

    if a.separate_iris:
        from .separation import check_closure
        veto = check_closure(tracks)
        log(f"iris   bilateral brightness check rejected {len(veto)} more frames")

    tracked = time.perf_counter()
    cv2.setNumThreads(1)
    # 3. enhance, re-project, grade, write -------------------------------------------------------------------
    # without mirroring, the eye on the image's left is the person's right eye
    left_idx = 1 if not a.mirrored else 0
    order = [left_idx, 1 - left_idx]
    labels = ["LEFT EYE", "RIGHT EYE"]
    offsets = [a.offset_left, a.offset_right]
    closeups = [a.closeup_left, a.closeup_right]
    use_close = any(c is not None for c in closeups)
    rect = a.shape == "rect"
    if a.fov is None:
        a.fov = 200.0 if rect else 140.0
    if rect:
        D, FW, FH, TS = 620, 1920, 1080, 290                 # D = panel height; panels are 930 x 620
    elif use_close:
        D, FW, FH, TS = 640, 1920, 820, 290
    else:
        D, FW, FH, TS = 900, 1920, 1080, 140
    reach = a.reach if a.reach is not None else (1.4 if rect else 0.985)
    focal = max(W, H) * a.focal35 / 36.0
    # Grade at no less than about two samples per native eye pixel, then
    # resize the graded result for presentation. Preserve exact panel aspect.
    work = min(D, max(320, 4*int(np.ceil(max(tr.r_ref for tr in tracks))))) if burst else D
    proj = Projector(a.fov, work, a.mirrored, focal, (W, H), shape=a.shape, aspect=1.5, reach=reach, projection=a.projection)
    PW, PH = (3*D//2 if rect else D), D
    roi = max(1.1, reach + .05)
    enh = [Burst(tracks[k], a, roi) if burst else
           Enhancer(tracks[k], a.scale, a.window, roi=roi, rl_iter=a.sharpen, denoise=a.denoise, median=a.median)
           for k in order]
    calibration = calibrate_pair(enh, previews, float(fps), start, a.sharpen, workers) if auto else {}
    for eye, model in calibration.items():
        log(f"screen eye {eye}: {model['status']}")
    del previews
    if a.gaze:
        gaze = analyze(faces, [e.tr for e in enh], calibration, offsets, proj, (PW, PH), weights, start)
        del faces
        log(f"gaze   displayed estimates per eye {gaze['shown']} over {n} frames")
    layers = {}
    if a.separate_iris:
        from .separation import IrisLayers
        for e in enh:
            layers[e.tr.name] = IrisLayers(e, float(fps))
            blocks = layers[e.tr.name].report
            log(f"iris   eye {e.tr.name}: subtraction in {sum(b['applied'] for b in blocks)}/{len(blocks)} blocks")
    calibrated = time.perf_counter()
    deconv = Deconvolver(a.deconv_kernel, a.deconv_iter, a.scale) if (a.deconv or a.deconv_kernel) else None
    graders = [Grader(a.saturation, a.contrast, a.detail, gamma=.70 if burst else .9) for _ in order]
    lag = (min(6, a.smooth_window) if burst else a.smooth_window) if a.smooth else 0
    smoothers = [(Stabilizer(proj, a.smooth_fast, lag) if burst else
                  Smoother(fast=a.smooth_fast, slow=a.smooth_slow, lag=lag)) if lag else None for _ in order]
    repeat = max(1, int(round(1 / a.speed))) if (a.repeat_frames or not burst) else 1
    # One encoded frame per exposure plays equally slowly at a lower stream rate.
    fps = fps * Fraction(str(a.speed)) * repeat
    wr = Writer(out_path, FW, FH, fps, a.crf, preset="veryfast")
    wr_raw = Writer(stem + "_unsmoothed.mp4", FW, FH, fps, a.crf, preset="veryfast") if (a.unsmoothed and a.smooth) else None
    per = [Writer(f"{stem}_{lab.split()[0].lower()}.mp4", PW, PH, fps, a.crf, preset="veryfast") for lab in labels] if a.per_eye else None
    if a.stills:
        os.makedirs(stem + "_stills", exist_ok=True)
    title = ("Rectilinear view   " if a.projection == "rectilinear" else "Eye-reflection POV   ") + os.path.basename(a.input)
    speed_note = f"{a.speed:g}x speed" if a.speed != 1 else ""
    pend = [dict() for _ in order]          # t -> (raw view, alpha, core, thumb, note, closed, stats)

    # Stage 1. Match simultaneous crops before projection or display reversal.
    if a.stereo_iris:
        from .stereo import separate_pair
        stereo_records = [None]*n
        canonical = sorted((0, 1), key=lambda k: enh[k].tr.name)

    def prepare(k, t):
        e = enh[k]
        tr = e.tr
        hr, used, tref = e.frame(t)
        if deconv is not None and tr.valid[t]:
            hr = deconv(hr)
        observed = hr
        if a.separate_iris and tr.valid[t]:
            hr = layers[tr.name].apply(hr, t, e.r*e.S)
        return observed, hr, used, tref

    def project(k, t, hr, used, tref):
        e, off = enh[k], offsets[k]
        tr = e.tr
        view, alpha, core = proj.render(hr, e.S, e.Rh, e.r, tr.center[tref], off)
        closed = not tr.valid[t]
        pend[k][t] = (view, alpha, core, thumb(e.native(tref) * 255, TS),
                      "" if closed else f"{used} frames fused" + (", smoothed" if a.smooth else ""), closed,
                      None if closed else measure(view, alpha, core))
        return view

    def heavy(k, t):
        return project(k, t, *prepare(k, t)[1:])

    def heavy_pair(t):
        parts = [prepare(k, t) for k in canonical]
        raw, mono = ([p[j] for p in parts] for j in (0, 1))
        radii = [enh[k].r*enh[k].S for k in canonical]
        result = mono
        debug = {} if stereo_observer is not None else None
        if not all(e.tr.valid[t] for e in enh):
            stats = dict(applied=False, reason="tracking gap")
        elif min(e.r for e in enh) < 25:
            stats = dict(applied=False, reason="iris too small")
        else:
            result, stats = separate_pair(raw, mono, radii, debug)
        stereo_records[t] = dict(frame=start+t, **stats)
        if stereo_observer is not None:
            stereo_observer(start+t, raw, mono, result, radii, stats, debug)
        views = [None, None]
        for j, k in enumerate(canonical):
            views[k] = project(k, t, result[j], *parts[j][2:])
        return views

    def finish_view(v, closed):
        if work != D:
            v = cv2.resize(v, (PW, PH), interpolation=cv2.INTER_CUBIC)
        if closed:
            v = (v * 0.35).astype(np.uint8)
            text(v, "eye closed / not tracked", PW // 2 - 170 * D // 900, PH // 2, 0.9 * D / 900, (235, 235, 235), 2)
        return v

    def close_crop(v, k):
        c = closeups[k]
        if c is None:
            return None
        ppd = (PW / 2) / (a.fov / 2)
        cx, cy = PW / 2 + c[0] * ppd, PH / 2 + c[1] * ppd
        half = a.closeup_fov / 2 * ppd
        if a.projection == "rectilinear":
            f = PW/2 / np.tan(np.deg2rad(a.fov/2))
            cx, cy = np.array([PW/2, PH/2])+f*np.tan(np.deg2rad(c))
            half = f*np.tan(np.deg2rad(a.closeup_fov/2))
        s = 290 / (2 * half)
        M = np.float32([[s, 0, -(cx - half) * s], [0, s, -(cy - half) * s]])
        return cv2.warpAffine(v, M, (290, 290), flags=cv2.INTER_LANCZOS4, borderValue=(16, 20, 26))

    def lay(vs, thumbs, ns, cs, t):
        args = dict(title=title, time_s=(start + t) / float(info["fps"]), progress=(t + 1) / n, fov=a.fov, note=speed_note)
        if rect:
            return compose_rect(vs, labels, thumbs, ns, cs, a.closeup_fov, W=FW, H=FH, **args)
        if use_close:
            return compose_closeup(vs, labels, thumbs, ns, cs, a.closeup_fov, W=FW, H=FH, D=D, **args)
        return compose(vs, labels, thumbs, ns, W=FW, H=FH, D=D, **args)

    # Stage 3 (worker pool): smooth, grade and lay out frame t. `states` were computed in order in stage 2.
    def finish(t, states):
        views, thumbs, notes, closes, raws = [], [], [], [], []
        for k in (0, 1):
            raw, alpha, core, th, note, closed, _ = pend[k][t]
            sm = smoothers[k].make(t) if smoothers[k] is not None else raw
            v = finish_view(graders[k].apply(sm, alpha, states[k]), closed)
            if a.gaze:
                record = gaze["frames"][t][enh[k].tr.name]
                overlay(v, record)
            views.append(v); thumbs.append(th); notes.append(note); closes.append(close_crop(v, k))
            if wr_raw is not None:
                raws.append(finish_view(graders[k].apply(raw, alpha, states[k]), closed))
                if a.gaze:
                    overlay(raws[-1], record)
        frame = lay(views, thumbs, notes, closes, t)
        rawf = lay(raws, thumbs, ["unsmoothed"] * 2, [close_crop(v, k) for k, v in enumerate(raws)], t) if raws else None
        return frame, rawf, views

    def write(t, result):
        frame, rawf, views = result
        wr.write(frame, repeat)
        if rawf is not None:
            wr_raw.write(rawf, repeat)
        if per:
            for k in (0, 1):
                per[k].write(views[k], repeat)
        if a.stills and t % a.stills == 0:
            cv2.imwrite(os.path.join(stem + "_stills", f"frame_{start + t:05d}.png"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        for k in (0, 1):
            pend[k].pop(t, None)
            if smoothers[k] is not None:
                smoothers[k].evict_before(t + 1)
        if (t + 1) % 30 == 0:
            log(f"render {t + 1}/{n}  ({time.perf_counter() - tic:.0f} s)")

    pool = ThreadPoolExecutor(workers)
    ahead = 2 * workers
    heavy_jobs, finish_jobs = {}, {}
    next_heavy = 0
    next_write = 0

    def submit_heavy_upto(limit):
        nonlocal next_heavy
        while next_heavy < min(limit, n):
            heavy_jobs[next_heavy] = (pool.submit(heavy_pair, next_heavy) if a.stereo_iris else
                                      [pool.submit(heavy, k, next_heavy) for k in (0, 1)])
            next_heavy += 1

    def drain(block_until):
        """Write finished frames in order; block until frame `block_until` is written."""
        nonlocal next_write
        while next_write in finish_jobs and (next_write <= block_until or finish_jobs[next_write].done()):
            write(next_write, finish_jobs.pop(next_write).result())
            enh[0].release_before(next_write); enh[1].release_before(next_write)
            next_write += 1

    submit_heavy_upto(ahead)
    for t in range(n):
        # Stage 2 (in order, cheap): collect frame t, feed the smoothers, update the grading statistics.
        jobs = heavy_jobs.pop(t)
        views = jobs.result() if a.stereo_iris else [job.result() for job in jobs]
        for k, view in enumerate(views):
            if smoothers[k] is not None:
                e = enh[k]
                smoothers[k].store(t, view, bool(e.tr.valid[t]), int(e.seg[t]))
        submit_heavy_upto(t + 1 + ahead)
        s = t - lag
        if s >= 0:
            states = [graders[k].update(pend[k][s][6]) for k in (0, 1)]
            finish_jobs[s] = pool.submit(finish, s, states)
        drain(s - ahead)
    for s in range(max(0, n - lag), n):
        states = [graders[k].update(pend[k][s][6]) for k in (0, 1)]
        finish_jobs[s] = pool.submit(finish, s, states)
    drain(n - 1)
    pool.shutdown()
    wr.close()
    for w in ([wr_raw] if wr_raw else []) + (per or []):
        w.close()
    now = time.perf_counter()
    options = vars(a).copy()
    if not a.gaze:
        for key in ("gaze", "gaze_model", "gaze_calibration"):
            options.pop(key)
    for key in ("input", "output", "deconv_kernel", "gaze_model", "gaze_calibration"):
        if options.get(key):
            options[key] = os.path.basename(options[key])
    report = dict(input=os.path.basename(a.input), engine=a.engine, scale=a.scale, workers=workers,
                  source_start=start, source_frames=n, source_fps=float(info["fps"]),
                  encoded_frames=wr.count, encoded_fps=float(fps), panel_height=PH, work_height=work,
                  tracking={tr.name: dict(valid=int(tr.valid.sum()), radius=float(tr.r_ref)) for tr in tracks},
                  screen=calibration, options=options, panel_order=[tracks[k].name for k in order],
                  seconds=dict(track=tracked-tic, calibration=calibrated-tracked,
                               render=now-calibrated, total=now-tic))
    if a.gaze:
        report["gaze"] = gaze
    if outer_report is not None:
        report["outer_iris"] = dict(zip(("A", "B"), outer_report))
    if a.stereo_iris:
        report["stereo_iris"] = dict(order=[enh[k].tr.name for k in canonical], frames=stereo_records)
    if a.separate_iris:
        report["iris_closure_veto"] = [start+t for t in veto]
        report["iris_separation"] = {
            name: [dict(block, start=block["start"]+start, stop=block["stop"]+start)
                   for block in model.report] for name, model in layers.items()}
    with open(stem + ".json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    log(f"done   {out_path}  ({wr.count} frames, {time.perf_counter() - tic:.0f} s)")
    return out_path


def run():
    """Console-script entry point. main() returns the rendered path to Python callers."""
    main()


if __name__ == "__main__":
    run()
