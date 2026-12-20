"""Behavior of the optional two-eye filter on known patterns."""
from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from examples.synthetic import CENTERS, make_input
from eyepov.cli import main, parse
from eyepov.separation import DIST, R, X, Y, encode, fit, linear
from eyepov.stereo import separate_pair
from eyepov.videoio import frames


def sample(k, present=True):
    # Different textures, same pupil rim. The chart stays fixed between frames.
    angle = np.arctan2(Y, X)
    tint = np.float32([.10, .16, .075])
    iris = (1+.17*np.sin((43+8*k)*angle+k)+.09*np.cos(Y/6+k))
    base = .005 + tint*(iris*np.clip((DIST-31)/3, 0., 1.))[..., None]
    u, v = X-27-17*k, Y+17+8*k
    signal = np.zeros_like(base)
    if present:
        rect = (abs(u) < 20) & (abs(v) < 26)
        signal[rect] = [.095, .094, .089]
        signal[rect & (abs(v-3) < 4)] = [.025, .023, .019]
        signal[(u+42)**2+(v-14)**2 < 12**2] = [.02, .063, .099]
        signal = cv2.GaussianBlur(signal, (0, 0), 1.5)
    raw = encode(base+signal)
    return raw, fit([raw]*5, R).subtract(raw, R), signal


class TestStereo(unittest.TestCase):
    def test_options(self):
        self.assertFalse(parse(["clip.mp4"]).separate_iris)
        self.assertFalse(parse(["clip.mp4", "--separate-iris"]).stereo_iris)
        self.assertTrue(parse(["clip.mp4", "--stereo-iris"]).separate_iris)
        with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
            parse(["clip.mp4", "--stereo-iris", "--engine", "classic"])

    def test_no_chart_on_second_eye(self):
        a, b = sample(0), sample(1, False)
        original = [a[1], b[1]]
        result, info = separate_pair([a[0], b[0]], original, [R, R])
        self.assertFalse(info["applied"])
        self.assertIs(result, original)

    def test_no_chart_on_either_eye(self):
        a, b = sample(0, False), sample(1, False)
        mono = [a[1], b[1]]
        result, info = separate_pair([a[0], b[0]], mono, [R, R])
        self.assertFalse(info["applied"])
        self.assertIs(result, mono)

    def test_disparity_and_recovery(self):
        a, b = sample(0), sample(1)
        debug = {}
        observed, filtered = [a[0], b[0]], [a[1], b[1]]
        result, info = separate_pair(observed, filtered, [R, R], debug)
        self.assertTrue(info["applied"])
        self.assertAlmostEqual(info["dx"], 17., delta=2.5)
        self.assertAlmostEqual(info["dy"], -8., delta=2.5)
        roi = DIST < 76

        def error(q):
            return np.mean((linear(q)[roi]-a[2][roi])**2)

        self.assertLess(error(result[0]), error(a[1]))
        for i, f in enumerate(result):
            self.assertTrue(np.isfinite(f).all())
            self.assertTrue((f >= 0).all())
            self.assertTrue((f <= np.maximum(observed[i], filtered[i])).all())
            np.testing.assert_array_equal(f[DIST > 100], filtered[i][DIST > 100])
        json.dumps(info, allow_nan=False)

    def test_different_scales_and_outer_pixels(self):
        a, b = sample(0), sample(1)

        def pad(x, size):
            return cv2.resize(cv2.copyMakeBorder(x, 44, 44, 44, 44, cv2.BORDER_REPLICATE), (size, size))

        raw = [pad(a[0], 312), pad(b[0], 468)]
        mono = [pad(a[1], 312), pad(b[1], 468)]
        output, info = separate_pair(raw, mono, [100., 150.])
        self.assertTrue(info["applied"])
        for x, y in zip(mono, output):
            self.assertEqual(x.shape, y.shape)
            np.testing.assert_array_equal(x[:28], y[:28])
            np.testing.assert_array_equal(x[:, -28:], y[:, -28:])

    def test_bad_radius(self):
        a = sample(0)
        with self.assertRaises(ValueError):
            separate_pair([a[0]]*2, [a[1]]*2, [100., 0.])

    def test_pipeline(self):
        work = Path("results/tests")
        work.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=work) as temp:
            source = Path(temp)/"source.mp4"
            target = Path(temp)/"out.mp4"
            make_input(source, count=6)
            main([str(source), "-o", str(target), "--range", "1:5", "--eyes", CENTERS,
                  "--workers", "2", "--projection", "rectilinear", "--stereo-iris"])
            report = json.loads(target.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(report["stereo_iris"]["order"], ["A", "B"])
            self.assertEqual([r["frame"] for r in report["stereo_iris"]["frames"]], [1, 2, 3, 4])
            self.assertEqual(len(list(frames(str(target)))), 4)
