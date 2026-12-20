"""Small deterministic, local regression tests. No personal footage required."""
import math
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from eyepov.burst import Burst
from eyepov.cli import parse
from eyepov.phone import calibrate, correct, check_parity, _fit
from eyepov.project import Projector
from eyepov.smooth import Stabilizer
from eyepov.track import EyeTrack


def example(flip=False, lag=3, negative=False, drop=False):
    rng = np.random.default_rng(813)
    n = 55
    # A stationary broad layout with varying fine content, like a camera preview.
    bg = rng.uniform(15, 240, (6, 4, 3))
    small = np.array([cv2.resize((.65*bg+.35*rng.uniform(0, 255, bg.shape)).astype(np.uint8),
                                 (90, 160), interpolation=cv2.INTER_CUBIC) for _ in range(n)])
    tiles = []
    for t in range(n):
        a = rng.normal(0.17, .012, (144, 144, 3)).astype(np.float32)
        if not negative and not (drop and t > 30):
            x = cv2.resize(small[max(0, t-lag)], (21, 38), interpolation=cv2.INTER_AREA)
            if flip:
                x = cv2.flip(x, 1)
            img = np.zeros_like(a)
            img[50:88, 57:78] = x.astype(np.float32)/255
            mat = cv2.getRotationMatrix2D((67, 68.5), -7., 1.)
            img = cv2.warpAffine(img, mat, (144, 144))
            a += .38*cv2.GaussianBlur(img, (0, 0), 1.0)
        tiles.append(a)
    eye = SimpleNamespace(r=60., Rh=72, good=np.arange(n), native=tiles.__getitem__)
    return eye, small


class CalibrationTests(unittest.TestCase):
    def test_delayed_preview_both_parities(self):
        for flip in [True, False]:
            with self.subTest(flip=flip):
                e, previews = example(flip)
                m = calibrate(e, previews, 30.)
                self.assertEqual(m.get("flip_preview"), flip, m)
                self.assertEqual(m["lag_frames"], 3)
                self.assertGreater(m["registration_ncc"], .75)
                self.assertGreater(m["validation_start"]-m["lag_frames"], m["train_end"])
                self.assertLess(abs(np.median([s["dx"] for s in m["samples"]])+4.5), 2.)
                if m.get("amount"):
                    self.assertGreater(m["corrected_ncc"], m["validation_ncc"])
                x = np.full((60, 60, 3), .25, np.float32)
                np.testing.assert_allclose(correct(x, m, 1), x, atol=1e-6)

    def test_missing_or_disappearing_screen(self):
        for kind in [dict(negative=True), dict(drop=True)]:
            e, p = example(**kind)
            m = calibrate(e, p, 30.)
            self.assertFalse(m["applied"], m)
            x = p[0]
            self.assertIs(correct(x, m, 1), x)

    def test_disagreeing_eyes_deactivate_both(self):
        models = [dict(applied=True, flip_preview=flip, default_ncc=.6, validation_ncc=.6,
                       corrected_ncc=.7, amount=1., chroma_gain=1.3) for flip in (True, False)]
        check_parity(models)
        for m in models:
            self.assertFalse(m["applied"])
            self.assertEqual(m["amount"], 0.)
            self.assertEqual(m["chroma_gain"], 1.)

    def test_known_chroma_attenuation(self):
        rng = np.random.default_rng(80)
        pairs = []
        for _ in range(10):
            y = rng.uniform(.25, .7, (36, 20)).astype(np.float32)
            pattern = rng.uniform(-.1, .1, y.shape).astype(np.float32)
            chroma = np.stack([pattern, -.299/.587*pattern, np.zeros_like(y)], -1)
            pairs.append((y[..., None] + .8*chroma, y[..., None]+chroma))
        m = _fit(pairs[:5], pairs[5:], 0)
        self.assertAlmostEqual(m["chroma_gain"], 1.25, places=3)
        self.assertTrue(m["applied"])

    def test_short_and_blank(self):
        e, p = example()
        self.assertFalse(calibrate(e, np.zeros_like(p), 30.)["applied"])
        e.good = e.good[:8]
        self.assertFalse(calibrate(e, p[:8], 30.)["applied"])


class RenderTests(unittest.TestCase):
    def test_vector_projection_equivalence(self):
        for mirrored in (True, False):
            for shape in ("rect", "circle"):
                p = Projector(170., 96, mirrored, shape=shape, reach=1.35)
                half, r = 90, 60.
                y, x = np.indices((p.h, p.w), dtype=float)
                x = (x+.5-p.w/2)/(p.w/2)
                y = (y+.5-p.h/2)/(p.w/2)
                phi, theta = np.arctan2(y, x), np.hypot(x, y)*math.radians(85.)
                # Independent ray-bisector calculation in a tilted camera basis.
                d = np.array([.1, .2, 1.])
                d /= np.linalg.norm(d)
                e = np.array([1., 0., 0.])-d*d[0]
                e /= np.linalg.norm(e)
                b = np.cross(d, e)
                right = e if mirrored else -e
                v = (np.cos(phi)[..., None]*right+np.sin(phi)[..., None]*b)*np.sin(theta)[..., None]
                v -= (1.+np.cos(theta))[..., None]*d
                v /= np.linalg.norm(v, axis=-1, keepdims=True)
                expected = np.stack([v @ e, v @ b], -1)*r*7.8/5.8+r*np.array([.02, -.03])+half-.5
                a, b, alpha, core = p._maps(1, half, r, (.02, -.03))
                mx, my = cv2.convertMaps(a, b, cv2.CV_32FC1)
                np.testing.assert_allclose(np.stack([mx, my], -1), expected, atol=.016)
                self.assertTrue(np.all((alpha >= 0) & (alpha <= 1)))
                self.assertTrue(core.any())

    def test_bad_track_remains_invalid(self):
        eye = EyeTrack("A", 45, 45, 20)
        eye.crops = [np.zeros((90, 90, 3), np.uint8)]*5
        eye.origins = [(0., 0.)]*5
        eye.rows = [[45, 45, 45, 45, 20, .1, .9, 0]]*5
        tr = eye.finish()
        self.assertFalse(tr.valid.any())
        self.assertTrue(np.isfinite(tr.center).all())
        e = Burst(tr, parse(["input.mov"]), 1.45)
        self.assertEqual(e.frame(0)[1:], (0, 0))
        tr.valid[:] = [True, True, False, True, True]
        tr.sharp[:] = 1.
        e = Burst(tr, parse(["input.mov"]), 1.45)
        self.assertEqual(e.frame(1)[1:], (2, 1))

    def test_stabilizer_preserves_segment_boundaries(self):
        proj = Projector(140., 96)
        s = Stabilizer(proj, 4., 6)
        x = np.random.default_rng(19).uniform(.1, .6, (96, 96, 3)).astype(np.float32)
        s.store(0, x, True, 0)
        s.store(1, x+.05, False, 1)
        s.store(3, x+.05, True, 1)
        np.testing.assert_array_equal(s.make(0), x)
        np.testing.assert_array_equal(s.make(1), x+.05)

    def test_legacy_flags(self):
        self.assertEqual(parse(["x"]).engine, "burst")
        self.assertEqual(parse(["x", "--deconv"]).engine, "classic")
        self.assertEqual(parse(["x", "--unsmoothed"]).scale, 3)


if __name__ == "__main__":
    unittest.main()
