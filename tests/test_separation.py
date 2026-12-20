"""Regression checks for optional iris suppression. No public or personal files."""
import unittest
from types import SimpleNamespace

import numpy as np
from eyepov.cli import parse
from eyepov.separation import DIST, R, X, Y, IrisLayers, check_closure, encode, fit, linear


class SeparationTests(unittest.TestCase):
    @staticmethod
    def image(shift=0):
        angle = np.arctan2(Y, X)
        pattern = np.where(DIST < 34, .01, .18 + .04 * np.sin(27 * angle))
        background = pattern[..., None] * np.float32([.55, .75, 1.0])
        patch = (abs(X - shift) < 11) & (abs(Y - 33) < 8)
        return encode(background + .28 * patch[..., None])

    def test_opt_in_and_transfer(self):
        self.assertFalse(parse(["x"]).separate_iris)
        self.assertTrue(parse(["x", "--separate-iris"]).separate_iris)
        ramp = np.linspace(0, 1, 250)
        np.testing.assert_allclose(encode(linear(ramp)), ramp, atol=3e-7)

    def test_small_flat_or_invalid_eyes(self):
        image = self.image()
        self.assertIs(fit([image], 19).subtract(image, 19), image)
        self.assertIsNone(fit([np.full_like(image, .29)], R).background)
        with self.assertRaises(ValueError):
            fit([], R)
        with self.assertRaises(ValueError):
            fit([np.full_like(image, np.nan)], R)

    def test_moving_glint_survives(self):
        model = fit([self.image(i) for i in (-48, -36, -22, 22, 36, 48)], R)
        self.assertEqual(model.report["reason"], "estimated")
        image = self.image()
        out = linear(model.subtract(image, R))
        self.assertGreater(out[(abs(X) < 8) & (abs(Y-33) < 6)].mean(), .21)
        ring = (DIST > 47) & (DIST < 73)
        self.assertLess(out[ring].mean(), .36 * linear(image)[ring].mean())
        np.testing.assert_array_equal(model.subtract(image, R)[DIST > 103], image[DIST > 103])

    def test_isolate_runs(self):
        valid = np.array([1, 1, 0, 1, 1], dtype=bool)
        eye = SimpleNamespace(tr=SimpleNamespace(valid=valid), r=R,
                              native=self.image, _roi={}, _bp={})
        m = IrisLayers(eye, 30)
        self.assertEqual([(r["start"], r["stop"]) for r in m.report], [(0, 2), (3, 5)])
        self.assertIsNot(m.frames[1], m.frames[3])
        self.assertIsNone(m.frames[2])

    def test_guard_requires_both_centers_to_change(self):
        def track(levels):
            return SimpleNamespace(valid=np.ones(9, bool),
                                   crops=[np.full((60, 60, 3), x, np.uint8) for x in levels],
                                   radius=np.full(9, 19.), center=np.full((9, 2), 30.),
                                   origins=np.zeros((9, 2)))
        tracks = [track([15]*5+[72, 72, 15, 15]), track([15]*5+[18, 51, 15, 15])]
        self.assertEqual(check_closure(tracks), [6])
        for tr in tracks:
            self.assertTrue(tr.valid[5])
            self.assertFalse(tr.valid[6])
