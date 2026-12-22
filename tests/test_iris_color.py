"""Offline regression checks for the single-photograph comparison."""
import io
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from examples.iris_color import lower_arc, main, project_views
from eyepov.iris_color import compare_iris
from eyepov.separation import DIST, R, X, Y, encode, fit, linear


def sample(pigment):
    fibers = .09 + .02*np.cos(30*np.arctan2(Y, X))
    iris = np.where(DIST < 32, .003, fibers)[..., None]*np.float32(pigment)
    patch = (np.abs(X-55) < 10) & (np.abs(Y) < 8)
    return encode(iris + .35*patch[..., None])


class IrisColorTests(unittest.TestCase):
    def test_signal_and_regions(self):
        for pigment in ([1.8, .75, .45], [.55, .95, 1.5]):
            with self.subTest(pigment=pigment):
                rgb = sample(pigment)
                copy = rgb.copy()
                result = compare_iris(rgb, R)
                self.assertEqual(result.color_reason, "estimated")
                self.assertTrue(np.isfinite(result.color).all())
                self.assertGreaterEqual(result.color.min(), 0.)
                self.assertLessEqual(result.color.max(), 1.)
                np.testing.assert_array_equal(rgb, copy)
                keep = (DIST < 18) | (DIST >= 102)
                np.testing.assert_array_equal(result.color[keep], rgb[keep])
                dark = (DIST > 45) & (DIST < 76) & (X < 0)
                glint = (np.abs(X-55) < 7) & (np.abs(Y) < 5)
                self.assertLess(linear(result.color)[dark].mean(), .04)
                self.assertGreater(linear(result.color)[glint].mean(), .25)
                np.testing.assert_allclose(result.standard, fit([rgb], R).subtract(rgb, R))

    def test_bypasses(self):
        gray = sample([1, 1, 1])
        for rgb, r in [(gray, R), (gray, 20), (np.full_like(gray, .25), R)]:
            result = compare_iris(rgb, r)
            self.assertNotEqual(result.color_reason, "estimated")
            np.testing.assert_array_equal(result.color, rgb)

    def test_invalid_inputs(self):
        rgb = sample([1, .7, .35])
        for image in (rgb[:-1], rgb[:, :, 0], np.uint8(rgb*255),
                      np.full_like(rgb, np.nan), rgb+1., -rgb):
            with self.assertRaises(ValueError):
                compare_iris(image, R)
        for radius in (0, -1, 120, np.inf, np.nan):
            with self.assertRaises(ValueError):
                compare_iris(rgb, radius)

    def test_arc_follows_lower_rim(self):
        # At the center of the strip, the arc runs vertically down the image.
        rows = np.indices((560, 880), dtype=np.float32)[0]
        arc = lower_arc(rows, (450, 302, 107, 152))
        self.assertEqual(arc.shape, (88, 780))
        np.testing.assert_allclose(arc[[0, -1], 390], [409, 454], atol=.1)
        for invalid in [(450, 302, 152, 107), (5, 302, 107, 152), (450, 302, 0, np.inf)]:
            with self.assertRaises(ValueError):
                lower_arc(rows, invalid)

    def test_partial_crop_padding_stays_dark(self):
        frame = np.full((180, 180, 3), 65, np.uint8)
        views, _, _ = project_views(frame, (30, 90, 76), detail=True)
        missing = np.all(views[0] == 0, axis=-1)
        self.assertGreater(missing.mean(), .15)
        np.testing.assert_array_equal(views[3][missing], 0)

    def test_example_creates_new_file(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"eye.png"
            target = Path(folder)/"comparison.png"
            rgb = np.uint8(255*sample([1.8, .75, .45]))
            cv2.imencode(".png", rgb[:, :, ::-1])[1].tofile(path)
            args = [str(path), "--circle", "112", "112", "100",
                    "--arc", "450", "302", "107", "152", "-o", str(target)]
            main(args)
            original = target.read_bytes()
            decoded = cv2.imdecode(np.frombuffer(original, np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(decoded.shape, (862, 1624, 3))
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(args)
            self.assertEqual(target.read_bytes(), original)
