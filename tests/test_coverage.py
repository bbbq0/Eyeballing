"""Regression tests for peripheral objects, including incomplete source photographs."""
import contextlib
import io
import unittest

import cv2
import numpy as np

from eyepov.cli import parse
from eyepov.project import Projector, full_iris_fov, project_region


class CoverageTests(unittest.TestCase):
    def setUp(self):
        self.center = (170, 140)
        self.radius = 120
        self.im = np.zeros((290, 360), dtype=np.uint8)
        # Peripheral ring-shaped object with an asymmetric support below it.
        cv2.circle(self.im, (256, 132), 23, 255, 4)
        cv2.line(self.im, (256, 156), (256, 179), 255, 3)

    def test_whole_object_beyond_the_default_perspective(self):
        old = Projector(94, 320, shape="rect", projection="rectilinear")
        cropped, _ = old.render_frame(self.im, self.center, self.radius)
        full = Projector(full_iris_fov(), 480, reach=1.)
        wide, ok = full.render_frame(self.im, self.center, self.radius)
        self.assertGreater(cropped[:, 0].max(), 0)
        self.assertEqual(wide[:, 0].max(), 0)
        self.assertEqual(len(cv2.findContours((cropped > 127).astype('uint8'),
                                              cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]), 1)
        self.assertTrue(ok[240, 240])
        self.assertFalse(ok[0, 0])
        self.assertEqual(wide[:, 240:].max(), 0)
        # A closed ring has an interior contour.
        self.assertEqual(len(cv2.findContours((wide > 127).astype('uint8'),
                                              cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]), 2)

    def test_largest_offset_fits_all_four_directions_in_video_and_still(self):
        offsets = [(.18, -.14), (0., .09)]
        fov = full_iris_fov(*offsets)
        self.assertGreater(fov, full_iris_fov())
        for dx, dy in [(94, 0), (-94, 0), (0, 94), (0, -94)]:
            frame = np.zeros((230, 230), np.uint8)
            cv2.circle(frame, (115+dx, 115+dy), 3, 255, -1)
            p = Projector(fov, 300, reach=1.)
            for offset in offsets:
                direct, ok = p.render_frame(frame, (114.5, 114.5), 100., offset)
                video, alpha, _ = p.render(frame, 1, 115, 100., None, offset)
                self.assertGreater((video * alpha).max(), 180)
                self.assertEqual(direct[ok].max(), 255)
                # Linear still and cubic video sampling can break ties differently.
                np.testing.assert_allclose(np.argwhere(direct > 127).mean(0),
                                           np.argwhere(video*alpha > 127).mean(0), atol=.6)

    def test_clipped_photo_has_no_replicated_edges(self):
        p = Projector(full_iris_fov(), 301, reach=1.)
        view, ok = p.render_frame(np.full((80, 120, 3), 232, 'uint8'), (28, 15), 70)
        self.assertTrue(ok.any() and (~ok).any())
        self.assertTrue((view[~ok] == 0).all())
        self.assertTrue((view[ok] == 232).all())

    def test_region_fit_and_mirror_parity(self):
        for size in [(500, 240), (211, 360)]:
            a, valid = project_region(self.im, self.center, self.radius, self.im, size)
            b, _ = project_region(self.im, self.center, self.radius, self.im, size, mirrored=True)
            np.testing.assert_array_equal(a, b[:, ::-1])
            self.assertEqual(a.shape, size[::-1])
            y, x = np.nonzero(a > 127)
            self.assertTrue(valid[y, x].all())
            self.assertGreater(min(x.min(), y.min(), size[0]-1-x.max(), size[1]-1-y.max()), 5)
            self.assertEqual(len(cv2.findContours((a > 127).astype('uint8'),
                                                  cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]), 2)

    def test_invalid_regions_and_projection_options(self):
        for mask in (self.im[:8], np.zeros_like(self.im), np.ones_like(self.im)):
            with self.assertRaises(ValueError):
                project_region(self.im, self.center, self.radius, mask)
        with self.assertRaises(ValueError):
            full_iris_fov((.5, 0.))
        self.assertEqual(parse(["in.mov"]).shape, "rect")
        opts = parse(["in.mov", "--full-iris", "--offset-left", "0,-0.15"])
        self.assertEqual((opts.shape, opts.projection, opts.reach), ("circle", "fisheye", 1.))
        self.assertAlmostEqual(opts.fov, full_iris_fov((0., -.15)))
        for flag in (["--fov", "100"], ["--projection", "rectilinear"], ["--offset-left", ".45,0"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                parse(["in.mov", "--full-iris", *flag])
