"""Synthetic gaze checks. No face model, private imagery or fitted weights required."""
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from examples.synthetic import CENTERS, make_input
from eyepov.autogaze import analyze, corrected_ray, load_weights, panel_point
from eyepov.cli import main, parse
from eyepov.gaze import estimate, panel_pixel, reflection_pixel
from eyepov.project import Projector


def scratch():
    work = Path("results/tests")
    work.mkdir(parents=True, exist_ok=True)
    return TemporaryDirectory(dir=work)


class AutomaticGazeTests(unittest.TestCase):
    def test_opt_in(self):
        self.assertFalse(parse(["input.mov"]).gaze)
        self.assertTrue(parse(["input.mov", "--gaze"]).gaze)
        for flag in ("--gaze-model", "--gaze-calibration"):
            with self.subTest(flag=flag), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse(["input.mov", flag, "unused"])

    def test_calibration(self):
        with scratch() as tmp:
            file = Path(tmp) / "fit.json"
            w = np.arange(22).reshape(11, 2).tolist()
            for data in ({"w": w}, {"5": {"w": w}}):
                file.write_text(json.dumps(data), encoding="utf-8")
                np.testing.assert_array_equal(load_weights(file), w)
            for data in ({}, {"w": w[:-1]}, {"w": w[:-1]+[[0, np.inf]]}):
                file.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_weights(file)

    def test_optical_center_and_off_axis_eye(self):
        # A zero local prediction looks back at the pinhole, including for
        # a subject near the edge of the camera's field of view.
        w = np.zeros((11, 2))
        pp = np.array([319.5, 239.5])
        for offset in ((0., 0.), (-103., 61.), (91., -37.)):
            iris = pp + offset
            ray = corrected_ray(iris, 20., iris + [[-40., 9.], [40., 9.]],
                                (17., -9., 3.), -1, 500., pp, w)
            expected = np.r_[pp - iris, 500.]
            np.testing.assert_allclose(ray, expected / np.linalg.norm(expected), atol=1e-8)

    def test_outward_side_and_roll(self):
        # Predict 0.1 outwards + half the center shift. A clockwise roll
        # rotates both the measured shift and the anatomical outwards axis.
        w = np.zeros((11, 2))
        w[0, 0] = .1
        w[1:3] = .5 * np.eye(2)
        iris = np.array([224., 201.])
        roll = np.radians(23.)
        direction = np.array([np.cos(roll), np.sin(roll)])
        for side in (-1, 1):
            corners = iris + (np.array([[-40.], [40.]]) - 4*side) * direction
            ray = corrected_ray(iris, 20., corners, (0., 0., 23.), side, 600., iris, w)
            np.testing.assert_allclose(ray, np.r_[side * .2 * direction, np.sqrt(.96)], atol=1e-8)

    def test_projection_matches_rendered_grid(self):
        # Use the renderer's true source coordinates as the round-trip oracle.
        iris = np.array([345., 106.])
        offset = (.07, -.18)
        for mirrored in (True, False):
            for shape in ("circle", "rect"):
                for projection, fov in (("fisheye", 168.), ("rectilinear", 119.)):
                    with self.subTest(mirrored=mirrored, shape=shape, projection=projection):
                        p = Projector(fov, 120, mirrored, shape=shape, projection=projection)
                        x, y = p._coordinates(offset)
                        for i, j in ((32, 75), (82, 39)):
                            source = iris + 51. * np.array([x[j, i], y[j, i]])
                            pt = panel_point(source, iris, 51., offset, fov, (p.w, p.h),
                                             projection, mirrored, shape, p.reach)
                            np.testing.assert_allclose(pt, [i, j], atol=1e-5)

    def test_no_clamping_to_visible_region(self):
        for source, reach in (([109., 100.], 1.), ([103., 100.], .2)):
            self.assertIsNone(panel_point(source, [100., 100.], 10., (0., 0.), 80.,
                                          (120, 80), "fisheye", False, "rect", reach))

    def test_head_pose_signs(self):
        iris = np.array([180., 241.])
        w = np.zeros((11, 2))
        w[3:5] = np.eye(2)
        angles = [17., -12., -6.]
        yaw, pitch = np.radians(angles[:2])
        expected = [np.sin(yaw)*np.cos(pitch), np.sin(pitch), np.cos(yaw)*np.cos(pitch)]
        for side in (-1, 1):
            ray = corrected_ray(iris, 24., iris + [[-48., 12.], [48., 12.]],
                                angles, side, 620., iris, w)
            np.testing.assert_allclose(ray, expected, atol=1e-8)

    def test_preview_projection_and_gap(self):
        # Only the first two samples form a continuous pair. An isolated
        # sample after a tracking gap cannot re-use pre-blink geometry.
        start = 30
        iris = np.array([[254., 673.], [645., 673.]])
        face = dict(angles=np.zeros(3), iris=iris, aperture=np.full(2, 50.),
                    corners=iris[:, None] + [[-120., 26.], [120., 26.]])
        w = np.zeros((11, 2))
        t = SimpleNamespace(valid=np.array([True, True, False, True, True]),
                            radius=np.full(5, 60.), r_ref=70.)
        principal = np.array([449.5, 799.5])
        ray = np.r_[principal - iris[0], 1120.]
        ray /= np.linalg.norm(ray)
        # The estimated lens is 0.54 preview lengths above its center.
        shift = np.array([7., 14. - .54 * 28.]) * 60./70.
        center = estimate(iris[0], 60., iris[0]+shift, 1120., principal, 1)[0]
        pixel = reflection_pixel(center, ray, 1120., principal)
        expected = panel_pixel(pixel, iris[0], 60., (0., 0.))
        for mirrored in (False, True):
            p = Projector(130., 120, mirrored, 1120., (900, 1600), shape="rect",
                          projection="rectilinear")
            t.name = "B" if mirrored else "A"
            t.center = np.repeat(iris[[int(mirrored)]], 5, axis=0)
            samples = [dict(frame=start+i, ncc=.8, dx=-7. if mirrored else 7.,
                            dy=14., angle=0., long_edge=28.) for i in (0, 1, 4)]
            window = dict(samples=samples, status="correction accepted", validation_ncc=.8)
            screen = {t.name: dict(windows=[window])}
            report = analyze([face]*5, [t], screen, [(0., 0.)], p, (930, 620), w, start)
            rows = [row[t.name] for row in report["frames"]]
            self.assertEqual(rows[2]["status"], "tracking gap")
            self.assertEqual([r.get("anchor") for r in rows],
                             ["preview", "preview", None, "inferred", "inferred"])
            np.testing.assert_allclose(rows[0]["panel"], expected, atol=1.e-5)
            expected_pixel = [899.-pixel[0], pixel[1]] if mirrored else pixel
            np.testing.assert_allclose(rows[0]["pixel"], expected_pixel, atol=1.e-5)

    def test_rendered_overlay_and_abstentions(self):
        # Measurements are always in unmirrored image order. The input
        # tracks A/B and the labels on the output can have opposite order.
        def face():
            iris = np.array([[320., 200.], [960., 200.]])
            corners = iris[:, None] + [[-96., 20.], [96., 20.]]
            return dict(angles=np.zeros(3), iris=iris, corners=corners,
                        aperture=np.array([42., 42.]))

        with scratch() as tmp, patch("eyepov.autogaze.FaceDetector") as detector:
            work = Path(tmp)
            source = work / "source.mp4"
            make_input(source, count=6)
            fit = work / "fit.json"
            fit.write_text(json.dumps({"w": np.zeros((11, 2)).tolist()}), encoding="utf-8")
            common = [str(source), "--range", "1:5", "--eyes", CENTERS, "--workers", "2",
                      "--projection", "rectilinear", "--stills", "1", "--calibration", "off"]
            main(common + ["-o", str(work / "plain.mp4")])
            detector.assert_not_called()
            plain = json.loads((work / "plain.json").read_text(encoding="utf-8"))
            self.assertNotIn("gaze", plain)
            self.assertNotIn("gaze", plain["options"])

            for mirrored in (False, True):
                with self.subTest(mirrored=mirrored):
                    shut, mismatch = face(), face()
                    shut["aperture"][0] = 0.
                    mismatch["iris"][1, 0] += 80.
                    stage = detector.return_value.__enter__.return_value
                    stage.measure.side_effect = [None, shut, mismatch, face()]
                    args = ["--gaze", "--gaze-calibration", str(fit), "--gaze-model", "unused.task"]
                    if mirrored:
                        args += ["--mirrored"]
                    target = work / f"gaze{int(mirrored)}.mp4"
                    main(common + args + ["-o", str(target)])
                    report = json.loads(target.with_suffix(".json").read_text(encoding="utf-8"))
                    self.assertEqual(report["options"]["gaze_calibration"], fit.name)
                    rows = report["gaze"]["frames"]
                    self.assertEqual([r["frame"] for r in rows], [1, 2, 3, 4])
                    left, right = ("A", "B") if mirrored else ("B", "A")
                    self.assertEqual(report["panel_order"], [left, right])
                    self.assertEqual([r[left]["status"] for r in rows],
                                     ["no stable pose", "ok", "iris mismatch", "ok"])
                    self.assertEqual([r[right]["status"] for r in rows],
                                     ["no stable pose", "eye closed", "ok", "ok"])
                    for key in ("A", "B"):
                        self.assertIsNone(rows[0][key].get("panel"))
                        self.assertEqual(rows[-1][key]["anchor"], "inferred")
                        self.assertAlmostEqual(np.linalg.norm(rows[-1][key]["ray"]), 1., places=4)
                    # Check actual rendered pixels. At frame 2 only the left
                    # panel may contain a marker. Compare lossless stills.
                    if not mirrored:
                        def still(stem):
                            return cv2.imread(str(work / (stem+"_stills") / "frame_00002.png"))
                        diff = cv2.absdiff(still("plain"), still(target.stem))
                        x, y = np.rint(rows[1][left]["panel"]).astype(int) + [20, 96]
                        self.assertGreater(diff[y-32:y+33, x-32:x+33].max(), 30)
                        self.assertFalse(diff[240:560, 1220:1660].any())
