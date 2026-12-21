"""Deterministic boundary checks using synthetic eyes with known geometry."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from examples.outer_iris import main as compare_image
from examples.synthetic import make_input, CENTERS
from eyepov.cli import main, parse
from eyepov.outer import fit_outer_iris, refine_video_pair


def synthetic():
    # A large, dark pupil, a bright peripheral reflection and occluding lids.
    a = np.full((400, 920, 3), 205, 'uint8')
    for x in (230, 690):
        cv2.circle(a, (x, 200), 85, (85, 50, 36), -1)
        cv2.circle(a, (x, 200), 46, (12, 10, 8), -1)
        cv2.circle(a, (x+54, 192), 11, (254, 254, 254), -1)
    a[:158] = a[248:] = (80, 64, 45)
    return cv2.GaussianBlur(a, (5, 5), 1)


class OuterTests(unittest.TestCase):
    def test_recover_from_pupil_and_scale(self):
        for scale in (.5, 1., 2.):
            frame = cv2.resize(synthetic(), None, fx=scale, fy=scale)
            result = fit_outer_iris(frame, 230*scale, 200*scale, 46*scale)
            self.assertEqual(result.status, "bilateral")
            np.testing.assert_allclose(np.array(result.circle)/scale, (230, 200, 85), atol=4.)
            self.assertEqual(result, fit_outer_iris(frame, 230*scale, 200*scale, 46*scale))

    def test_partial_requires_cropped_rim_and_permission(self):
        im = np.full((360, 280, 3), 199, 'uint8')
        cv2.circle(im, (20, 186), 174, (80, 42, 22), -1)
        cv2.circle(im, (20, 186), 92, (3, 3, 2), -1)
        cv2.circle(im, (137, 168), 24, (252, 252, 250), -1)
        seed = (20, 186, 92)
        result = fit_outer_iris(im, *seed)
        self.assertEqual(result.status, "partial")
        np.testing.assert_allclose(result.circle, (20, 186, 174), atol=4.)
        self.assertEqual(fit_outer_iris(im, *seed, allow_partial=False).circle, seed)

    def test_weak_or_invalid_input(self):
        blank = np.full((200, 200, 3), 150, np.uint8)
        self.assertEqual(fit_outer_iris(blank, 100, 100, 40).status, "kept")
        self.assertEqual(fit_outer_iris(blank, 100, 100, 8).status, "kept")
        for r in (0, -1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                fit_outer_iris(blank, 100, 100, r)
        with self.assertRaises(ValueError):
            fit_outer_iris(blank[:, :, 0], 100, 100, 30)

    def test_video_uses_stricter_criteria(self):
        im = synthetic()
        initial = [(230, 200, 46), (690, 200, 46)]
        updated, decisions = refine_video_pair(im, initial)
        self.assertTrue(all(item["applied"] for item in decisions))
        np.testing.assert_allclose([c[2] for c in updated], (85, 85), atol=3.)
        again, decisions = refine_video_pair(im, updated)
        self.assertEqual(updated, again)
        self.assertFalse(any(item["applied"] for item in decisions))
        edge = im[:, 140:]
        moved = [(90, 200, 46), (550, 200, 46)]
        _, decisions = refine_video_pair(edge, moved)
        self.assertFalse(decisions[0]["applied"])

    def test_still_example(self):
        work = Path("results/tests")
        work.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=work) as folder:
            source, target = Path(folder)/"eyes.png", Path(folder)/"board.jpg"
            cv2.imwrite(str(source), cv2.cvtColor(synthetic(), cv2.COLOR_RGB2BGR))
            argv = [str(source), "--circle", "230", "200", "46", "-o", str(target)]
            compare_image(argv)
            board = cv2.imread(str(target))
            self.assertEqual(board.shape, (422, 1722, 3))
            with self.assertRaises(FileExistsError):
                compare_image(argv)

    def test_optional_video_report(self):
        self.assertFalse(parse(["input.mp4"]).outer_iris)
        work = Path("results/tests")
        work.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=work) as folder:
            source, target = Path(folder)/"input.mp4", Path(folder)/"out.mp4"
            make_input(source, count=5)
            main([str(source), "-o", str(target), "--outer-iris", "--full-iris",
                  "--eyes", CENTERS, "--calibration", "off", "--workers", "2"])
            report = json.loads(target.with_suffix(".json").read_text(encoding="utf8"))
            self.assertEqual(report["encoded_frames"], 5)
            self.assertEqual(set(report["outer_iris"]), {"A", "B"})
            self.assertTrue(all(report["tracking"][k]["valid"] for k in ("A", "B")))
