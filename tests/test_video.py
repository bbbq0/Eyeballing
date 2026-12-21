"""End-to-end tests with synthetic inputs and real codecs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from examples.synthetic import CENTERS, make_input
from eyepov.cli import main
from eyepov.deconv import Deconvolver
from eyepov.videoio import frames, probe
from eyepov.iris import plausible_pair


class VideoTests(unittest.TestCase):
    def test_automatic_iris_pair(self):
        self.assertTrue(plausible_pair([(12, 24, 10), (115, 35, 9)]))
        for pair in ([(12, 24, 10), (125, 35, 31)],
                     [(12, 24, 10), (255, 24, 11)],
                     [(12, 24, 10), (20, 24, 10)],
                     [(12, 24, 10), (60, 95, 10)]):
            with self.subTest(pair=pair):
                self.assertFalse(plausible_pair(pair))

    def test_installed_kernel(self):
        deconvolve = Deconvolver(iterations=1)
        x = np.full((64, 64, 3), .5, np.float32)
        np.testing.assert_allclose(deconvolve(x), x, atol=1e-5)

    def test_full_iris_export(self):
        work = Path("results/tests")
        work.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=work) as temp:
            source, target = Path(temp)/"source.mp4", Path(temp)/"full.mp4"
            make_input(source, count=5)
            main([str(source), "-o", str(target), "--full-iris", "--eyes", CENTERS,
                  "--offset-right", "0,-0.12", "--workers", "2", "--calibration", "off"])
            report = json.loads(target.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(report["options"]["shape"], "circle")
            self.assertGreater(report["options"]["fov"], 192.)
            self.assertEqual(len(list(frames(str(target)))), 5)

    def test_rectilinear_export(self):
        work = Path("results/tests")
        work.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=work) as temp:
            source = Path(temp) / "two mirrors.mp4"
            target = Path(temp) / "render.mp4"
            make_input(source, count=7)
            main([str(source), "-o", str(target), "--range", "1:6", "--eyes", CENTERS,
                  "--workers", "2", "--projection", "rectilinear"])
            report = json.loads(target.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(report["source_start"], 1)
            self.assertEqual(report["encoded_frames"], 5)
            self.assertEqual(report["options"]["input"], source.name)
            self.assertEqual(report["options"]["output"], target.name)
            for eye in ("A", "B"):
                self.assertGreater(report["tracking"][eye]["valid"], 0)
                self.assertFalse(report["screen"][eye]["applied"])
            self.assertTrue((Path(temp) / "render_detect.jpg").is_file())
            self.assertEqual(probe(str(target))["fps"], 6)
            decoded = list(frames(str(target)))
            self.assertEqual(len(decoded), 5)
            image = decoded[2][1]
            self.assertEqual(image.shape, (1080, 1920, 3))
            for cx in (485, 1445):
                left = image[315:365, cx-205:cx-180].mean(axis=(0, 1))
                right = image[365:400, cx+155:cx+180].mean(axis=(0, 1))
                self.assertGreater(left[0], left[1] + 30)
                self.assertGreater(right[1], right[0] + 30)
