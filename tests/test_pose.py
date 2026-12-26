import unittest
import numpy as np
from eyepov.pose import ellipse_axes, resolve, pose_features, calibrated_axis


class PoseTests(unittest.TestCase):
    def setUp(self):
        self.axes = ellipse_axes([10, 11, 75, 100, 0])
        self.corners = np.array([[-100, 21.5], [100, 21.5]])

    def test_axes_and_rotated_diameter_convention(self):
        np.testing.assert_allclose(self.axes, ellipse_axes([10, 11, 100, 75, 90]), atol=1e-10)
        np.testing.assert_allclose(np.linalg.norm(self.axes, axis=1), 1)
        self.assertAlmostEqual(self.axes[0, 2], .75)
        np.testing.assert_allclose(self.axes[0, :2], -self.axes[1, :2])

    def test_inputs(self):
        for r in (0, -1, np.nan):
            with self.assertRaises(ValueError):
                resolve(self.axes, [0, 0], r)
        with self.assertRaises(ValueError):
            ellipse_axes([0, 0, 0, 1, 53])
        with self.assertRaises(ValueError):
            resolve(self.axes, [0, 0], 5, head=(122, 0))

    def test_no_head_no_corners_and_weak_margin(self):
        self.assertIsNone(resolve(self.axes, [0, 0], 50)['pick'])
        self.assertIsNone(resolve(self.axes, [0, 0], 50, self.corners, (0, 0))['pick'])
        self.assertIsNone(resolve(self.axes, [0, 0], 50, self.corners[:1])['pick'])
        self.assertIsNone(resolve(ellipse_axes([0, 0, 40, 40, 0]), [0, 0], 20,
                                  self.corners * .4, (20, 15))['pick'])

    def test_turned_head_and_eye_counterrotation(self):
        self.assertEqual(resolve(self.axes, [0, 0], 50, None, (30, 0))['pick'], 0)
        self.assertEqual(resolve(self.axes, [0, 0], 50, self.corners, (30, 0))['pick'], 0)
        # Counter-rotation makes the candidate sign unclear.
        self.assertIsNone(resolve(self.axes, [-37.5, 0], 50, self.corners, (30, 0))['pick'])

    def test_reflection_and_order(self):
        for sign in (-1, 1):
            z = resolve(self.axes, [sign * 30, 0], 50, self.corners, (sign * 17, 0))
            self.assertEqual(z['pick'], int(sign < 0))
            np.testing.assert_allclose(np.linalg.norm(z['fused']), 1)
            swapped = resolve(self.axes[::-1], [sign * 30, 0], 50, self.corners[::-1], (sign * 17, 0))
            self.assertEqual(swapped['pick'], 1 - z['pick'])
            self.assertAlmostEqual(swapped['support'], z['support'])

    def test_translation_scale_and_roll(self):
        x = resolve(self.axes, [45, 0], 50, self.corners)
        y = resolve(self.axes, [190, 100], 100, self.corners * 2 + 100)
        self.assertEqual(x['pick'], 0)
        self.assertAlmostEqual(y['support'], x['support'])
        rot = np.array([[0., -1.], [1., 0.]])
        z = resolve(ellipse_axes([0, 0, 75, 100, 90]), [0, 45], 50, self.corners @ rot.T, roll=90)
        np.testing.assert_allclose(z['cue'][:2], rot @ x['cue'][:2], atol=1.e-10)

    def test_invalid_calibration_features(self):
        for shift, head, roll, width in [
            ([0, 0], [0, 0], 0, np.nan),
            ([0, np.inf], [0, 0], 0, 4.2),
            ([0, 0], [90, 0], 0, 4.2),
            ([0, 0], [0, 0], np.nan, 4.2),
        ]:
            with self.assertRaises(ValueError):
                pose_features(shift, head, roll, 1, width)

    def test_calibration_mirrored_coordinates(self):
        a = pose_features([.20, -.45], [17, 0], 0, 1, 4.2)
        b = pose_features([-.20, -.45], [-17, 0], 0, -1, 4.2)
        np.testing.assert_allclose(a[0][:-1], b[0][:-1])
        w = np.zeros((len(a[0]), 2))
        w[1, 0] = .5
        v = calibrated_axis(*a, w)
        self.assertAlmostEqual(np.linalg.norm(v), 1)
        self.assertAlmostEqual(v[0], .1)
        self.assertAlmostEqual(calibrated_axis(*b, w)[0], -.1)
