"""Make a tiny optical test pattern and pass it through the real CLI.

Run from the repository root with python -m examples.synthetic.
"""
import math
from pathlib import Path

import cv2
import numpy as np

from eyepov.cli import main
from eyepov.videoio import Writer

CENTERS = "320,200,960,200"


def make_input(path, count=24):
    """Two moving spherical mirrors with an asymmetric, planar color chart."""
    y, x = np.mgrid[-96:96, -96:96].astype(np.float32) + .5
    # Trace a camera ray back off each sphere using the reflection law.
    nx, ny = x / (48 * 7.8 / 5.8), y / (48 * 7.8 / 5.8)
    nz = np.sqrt(np.maximum(0, 1 - nx**2 - ny**2))
    z = 2 * nz**2 - 1
    u = -2 * nx * nz / np.maximum(z, .01)
    v = 2 * ny * nz / np.maximum(z, .01)
    r = np.hypot(x, y)
    writer = Writer(str(path), 1280, 400, 24, crf=10)
    try:
        for t in range(count):
            rgb = np.full((400, 1280, 3), (199, 207, 215), np.uint8)
            phase = t * 2 * math.pi / count
            for cx, side in ((320, 1), (960, -1)):
                chart = np.full((192, 192, 3), (25, 39, 65), np.uint8)
                # Fine grid and two shapes with different horizontal disparities.
                chart[(np.abs(u * 3 - np.round(u * 3)) < .055) |
                      (np.abs(v * 3 - np.round(v * 3)) < .055)] = (68, 94, 119)
                chart[(u + .59 + .07 * side)**2 + (v + .19)**2 < .32**2] = (240, 122, 66)
                chart[(np.abs(u - .54 + .025 * side) < .27) &
                      (np.abs(v + .05) < .41)] = (61, 190, 175)
                chart[(np.abs(v - .55) < .052) &
                      (np.abs(u - .35 * math.cos(phase)) < .62)] = (238, 205, 115)
                chart[(z <= 0) | (r > 43)] = (25, 30, 42)
                chart[r >= 48] = (199, 207, 215)
                chart = cv2.GaussianBlur(chart, (5, 5), .68)
                left = cx - 96 + round(4 * math.sin(phase))
                top = 104 + round(2 * math.cos(phase))
                rgb[top:top+192, left:left+192] = chart
            writer.write(rgb)
    finally:
        writer.close()


def demo():
    folder = Path("results/demo")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "synthetic.mp4"
    if path.exists():
        raise SystemExit(f"{path} already exists. Move it before regenerating the demo.")
    make_input(path)
    main([str(path), "--eyes", CENTERS, "--projection", "rectilinear", "--stills", "12"])


if __name__ == "__main__":
    demo()
