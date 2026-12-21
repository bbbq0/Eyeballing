"""Compare two iris boundaries on the same photograph at a fixed 170 degrees.

Run from the repository root. See docs/outer-iris.md for the sample images,
attribution and the starting circles used for the published comparisons.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from eyepov.outer import fit_outer_iris
from eyepov.project import Projector


def compare(rgb, initial):
    """Return an annotated RGB comparison and the fit used in the last panel."""
    result = fit_outer_iris(rgb, *initial)
    projector = Projector(170, size=700, shape="rect", aspect=11 / 7, reach=1.)
    tone = np.uint8(255 * (np.arange(256) / 255.) ** .78 + .5)
    panels = []
    for x, y, radius in (initial, result.circle):
        view, _ = projector.render_frame(rgb, (x, y), radius)
        panels.append(cv2.LUT(view, tone))

    # Keep the camera image in its original orientation and preserve its aspect.
    height = 350
    width = int(round(height * rgb.shape[1] / rgb.shape[0]))
    width = min(550, max(1, width))
    scale = min(width / rgb.shape[1], height / rgb.shape[0])
    h = max(1, round(rgb.shape[0] * scale))
    camera = cv2.resize(rgb, (width, h), interpolation=cv2.INTER_AREA)
    orange, mint = (255, 184, 108), (103, 232, 197)
    for (x, y, r), color in zip((initial, result.circle), (orange, mint)):
        cv2.circle(camera, (round(x * scale), round(y * scale)),
                   round(r * scale), color, 2, cv2.LINE_AA)

    pad = 18
    board = np.full((height + 72, width + 1100 + 4 * pad, 3), (11, 19, 28), np.uint8)
    offset = pad
    top = 54 + (height - h) // 2
    board[top:top+h, offset:offset+width] = camera

    def label(x, title, color):
        cv2.putText(board, title, (x, 35), cv2.FONT_HERSHEY_SIMPLEX, .88, color, 2, cv2.LINE_AA)

    label(offset, "Camera image", (236, 244, 247))
    offset += width + pad
    status = {"partial": "Partial rim", "bilateral": "Outer rim", "kept": "Unchanged"}
    labels = (f"Initial radius   {initial[2]:.0f} px",
              f"{status[result.status]}   {result.circle[2]:.0f} px")
    for panel, title, color in zip(panels, labels, (orange, mint)):
        label(offset, title, color)
        board[54:54+height, offset:offset+550] = cv2.resize(
            panel, (550, height), interpolation=cv2.INTER_AREA)
        offset += 550 + pad
    return board, result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--circle", type=float, nargs=3, required=True,
                        metavar=("X", "Y", "R"), help="initial center and radius in image pixels")
    parser.add_argument("-o", "--output", type=Path, required=True, help="new .jpg or .png file")
    args = parser.parse_args(argv)
    ext = args.output.suffix.lower()
    if ext not in (".jpg", ".png"):
        parser.error("Choose a .jpg or .png output")
    frame = cv2.imdecode(np.fromfile(args.image, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        parser.error("Could not decode the photograph")
    board, result = compare(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), args.circle)
    ok, data = cv2.imencode(ext, cv2.cvtColor(board, cv2.COLOR_RGB2BGR))
    if not ok:
        parser.error("Could not encode the comparison")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as file:
        file.write(data.tobytes())
    x, y, r = result.circle
    print(f"{result.status}  center ({x:.1f}, {y:.1f})  radius {r:.1f} px  {result.reason}")


if __name__ == "__main__":
    main()
