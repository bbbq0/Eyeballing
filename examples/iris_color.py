"""Compare iris filters and optionally straighten a lower semicircle for inspection.

Run from the repository root. See docs/iris-color.md for example coordinates.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from eyepov.iris_color import compare_iris
from eyepov.outer import fit_outer_iris
from eyepov.project import Projector
from eyepov.separation import linear


def _detail_view(image, color, radius):
    """Add measured local contrast to shadows for inspection only."""
    log_y = np.log(.006 + linear(image) @ np.float32([.2126, .7152, .0722]))

    def blur(a, scale):
        return cv2.GaussianBlur(a, (0, 0), scale*radius)

    middle = blur(log_y, .014)
    detail = blur(log_y, .00165) - middle + .26*(middle-blur(log_y, .048))
    rms = np.sqrt(blur(detail**2, .039) + .10**2)
    guide = .26 + .24*np.tanh(.78*detail/rms)
    amount = .65*np.clip((.56-color.mean(-1))/.45, 0, 1)
    return color*(1-amount[..., None]) + (guide*amount)[..., None]


def project_views(rgb, initial, *, detail=False):
    """Fit a rim and render matched 880 x 560 views of the same camera samples."""
    if not 0 < initial[2] <= max(rgb.shape[:2]):
        raise ValueError("Choose a radius within the image dimensions")
    rim = fit_outer_iris(rgb, *initial)
    x, y, radius = rim.circle
    # Limit the working size for very large macro photographs.
    r = min(radius, 768.)
    half = max(1, round(1.14*r))
    scale = radius/r
    mid = half-.5
    matrix = np.float32([[scale, 0, x-scale*mid], [0, scale, y-scale*mid]])
    crop = cv2.warpAffine(rgb, matrix, (2*half, 2*half),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    image = crop.astype(np.float32)/255.
    result = compare_iris(image, r)
    panels = [image, result.standard, result.color]
    if detail:
        display = _detail_view(image, result.color, r)
        # Contrast enhancement can lift the black padding on a partial eye.
        h, w = rgb.shape[:2]
        offsets = (np.arange(2*half)-mid)*scale
        valid_x = (0 <= x+offsets) & (x+offsets <= w-1)
        valid_y = (0 <= y+offsets) & (y+offsets <= h-1)
        display[~(valid_y[:, None] & valid_x[None, :])] = 0
        panels.append(display)

    projector = Projector(170, size=560, shape="rect", aspect=11/7, reach=1.)
    views = []
    for panel in panels:
        view, _ = projector.render_frame(panel, (mid, mid), r)
        views.append(np.uint8(255*np.clip(view, 0, 1)**.78+.5))
    return views, result.standard_reason, result.color_reason


def lower_arc(view, arc):
    """Unroll a manually selected lower rim in projected pixel coordinates."""
    x, y, inner, outer = arc
    h, w = view.shape[:2]
    if not (np.isfinite(arc).all() and 0 < inner < outer and
            outer <= x <= w-1-outer and outer <= y <= h-1-outer):
        raise ValueError("Choose a concentric ring within the 880 x 560 projection")
    angles = np.linspace(-1.59, 1.59, 780, dtype=np.float32)
    radii = np.linspace(inner, outer, 88, dtype=np.float32)[:, None]
    return cv2.remap(view, x+radii*np.sin(angles), y+radii*np.cos(angles), cv2.INTER_CUBIC)


def comparison(views, arc=None):
    """Use the same projection and display curve in every column."""
    labels = ["Projection only", "Standard filter", "Color filter", "Local contrast"]
    white, mint = (240, 245, 249), (113, 231, 197)
    board = np.full((862 if arc else 392, 1624, 3), (12, 20, 30), np.uint8)

    def label(x, y, text, active=False):
        cv2.putText(board, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .86,
                    mint if active else white, 2, cv2.LINE_AA)

    for i, panel in enumerate(views[:3]):
        left = 20 + i*536
        label(left, 39, labels[i], i == 2)
        board[56:385, left:left+517] = cv2.resize(panel, (517, 329), interpolation=cv2.INTER_AREA)
    if arc:
        label(20, 431, "Lower rim   /   same arc in all four views")
        for i, panel in enumerate(views):
            top = 453 + 100*i
            label(20, top+53, labels[i], i == 3)
            board[top:top+88, 292:1072] = lower_arc(panel, arc)
        board[477:806, 1092:1609] = cv2.resize(views[3], (517, 329), interpolation=cv2.INTER_AREA)
        label(1092, 451, "Local contrast", True)
    return board


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--circle", type=float, nargs=3, required=True, metavar=("X", "Y", "R"),
                        help="initial eye circle in original image pixels")
    parser.add_argument("--arc", type=float, nargs=4, metavar=("X", "Y", "INNER", "OUTER"),
                        help="lower lens rim measured on the 880 x 560 projection")
    parser.add_argument("-o", "--output", type=Path, required=True, help="new .jpg or .png file")
    args = parser.parse_args(argv)
    ext = args.output.suffix.lower()
    if ext not in (".jpg", ".png"):
        parser.error("Choose a .jpg or .png output")
    try:
        data = np.fromfile(args.image, dtype=np.uint8)
        frame = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        if frame is None:
            parser.error("Could not decode the photograph")
        views, standard, color = project_views(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                                               args.circle, detail=args.arc is not None)
        board = comparison(views, args.arc)
        ok, encoded = cv2.imencode(ext, cv2.cvtColor(board, cv2.COLOR_RGB2BGR))
        if not ok:
            parser.error("Could not encode the comparison")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as output:
            output.write(encoded.tobytes())
    except (OSError, ValueError, cv2.error) as error:
        parser.error(str(error))
    print(f"Standard filter: {standard}. Color filter: {color}.")


if __name__ == "__main__":
    main()
