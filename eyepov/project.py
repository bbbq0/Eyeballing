"""Re-project the cornea image into what the eye sees (corneal mirror model, Nishino & Nayar).

The cornea is a sphere of radius 7.8 mm whose visible rim (limbus) has radius 5.8 mm, so the limbus radius in the
image fixes the scale. For a viewing direction r of the eye, the mirror normal is n ~ (r - d0), d0 being the ray
from the camera to the eye, and the image point is sphere_centre + R_c * (n . e1, n . e2). The output is an
equidistant fisheye or a rectilinear view, oriented as the person sees it (their left on the left).

shape="circle" shows a disc of the given field of view. shape="rect" fills a rectangle whose width spans the
field of view; the corners then reach further out. Past the limbus the sphere model no longer holds (the sclera
is flatter and only partly mirror-like), so with reach > 1 the outer band is an approximate, warped extension.
"""
from functools import lru_cache

import cv2
import numpy as np

from .perspective import R_CORNEA, R_LIMBUS, RATIO, eye_to_plane, plane_to_eye


def full_iris_fov(*offsets):
    """Angular diameter of the smallest centered fisheye containing each iris.

    The most distant rim point is one iris radius plus the center offset.
    Invert the mirror half-angle mapping, allowing for the fisheye angle cap.
    """
    extent = 1. + np.max([np.hypot(*o) for o in offsets], initial=0.)
    if not 1. <= extent <= RATIO * np.sin(np.deg2rad(88.)):
        raise ValueError("The entire iris cannot fit this mirror model at the given offset")
    return float(4. * np.rad2deg(np.arcsin(extent / RATIO)))


def _sample_frame(frame, center, radius, x, y, reach):
    """Read directly from a full source frame without manufacturing missing edges."""
    mx = (center[0] + radius*x).astype(np.float32)
    my = (center[1] + radius*y).astype(np.float32)
    h, w = frame.shape[:2]
    valid = ((mx >= 0) & (mx <= w-1) & (my >= 0) & (my <= h-1)
             & (x*x + y*y <= reach*reach))
    view = cv2.remap(frame, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    view[~valid] = 0
    return view, valid


def project_region(frame, center, radius, mask, size=(640, 480), margin=.2, mirrored=False):
    """Aim a rectilinear view at a source mask, fitting the whole marked region.

    Supply a full-frame, 2D mask and iris circle in source pixels. Size is
    (width, height). Margin expands the fitted extent on each axis. Returns
    the unmirrored view and a boolean mask of pixels supported by the source.
    """
    w, h = size
    if mask.shape != frame.shape[:2] or min(w, h) < 2 or not np.isfinite(margin) or margin < 0:
        raise ValueError("Expected a frame-sized mask, valid output size and nonnegative margin")
    if not np.isfinite(radius) or radius <= 0 or not np.isfinite(center).all():
        raise ValueError("Expected a finite iris center and positive radius")
    y, x = np.nonzero(mask)
    if not len(x):
        raise ValueError("The target mask is empty")
    xy = (np.column_stack((x, y)) - center) / radius
    if np.any(np.sum(xy**2, axis=1) > 1.):
        raise ValueError("Target extends outside the supplied iris")
    aim = .5 * (xy.min(axis=0) + xy.max(axis=0))
    # Keep the virtual axis in the forward hemisphere even for rim targets.
    aim *= .94 / max(.94, np.linalg.norm(aim))
    uv = eye_to_plane(xy-aim, -aim)
    if not np.isfinite(uv).all():
        raise ValueError("Region spans the perspective horizon. Use the full iris view")
    # Fit in angular coordinates. Flattening the source bounding box first
    # can push corners of a peripheral target outside the output.
    half = .5 * (np.array([w, h]) - 1)
    step = max(np.max(np.abs(uv) / half), 1. / (radius * min(half))) * (1. + margin)
    j, i = np.indices((h, w))
    plane = np.stack([i-half[0] if mirrored else half[0]-i, j-half[1]], axis=-1)
    xy = plane_to_eye(plane*step, -aim) + aim
    return _sample_frame(frame, center, radius, xy[..., 0], xy[..., 1], 1.)


class Projector:
    def __init__(self, fov=140.0, size=880, mirrored=False, focal_px=2770.0, frame_wh=(2160, 3840),
                 shape="circle", aspect=1.5, reach=0.985, projection="fisheye"):
        self.projection = projection
        if projection == "rectilinear" and not 0 < fov < 180:
            raise ValueError("Rectilinear FOV must be between 0 and 180 degrees")
        self.fov, self.mirrored, self.shape, self.reach = fov, mirrored, shape, reach
        self.f, (self.W, self.H) = focal_px, frame_wh
        self.h = int(size)
        self.w = int(size) if shape == "circle" else int(round(size * aspect / 2)) * 2
        j, i = np.meshgrid(np.arange(self.w), np.arange(self.h))
        half_px = self.w / 2
        px = (j + 0.5 - self.w / 2) / half_px
        py = (i + 0.5 - self.h / 2) / half_px
        rho = np.hypot(px, py)
        self.frame_alpha = (np.clip((1.-rho)/.01, 0, 1) if shape == "circle" else 1.)
        if projection == "rectilinear":
            self.plane = np.stack([px if mirrored else -px, py], axis=-1)*np.tan(np.deg2rad(fov/2))
            return
        th = np.minimum(rho * np.deg2rad(fov / 2), np.deg2rad(176))
        ph = np.arctan2(py, px)
        # The camera basis cancels in (direction - camera_ray) projected
        # onto the two tangent axes. Only the bisector's half angle remains.
        r = RATIO*np.sin(th*.5)
        self.x = (1 if mirrored else -1)*r*np.cos(ph)
        self.y = r*np.sin(ph)

    def _coordinates(self, offset):
        if self.projection == "rectilinear":
            raw = plane_to_eye(self.plane, offset)
            return raw[..., 0], raw[..., 1]
        return self.x+offset[0], self.y+offset[1]

    def render_frame(self, frame, center, radius, offset=(0., 0.)):
        """Project a still directly from its original pixels and return (view, valid)."""
        if not np.isfinite(radius) or radius <= 0 or not np.isfinite(center).all():
            raise ValueError("Expected a finite iris center and positive radius")
        x, y = self._coordinates(offset)
        view, valid = _sample_frame(frame, center, radius, x, y, self.reach)
        if self.shape == "circle":
            valid &= self.frame_alpha > 0
            view[~valid] = 0
        return view, valid

    @lru_cache(maxsize=6)
    def _maps(self, scale, half, r_limbus, offset):
        x, y = self._coordinates(offset)
        mx = ((x*r_limbus+half)*scale-.5).astype(np.float32)
        my = ((y*r_limbus+half)*scale-.5).astype(np.float32)
        m1, m2 = cv2.convertMaps(mx, my, cv2.CV_16SC2)
        rad = np.hypot(x, y)
        reach = min(self.reach, .98*half/r_limbus)
        alpha = np.clip((reach-rad)/.05, 0, 1)*self.frame_alpha
        core = (rad < .97) & (alpha > .5)
        return m1, m2, alpha.astype(np.float32), core

    def render(self, hr, scale, half, r_limbus, eye_xy, offset=(0., 0.)):
        """eye_xy stays in the API for callers of the earlier vector implementation."""
        m1, m2, alpha, core = self._maps(scale, half, r_limbus, tuple(offset))
        view = cv2.remap(hr, m1, m2, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return view, alpha, core
