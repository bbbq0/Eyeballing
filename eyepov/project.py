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

from .perspective import plane_to_eye

import numpy as np
import cv2

R_CORNEA, R_LIMBUS = 7.8, 5.8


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
        r = (R_CORNEA / R_LIMBUS)*np.sin(th*.5)
        self.x = (1 if mirrored else -1)*r*np.cos(ph)
        self.y = r*np.sin(ph)

    @lru_cache(maxsize=6)
    def _maps(self, scale, half, r_limbus, offset):
        if self.projection == "rectilinear":
            raw = plane_to_eye(self.plane, offset)
            x, y = raw[..., 0], raw[..., 1]
        else:
            x, y = self.x+offset[0], self.y+offset[1]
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
