"""Invert a spherical mirror onto a pinhole camera plane.

All eye coordinates are in limbus radii. The optical shift is measured relative to
the tracked iris. Rotate the virtual camera toward the iris center, so adjusting
the mirror center does not also move the target out of the middle of the frame.
"""
import numpy as np

R_CORNEA, R_LIMBUS = 7.8, 5.8
RATIO = R_CORNEA / R_LIMBUS


def basis(offset):
    # Rotation carrying the camera axis into the ray at the iris center.
    a, b = -np.asarray(offset, dtype=float) / RATIO
    if a*a+b*b >= .5:
        raise ValueError("Rectilinear center must be less than 0.95 iris radii away")
    c = np.sqrt(1.-a*a-b*b)
    return np.array([[1.-2*a*a, -2*a*b, 2*c*a],
                     [-2*a*b, 1.-2*b*b, 2*c*b],
                     [-2*c*a, -2*c*b, 2*c*c-1.]])


def eye_to_plane(points, offset=(0., 0.)):
    """Source pixels in units of iris radius to tangent-plane coordinates."""
    a = (np.asarray(points, dtype=float)-offset)/RATIO
    rr = (a*a).sum(axis=-1, keepdims=True)
    rays = np.concatenate([2*a*np.sqrt(np.maximum(0., 1.-rr)), 1.-2.*rr], axis=-1)
    v = rays @ basis(offset)
    return v[..., :2]/np.where((v[..., 2:] > 1e-5) & (rr < 1.), v[..., 2:], np.nan)


def plane_to_eye(points, offset=(0., 0.)):
    """Tangent-plane coordinates to source pixel positions in iris radii."""
    xy = np.asarray(points, dtype=float)
    v = np.concatenate([xy, np.ones_like(xy[..., :1])], axis=-1) @ basis(offset).T
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    return offset+RATIO*v[..., :2]/np.sqrt(np.maximum(1e-10, 2.*(1.+v[..., 2:])))
