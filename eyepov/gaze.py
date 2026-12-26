"""Experimental weak-perspective binocular geometry for a reflected camera.

Coordinates are upright native pixels, camera x to the right, y down and z
towards the camera. Millimetres are an estimate derived from limbus size.
"""
import numpy as np
from .perspective import R_CORNEA, R_LIMBUS, eye_to_plane

def _unit(v):
    # A zero vector has no direction. Mark just that sample as missing
    # rather than drawing a false crosshair at the center of the mirror.
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    valid = np.isfinite(length) & (length > 1.e-10)
    return np.divide(v, length, out=np.full_like(v, np.nan, dtype=float), where=valid)


def _radius(value):
    radius = np.asarray(value, dtype=float)
    if np.any(radius <= 0) or not np.isfinite(radius).all():
        raise ValueError('Iris radius must be finite and positive')
    return radius

def _dot(a,b):
    return np.sum(a*b,axis=-1,keepdims=True)

def estimate(iris, radius, lens, focal, principal, nasal_sign,
             nasal_deg=5., down_deg=0., rc=R_CORNEA, rl=R_LIMBUS):
    """Estimate a single visual ray from the limbus and reflected lens pixel.

    The lens pixel is a measured or approximated camera reflection on the
    eye. Its back-projected ray passes through the corneal sphere center C.
    The limbus center L lies sqrt(rc**2 - rl**2) ahead of C. Choose the
    physically forward-facing of the two sphere solutions. Return NaNs for
    incompatible geometry. A missing subject calibration requires explicit
    sensitivity analysis of the assumed optical-to-visual axis offset.
    """
    if not (np.isfinite([rc, rl, focal]).all() and rc > rl > 0 and
            focal > 0 and nasal_sign in (-1, 1)):
        raise ValueError('Invalid eye radius, camera or nasal sign')
    iris,lens,pp=[np.asarray(x,float) for x in (iris,lens,principal)]
    radius = _radius(radius)
    if any(p.shape[-1:] != (2,) for p in (iris, lens, pp)):
        raise ValueError('Eye, lens and principal points must be 2D')
    def backproject(x):
        return np.concatenate([(x-pp)/focal,-np.ones_like(x[...,:1])],axis=-1)
    L=backproject(iris)*(focal*rl/radius)[...,None]
    d=_unit(backproject(lens))
    h=L-d*_dot(L,d)
    span=np.sqrt(np.where((delta:=rc**2-rl**2-_dot(h,h))>0,delta,np.nan))
    g=(h-span*d)/np.sqrt(rc**2-rl**2)
    C=L-g*np.sqrt(rc**2-rl**2)
    # Small-angle subject correction in the local tangent plane.
    ex=_unit(np.cross([0.,1.,0.],g))
    ey=np.cross(g,ex)
    ray=_unit(g+nasal_sign*ex*np.tan(np.deg2rad(nasal_deg))[...,None]+
              ey*np.tan(np.deg2rad(down_deg))[...,None])
    return C,g,ray

def reflection_pixel(center, outgoing, focal, principal, rc=R_CORNEA):
    """Project a visual direction back to its corneal specular point.

    Iterate the direction to the pinhole camera at the actual mirror point.
    Missing directions and undefined reflection bisectors produce NaN pixels.
    """
    if not (np.isfinite([focal, rc]).all() and focal > 0 and rc > 0):
        raise ValueError('Focal length and corneal radius must be finite and positive')
    origin, outgoing, principal = [np.asarray(x, float) for x in (center, outgoing, principal)]
    if (origin.shape[-1:] != (3,) or outgoing.shape[-1:] != (3,) or
            principal.shape[-1:] != (2,)):
        raise ValueError('Expected 3D center and direction and a 2D principal point')
    v = _unit(outgoing)
    point = origin
    for _ in range(5):
        point=origin+rc*_unit(v+_unit(-point))
    depth = np.where(point[..., 2:] < 0, -point[..., 2:], np.nan)
    return principal + focal * point[..., :2] / depth

def panel_pixel(source, iris, radius, offset, fov=130., size=(930,620)):
    """Map a native image point into Eyeballing's unmirrored rectilinear panel."""
    wh = np.asarray(size, dtype=float)
    if (wh.shape != (2,) or not np.isfinite(wh).all() or
            np.any(wh <= 0) or not 0 < fov < 180):
        raise ValueError('Expected positive panel size and a field of view between 0 and 180 degrees')
    uv = eye_to_plane((np.asarray(source) - iris) / _radius(radius)[..., None], offset)
    return (wh-1.)*.5 + uv*[-1.,1.]*wh[0]/(2*np.tan(np.deg2rad(fov)/2))

def closest(c1,v1,c2,v2):
    """Closest points on two forward rays, or NaNs when no stable solution."""
    c1,c2=np.asarray(c1),np.asarray(c2)
    v1,v2=_unit(np.asarray(v1)),_unit(np.asarray(v2))
    d=c2-c1
    dot=_dot(v1,v2)
    det=1-dot*dot
    t=(_dot(d,v1)-dot*_dot(d,v2))/np.maximum(det,1e-12)
    u=(dot*_dot(d,v1)-_dot(d,v2))/np.maximum(det,1e-12)
    good=(det>np.sin(np.deg2rad(2))**2)&(t>0)&(u>0)
    return np.where(good,c1+v1*t,np.nan),np.where(good,c2+v2*u,np.nan)
