"""Experimental disambiguation of two optical axes from one limbus.

Use unmirrored camera pixels (x image-right, y down) with z towards the
camera. Both image and face inputs must be in this convention. Output rays
are camera relative and uncalibrated. No target labels are needed.
"""
import numpy as np


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _angle(a, b):
    return np.rad2deg(np.arccos(np.clip(np.asarray(a) @ b, -1., 1.)))


def ellipse_axes(ellipse):
    """Return the two possible unit vectors for an OpenCV ellipse in pixels.

    Accept (x, y, first diameter, second diameter, first axis angle in degrees).
    A has nonnegative image y, as in the still-photo gallery.
    """
    values = np.asarray(ellipse, dtype=float)
    if values.shape != (5,) or not np.isfinite(values).all() or min(values[2:4]) <= 0:
        raise ValueError("Expected a finite ellipse with positive diameters")
    _, _, a, b, ang = values
    if a > b:
        a, b, ang = b, a, ang + 90.
    angle = np.deg2rad(ang % 180.)
    v = np.array([np.cos(angle), np.sin(angle)]) * np.sqrt(max(0., 1. - (a/b)**2))
    return np.stack([np.r_[v, a/b], np.r_[-v, a/b]])


def _empty(reason):
    return dict(pick=None, choice=None, gap_deg=0., reason=reason, cue=None,
                fused=None, angle_deg=None, support=0., source='none')


def resolve(axes, center, radius, corners=None, head=None, roll=0., side=0,
            *, corner_noise=0.12, pose_noise=10.):
    """Rank two possible optical directions by consistency with eye position.

    Inputs are 2x3 camera rays, iris center and major radius in native pixels.
    Give both canthi (any order) or None. Head is (yaw right, pitch down)
    in camera coordinates in degrees. Roll is clockwise in the image. Side
    is -1 for the eye on image left, +1 for image right, 0 for unknown.
    Corner noise is in iris radii and pose noise in degrees.

    'choice' is the closest ray even if the margin is weak. 'pick' may
    abstain. 'cue' is the independent center-based direction. 'fused'
    blends both when a decision is supported. The sensitivity score is
    heuristic and must not be read as a probability.
    """
    axes = np.asarray(axes, dtype=float)
    center = np.asarray(center, dtype=float)
    if (axes.shape != (2, 3) or not np.isfinite(axes).all() or
            np.any(axes[:, 2] <= 0) or center.shape != (2,) or not np.isfinite(center).all()
            or side not in (-1, 0, 1) or not np.isfinite([radius, roll, corner_noise, pose_noise]).all()
            or radius <= 0 or corner_noise < 0 or pose_noise < 0):
        raise ValueError("Invalid geometry, side or uncertainty")
    axes = _unit(axes)
    if head is None:
        direction = np.array([0., 0., 1.])
    else:
        head = np.asarray(head, dtype=float)
        if head.shape != (2,) or not np.isfinite(head).all() or max(abs(head)) >= 90:
            raise ValueError("Head angles must be finite degrees facing the camera")
        y, p = np.deg2rad(head)
        direction = np.array([np.sin(y)*np.cos(p), np.sin(p), np.cos(y)*np.cos(p)])
    if corners is not None:
        pts = np.asarray(corners, dtype=float)
        if pts.shape != (2, 2) or not np.isfinite(pts).all():
            return _empty("Incomplete corner pair")
        width = np.linalg.norm(pts[1] - pts[0]) / radius
        if not 1.6 <= width <= 7.2:
            return _empty("Implausible corner separation")
        a = np.deg2rad(roll)
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        shift = (center - pts.mean(axis=0)) / radius
        # Low-order weak-perspective eye model. The canthal midpoint is
        # forward of the globe's center. Its height and lateral offsets
        # are approximate population priors. All lengths use iris radii.
        neutral = R @ np.array([.20 * side, -.43])
        q = (shift - neutral + 1.5 * direction[:2]) / 2.
        qnorm = np.linalg.norm(q)
        if qnorm > 1.08:
            return _empty("Head and eye geometry disagree")
        if qnorm > .97:
            q *= .97 / qnorm
        cue = np.r_[q, np.sqrt(max(0., 1. - q @ q))]
        mode = "pose+corners" if head is not None else "corners"
        # Unobserved pose increases the required margin in a tight crop.
        sigma = pose_noise if head is not None else max(pose_noise, 19.)
        noise = np.hypot(corner_noise, 1.5*np.deg2rad(sigma))
        diff = R.T @ (axes[0, :2] - axes[1, :2])
        if np.linalg.norm(diff) < 1.e-8:
            return _empty("Coincident directions")
        u = _unit(diff)
        anatomy = np.linalg.norm(u * [.23 if side else .31, .30])
        support = abs(u @ (R.T @ (2.*q))) / max(.001, np.hypot(anatomy, noise))
    elif head is not None:
        cue = direction
        mode = "pose"
        # A turned head can be looking into the lens. Only rely on pose
        # alone if one hypothesis requires a very large eye rotation.
        support = max(_angle(axes, cue)) / (50. + pose_noise)
    else:
        return _empty("No head estimate or corner pair")
    angles = _angle(axes, cue)
    i = int(np.argmin(angles))
    gap = float(abs(angles[1] - angles[0]))
    reason = "Supported"
    if gap < 6. or support < 1.:
        reason = "Small margin"
    elif min(angles) > 40. or (mode == "pose" and min(angles) > 30.):
        reason = "Inconsistent directions"
    elif mode == "pose" and gap < 25.:
        reason = "Head alone is insufficient"
    pick = i if reason == "Supported" else None
    # Keep the original sign decision separate from any tilt correction.
    fused = None if pick is None or mode == "pose" else _unit(.25*axes[i] + .75*cue).tolist()
    return dict(pick=pick, choice=i if gap > 1.e-7 else None, gap_deg=gap, reason=reason,
                cue=cue.tolist(), fused=fused, angle_deg=angles.tolist(),
                support=float(support), source=mode)


def pose_features(shift, head, roll, side, width):
    """Local outward and down coordinates for optional population calibration.

    shift = (iris center - corner midpoint) / iris radius.
    width = corner separation / iris radius. Use image-measured head pose.
    Convert the predicted local (x,y) back to the camera with mat.T.
    """
    shift = np.asarray(shift, dtype=float)
    head = np.asarray(head, dtype=float)
    if (side not in (-1, 1) or not np.isfinite([width, roll]).all() or width <= 0
            or shift.shape != (2,) or not np.isfinite(shift).all()
            or head.shape != (2,) or not np.isfinite(head).all() or max(abs(head)) >= 90):
        raise ValueError("Expected finite shift, forward head pose, known side and positive width")
    # Mirror the right and left data into a single outward / down system.
    y,p=np.radians(head)
    a=np.radians(roll)
    u=np.array([np.cos(a),np.sin(a)])
    mat=np.array([side*u,[-u[1],u[0]]])
    dx,dy=mat@shift
    hx,hy=mat@np.array([np.sin(y)*np.cos(p),np.sin(p)])
    w=width-4.3
    x=np.array([1.,dx,dy,hx,hy,hx*hx,dx*hx,dy*hx,w,hx*w,side])
    return x,mat

def calibrated_axis(features, mat, weights):
    """Apply supplied two-output regression weights. No model ships by default."""
    y = np.asarray(features) @ np.asarray(weights)
    v = np.asarray(mat).T @ y
    if v.shape != (2,) or not np.isfinite(v).all():
        raise ValueError("Invalid calibration")
    return _unit(np.r_[v, np.sqrt(max(.001, 1. - v @ v))])
