"""Optional head-pose and eye-corner correction on tracked video.

Features are measured on unmirrored upright images. Only after recovering the
specular point do we map back to the actual image and its displayed panel.
No face model or fitted coefficients are imported by the default pipeline.
"""
import json
from pathlib import Path

import cv2
import numpy as np

from .gaze import estimate, reflection_pixel
from .perspective import R_CORNEA, R_LIMBUS, RATIO, eye_to_plane
from .pose import calibrated_axis, pose_features


def load_weights(path):
    """Read a single {'w': 11x2} model, or fold 5 of the local study export."""
    try:
        data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
        if 'w' not in data:
            data = data['5']
        weights = np.asarray(data['w'], dtype=float)
        if weights.shape != (11, 2) or not np.isfinite(weights).all():
            raise ValueError
    except (TypeError, KeyError, ValueError, IndexError, OverflowError) as exc:
        raise ValueError("Expected a JSON gaze calibration with 11 by 2 finite weights under 'w'") from exc
    return weights


class FaceDetector:
    """MediaPipe Tasks adapter. Require agreement at two or more resolutions."""

    def __init__(self, model):
        if not Path(model).is_file():
            raise ValueError(f"Supply --gaze-model with a local face_landmarker.task file. Missing {model}")
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise ValueError("--gaze needs the optional mediapipe package") from exc
        self.mp = mp
        vis = mp.tasks.vision
        opts = vis.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
            running_mode=vis.RunningMode.IMAGE,
            output_facial_transformation_matrixes=True, num_faces=1)
        self.detector = vis.FaceLandmarker.create_from_options(opts)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.detector.close()

    def _one(self, rgb, size):
        h, w = rgb.shape[:2]
        image = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        result = self.detector.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=image))
        if (not result.face_landmarks or len(result.face_landmarks[0]) < 478 or
                not result.facial_transformation_matrixes):
            return None
        points = np.array([(p.x, p.y) for p in result.face_landmarks[0]])
        points = (points * size + .5) * (np.array([w, h]) / size) - .5
        matrix = np.asarray(result.facial_transformation_matrixes[0], dtype=float)[:3, :3]
        if not (np.isfinite(matrix).all() and np.isfinite(points).all()):
            return None
        u, scale, vt = np.linalg.svd(matrix)
        if scale.min() < 1.e-8:
            return None
        rot = u @ vt
        if np.linalg.det(rot) < .99:
            return None
        x, y, z = rot[:, 2]
        angles = np.degrees([np.arctan2(x, z), np.arcsin(np.clip(-y, -1, 1)),
                             np.arctan2(-rot[1, 0], rot[0, 0])])
        return dict(angles=angles, corners=points[[33, 133, 362, 263]].reshape(2, 2, 2),
                    iris=points[[468, 473]], lids=points[[159, 145, 386, 374]].reshape(2, 2, 2))

    def measure(self, rgb):
        h, w = rgb.shape[:2]
        scales = [min(1., 1920 / max(w, h)) * s for s in (.5, 2/3, 1.)]
        samples = [self._one(rgb, (max(1, round(w*s)), max(1, round(h*s)))) for s in scales]
        samples = [s for s in samples if s is not None]
        if len(samples) < 2:
            return None
        readings = {key: np.stack([s[key] for s in samples]) for key in samples[0]}
        face = {key: np.median(a, axis=0) for key, a in readings.items()}
        yaw, pitch, roll = face['angles']
        pts = face['corners']
        dx, dy = np.diff(pts.mean(axis=1), axis=0)[0]
        distance = np.hypot(dx, dy)
        bearing = np.degrees(np.arctan2(dy, dx))
        err = np.linalg.norm(readings['corners'] - pts, axis=-1).max()
        if (distance < 32 or abs(bearing-roll) >= 12 or abs(yaw) >= 65 or abs(pitch) >= 45 or
                np.any(np.diff(pts[..., 0].ravel()) <= 0) or not np.all((pts > 0) & (pts < [w, h])) or
                err >= .06*distance or np.ptp(readings['angles'], axis=0).max() >= 6):
            return None
        face['aperture'] = np.linalg.norm(np.diff(face.pop('lids'), axis=1)[:, 0], axis=-1)
        return face


def _unit(v):
    return v / np.linalg.norm(v)


def corrected_ray(iris, radius, corners, angles, side, focal, principal, weights):
    """Predict gaze in the lens-relative tangent frame, rotate to camera axes."""
    corners = np.asarray(corners, dtype=float)
    shift = (iris - corners.mean(axis=0)) / radius
    width = np.linalg.norm(corners[1] - corners[0]) / radius
    features, mat = pose_features(shift, angles[:2], angles[2], side, width)
    local = calibrated_axis(features, mat, weights)
    normal = _unit(np.r_[np.subtract(principal, iris), focal])
    ex = _unit(np.array([1., 0., -normal[0]/normal[2]]))
    return _unit(local @ np.stack((ex, np.cross(normal, ex), normal)))


def panel_point(pixel, iris, radius, offset, fov, size, projection, mirrored, shape, reach):
    """Invert Projector._coordinates, keeping the output pixel-center convention."""
    uv = np.subtract(pixel, iris) / radius
    if not np.isfinite(uv).all() or np.linalg.norm(uv) > reach:
        return None
    if projection == 'rectilinear':
        xy = eye_to_plane(uv, offset) / np.tan(np.deg2rad(fov / 2.))
    else:
        xy = uv - offset
        r = np.linalg.norm(xy)
        if r > RATIO*np.sin(np.deg2rad(88.)) or fov <= 0:
            return None
        if r > 0:
            xy *= 2.*np.arcsin(r / RATIO) / (r*np.deg2rad(fov / 2.))
    if not mirrored:
        xy[0] *= -1
    wh = np.asarray(size)
    point = (wh-1.)*.5 + xy*wh[0]*.5
    if (shape == 'circle' and np.linalg.norm(xy) >= 1.) or not np.all((0 <= point) & (point < wh)):
        return None
    return point


def _inferred_center(iris, radius, ray, focal, principal, side):
    """Approximate the corneal center when no independent lens landmark exists."""
    limbus = np.r_[iris-principal, -focal] * R_LIMBUS / radius
    # Undo a nominal five-degree nasal visual-axis offset before stepping
    # backwards from the limbus plane. Individual anatomy remains unknown.
    alpha = np.deg2rad(-5.*side)
    pitch = np.arcsin(np.clip(ray[1]/np.cos(alpha), -1., 1.))
    yaw = np.arctan2(ray[0], ray[2]) - np.arctan2(np.sin(alpha), np.cos(alpha)*np.cos(pitch))
    optical = np.array([np.sin(yaw)*np.cos(pitch), np.sin(pitch), np.cos(yaw)*np.cos(pitch)])
    return limbus - np.sqrt(R_CORNEA**2 - R_LIMBUS**2)*optical


def _preview_samples(screen):
    """Collect measured preview poses, including tentative filter fits."""
    samples = {}
    for window in screen.get('windows', ()):
        if window['status'] == 'eye orientations disagree':
            continue
        for sample in window.get('samples', ()):
            if sample['ncc'] >= .50:
                pose = [sample[k] for k in ('dx', 'dy', 'angle', 'long_edge')]
                samples[sample['frame']] = (pose, 'validation_ncc' in window)
    return samples


def _lens_offset(samples, t, start, track):
    """Local screen pose in native pixels. Never bridge a tracking gap."""
    hits = []
    for i in range(max(0, t-5), min(len(track.valid), t+6)):
        if i+start in samples and np.all(track.valid[min(i, t):max(i, t)+1]):
            hits.append((abs(i-t), *samples[i+start]))
    if len(hits) < 2 or min(d for d, _, _ in hits) > 3:
        return None, 'inferred'
    dx, dy, angle, length = np.median([p for _, p, _ in hits], axis=0)
    angle = np.deg2rad(angle)
    # Approximate the front lens just above a portrait preview.
    shift = np.array([dx, dy]) + .54*length*np.array([np.sin(angle), -np.cos(angle)])
    kind = 'preview' if all(ok for _, _, ok in hits) else 'tentative preview'
    return shift * track.radius[t] / track.r_ref, kind


def _eye(t, start, face, track, samples, offset, proj, size, weights):
    if not track.valid[t]:
        return dict(status='tracking gap')
    if face is None:
        return dict(status='no stable pose')
    # Tracks follow the stored image. The landmark model always sees an
    # unmirrored input, so a mirrored recording also exchanges A and B.
    index = int(track.name == 'B') ^ int(proj.mirrored)
    side = 2*index - 1
    radius = float(track.radius[t])
    iris = track.center[t].copy()
    if proj.mirrored:
        iris[0] = proj.W-1-iris[0]
    corners = face['corners'][index]
    if not np.isfinite(radius) or radius < 8:
        return dict(status='invalid geometry')
    width = np.linalg.norm(corners[1] - corners[0]) / radius
    if face['aperture'][index] < .30*radius:
        return dict(status='eye closed')
    if np.linalg.norm(face['iris'][index] - iris) > .55*radius:
        return dict(status='iris mismatch')
    if not 1.6 <= width <= 7.2:
        return dict(status='invalid geometry')
    principal = .5*(np.array([proj.W, proj.H])-1.)
    ray = corrected_ray(iris, radius, corners, face['angles'], side, proj.f, principal, weights)
    if ray[2] < .25:
        return dict(status='invalid geometry')
    shift, anchor = _lens_offset(samples, t, start, track)
    if shift is not None:
        if proj.mirrored:
            shift[0] *= -1
        center = estimate(iris, radius, iris+shift, proj.f, principal, -side)[0]
    else:
        center = _inferred_center(iris, radius, ray, proj.f, principal, side)
    pixel = reflection_pixel(center, ray, proj.f, principal)
    if not np.isfinite(pixel).all() or np.linalg.norm(pixel-iris) > radius:
        return dict(status='invalid geometry')
    if proj.mirrored:
        pixel[0] = proj.W-1-pixel[0]
        ray[0] *= -1
    point = panel_point(pixel, track.center[t], radius, offset, proj.fov, size,
                        proj.projection, proj.mirrored, proj.shape, proj.reach)
    record = dict(anchor=anchor, ray=ray.tolist(), pixel=pixel.tolist(),
                  iris=track.center[t].tolist(), radius=radius)
    if point is None:
        return dict(record, status='outside panel')
    return dict(record, status='ok', panel=point.tolist())


def analyze(faces, tracks, calibration, offsets, proj, size, weights, start):
    """Emit one record per input exposure, independent of the playback rate."""
    rows = [dict(frame=start+t) for t in range(len(faces))]
    counts = {}
    for tr, offset in zip(tracks, offsets):
        # The lens approximation requires an upright portrait phone.
        samples = _preview_samples(calibration.get(tr.name, {})) if proj.H > proj.W else {}
        for t, face in enumerate(faces):
            rows[t][tr.name] = _eye(t, start, face, tr, samples, offset, proj, size, weights)
        counts[tr.name] = sum(row[tr.name]['status'] == 'ok' for row in rows)
    return dict(method='head pose and eye corners', coordinates='upright source, x right, y down, z toward lens',
                panel_size=size, shown=counts, frames=rows)


def overlay(view, record):
    """Paint an open marker after all image processing. Size is illustrative."""
    h, w = view.shape[:2]
    shown = record['status'] == 'ok'
    ink, shade = (115, 255, 215), (6, 19, 27)
    if shown:
        x, y = np.rint(record['panel']).astype(int)
        for color, width in ((shade, 5), (ink, 2)):
            for angle in range(0, 360, 90):
                cv2.ellipse(view, (x, y), (26, 26), 0, angle+9, angle+81, color, width, cv2.LINE_AA)
            cv2.circle(view, (x, y), 4, color, width, cv2.LINE_AA)
    label = 'Estimated gaze' if shown else 'Gaze unavailable'
    pos = (w//2-78, h-27) if w == h else (17, 33)
    for color, thickness in ((shade, 5), (ink if shown else (211, 218, 227), 2)):
        cv2.putText(view, label, pos, cv2.FONT_HERSHEY_SIMPLEX, .62, color, thickness, cv2.LINE_AA)
