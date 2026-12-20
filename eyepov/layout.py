"""Compose the two eye views into one video frame."""
import cv2
import numpy as np

BG = (16, 20, 26)
INK = (232, 236, 240)
ACCENT = (142, 226, 189)
DIM = (150, 160, 170)


def text(img, s, x, y, size=0.7, color=INK, thick=1):
    cv2.putText(img, s, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, size, color, thick, cv2.LINE_AA)


def thumb(src, size):
    t = cv2.resize(src, (size, size), interpolation=cv2.INTER_AREA)
    lo, hi = np.percentile(t, 1), np.percentile(t, 99.5)
    t = np.clip((t.astype(np.float32) - lo) * 255 / max(hi - lo, 1), 0, 255).astype(np.uint8)
    cv2.rectangle(t, (0, 0), (size - 1, size - 1), DIM, 1)
    return t


def _header(img, title, time_s, note, W):
    text(img, title, 32, 52, 1.05, INK, 2)
    if note:
        text(img, note, W - 420, 52, 0.75, DIM, 1)
    text(img, f"{time_s:6.2f} s", W - 180, 52, 0.9, ACCENT, 2)


def _progress(img, progress, W, H):
    cv2.rectangle(img, (32, H - 14), (W - 32, H - 10), (40, 46, 54), -1)
    cv2.rectangle(img, (32, H - 14), (32 + int((W - 64) * progress), H - 10), ACCENT, -1)


def compose(views, labels, thumbs, notes, title, time_s, progress, fov, note="", W=1920, H=1080, D=900):
    """Two large eye views side by side; the source eye in the outer bottom corners."""
    img = np.full((H, W, 3), BG, np.uint8)
    _header(img, title, time_s, note, W)
    for k, (v, lab, th, nt) in enumerate(zip(views, labels, thumbs, notes)):
        x0 = 60 + k * (W - 120 - D)
        y0 = 92
        img[y0:y0 + D, x0:x0 + D] = v
        sub = f"{fov:.0f} deg view"
        if k == 0:
            text(img, lab, x0, y0 + 34, 0.8, INK, 2)
            text(img, sub, x0, y0 + 64, 0.6, ACCENT, 1)
        else:
            text(img, lab, x0 + D - 12 * len(lab), y0 + 34, 0.8, INK, 2)
            text(img, sub, x0 + D - 11 * len(sub), y0 + 64, 0.6, ACCENT, 1)
        if th is not None:
            ts = th.shape[0]
            ty, thx = y0 + D - ts, (x0 if k == 0 else x0 + D - ts)
            img[ty:ty + ts, thx:thx + ts] = th
            text(img, "source", thx + 6, ty - 8, 0.5, DIM, 1)
        if nt:
            text(img, nt, x0 + D // 2 - 6 * len(nt), y0 + D + 42, 0.6, DIM, 1)
    _progress(img, progress, W, H)
    return img


def compose_rect(views, labels, thumbs, notes, closes, close_fov, title, time_s, progress, fov, note="",
                 W=1920, H=1080):
    """Two rectangular wide views side by side; under each, the source eye, an optional close-up and a note."""
    img = np.full((H, W, 3), BG, np.uint8)
    _header(img, title, time_s, note, W)
    for k, (v, lab, th, nt, cl) in enumerate(zip(views, labels, thumbs, notes, closes)):
        ph, pw = v.shape[:2]
        x0, y0 = 20 + k * (W // 2), 96
        img[y0:y0 + ph, x0:x0 + pw] = v
        text(img, lab, x0, y0 - 12, 0.75, INK, 2)
        text(img, f"{fov:.0f} deg across", x0 + 170, y0 - 12, 0.55, ACCENT, 1)
        by = y0 + ph + 34
        px = x0
        if th is not None:
            s = th.shape[0]
            img[by:by + s, px:px + s] = th
            text(img, "source eye", px, by - 10, 0.55, DIM, 1)
            px += s + 14
        if cl is not None:
            s = cl.shape[0]
            img[by:by + s, px:px + s] = cl
            cv2.rectangle(img, (px, by), (px + s - 1, by + s - 1), DIM, 1)
            text(img, f"close-up  {close_fov:.0f} deg", px, by - 10, 0.55, ACCENT, 1)
            px += s + 14
        if nt:
            text(img, nt, px, by + 24, 0.6, DIM, 1)
    _progress(img, progress, W, H)
    return img


def compose_closeup(views, labels, thumbs, notes, closes, close_fov, title, time_s, progress, fov, note="",
                    W=1920, H=820, D=640):
    """Per eye: the wide view, and beside it a close-up panel above the source eye."""
    img = np.full((H, W, 3), BG, np.uint8)
    _header(img, title, time_s, note, W)
    half = W // 2
    for k, (v, lab, th, nt, cl) in enumerate(zip(views, labels, thumbs, notes, closes)):
        x0, y0 = 15 + k * half, 100
        img[y0:y0 + D, x0:x0 + D] = v
        text(img, lab, x0, y0 + 30, 0.75, INK, 2)
        text(img, f"{fov:.0f} deg view", x0, y0 + 58, 0.55, ACCENT, 1)
        px = x0 + D + 10
        if cl is not None:
            s = cl.shape[0]
            img[y0:y0 + s, px:px + s] = cl
            cv2.rectangle(img, (px, y0), (px + s - 1, y0 + s - 1), DIM, 1)
            text(img, f"close-up  {close_fov:.0f} deg", px, y0 - 10, 0.55, ACCENT, 1)
        if th is not None:
            s = th.shape[0]
            ty = y0 + 340
            img[ty:ty + s, px:px + s] = th
            text(img, "source eye", px, ty - 10, 0.55, DIM, 1)
        if nt:
            text(img, nt, x0 + D // 2 - 6 * len(nt), y0 + D + 40, 0.6, DIM, 1)
    _progress(img, progress, W, H)
    return img
