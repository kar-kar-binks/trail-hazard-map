from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass
class Camera:
    f: float
    cx: float
    cy: float
    k1: float = 0.0
    k2: float = 0.0

    @property
    def K(self):
        return np.array([[self.f, 0, self.cx], [0, self.f, self.cy], [0, 0, 1.0]])

    def normalize(self, px, iters=8):
        xd = (px - [self.cx, self.cy]) / self.f
        x = xd.copy()
        for _ in range(iters):
            r2 = np.sum(x**2, 1, keepdims=True)
            x = xd / (1 + self.k1 * r2 + self.k2 * r2**2)
        return x

    def pixel(self, xn):
        r2 = np.sum(xn**2, 1, keepdims=True)
        return xn * (1 + self.k1 * r2 + self.k2 * r2**2) * self.f + [self.cx, self.cy]

    def scaled(self, s):
        return Camera(self.f * s, self.cx * s, self.cy * s, self.k1, self.k2)


def default_camera(width, height, focal_ratio):
    return Camera(focal_ratio * max(width, height), width / 2.0, height / 2.0)


def mapillary_camera(width, height, meta, focal_ratio):
    p = meta.get("camera_parameters") if meta.get("camera_type") in ("perspective", "brown") else None
    if not p or not 0.2 < p[0] < 3.0:
        return default_camera(width, height, focal_ratio)
    k1, k2 = (p[1], p[2]) if len(p) >= 3 else (0.0, 0.0)
    return Camera(p[0] * max(width, height), width / 2.0, height / 2.0, k1, k2)


def undistort(image, cam):
    if cam.k1 == 0 and cam.k2 == 0:
        return image
    h, w = image.shape[:2]
    u, v = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
    xn = np.column_stack([(u.ravel() - cam.cx) / cam.f, (v.ravel() - cam.cy) / cam.f])
    src = cam.pixel(xn)
    coords = [src[:, 1].reshape(h, w), src[:, 0].reshape(h, w)]
    if image.ndim == 2:
        return ndimage.map_coordinates(image, coords, order=1, mode="nearest")
    return np.stack([ndimage.map_coordinates(image[..., c], coords, order=1, mode="nearest") for c in range(image.shape[2])], -1)


def project(X, R, t):
    Xc = X @ R.T + t
    z = Xc[:, 2]
    return Xc[:, :2] / np.where(np.abs(z) < 1e-9, 1e-9, z)[:, None], z


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0.0]])


def rodrigues(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3) + skew(w)
    K = skew(w / th)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def rotation_angle_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
