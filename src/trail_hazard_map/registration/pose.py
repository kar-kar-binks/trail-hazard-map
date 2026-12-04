import numpy as np

from trail_hazard_map.geometry.camera import rodrigues


def rotation(yaw, pitch, roll):
    forward = np.array([np.sin(yaw) * np.cos(pitch), np.cos(yaw) * np.cos(pitch), np.sin(pitch)])
    right = np.array([np.cos(yaw), -np.sin(yaw), 0.0])
    down = np.cross(forward, right)
    c, s = np.cos(roll), np.sin(roll)
    return np.array([c * right + s * down, -s * right + c * down, forward])


def angles(R):
    forward = R[2]
    yaw = np.arctan2(forward[0], forward[1])
    pitch = np.arcsin(np.clip(forward[2], -1, 1))
    level = rotation(yaw, pitch, 0.0)
    roll = np.arctan2(R[0] @ level[1], R[0] @ level[0])
    return np.array([yaw, pitch, roll])


def reference(entry):
    if not entry or "computed_rotation" not in entry:
        return None
    return rodrigues(np.array(entry["computed_rotation"], float))


def world_directions(R, camera, pixels):
    normal = camera.normalize(pixels)
    rays = np.column_stack([normal, np.ones(len(normal))])
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    return rays @ R


def azimuth_elevation(directions):
    return np.arctan2(directions[:, 0], directions[:, 1]), np.arctan2(directions[:, 2], np.hypot(directions[:, 0], directions[:, 1]))


def project(R, camera, directions):
    Xc = directions @ R.T
    front = Xc[:, 2] > 0.05 * np.linalg.norm(Xc, axis=1)
    pixels = np.full((len(Xc), 2), np.nan)
    if front.any():
        normal = Xc[front, :2] / Xc[front, 2:3]
        inside = np.sum(normal**2, 1) < 2.5
        index = np.nonzero(front)[0][inside]
        pixels[index] = camera.pixel(normal[inside])
        front = np.zeros(len(Xc), bool)
        front[index] = True
    return pixels, front


def angle_difference(a, b):
    return np.angle(np.exp(1j * (a - b)))
