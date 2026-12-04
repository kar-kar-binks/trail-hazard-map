import numpy as np
from PIL import Image

from trail_hazard_map.geometry.camera import rodrigues


def splat(P, colors, K, shape, R, t, radius=1):
    h, w = shape
    Q = P @ R.T + t
    front = Q[:, 2] > 1e-6
    Q, colors = Q[front], colors[front]
    uv = Q @ K.T
    u = np.round(uv[:, 0] / uv[:, 2]).astype(int)
    v = np.round(uv[:, 1] / uv[:, 2]).astype(int)
    canvas = np.full((h, w, 3), 0.08)
    order = np.argsort(-Q[:, 2])
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            x, y = u[order] + dx, v[order] + dy
            ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            canvas[y[ok], x[ok]] = colors[order][ok]
    return canvas


def orbit(depth, mask, rgb, K, frames=24, yaw_deg=18.0, scale=2):
    big = K.copy()
    big[:2] *= scale
    h, w = depth.shape
    ys, xs = np.nonzero(mask & (depth < np.percentile(depth[mask], 92)))
    z = depth[ys, xs]
    inv = np.linalg.inv(K)
    P = (np.column_stack([xs, ys, np.ones_like(xs)]) @ inv.T) * z[:, None]
    colors = rgb[ys, xs]
    pivot = np.array([0.0, 0.0, np.median(z)])
    images = []
    for i in range(frames):
        phase = 2 * np.pi * i / frames
        R = rodrigues(np.array([0.0, np.radians(yaw_deg) * np.sin(phase), 0.0])) @ rodrigues(np.array([np.radians(-6.0) * (1 - np.cos(phase)) / 2, 0.0, 0.0]))
        images.append(splat(P, colors, big, (h * scale, w * scale), R, pivot - R @ pivot, radius=scale))
    return images


def side_by_side(left, right):
    reps = right.shape[0] // left.shape[0]
    left = np.repeat(np.repeat(left, reps, 0), reps, 1)
    return np.concatenate([left, right], 1)


def save_gif(path, frames, duration=90):
    ims = [Image.fromarray((f * 255).astype(np.uint8)).convert("P", palette=Image.ADAPTIVE, colors=128) for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=duration, loop=0, optimize=True)
