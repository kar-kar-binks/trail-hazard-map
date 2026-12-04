import numpy as np
from scipy import ndimage


def pixel_rays(shape, K):
    h, w = shape
    u, v = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
    p = np.stack([u, v, np.ones_like(u)])
    return np.einsum("ij,jhw->ihw", np.linalg.inv(K), p), p


def plane_homography(K_ref, K_src, R, t, n, d):
    return K_src @ (R + np.outer(t, n) / d) @ np.linalg.inv(K_ref)


def warp(src, H, p):
    q = np.einsum("ij,jhw->ihw", H.astype(np.float32), p)
    z = np.where(np.abs(q[2]) < 1e-9, 1e-9, q[2])
    x, y = q[0] / z, q[1] / z
    valid = (q[2] > 0) & (x >= 0) & (x <= src.shape[1] - 1) & (y >= 0) & (y <= src.shape[0] - 1)
    return ndimage.map_coordinates(src, [y, x], order=1, mode="nearest"), valid


def zncc(ref, ref_mean, ref_var, img, window):
    mean = ndimage.uniform_filter(img, window)
    var = ndimage.uniform_filter(img * img, window) - mean**2
    cov = ndimage.uniform_filter(ref * img, window) - ref_mean * mean
    return cov / np.sqrt(np.maximum(ref_var * var, 1e-10))


def depth_planes(near, far, count):
    n = np.array([0.0, 0.0, 1.0])
    return [(n, 1.0 / q) for q in np.linspace(1.0 / far, 1.0 / near, count)]


def oriented_planes(normal, offsets):
    return [(normal, d) for d in offsets]


def sweep(ref, sources, K, planes, window=9, min_score=0.55, min_margin=0.0):
    ref = ref.astype(np.float32)
    sources = [(src.astype(np.float32), R, t) for src, R, t in sources]
    rays, p = pixel_rays(ref.shape, K)
    rays, p = rays.astype(np.float32), p.astype(np.float32)
    ref_mean = ndimage.uniform_filter(ref, window)
    ref_var = ndimage.uniform_filter(ref * ref, window) - ref_mean**2
    best = np.full(ref.shape, -2.0)
    second = np.full(ref.shape, -2.0)
    depth = np.zeros(ref.shape)
    index = np.full(ref.shape, -1)
    for i, (n, d) in enumerate(planes):
        denom = np.einsum("i,ihw->hw", n.astype(np.float32), rays)
        z = d / np.where(np.abs(denom) < 1e-9, 1e-9, denom)
        scores = []
        for src, R, t in sources:
            img, valid = warp(src, plane_homography(K, K, R, t, n, d), p)
            s = zncc(ref, ref_mean, ref_var, img, window)
            scores.append(np.where(valid, s, -1.0))
        s = np.max(scores, axis=0) if len(scores) > 1 else scores[0]
        s = np.where(z > 0, s, -2.0)
        better = s > best
        second = np.where(better, best, np.maximum(second, s))
        best = np.where(better, s, best)
        depth = np.where(better, z, depth)
        index = np.where(better, i, index)
    textured = ref_var > (3.0 / 255.0) ** 2
    mask = (best >= min_score) & (best - second >= min_margin) & textured & (depth > 0)
    return depth, best, mask, index


def left_right_mask(depth, mask, K, R, t, other_depth, other_mask, tol=0.08):
    rays, _ = pixel_rays(depth.shape, K)
    X = rays * depth[None]
    Y = np.einsum("ij,jhw->ihw", R, X) + t[:, None, None]
    z = np.where(Y[2] < 1e-9, 1e-9, Y[2])
    q = np.einsum("ij,jhw->ihw", K, Y / z[None])
    x, y = np.round(q[0]).astype(int), np.round(q[1]).astype(int)
    h, w = depth.shape
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (Y[2] > 0)
    xc, yc = np.clip(x, 0, w - 1), np.clip(y, 0, h - 1)
    seen = other_depth[yc, xc]
    agree = np.abs(seen - Y[2]) <= tol * np.maximum(Y[2], 1e-9)
    return mask & inside & other_mask[yc, xc] & agree
