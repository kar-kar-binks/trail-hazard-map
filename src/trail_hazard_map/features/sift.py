import numpy as np
from scipy import ndimage

from .image import gaussian, gradients, pyramid

BORDER = 12


def harris_response(gray, k=0.05, sigma=1.5):
    ix, iy = gradients(gray)
    sxx = gaussian(ix * ix, sigma)
    syy = gaussian(iy * iy, sigma)
    sxy = gaussian(ix * iy, sigma)
    return sxx * syy - sxy**2 - k * (sxx + syy) ** 2


def subpixel(resp, ys, xs):
    c = resp[ys, xs]
    left, right = resp[ys, xs - 1], resp[ys, xs + 1]
    up, down = resp[ys - 1, xs], resp[ys + 1, xs]
    dx = np.where(np.abs(left - 2 * c + right) > 1e-12, 0.5 * (left - right) / (left - 2 * c + right + 1e-20), 0.0)
    dy = np.where(np.abs(up - 2 * c + down) > 1e-12, 0.5 * (up - down) / (up - 2 * c + down + 1e-20), 0.0)
    return xs + np.clip(dx, -0.5, 0.5), ys + np.clip(dy, -0.5, 0.5)


def detect_level(gray, n_best, rel_thresh=1e-4):
    resp = harris_response(gray)
    peaks = (resp == ndimage.maximum_filter(resp, size=5)) & (resp > rel_thresh * max(resp.max(), 1e-12))
    peaks[:BORDER] = False
    peaks[-BORDER:] = False
    peaks[:, :BORDER] = False
    peaks[:, -BORDER:] = False
    ys, xs = np.nonzero(peaks)
    order = np.argsort(-resp[ys, xs])[:n_best]
    ys, xs = ys[order], xs[order]
    sx, sy = subpixel(resp, ys, xs)
    return np.stack([sx, sy], 1), resp[ys, xs]


def orientations(mag, ang, pts, radius=8, bins=36):
    off = np.arange(-radius, radius + 1)
    dy, dx = np.meshgrid(off, off, indexing="ij")
    inside = dx**2 + dy**2 <= radius**2
    dx, dy = dx[inside], dy[inside]
    weight = np.exp(-(dx**2 + dy**2) / (2 * (0.5 * radius) ** 2))
    px = np.clip(np.round(pts[:, 0, None] + dx).astype(int), 0, mag.shape[1] - 1)
    py = np.clip(np.round(pts[:, 1, None] + dy).astype(int), 0, mag.shape[0] - 1)
    b = ((ang[py, px] % (2 * np.pi)) / (2 * np.pi) * bins).astype(int) % bins
    hist = np.zeros((len(pts), bins))
    np.add.at(hist, (np.arange(len(pts))[:, None], b), mag[py, px] * weight)
    for _ in range(2):
        hist = (np.roll(hist, 1, 1) + hist + np.roll(hist, -1, 1)) / 3.0
    i = hist.argmax(1)
    rows = np.arange(len(pts))
    left, mid, right = hist[rows, (i - 1) % bins], hist[rows, i], hist[rows, (i + 1) % bins]
    delta = 0.5 * (left - right) / (left - 2 * mid + right - 1e-12)
    return (i + 0.5 + delta) / bins * 2 * np.pi


def descriptors(gray, pts, cells=4, ori_bins=8, samples=16, spacing=1.0):
    smooth = gaussian(gray, 1.0)
    ix, iy = gradients(smooth)
    mag = np.hypot(ix, iy)
    ang = np.arctan2(iy, ix)
    theta = orientations(mag, ang, pts)
    off = (np.arange(samples) - (samples - 1) / 2.0) * spacing
    v, u = np.meshgrid(off, off, indexing="ij")
    u, v = u.ravel(), v.ravel()
    c, s = np.cos(theta)[:, None], np.sin(theta)[:, None]
    xs = pts[:, 0, None] + c * u - s * v
    ys = pts[:, 1, None] + s * u + c * v
    gx = ndimage.map_coordinates(ix, [ys, xs], order=1, mode="nearest")
    gy = ndimage.map_coordinates(iy, [ys, xs], order=1, mode="nearest")
    m = np.hypot(gx, gy) * np.exp(-(u**2 + v**2) / (2 * (0.5 * samples * spacing) ** 2))
    a = (np.arctan2(gy, gx) - theta[:, None]) % (2 * np.pi)
    cell = samples / cells
    cu = (u / spacing + (samples - 1) / 2.0 + 0.5) / cell - 0.5
    cv = (v / spacing + (samples - 1) / 2.0 + 0.5) / cell - 0.5
    ob = a / (2 * np.pi) * ori_bins
    hist = np.zeros((len(pts), cells, cells, ori_bins))
    rows = np.broadcast_to(np.arange(len(pts))[:, None], m.shape)
    u0, v0, o0 = np.floor(cu).astype(int), np.floor(cv).astype(int), np.floor(ob).astype(int)
    fu, fv, fo = cu - u0, cv - v0, ob - o0
    for du in (0, 1):
        for dv in (0, 1):
            ui, vi = u0 + du, v0 + dv
            ok = (ui >= 0) & (ui < cells) & (vi >= 0) & (vi < cells)
            ws = (fu if du else 1 - fu) * (fv if dv else 1 - fv)
            for do in (0, 1):
                w = m * ws[None, :] * (fo if do else 1 - fo)
                np.add.at(
                    hist,
                    (rows[:, ok], np.broadcast_to(vi[ok], rows[:, ok].shape), np.broadcast_to(ui[ok], rows[:, ok].shape), (o0[:, ok] + do) % ori_bins),
                    w[:, ok],
                )
    d = hist.reshape(len(pts), -1)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
    d = np.minimum(d, 0.2)
    d /= d.sum(1, keepdims=True) + 1e-12
    return np.sqrt(d).astype(np.float32)


def extract(gray, max_keypoints=2500, levels=4):
    pyr = pyramid(gray, levels)
    area = np.array([img.size for img, _ in pyr], float)
    quota = np.maximum((max_keypoints * area / area.sum()).astype(int), 50)
    pts_all, desc_all = [], []
    for (img, scale), n in zip(pyr, quota):
        pts, _ = detect_level(img, n)
        if len(pts) == 0:
            continue
        desc_all.append(descriptors(img, pts))
        pts_all.append(pts * scale)
    if not pts_all:
        return np.zeros((0, 2)), np.zeros((0, 128), np.float32)
    return np.concatenate(pts_all), np.concatenate(desc_all)
