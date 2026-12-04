import numpy as np
from scipy import ndimage

from .pose import rotation
from .skyline import sky_likelihood


def evidence(rgb, cfg, sky=None):
    c = cfg["align"]
    if sky is None:
        sky = sky_likelihood(rgb)
    gray = ndimage.gaussian_filter(rgb.mean(-1), 1.0)
    height = sky.shape[0]
    edge = np.hypot(ndimage.sobel(gray, 0), ndimage.sobel(gray, 1))
    edge = np.clip(edge / (np.percentile(edge, 97) + 1e-6), 0, 1)
    band = c["band"]
    above = ndimage.uniform_filter1d(sky, band, axis=0, origin=(band - 1) // 2, mode="nearest")
    below = ndimage.uniform_filter1d(sky, band, axis=0, origin=-(band // 2), mode="nearest")
    rows = np.arange(1, height + 1)[:, None]
    ground_above = np.cumsum(1.0 - sky, 0) / rows
    value = c["edge_weight"] * edge + c["contrast_weight"] * (above - below) - c["above_weight"] * ground_above
    return ndimage.maximum_filter1d(value, 3, axis=0).astype(np.float32)


def directions(horizon, centre, half_width, stride):
    count = len(horizon.elevation)
    step = horizon.step_deg
    middle = int(round(np.degrees(centre) / step))
    half = int(round(half_width / step))
    index = np.arange(middle - half, middle + half, stride) % count if half < count // 2 else np.arange(0, count, stride)
    azimuth = np.radians(index * step)
    elevation = horizon.elevation[index]
    return np.column_stack([np.sin(azimuth) * np.cos(elevation), np.cos(azimuth) * np.cos(elevation), np.sin(elevation)])


def rotations(poses):
    y, p, r = poses[:, 0], poses[:, 1], poses[:, 2]
    zero = np.zeros(len(y))
    forward = np.stack([np.sin(y) * np.cos(p), np.cos(y) * np.cos(p), np.sin(p)], 1)
    right = np.stack([np.cos(y), -np.sin(y), zero], 1)
    down = np.cross(forward, right)
    c, s = np.cos(r)[:, None], np.sin(r)[:, None]
    return np.stack([c * right + s * down, -s * right + c * down, forward], 1)


def score(evidence_map, camera, rays, poses, scales, cfg, chunk=1500):
    c = cfg["align"]
    height, width = evidence_map.shape
    flat = evidence_map.ravel()
    out = np.full(len(poses), -np.inf)
    spread = np.zeros(len(poses))
    for start in range(0, len(poses), chunk):
        part = slice(start, start + chunk)
        R = rotations(poses[part]).astype(np.float32)
        Xc = np.einsum("mij,nj->mni", R, rays.astype(np.float32))
        z = Xc[..., 2]
        front = z > 0.3
        safe = np.where(front, z, 1.0)
        x, y = Xc[..., 0] / safe, Xc[..., 1] / safe
        r2 = x * x + y * y
        gain = (1 + camera.k1 * r2 + camera.k2 * r2 * r2) * camera.f * scales[part, None]
        u = x * gain + camera.cx
        v = y * gain + camera.cy
        inside = front & (r2 < 1.5) & (u >= 0) & (u <= width - 1) & (v >= 1) & (v <= height - 2)
        lookup = np.where(inside, np.rint(np.where(inside, v, 0)).astype(np.int64) * width + np.rint(np.where(inside, u, 0)).astype(np.int64), 0)
        values = np.where(inside, np.clip(flat[lookup], c["floor"], None), 0.0)
        count = inside.sum(1)
        low = np.where(inside, u, width).min(1)
        high = np.where(inside, u, 0).max(1)
        coverage = np.clip((high - low) / width, 0, 1) * np.clip(count / (c["min_points"]), 0, 1)
        mean = values.sum(1) / np.maximum(count, 1)
        out[part] = np.where(coverage >= c["min_coverage"], mean - (1 - coverage) * c["coverage_penalty"], -np.inf)
        spread[part] = coverage
    return out, spread


def grid(centre, ranges, steps, scales):
    axes = [centre[i] + np.arange(-ranges[i], ranges[i] + steps[i] / 2, steps[i]) for i in range(3)]
    mesh = np.meshgrid(*axes, scales, indexing="ij")
    flat = np.stack([m.ravel() for m in mesh], 1)
    return flat[:, :3], flat[:, 3]


def prior(poses, scales, compass, cfg):
    c = cfg["align"]
    penalty = (np.degrees(poses[:, 1]) / c["pitch_sigma"]) ** 2 + (np.degrees(poses[:, 2]) / c["roll_sigma"]) ** 2 + ((scales - 1) / c["scale_sigma"]) ** 2
    if compass is not None:
        penalty = penalty + (np.degrees(np.angle(np.exp(1j * (poses[:, 0] - compass)))) / c["compass_sigma"]) ** 2
    return c["prior_weight"] * penalty


def align(evidence_map, camera, horizon, compass, cfg):
    c = cfg["align"]
    full = compass is None
    start = 0.0 if full else compass
    yaw_range = 180.0 if full else c["yaw_range"]
    rays = directions(horizon, start, yaw_range + 45.0, c["stride"])
    ranges = np.radians([yaw_range, c["pitch_range"], c["roll_range"]])
    steps = np.radians(c["coarse_steps"])
    poses, scales = grid(np.array([start, 0.0, 0.0]), ranges, steps, np.array([1.0]))
    raw, _ = score(evidence_map, camera, rays, poses, scales, cfg)
    total = raw - prior(poses, scales, compass, cfg)
    if not np.isfinite(total).any():
        return None
    order = np.argsort(-total)
    seeds = []
    for k in order:
        if not np.isfinite(total[k]) or len(seeds) == c["candidates"]:
            break
        if all(abs(np.angle(np.exp(1j * (poses[k, 0] - poses[s, 0])))) > np.radians(3) or abs(poses[k, 1] - poses[s, 1]) > np.radians(3) for s in seeds):
            seeds.append(k)
    best = None
    for k in seeds:
        local_rays = directions(horizon, poses[k, 0], 50.0, 2)
        fine, fine_scales = grid(poses[k], np.radians([1.0, 1.0, 1.5]), np.radians([0.2, 0.2, 0.5]), np.array([0.96, 0.98, 1.0, 1.02, 1.04]))
        values, coverage = score(evidence_map, camera, local_rays, fine, fine_scales, cfg)
        values_with_prior = values - prior(fine, fine_scales, compass, cfg)
        j = int(np.argmax(values_with_prior))
        if best is None or values_with_prior[j] > best["total"]:
            best = {"pose": fine[j], "scale": float(fine_scales[j]), "total": float(values_with_prior[j]), "score": float(values[j]), "coverage": float(coverage[j])}
    far = np.abs(np.angle(np.exp(1j * (poses[:, 0] - best["pose"][0])))) > np.radians(6)
    rival = float(np.max(total[far])) if far.any() and np.isfinite(total[far]).any() else best["total"] - 1.0
    best["margin"] = best["total"] - rival
    return best


def predicted_rows(horizon, camera, pose, scale, width):
    rays = directions(horizon, pose[0], 55.0, 1)
    Xc = rays @ rotation(*pose).T
    keep = Xc[:, 2] > 0.3
    normal = Xc[keep, :2] / Xc[keep, 2:3]
    normal = normal[np.sum(normal**2, 1) < 1.5]
    scaled = type(camera)(camera.f * scale, camera.cx, camera.cy, camera.k1, camera.k2)
    pixels = scaled.pixel(normal)
    order = np.argsort(pixels[:, 0])
    columns = np.arange(width)
    rows = np.interp(columns, pixels[order, 0], pixels[order, 1], left=np.nan, right=np.nan)
    return rows


def band_points(evidence_map, rows, half):
    height, width = evidence_map.shape
    columns = np.nonzero(np.isfinite(rows) & (rows > 2) & (rows < height - 3))[0]
    if len(columns) == 0:
        return np.zeros((0, 2)), np.zeros(0)
    offsets = np.arange(-half, half + 1)
    window = np.clip(np.rint(rows[columns]).astype(int)[None, :] + offsets[:, None], 0, height - 1)
    values = evidence_map[window, columns] - 0.01 * np.abs(offsets)[:, None]
    pick = np.argmax(values, 0)
    chosen = window[pick, np.arange(len(columns))]
    return np.column_stack([columns, chosen]).astype(float), np.clip(values[pick, np.arange(len(columns))], 0, 1)


def residuals(parameters, pixels, camera, horizon):
    yaw, pitch, roll, scale = parameters
    scaled = type(camera)(camera.f * scale, camera.cx, camera.cy, camera.k1, camera.k2)
    normal = scaled.normalize(pixels)
    rays = np.column_stack([normal, np.ones(len(normal))])
    world = rays @ rotation(yaw, pitch, roll)
    azimuth = np.arctan2(world[:, 0], world[:, 1])
    elevation = np.arctan2(world[:, 2], np.hypot(world[:, 0], world[:, 1]))
    return elevation - horizon.at(azimuth)


def robust_weights(r, weight, sigma):
    return weight / (1.0 + (r / sigma) ** 2) ** np.where(r > 0, 1.0, 1.5)


def levenberg(pixels, weight, camera, horizon, start, cfg, iterations=25):
    c = cfg["align"]
    sigma = np.radians(c["residual_sigma_deg"])
    anchor = np.array(start, float)
    spread = np.array([np.radians(1.0), np.radians(1.0), np.radians(1.0), 0.02])
    p = anchor.copy()

    def cost(q):
        r = residuals(q, pixels, camera, horizon)
        a = np.where(r > 0, np.log1p((r / sigma) ** 2), 2.0 * (1.0 - 1.0 / np.sqrt(1.0 + (r / sigma) ** 2)))
        return float(np.sum(weight * a) * sigma**2 + c["anchor_weight"] * sigma**2 * np.sum(((q - anchor) / spread) ** 2))

    current, damping = cost(p), 1e-3
    for _ in range(iterations):
        r = residuals(p, pixels, camera, horizon)
        steps = np.array([1e-4, 1e-4, 1e-4, 1e-4])
        J = np.column_stack([(residuals(p + np.eye(4)[i] * steps[i], pixels, camera, horizon) - r) / steps[i] for i in range(4)])
        W = robust_weights(r, weight, sigma)
        prior_scale = c["anchor_weight"] * sigma**2 / spread**2
        H = J.T @ (J * W[:, None]) + np.diag(prior_scale)
        g = J.T @ (W * r) + prior_scale * (p - anchor)
        step = np.linalg.solve(H + damping * np.diag(np.diag(H) + 1e-12), g)
        value = cost(p - step)
        if value < current:
            p, current, damping = p - step, value, damping / 3
            if np.max(np.abs(step)) < 1e-6:
                break
        else:
            damping *= 6
    return p


def refine(evidence_map, camera, horizon, result, cfg):
    c = cfg["align"]
    parameters = np.array([*result["pose"], result["scale"]])
    for half in c["bands"]:
        scaled = type(camera)(camera.f * parameters[3], camera.cx, camera.cy, camera.k1, camera.k2)
        rows = predicted_rows(horizon, scaled, parameters[:3], 1.0, evidence_map.shape[1])
        pixels, weight = band_points(evidence_map, rows, half)
        if len(pixels) < 40:
            return {**result, "residual_deg": None, "inliers": 0.0, "points": []}
        parameters = levenberg(pixels, weight, camera, horizon, parameters, cfg)
    r = residuals(parameters, pixels, camera, horizon)
    close = np.abs(r) < np.radians(c["residual_sigma_deg"])
    return {
        **result,
        "pose": parameters[:3],
        "scale": float(parameters[3]),
        "residual_deg": float(np.degrees(np.median(np.abs(r)))),
        "inliers": float(np.sum(weight * close) / max(len(r), 1)),
        "points": pixels[close][::6].tolist(),
    }
