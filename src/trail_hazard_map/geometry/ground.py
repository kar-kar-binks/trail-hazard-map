import numpy as np

from .planesweep import pixel_rays

FEATURE_NAMES = [
    "tilt_deg",
    "ground_fraction",
    "roughness_rms",
    "roughness_p90",
    "step_p95",
    "ground_width",
    "above_fraction",
    "below_fraction",
    "slope_variation_deg",
    "valid_depth_fraction",
]


def fit_plane(P):
    mu = P.mean(0)
    _, _, Vt = np.linalg.svd(P - mu, full_matrices=False)
    n = Vt[-1]
    return n, -n @ mu


def ransac_ground(P, up, thresh, rng, iters=600, max_tilt_deg=45.0):
    best, best_count = None, 0
    cos_min = np.cos(np.radians(max_tilt_deg))
    for _ in range(iters):
        s = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        norm = np.linalg.norm(n)
        if norm < 1e-12:
            continue
        n = n / norm
        if n @ up < 0:
            n = -n
        if n @ up < cos_min:
            continue
        d = -n @ s[0]
        if d <= 0:
            continue
        count = int((np.abs(P @ n + d) < thresh).sum())
        if count > best_count:
            best, best_count = (n, d), count
    if best is None:
        return None
    inl = np.abs(P @ best[0] + best[1]) < thresh
    n, d = fit_plane(P[inl])
    if n @ up < 0:
        n, d = -n, -d
    return n, d


def analyse(depth, mask, K, rng, up=np.array([0.0, -1.0, 0.0])):
    rays, _ = pixel_rays(depth.shape, K)
    h = depth.shape[0]
    lower = mask.copy()
    lower[: h // 2] = False
    if lower.sum() < 500:
        return None
    P_low = (rays * depth[None])[:, lower].T
    scale = np.median(P_low @ -up)
    if scale <= 0:
        scale = np.median(np.linalg.norm(P_low, axis=1))
    thresh = 0.12 * scale
    sub = P_low[rng.choice(len(P_low), min(6000, len(P_low)), replace=False)]
    plane = ransac_ground(sub, up, thresh, rng)
    if plane is None:
        return None
    n, d = plane
    cam_height = max(d, 1e-6)
    all_points = (rays * depth[None]).reshape(3, -1).T
    height = ((all_points @ n + d) / cam_height).reshape(depth.shape)
    low_h = height[lower]
    ground = mask & (np.abs(height) < 0.12)
    ground[: h // 3] = False
    near = low_h[np.abs(low_h) < 0.5]
    if ground.sum() < 200 or len(near) < 200:
        return None
    G = (rays * depth[None])[:, ground].T / cam_height
    forward = np.array([0.0, 0.0, 1.0]) - n * n[2]
    forward /= np.linalg.norm(forward) + 1e-12
    side = np.cross(n, forward)
    lateral = G @ side
    ahead = G @ forward
    normals = []
    edges = np.quantile(ahead, np.linspace(0, 1, 4))
    for a, b in zip(edges[:-1], edges[1:]):
        part = G[(ahead >= a) & (ahead <= b)]
        if len(part) > 50:
            m, _ = fit_plane(part)
            normals.append(m if m @ n > 0 else -m)
    variation = np.mean([np.degrees(np.arccos(np.clip(m @ n, -1, 1))) for m in normals]) if normals else 0.0
    order = np.argsort(ahead)
    profile = (G @ n)[order]
    chunks = np.array_split(profile, 30)
    levels = np.array([np.median(c) for c in chunks if len(c)])
    features = [
        np.degrees(np.arccos(np.clip(n @ up, -1, 1))),
        ground.sum() / max(lower.sum(), 1),
        float(np.sqrt(np.mean(near**2))),
        float(np.percentile(np.abs(near), 90)),
        float(np.percentile(np.abs(np.diff(levels)), 95)) if len(levels) > 1 else 0.0,
        float(np.percentile(lateral, 95) - np.percentile(lateral, 5)),
        float(np.mean(low_h > 0.25)),
        float(np.mean(low_h < -0.25)),
        float(variation),
        float(mask.mean()),
    ]
    return {"features": np.array(features), "normal": n, "d": d, "ground_mask": ground, "height": height, "camera_height_units": cam_height}
