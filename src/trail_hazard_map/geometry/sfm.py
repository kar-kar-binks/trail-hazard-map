from dataclasses import dataclass, field

import numpy as np

from trail_hazard_map.features.matching import match

from .bundle import bundle_adjust
from .camera import project
from .epipolar import ransac_essential, recover_pose
from .triangulation import center, parallax_deg, triangulate_two


@dataclass
class View:
    name: str
    kp: np.ndarray
    desc: np.ndarray
    cam: object
    enu: np.ndarray
    xn: np.ndarray = field(default=None)

    def __post_init__(self):
        self.xn = self.cam.normalize(self.kp) if len(self.kp) else np.zeros((0, 2))


def refine_pair(R, t, X, x1, x2, huber):
    n = len(X)
    cam_idx = np.repeat([0, 1], n)
    pt_idx = np.tile(np.arange(n), 2)
    obs = np.concatenate([x1, x2])
    Rs, ts, _, _ = bundle_adjust([np.eye(3), R], [np.zeros(3), t], X, cam_idx, pt_idx, obs, fixed=(0,), iters=15, huber=huber)
    return Rs[1], ts[1] / np.linalg.norm(ts[1])


def two_view(a, b, cfg, rng, matches=None):
    m = match(a.desc, b.desc, cfg["features"]["ratio"]) if matches is None else matches
    s = cfg["sfm"]
    if len(m) < s["min_inliers"]:
        return None
    x1, x2 = a.xn[m[:, 0]], b.xn[m[:, 1]]
    thresh = s["ransac_px"] / a.cam.f
    E, inl = ransac_essential(x1, x2, thresh, rng)
    if E is None or inl.sum() < s["min_inliers"]:
        return None
    R, t, X, front = recover_pose(E, x1[inl], x2[inl])
    usable = front & (parallax_deg(X, np.zeros(3), center(R, t)) > s["min_parallax_deg"])
    if usable.sum() >= 12:
        R, t = refine_pair(R, t, X[usable], x1[inl][usable], x2[inl][usable], thresh)
        X = triangulate_two(np.eye(3), np.zeros(3), R, t, x1[inl], x2[inl])
        front = (X[:, 2] > 0) & ((X @ R.T + t)[:, 2] > 0)
    angle = parallax_deg(X, np.zeros(3), center(R, t))
    good = front & (angle > s["min_parallax_deg"])
    e1 = np.linalg.norm(project(X, np.eye(3), np.zeros(3))[0] - x1[inl], axis=1)
    e2 = np.linalg.norm(project(X, R, t)[0] - x2[inl], axis=1)
    good &= (e1 < 2 * thresh) & (e2 < 2 * thresh)
    if good.sum() < s["min_inliers"] // 2:
        return None
    return {
        "R": R,
        "t": t,
        "X": X[good],
        "matches": m[inl][good],
        "n_matches": int(len(m)),
        "n_inliers": int(inl.sum()),
        "parallax_deg": float(np.median(angle[good])),
        "reproj_px": float(np.median(np.concatenate([e1[good], e2[good]])) * a.cam.f),
    }
