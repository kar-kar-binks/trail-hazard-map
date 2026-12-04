from dataclasses import dataclass, field

import numpy as np

from trail_hazard_map.features.matching import match

from .bundle import bundle_adjust
from .camera import project
from .epipolar import ransac_essential, recover_pose
from .pnp import ransac_pnp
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


class Reconstruction:
    def __init__(self, views, cfg, rng):
        self.views, self.cfg, self.rng = views, cfg, rng
        self.poses = {}
        self.X = []
        self.tracks = []
        self.kp_to_point = {}
        self.matches = {}
        self.history = []
        enu = np.array([v.enu for v in views])
        distance = np.linalg.norm(enu[:, None] - enu[None], axis=2)
        np.fill_diagonal(distance, np.inf)
        k = cfg["sfm"]["neighbors"]
        self.adjacent = np.zeros_like(distance, bool)
        for i, row in enumerate(distance):
            order = np.argsort(row, kind="stable")[:k]
            self.adjacent[i, order[row[order] <= cfg["sfm"]["pair_max_m"]]] = True
        self.adjacent |= self.adjacent.T

    def pair_matches(self, i, j):
        if (i, j) not in self.matches:
            m = match(self.views[i].desc, self.views[j].desc, self.cfg["features"]["ratio"])
            self.matches[(i, j)] = m
            self.matches[(j, i)] = m[:, ::-1]
        return self.matches[(i, j)]

    def near(self, i, j):
        return bool(self.adjacent[i, j])

    def thresh(self, i):
        return self.cfg["sfm"]["ransac_px"] / self.views[i].cam.f

    def add_point(self, X, obs):
        pid = len(self.X)
        self.X.append(X)
        self.tracks.append(dict(obs))
        for v, k in obs.items():
            self.kp_to_point[(v, k)] = pid

    def seeds(self):
        found = []
        pairs = [(int(i), int(j)) for i, j in zip(*np.nonzero(np.triu(self.adjacent)))]
        pairs.sort(key=lambda p: -len(self.pair_matches(*p)))
        for i, j in pairs[: self.cfg["sfm"]["initial_candidates"]]:
            tv = two_view(self.views[i], self.views[j], self.cfg, self.rng, self.pair_matches(i, j))
            if tv is not None:
                found.append((len(tv["matches"]) * min(tv["parallax_deg"], 5.0), i, j, tv))
        found.sort(key=lambda f: -f[0])
        chosen, used = [], set()
        for f in found:
            if f[1] not in used and f[2] not in used:
                chosen.append(f)
                used.update(f[1:3])
        return chosen[: self.cfg["sfm"]["seeds"]]

    def start(self, seed):
        _, i, j, tv = seed
        self.poses = {i: (np.eye(3), np.zeros(3)), j: (tv["R"], tv["t"])}
        self.X, self.tracks, self.kp_to_point, self.history = [], [], {}, []
        self.root = i
        for X, (a, b) in zip(tv["X"], tv["matches"]):
            self.add_point(X, {i: int(a), j: int(b)})

    def correspondences(self, i):
        found = {}
        for j in self.poses:
            if not self.near(i, j):
                continue
            for a, b in self.pair_matches(i, j):
                pid = self.kp_to_point.get((j, int(b)))
                if pid is not None:
                    found.setdefault(int(a), pid)
        used, kps, pids = set(), [], []
        for k, p in found.items():
            if p not in used:
                used.add(p)
                kps.append(k)
                pids.append(p)
        return np.array(kps, int), np.array(pids, int)

    def register_next(self, failed):
        options = []
        for i in range(len(self.views)):
            if i in self.poses or i in failed:
                continue
            kps, pids = self.correspondences(i)
            if len(kps) >= 15:
                options.append((len(kps), i, kps, pids))
        if not options:
            return None
        _, i, kps, pids = max(options, key=lambda o: o[0])
        X = np.array(self.X)[pids]
        pose, inl = ransac_pnp(X, self.views[i].xn[kps], 3 * self.thresh(i), self.rng)
        if pose is None or inl.sum() < 12:
            failed.add(i)
            return -1
        self.poses[i] = pose
        for k, p in zip(kps[inl], pids[inl]):
            self.tracks[p][i] = int(k)
            self.kp_to_point[(i, int(k))] = int(p)
        self.triangulate_new(i)
        return i

    def triangulate_new(self, i):
        Ri, ti = self.poses[i]
        for j in list(self.poses):
            if j == i or not self.near(i, j):
                continue
            Rj, tj = self.poses[j]
            m = self.pair_matches(i, j)
            m = np.array([(a, b) for a, b in m if (i, int(a)) not in self.kp_to_point and (j, int(b)) not in self.kp_to_point], int)
            if len(m) == 0:
                continue
            x1, x2 = self.views[i].xn[m[:, 0]], self.views[j].xn[m[:, 1]]
            X = triangulate_two(Ri, ti, Rj, tj, x1, x2)
            p1, z1 = project(X, Ri, ti)
            p2, z2 = project(X, Rj, tj)
            ok = (z1 > 0) & (z2 > 0)
            ok &= np.linalg.norm(p1 - x1, axis=1) < 2 * self.thresh(i)
            ok &= np.linalg.norm(p2 - x2, axis=1) < 2 * self.thresh(j)
            ok &= parallax_deg(X, center(Ri, ti), center(Rj, tj)) > self.cfg["sfm"]["min_parallax_deg"]
            for Xk, (a, b) in zip(X[ok], m[ok]):
                self.add_point(Xk, {i: int(a), j: int(b)})

    def observations(self):
        order = sorted(self.poses, key=lambda v: v != self.root)
        slot = {v: s for s, v in enumerate(order)}
        cam_idx, pt_idx, obs = [], [], []
        for p, tr in enumerate(self.tracks):
            for v, k in tr.items():
                cam_idx.append(slot[v])
                pt_idx.append(p)
                obs.append(self.views[v].xn[k])
        return order, np.array(cam_idx), np.array(pt_idx), np.array(obs)

    def adjust(self, iters):
        order, ci, pi, obs = self.observations()
        Rs = [self.poses[v][0] for v in order]
        ts = [self.poses[v][1] for v in order]
        huber = self.thresh(self.root)
        Rs, ts, X, hist = bundle_adjust(Rs, ts, np.array(self.X), ci, pi, obs, fixed=(0,), iters=iters, huber=huber)
        for v, R, t in zip(order, Rs, ts):
            self.poses[v] = (R, t)
        self.X = list(X)
        self.history.append((hist[0], hist[-1]))

    def errors(self):
        order, ci, pi, obs = self.observations()
        X = np.array(self.X)
        out = np.zeros(len(obs))
        for s, v in enumerate(order):
            m = ci == s
            R, t = self.poses[v]
            pred, z = project(X[pi[m]], R, t)
            e = np.linalg.norm(pred - obs[m], axis=1) * self.views[v].cam.f
            out[m] = np.where(z > 0, e, 1e6)
        return out, pi

    def prune(self, max_px):
        e, pi = self.errors()
        bad = set(pi[e > max_px].tolist())
        keep = [p for p in range(len(self.X)) if p not in bad]
        self.X = [self.X[p] for p in keep]
        self.tracks = [self.tracks[p] for p in keep]
        self.kp_to_point = {(v, k): n for n, tr in enumerate(self.tracks) for v, k in tr.items()}

    def grow(self):
        self.adjust(10)
        failed = set()
        adjusted = len(self.poses)
        while True:
            got = self.register_next(failed)
            if got is None:
                break
            if got >= 0 and (len(self.poses) <= 12 or len(self.poses) >= 1.15 * adjusted):
                self.adjust(8)
                adjusted = len(self.poses)

    def run(self):
        best = None
        for seed in self.seeds():
            if best is not None and (seed[1] in best[0] or seed[2] in best[0]):
                continue
            self.start(seed)
            self.grow()
            state = (self.poses, self.X, self.tracks, self.kp_to_point, self.history, self.root)
            if best is None or (len(state[0]), len(state[1])) > (len(best[0]), len(best[1])):
                best = state
            if len(self.poses) > 0.6 * len(self.views):
                break
        if best is None:
            return False
        self.poses, self.X, self.tracks, self.kp_to_point, self.history, self.root = best
        self.adjust(30)
        self.prune(4.0)
        self.adjust(20)
        return True

    def metric_scale(self):
        ratios = []
        ids = list(self.poses)
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                gps = np.linalg.norm(self.views[ids[a]].enu - self.views[ids[b]].enu)
                model = np.linalg.norm(center(*self.poses[ids[a]]) - center(*self.poses[ids[b]]))
                if gps > 1.0 and model > 1e-6:
                    ratios.append(gps / model)
        return float(np.median(ratios)) if ratios else None

    def summary(self):
        e, _ = self.errors()
        return {
            "registered": len(self.poses),
            "views": len(self.views),
            "points": len(self.X),
            "median_reproj_px": float(np.median(e)),
            "mean_track_length": float(np.mean([len(t) for t in self.tracks])),
            "metres_per_unit": self.metric_scale(),
        }
