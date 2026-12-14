import numpy as np
from scipy.spatial import cKDTree

from trail_hazard_map.data.projection import lv95_to_wgs84, wgs84_to_lv95

from .terrain import terrain_score


class TrailScorer:
    def __init__(self, dem, cfg, photos=(), surfaces=None, trails=None):
        self.dem = dem
        self.cfg = cfg
        project = wgs84_to_lv95
        self.unproject = lv95_to_wgs84
        if trails is not None:
            project = trails.project
            self.unproject = trails.unproject

        known = [(project(p.lon, p.lat), surfaces[p.photo_id]["score"]) for p in photos if surfaces and surfaces.get(p.photo_id, {}).get("found")]
        self.tree = cKDTree(np.array([[float(xy[0]), float(xy[1])] for xy, _ in known])) if known else None
        self.values = np.array([v for _, v in known])
        self.cache = {}

    def terrain(self, points):
        reach = self.cfg["difficulty"]["side_m"]
        if len(points) < 2:
            return np.zeros(len(points))
        east, north = points[:, 0], points[:, 1]
        heights = self.dem.sample(*self.unproject(east, north))
        step_east, step_north = np.gradient(east), np.gradient(north)
        length = np.maximum(np.hypot(step_east, step_north), 1e-6)
        steep = np.degrees(np.arctan(np.abs(np.gradient(heights)) / length))
        side_east, side_north = -step_north / length, step_east / length
        left = self.dem.sample(*self.unproject(east + reach * side_east, north + reach * side_north))
        right = self.dem.sample(*self.unproject(east - reach * side_east, north - reach * side_north))
        cross = np.degrees(np.arctan(np.maximum(np.abs(left - heights), np.abs(right - heights)) / reach))
        return terrain_score(steep, cross, self.cfg)

    def seen(self, points):
        out = np.full(len(points), -1.0)
        if self.tree is None:
            return out
        found = self.tree.query_ball_point(points[:, :2], self.cfg["difficulty"]["photo_reach_m"])
        for i, near in enumerate(found):
            if near:
                out[i] = float(np.median(self.values[near]))
        return out

    def __call__(self, points):
        key = (len(points), points[0, 0], points[0, 1], points[-1, 0], points[-1, 1])
        if key not in self.cache:
            self.cache[key] = np.maximum(self.terrain(points), self.seen(points))
        return self.cache[key]
