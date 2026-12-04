from dataclasses import dataclass

import numpy as np

from trail_hazard_map.data.dem import offset

EARTH_RADIUS = 6371000.0


@dataclass
class Horizon:
    elevation: np.ndarray
    distance: np.ndarray
    step_deg: float

    def at(self, azimuth_rad):
        n = len(self.elevation)
        x = np.mod(np.degrees(azimuth_rad) / self.step_deg, n)
        i = np.floor(x).astype(int) % n
        f = x - np.floor(x)
        return self.elevation[i] * (1 - f) + self.elevation[(i + 1) % n] * f


def ranges(near, far, spacing, growth):
    out, d = [], near
    while d < far:
        out.append(d)
        d += max(spacing, d * growth)
    return np.array(out)


def drop(distance, refraction):
    return (1.0 - refraction) * distance**2 / (2.0 * EARTH_RADIUS)


def sweep(dem, lon, lat, eye, azimuth, distance, refraction):
    east = np.outer(np.sin(azimuth), distance)
    north = np.outer(np.cos(azimuth), distance)
    heights = dem.sample(*offset(lon, lat, east, north))
    return np.arctan2(heights - eye - drop(distance, refraction), distance)


def render(dem, lon, lat, cfg, eye=None):
    c = cfg["horizon"]
    if eye is None:
        eye = float(dem.sample(lon, lat)) + c["eye_m"]
    azimuth = np.radians(np.arange(0.0, 360.0, c["azimuth_step_deg"]))
    distance = ranges(c["near_m"], c["far_m"], c["spacing_m"], c["growth"])
    angles = sweep(dem, lon, lat, eye, azimuth, distance, c["refraction"])
    best = np.argmax(angles, 1)
    return Horizon(angles[np.arange(len(azimuth)), best].astype(np.float32), distance[best].astype(np.float32), c["azimuth_step_deg"])


def visible(dem, lon, lat, eye, east, north, height, cfg, margin=0.004):
    c = cfg["horizon"]
    distance = np.hypot(east, north)
    azimuth = np.arctan2(east, north)
    angle = np.arctan2(height - eye - drop(distance, c["refraction"]), np.maximum(distance, 1.0))
    out = np.zeros(len(distance), bool)
    samples = ranges(c["near_m"], c["far_m"], c["spacing_m"], c["growth"])
    for start in range(0, len(distance), 2000):
        part = slice(start, start + 2000)
        angles = np.maximum.accumulate(sweep(dem, lon, lat, eye, azimuth[part], samples, c["refraction"]), axis=1)
        limit = np.searchsorted(samples, distance[part] * 0.95 - c["spacing_m"]) - 1
        blocking = np.where(limit >= 0, angles[np.arange(len(limit)), np.maximum(limit, 0)], -np.pi / 2)
        out[part] = angle[part] >= blocking - margin
    return out
