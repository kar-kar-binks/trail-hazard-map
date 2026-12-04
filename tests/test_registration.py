import numpy as np
import yaml

from trail_hazard_map.data.dem import Dem
from trail_hazard_map.geometry.camera import Camera
from trail_hazard_map.registration.align import align, refine, predicted_rows
from trail_hazard_map.registration.fuse import average_rotations, log_rotation
from trail_hazard_map.registration.horizon import render, visible
from trail_hazard_map.registration.pose import angles, project, rotation
from trail_hazard_map.registration.skyline import shortest_path

CFG = yaml.safe_load(open("config.yaml"))


def terrain():
    rng = np.random.default_rng(0)
    step = 1.0 / 1200
    lat, lon = np.meshgrid(46.5 - np.arange(1200) * step, 7.0 + np.arange(1200) * step, indexing="ij")
    height = np.full(lat.shape, 1000.0)
    for _ in range(60):
        x, y = rng.uniform(7.05, 7.95), rng.uniform(45.55, 46.45)
        height += rng.uniform(200, 1500) * np.exp(-(((lon - x) * 77000) ** 2 + ((lat - y) * 111000) ** 2) / rng.uniform(800, 4000) ** 2)
    return Dem(height.astype(np.float32), 7.0, 46.5, step)


def settings():
    cfg = {**CFG, "horizon": {**CFG["horizon"], "far_m": 25000.0}}
    return cfg


def synthetic_evidence(rows, height, width):
    grid = np.arange(height)[:, None]
    return np.where(np.isfinite(rows), np.exp(-((grid - np.nan_to_num(rows)) ** 2) / 4.0), 0.0).astype(np.float32)


def test_rotation_round_trip():
    R = rotation(0.7, 0.15, -0.08)
    assert np.allclose(R @ R.T, np.eye(3))
    assert np.allclose(angles(R), [0.7, 0.15, -0.08])


def test_centre_pixel_looks_along_forward():
    camera = Camera(500.0, 320.0, 240.0)
    R = rotation(1.0, 0.1, 0.2)
    pixels, front = project(R, camera, R[2][None, :])
    assert front[0] and np.allclose(pixels[0], [320, 240])


def test_ridge_hides_what_is_behind_it():
    cfg = settings()
    step = 1.0 / 1200
    height = np.full((1200, 1200), 1000.0, np.float32)
    height[:560, :] = 1000.0
    height[560:580, :] = 1500.0
    dem = Dem(height, 7.0, 46.5, step)
    lat = 46.5 - 640 * step
    seen = visible(dem, 7.5, lat, 1002.0, np.array([0.0, 0.0]), np.array([2000.0, 9000.0]), np.array([1000.0, 1000.0]), cfg)
    assert seen.tolist() == [True, False]


def test_alignment_recovers_a_known_pose():
    cfg = settings()
    dem = terrain()
    horizon = render(dem, 7.5, 46.0, cfg)
    camera = Camera(520.0, 320.0, 240.0)
    truth = np.radians([40.0, 4.0, 2.0])
    horizon_up = float(np.degrees(np.max(horizon.elevation)))
    truth[1] = np.radians(min(horizon_up, 6.0))
    rows = predicted_rows(horizon, camera, truth, 1.0, 640)
    evidence_map = synthetic_evidence(rows, 480, 640)
    result = align(evidence_map, camera, horizon, truth[0] + np.radians(12.0), cfg)
    result = refine(evidence_map, camera, horizon, result, cfg)
    assert np.all(np.abs(np.degrees(result["pose"] - truth)) < 0.4)


def test_shortest_path_follows_the_cheap_ridge():
    cost = np.ones((60, 80))
    truth = (30 + 10 * np.sin(np.linspace(0, 3, 80))).astype(int)
    cost[truth, np.arange(80)] = 0.0
    assert np.abs(shortest_path(cost, 0.02, 5) - truth).max() == 0


def test_rotation_averaging_ignores_a_bad_anchor():
    truth = {n: rotation(0.1 * n, 0.02 * n, 0.0) for n in range(6)}
    edges = [(a, b, truth[b] @ truth[a].T, 1.0) for a in range(6) for b in range(a + 1, min(a + 3, 6))]
    anchors = {0: (truth[0], 1.0), 2: (truth[2], 1.0), 3: (rotation(2.0, 0.0, 0.0), 1.0), 5: (truth[5], 1.0)}
    estimate, hops = average_rotations(list(range(6)), edges, anchors, rounds=80)
    assert hops[1] == 1
    for n in range(6):
        assert np.linalg.norm(log_rotation(estimate[n] @ truth[n].T)) < 0.02
