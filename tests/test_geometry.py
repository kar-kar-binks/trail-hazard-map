import numpy as np

from trail_hazard_map.geometry.bundle import bundle_adjust
from trail_hazard_map.geometry.camera import project, rodrigues, rotation_angle_deg
from trail_hazard_map.geometry.epipolar import ransac_essential, recover_pose
from trail_hazard_map.geometry.triangulation import triangulate_two


def scene(rng, n=200):
    return np.column_stack([rng.uniform(-3, 3, n), rng.uniform(-2, 2, n), rng.uniform(4, 10, n)])


def pose():
    return rodrigues(np.array([0.02, 0.08, -0.01])), np.array([-0.9, 0.05, 0.2])


def test_essential_recovers_pose_with_outliers():
    rng = np.random.default_rng(0)
    X = scene(rng)
    R, t = pose()
    x1, _ = project(X, np.eye(3), np.zeros(3))
    x2, _ = project(X, R, t)
    x2 = x2 + rng.normal(0, 2e-4, x2.shape)
    x2[:50] = rng.uniform(-0.5, 0.5, (50, 2))
    E, inl = ransac_essential(x1, x2, 2e-3, rng)
    Re, te, _, front = recover_pose(E, x1[inl], x2[inl])
    assert rotation_angle_deg(Re @ R.T) < 0.5
    assert np.degrees(np.arccos(te @ t / np.linalg.norm(t))) < 2.0
    assert front.mean() > 0.98


def test_triangulation_is_exact_without_noise():
    rng = np.random.default_rng(1)
    X = scene(rng)
    R, t = pose()
    x1, _ = project(X, np.eye(3), np.zeros(3))
    x2, _ = project(X, R, t)
    assert np.abs(triangulate_two(np.eye(3), np.zeros(3), R, t, x1, x2) - X).max() < 1e-6


def test_bundle_adjustment_reduces_error():
    rng = np.random.default_rng(2)
    X = scene(rng, 80)
    poses = [(np.eye(3), np.zeros(3)), pose(), (rodrigues(np.array([0.0, 0.15, 0.0])), np.array([-1.8, 0.0, 0.4]))]
    ci = np.repeat(np.arange(3), len(X))
    pi = np.tile(np.arange(len(X)), 3)
    obs = np.concatenate([project(X, R, t)[0] for R, t in poses])
    Rs = [poses[0][0]] + [rodrigues(rng.normal(0, 0.01, 3)) @ R for R, _ in poses[1:]]
    ts = [poses[0][1]] + [t + rng.normal(0, 0.03, 3) for _, t in poses[1:]]
    _, _, _, history = bundle_adjust(Rs, ts, X + rng.normal(0, 0.05, X.shape), ci, pi, obs, iters=40)
    assert history[-1] < 1e-4 * history[0]
