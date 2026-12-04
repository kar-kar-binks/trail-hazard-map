from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from trail_hazard_map.cli import main
from trail_hazard_map.data.manifest import usable_image
from trail_hazard_map.data.mapillary import read_token
from trail_hazard_map.eval.gps import align_rmse
from trail_hazard_map.features.image import load_rgb
from trail_hazard_map.geometry.camera import rodrigues
from trail_hazard_map.viz.render import splat


def test_gps_alignment_is_similarity_invariant():
    rng = np.random.default_rng(0)
    enu = rng.uniform(-20, 20, (6, 2))
    C = np.column_stack([enu, np.zeros(6)]) @ rodrigues(np.array([0.3, -0.2, 0.9])).T * 0.07 + 5
    assert align_rmse(C, enu) < 1e-6
    assert align_rmse(rng.uniform(-1, 1, (6, 3)), enu) > 1.0


def test_splat_keeps_the_nearest_point():
    K = np.array([[10.0, 0, 5], [0, 10, 5], [0, 0, 1]])
    P = np.array([[0.0, 0, 4], [0.0, 0, 2]])
    colours = np.array([[1.0, 0, 0], [0, 1.0, 0]])
    out = splat(P, colours, K, (11, 11), np.eye(3), np.zeros(3), radius=0)
    assert np.allclose(out[5, 5], [0, 1, 0])


def test_images_are_resized_and_placeholders_rejected(tmp_path):
    rng = np.random.default_rng(0)
    photo, blank = tmp_path / "a.jpg", tmp_path / "b.jpg"
    Image.fromarray((rng.random((300, 400, 3)) * 255).astype(np.uint8)).save(photo)
    Image.new("RGB", (100, 100), "white").save(blank)
    assert load_rgb(photo, 200).shape == (150, 200, 3)
    assert usable_image(photo) and not usable_image(blank)


def test_fetch_needs_a_token(monkeypatch, tmp_path):
    config = Path("config.yaml").resolve()
    monkeypatch.delenv("MAPILLARY_TOKEN", raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="MAPILLARY_TOKEN"):
        main(["fetch", "--config", str(config)])
    (tmp_path / ".env").write_text("MAPILLARY_TOKEN='abc|1|2'\n")
    assert read_token() == "abc|1|2"
