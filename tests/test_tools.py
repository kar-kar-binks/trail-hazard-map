from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from trail_hazard_map.cli import main
from trail_hazard_map.data.manifest import usable_image
from trail_hazard_map.data.mapillary import read_token
from trail_hazard_map.features.image import load_rgb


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
