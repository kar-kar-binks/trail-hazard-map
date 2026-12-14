"""Snow flags from downloaded Sentinel-2 tiles for the photo overlay."""

import functools
import json
import os
import re
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import rasterio
from rasterio.transform import rowcol
from rasterio.warp import transform

from trail_hazard_map.learning.snow_model import RAW_BANDS, SnowUNet

from .records import snow_data_dir


PHOTO_ID = re.compile(r"[0-9]{1,24}|upload-[0-9a-f]{32}")
BAND_FILE = re.compile(
    rf"(?:^|_)({'|'.join(RAW_BANDS)})(?:_\(Raw\))?(?:\(\d+\))?\.tiff?$", re.IGNORECASE
)
TILES_DIR = Path(__file__).resolve().parents[3] / "TrailHazard_Snow_Training" / "TrailGuard_snow_masks"


class SnowUnavailable(Exception):
    """The server needs configuration before it can run inference."""


def local_band_paths(root, day):
    """Read one set of raw bands for the starting photo's capture date."""
    if not root.is_dir():
        raise SnowUnavailable(f"Satellite tile folder not found: {root}")

    folders = [
        path for path in root.iterdir()
        if path.is_dir() and (path.name == day or path.name.startswith(f"{day}_"))
    ]
    if not folders:
        return None
    if len(folders) > 1:
        raise SnowUnavailable(f"Found more than one Sentinel-2 folder for {day}.")
    folder = folders[0]

    bands = {}
    for path in folder.iterdir():
        match = BAND_FILE.search(path.name) if path.is_file() else None
        if not match:
            continue
        band = match[1].upper()
        if band in bands:
            raise SnowUnavailable(f"{folder.name}: found more than one {band} TIFF for {day}.")
        bands[band] = path
    missing = [name for name in RAW_BANDS if name not in bands]
    if missing:
        raise SnowUnavailable(f"{folder.name}: missing raw bands {', '.join(missing)}.")
    return tuple(bands[name] for name in RAW_BANDS)


@dataclass
class SnowGrid:
    probability: np.ndarray
    crs: object
    affine: object

    def flags(self, runs, threshold):
        points = [point for run in runs for point in run]
        if not points:
            return [[] for _ in runs]
        lons, lats = zip(*points)
        x, y = transform("EPSG:4326", self.crs, lons, lats)
        rows, cols = rowcol(self.affine, x, y)
        height, width = self.probability.shape
        values = []
        for row, col in zip(rows, cols):
            value = self.probability[row, col] if 0 <= row < height and 0 <= col < width else np.nan
            values.append(int(value >= threshold) if np.isfinite(value) else None)
        offset = 0
        result = []
        for run in runs:
            end = offset + len(run)
            result.append(values[offset:end])
            offset = end
        return result


class SnowService:
    def __init__(self, cfg, upload_photo=None):
        settings = cfg.get("snow", {})
        self.directory = snow_data_dir(cfg)
        self.upload_photo = upload_photo
        self.threshold = float(settings.get("threshold", .5))
        if not 0 <= self.threshold <= 1:
            raise SnowUnavailable("Set snow.threshold between 0 and 1.")
        self.lock = threading.Lock()

    def photo(self, photo_id):
        if not isinstance(photo_id, str) or not PHOTO_ID.fullmatch(photo_id):
            raise ValueError("Expected a valid photo ID.")
        if photo_id.startswith("upload-"):
            photo = self.upload_photo(photo_id) if self.upload_photo else None
            if photo is None:
                raise FileNotFoundError("Uploaded photo is no longer in this server session.")
            return photo
        return json.loads((self.directory / f"{photo_id}.json").read_text())

    @functools.cached_property
    def checkpoint(self):
        path = os.environ.get("TRAILGUARD_SNOW_CHECKPOINT")
        if not path or not os.path.isfile(path):
            raise SnowUnavailable("Set TRAILGUARD_SNOW_CHECKPOINT to a trained five-band checkpoint.")
        weights = torch.load(path, map_location="cpu", weights_only=True)
        if tuple(weights.get("layers", RAW_BANDS)) != RAW_BANDS or len(weights["mean"]) != len(RAW_BANDS):
            raise SnowUnavailable("Train the checkpoint with --raw-only to match the downloaded bands.")
        model = SnowUNet()
        model.load_state_dict(weights["weights"])
        model.eval()
        mean = np.asarray(weights["mean"], dtype=np.float32)[:, None, None]
        scale = np.asarray(weights["scale"], dtype=np.float32)[:, None, None]
        return model, mean, scale

    @functools.lru_cache(maxsize=8)
    def grid_for(self, paths):
        layers = []
        for path in paths:
            with rasterio.open(path) as band:
                grid = band.crs, band.transform, band.shape
                if not layers:
                    reference = grid
                if band.count != 1 or grid != reference:
                    raise SnowUnavailable("The five raw bands must be single-band TIFFs on the same grid.")
                layers.append(band.read(1, masked=True, out_dtype="float32").filled(np.nan))
        inputs = np.stack(layers)
        valid = np.isfinite(inputs).all(axis=0)
        if not valid.any():
            return None
        model, mean, scale = self.checkpoint
        normalized = (inputs - mean) / scale
        normalized[:, ~valid] = 0
        with torch.inference_mode():
            logits = model(torch.from_numpy(normalized[None]))
            scores = logits.softmax(dim=1)[0, 1].numpy()
        scores[~valid] = np.nan
        crs, affine, _ = reference
        return SnowGrid(scores, crs, affine)

    def flags(self, start_photo_id, view_photo_id):
        anchor = self.photo(start_photo_id)
        view = anchor if start_photo_id == view_photo_id else self.photo(view_photo_id)
        return self.flags_for_runs(anchor, view["trail_gps"])

    def flags_for_runs(self, anchor, runs):
        captured_at = anchor.get("captured_at")
        day = anchor.get("capture_day")
        if not day and captured_at:
            day = datetime.fromtimestamp(captured_at / 1000, tz=timezone.utc).date().isoformat()
        if not day or not runs:
            return [[None] * len(run) for run in runs]
        paths = local_band_paths(TILES_DIR, day)
        # Cache inference by tile so advancing the walk only samples new points.
        with self.lock:
            grid = self.grid_for(paths) if paths else None
        if grid is None:
            return [[None] * len(run) for run in runs]
        return grid.flags(runs, self.threshold)
