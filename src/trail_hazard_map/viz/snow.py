

import functools
import json
import math
import os
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import torch
from rasterio.io import MemoryFile
from rasterio.transform import rowcol
from rasterio.warp import transform

from trail_hazard_map.learning.snow_model import RAW_BANDS, SnowUNet

from .records import snow_data_dir


TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
PROCESS_URL = "https://sh.dataspace.copernicus.eu/process/v1"
CRS84 = "http://www.opengis.net/def/crs/OGC/1.3/CRS84"
PHOTO_ID = re.compile(r"[0-9]{1,24}")

EVALSCRIPT = """//VERSION=3
function setup() {
  return {
    input: ["B02", "B03", "B04", "B08", "B11", "SCL", "dataMask"],
    output: {bands: 6, sampleType: "FLOAT32"}
  };
}
function evaluatePixel(s) {
  const clear = s.dataMask === 1 && [4, 5, 6, 11].includes(s.SCL);
  return [s.B02, s.B03, s.B04, s.B08, s.B11, clear ? 1 : 0];
}
"""


class SnowUnavailable(Exception):
    pass


def scene_request(day, lon, lat, radius_m, pixel_m):


    half_lat = radius_m / 111320
    half_lon = half_lat / math.cos(math.radians(lat))
    size = max(4, math.ceil(2 * radius_m / pixel_m))
    if size > 2500:
        raise SnowUnavailable("Snow request is too large. Reduce snow.radius_m or increase snow.pixel_m.")
    return {
        "input": {
            "bounds": {
                "bbox": [lon - half_lon, lat - half_lat, lon + half_lon, lat + half_lat],
                "properties": {"crs": CRS84},
            },
            "data": [{
                "type": "sentinel-2-l2a",
                "dataFilter": {
                    "timeRange": {"from": f"{day}T00:00:00Z", "to": f"{day}T23:59:59.999Z"},
                    "mosaickingOrder": "leastCC",
                },
            }],
        },
        "output": {
            "width": size,
            "height": size,
            "responses": [{"identifier": "default", "format": {"type": "image/tiff"}}],
        },
        "evalscript": EVALSCRIPT,
    }


class SentinelClient:
    def __init__(self):
        self.token = None
        self.expires = 0

    def access_token(self):
        if self.token and time.monotonic() < self.expires:
            return self.token
        client_id = os.environ.get("CDSE_CLIENT_ID")
        client_secret = os.environ.get("CDSE_CLIENT_SECRET")
        if not client_id or not client_secret:
            raise SnowUnavailable("Set CDSE_CLIENT_ID and CDSE_CLIENT_SECRET on the server.")
        form = urlencode({"grant_type": "client_credentials", "client_id": client_id,
                         "client_secret": client_secret}).encode()
        request = Request(TOKEN_URL, data=form,
                          headers={"Content-Type": "application/x-www-form-urlencoded"})
        with urlopen(request, timeout=20) as response:
            token = json.load(response)
        self.token = token["access_token"]
        self.expires = time.monotonic() + max(0, int(token["expires_in"]) - 30)
        return self.token

    def fetch(self, payload):
        request = Request(PROCESS_URL, data=json.dumps(payload).encode(), headers={
            "Authorization": f"Bearer {self.access_token()}",
            "Content-Type": "application/json",
            "Accept": "image/tiff",
        })
        with urlopen(request, timeout=60) as response:
            return response.read()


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
    def __init__(self, cfg):
        settings = cfg.get("snow", {})
        self.directory = snow_data_dir(cfg)
        self.radius = float(settings.get("radius_m", cfg["overlay"]["trail_radius_m"]))
        self.pixel_m = float(settings.get("pixel_m", 14))
        self.threshold = float(settings.get("threshold", .5))
        if self.radius <= 0 or self.pixel_m <= 0 or not 0 <= self.threshold <= 1:
            raise SnowUnavailable("Set positive snow radius and pixel size and a threshold between 0 and 1.")
        self.client = SentinelClient()
        self.lock = threading.Lock()

    def photo(self, photo_id):
        if not isinstance(photo_id, str) or not PHOTO_ID.fullmatch(photo_id):
            raise ValueError("Expected a Mapillary photo ID.")
        return json.loads((self.directory / f"{photo_id}.json").read_text())

    @functools.cached_property
    def checkpoint(self):
        path = os.environ.get("TRAILGUARD_SNOW_CHECKPOINT")
        if not path or not os.path.isfile(path):
            raise SnowUnavailable("Set TRAILGUARD_SNOW_CHECKPOINT to a trained five-band checkpoint.")
        weights = torch.load(path, map_location="cpu", weights_only=True)
        if tuple(weights.get("layers", RAW_BANDS)) != RAW_BANDS or len(weights["mean"]) != len(RAW_BANDS):
            raise SnowUnavailable("Train the checkpoint with --raw-only to match the fetched bands.")
        model = SnowUNet()
        model.load_state_dict(weights["weights"])
        model.eval()
        mean = np.asarray(weights["mean"], dtype=np.float32)[:, None, None]
        scale = np.asarray(weights["scale"], dtype=np.float32)[:, None, None]
        return model, mean, scale

    @functools.lru_cache(maxsize=8)
    def grid_for(self, day, lon, lat):
        payload = scene_request(day, lon, lat, self.radius, self.pixel_m)
        model, mean, scale = self.checkpoint
        with MemoryFile(self.client.fetch(payload)) as memory, memory.open() as image:
            if image.count != 6 or image.crs is None:
                raise RuntimeError("Sentinel did not return the expected bands and validity mask.")
            pixels = image.read(out_dtype="float32")
            crs, affine = image.crs, image.transform
        inputs = pixels[:5]
        valid = (pixels[5] == 1) & np.isfinite(inputs).all(axis=0)
        if not valid.any():
            return None
        normalized = (inputs - mean) / scale
        normalized[:, ~valid] = 0
        with torch.inference_mode():
            logits = model(torch.from_numpy(normalized[None]))
            scores = logits.softmax(dim=1)[0, 1].numpy()
        scores[~valid] = np.nan
        return SnowGrid(scores, crs, affine)

    def flags(self, start_photo_id, view_photo_id):
        anchor = self.photo(start_photo_id)
        view = anchor if start_photo_id == view_photo_id else self.photo(view_photo_id)
        runs = view["trail_gps"]
        captured_at = anchor.get("captured_at")
        if not captured_at or not runs:
            return [[None] * len(run) for run in runs]
        day = datetime.fromtimestamp(captured_at / 1000, tz=timezone.utc).date()

        with self.lock:
            grid = self.grid_for(day, anchor["lon"], anchor["lat"])
        if grid is None:
            return [[None] * len(run) for run in runs]
        return grid.flags(runs, self.threshold)
