import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

METRES_PER_DEGREE = 111320.0


def tile_name(lat, lon):
    return f"Copernicus_DSM_COG_10_N{lat:02d}_00_E{lon:03d}_00_DEM"


def download_tiles(cfg):
    folder = Path(cfg["dem"]["folder"])
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for lat in cfg["dem"]["lats"]:
        for lon in cfg["dem"]["lons"]:
            target = folder / f"N{lat:02d}E{lon:03d}.tif"
            if not target.exists():
                name = tile_name(lat, lon)
                part = target.with_suffix(".part")
                urllib.request.urlretrieve(f"{cfg['dem']['url']}/{name}/{name}.tif", part)
                part.rename(target)
            paths.append((lat, lon, target))
    return paths


class Dem:
    def __init__(self, grid, west, north, step):
        self.grid, self.west, self.north, self.step = grid, west, north, step

    @classmethod
    def load(cls, cfg):
        paths = download_tiles(cfg)
        lats, lons = sorted(cfg["dem"]["lats"]), sorted(cfg["dem"]["lons"])
        size = 3600
        grid = np.zeros((size * len(lats), size * len(lons)), np.float32)
        Image.MAX_IMAGE_PIXELS = None
        for lat, lon, path in paths:
            row = (lats[-1] - lat) * size
            col = (lon - lons[0]) * size
            with Image.open(path) as im:
                grid[row : row + size, col : col + size] = np.asarray(im, np.float32)
        return cls(grid, lons[0], lats[-1] + 1, 1.0 / size)

    def sample(self, lon, lat):
        rows = (self.north - np.asarray(lat)) / self.step
        cols = (np.asarray(lon) - self.west) / self.step
        rows, cols = np.broadcast_arrays(rows, cols)
        values = ndimage.map_coordinates(self.grid, [rows.ravel(), cols.ravel()], order=1, mode="nearest")
        return values.reshape(rows.shape)


def offset(lon, lat, east, north):
    return lon + east / (METRES_PER_DEGREE * np.cos(np.radians(lat))), lat + north / METRES_PER_DEGREE


def local(lon0, lat0, lon, lat):
    return (lon - lon0) * METRES_PER_DEGREE * np.cos(np.radians(lat0)), (lat - lat0) * METRES_PER_DEGREE
