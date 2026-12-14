import urllib.request
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError

import numpy as np
from PIL import Image
from scipy import ndimage

METRES_PER_DEGREE = 111320.0


def tile_coordinates(lat, lon):
    north_south = "N"
    east_west = "E"
    if lat < 0:
        north_south = "S"
    if lon < 0:
        east_west = "W"
    return f"{north_south}{abs(lat):02d}", f"{east_west}{abs(lon):03d}"


def tile_name(lat, lon, arc_seconds=10):
    latitude, longitude = tile_coordinates(lat, lon)
    return f"Copernicus_DSM_COG_{arc_seconds}_{latitude}_00_{longitude}_00_DEM"


def download_tile(settings, lat, lon, fallback=False):
    folder = Path(settings["folder"])
    folder.mkdir(parents=True, exist_ok=True)
    latitude, longitude = tile_coordinates(lat, lon)
    filename = f"{latitude}{longitude}"
    target = folder / f"{filename}.tif"
    low_resolution = folder / f"{filename}_90m.tif"

    if target.is_file():
        return target
    if fallback and low_resolution.is_file():
        return low_resolution

    sources = [(settings["url"], 10, target)]
    if fallback and settings.get("fallback_url"):
        sources.append((settings["fallback_url"], 30, low_resolution))

    for source, arc_seconds, destination in sources:
        name = tile_name(lat, lon, arc_seconds)
        try:
            reply = urllib.request.urlopen(f"{source.rstrip('/')}/{name}/{name}.tif", timeout=45)
        except HTTPError as error:
            if not fallback or error.code != 404:
                raise
            error.close()
            continue

        with reply, NamedTemporaryFile(dir=folder, suffix=".part", delete=False) as part:
            temporary_path = Path(part.name)
            try:
                copyfileobj(reply, part)
                part.close()
                temporary_path.replace(destination)
            finally:
                temporary_path.unlink(missing_ok=True)
        return destination

    return None


def download_tiles(cfg):
    paths = []
    for lat in cfg["dem"]["lats"]:
        for lon in cfg["dem"]["lons"]:
            paths.append((lat, lon, download_tile(cfg["dem"], lat, lon)))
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


class RegionalDem:
    def __init__(self, settings):
        self.settings = settings
        self.tiles = {}

    def tile(self, lat, lon):
        key = (lat, lon)
        if key not in self.tiles:
            path = download_tile(self.settings, lat, lon, fallback=True)
            grid = None
            if path is not None:
                with Image.open(path) as image:
                    grid = np.asarray(image, dtype=np.float32)
            self.tiles[key] = grid
        return self.tiles[key]

    def sample(self, lon, lat):
        longitude, latitude = np.broadcast_arrays(lon, lat)
        south = np.floor(latitude).astype(int)
        west = np.floor(longitude).astype(int)
        heights = np.zeros(latitude.shape, dtype=np.float32)
        if not heights.size:
            return heights

        for tile_latitude in range(south.min(), south.max() + 1):
            for tile_longitude in range(west.min(), west.max() + 1):
                selected = (south == tile_latitude) & (west == tile_longitude)
                if not selected.any():
                    continue

                tile = self.tile(tile_latitude, (tile_longitude + 180) % 360 - 180)
                if tile is not None:
                    rows = (tile_latitude + 1 - latitude[selected]) * tile.shape[0]
                    columns = (longitude[selected] - tile_longitude) * tile.shape[1]
                    heights[selected] = ndimage.map_coordinates(tile, [rows, columns], order=1, mode="nearest")

        return heights


def offset(lon, lat, east, north):
    return lon + east / (METRES_PER_DEGREE * np.cos(np.radians(lat))), lat + north / METRES_PER_DEGREE


def local(lon0, lat0, lon, lat):
    return (lon - lon0) * METRES_PER_DEGREE * np.cos(np.radians(lat0)), (lat - lat0) * METRES_PER_DEGREE
