import sqlite3
import struct
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from pyogrio import read_dataframe, read_info
from pyproj import CRS, Transformer
from shapely.geometry import box

from .projection import lv95_to_wgs84, wgs84_to_lv95

ENVELOPE_BYTES = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}
TABLE = "tlm_strassen_strasse"


def download(url, target):
    target = Path(target)
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    archive = target.with_suffix(".zip")
    urllib.request.urlretrieve(url, archive)
    with zipfile.ZipFile(archive) as z:
        member = next(n for n in z.namelist() if n.lower().endswith(".gpkg"))
        target.write_bytes(z.read(member))
    archive.unlink()
    return target


def linestring(blob):
    start = 8 + ENVELOPE_BYTES[(blob[3] >> 1) & 7]
    order = "<" if blob[start] == 1 else ">"
    kind, count = struct.unpack(order + "II", blob[start + 1 : start + 9])
    dims = 2 + {0: 0, 1: 1, 2: 1, 3: 2}[kind // 1000]
    values = np.frombuffer(blob, dtype=order + "f8", count=count * dims, offset=start + 9)
    return values.reshape(count, dims)[:, :2]


def point_to_line(point, line):
    a, b = line[:-1], line[1:]
    d = b - a
    s = np.clip(np.sum((point - a) * d, 1) / np.maximum(np.sum(d * d, 1), 1e-12), 0.0, 1.0)
    return float(np.min(np.linalg.norm(a + s[:, None] * d - point, axis=1)))


class Trails:
    project = staticmethod(wgs84_to_lv95)
    unproject = staticmethod(lv95_to_wgs84)

    def __init__(self, path, check_same_thread=True):
        uri = Path(path).resolve().as_uri() + "?mode=ro"
        self.db = sqlite3.connect(uri, uri=True, check_same_thread=check_same_thread)

    def near(self, east, north, radius):
        query = f"select t.uuid, t.wanderwege, t.geom from rtree_{TABLE}_geom r join {TABLE} t on t.id = r.id where r.maxx >= ? and r.minx <= ? and r.maxy >= ? and r.miny <= ?"
        point = np.array([east, north])
        rows = self.db.execute(query, (east - radius, east + radius, north - radius, north + radius))
        found = [(point_to_line(point, linestring(blob)), kind, uuid) for uuid, kind, blob in rows if kind]
        return sorted(f for f in found if f[0] <= radius)

    def within(self, east, north, radius):
        query = f"select t.wanderwege, t.geom from rtree_{TABLE}_geom r join {TABLE} t on t.id = r.id where r.maxx >= ? and r.minx <= ? and r.maxy >= ? and r.miny <= ?"
        rows = self.db.execute(query, (east - radius, east + radius, north - radius, north + radius))
        return [(kind, linestring(blob)) for kind, blob in rows if kind]


class RegionalTrails:
    def __init__(self, lines, local_crs):
        self.lines = lines
        self.project = Transformer.from_crs("EPSG:4326", local_crs, always_xy=True).transform
        self.unproject = Transformer.from_crs(local_crs, "EPSG:4326", always_xy=True).transform

    @classmethod
    def load(cls, paths, lon, lat, radius):
        local_crs = CRS.from_proj4(f"+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m")
        window = box(-radius, -radius, radius, radius)

        for filename in paths:
            path = Path(filename)
            if not path.is_file():
                continue

            info = read_info(path)
            to_source = Transformer.from_crs(local_crs, info["crs"], always_xy=True)
            bounds = to_source.transform_bounds(*window.bounds)
            if not np.isfinite(bounds).all():
                continue

            frame = read_dataframe(path, bbox=bounds, columns=[])
            if frame.empty:
                continue

            lines = frame.geometry.to_crs(local_crs).clip(window).explode(index_parts=False)
            lines = lines[lines.geom_type == "LineString"]
            if not lines.empty:
                return cls(lines, local_crs)

        return None

    def within(self, east, north, radius):
        nearby = self.lines.cx[east - radius : east + radius, north - radius : north + radius]
        return [(None, np.asarray(line.coords)) for line in nearby]


def densify(line, spacing):
    step = np.linalg.norm(np.diff(line, axis=0), axis=1)
    along = np.concatenate([[0.0], np.cumsum(step)])
    count = max(int(np.ceil(along[-1] / spacing)) + 1, 2)
    wanted = np.linspace(0.0, along[-1], count)
    return np.column_stack([np.interp(wanted, along, line[:, 0]), np.interp(wanted, along, line[:, 1])])
