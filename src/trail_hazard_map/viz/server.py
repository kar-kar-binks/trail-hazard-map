import base64
import functools
import http.server
import io
import json
import math
import threading
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

import numpy as np
from PIL import ExifTags, Image, ImageOps

from trail_hazard_map.data.dem import Dem, RegionalDem
from trail_hazard_map.data.peaks import load_peaks
from trail_hazard_map.data.trails import RegionalTrails, Trails, download
from trail_hazard_map.difficulty.trails import TrailScorer
from trail_hazard_map.features.image import to_gray
from trail_hazard_map.geometry.camera import default_camera
from trail_hazard_map.registration.align import align, evidence, refine
from trail_hazard_map.registration.horizon import render

from .records import photo_record
from .terrain3d import region

upload_limit = 25 * 1024 * 1024
web_directory = Path(__file__).with_name("web")


def exif_of(image):
    exif = image.getexif()
    out = {"lat": None, "lon": None, "compass": None, "focal35": None, "capture_day": None}
    gps = exif.get_ifd(ExifTags.IFD.GPSInfo)
    detail = exif.get_ifd(ExifTags.IFD.Exif)

    def degrees(value, reference):
        total = float(value[0]) + float(value[1]) / 60.0 + float(value[2]) / 3600.0
        return -total if reference in ("S", "W") else total

    try:
        if 2 in gps and 4 in gps:
            out["lat"], out["lon"] = degrees(gps[2], gps.get(1, "N")), degrees(gps[4], gps.get(3, "E"))
        if 17 in gps:
            out["compass"] = float(gps[17]) % 360.0
        if detail.get(41989):
            out["focal35"] = float(detail[41989])
    except (TypeError, ValueError, ZeroDivisionError, IndexError):
        pass
    taken = detail.get(36867) or exif.get(36867)  # EXIF DateTimeOriginal
    if taken:
        try:
            out["capture_day"] = datetime.strptime(taken, "%Y:%m:%d %H:%M:%S").date().isoformat()
        except (TypeError, ValueError):
            pass
    return out


class Registrar:
    def __init__(self, cfg, log=print):
        self.cfg = cfg
        self.log = log
        self.lock = threading.Lock()
        self.snow_photos = OrderedDict()

    @functools.cached_property
    def models(self):
        if not (Path(self.cfg["register"]["folder"]) / "sky_model.npz").is_file():
            raise FileNotFoundError("sky_model.npz")

        from trail_hazard_map.difficulty.surface import Surface
        from trail_hazard_map.registration.learned_sky import SkyModel

        sky = SkyModel(self.cfg).load()
        surface = Surface(self.cfg)
        self.log("upload: models ready")
        return sky, surface

    @functools.cached_property
    def swiss_landscape(self):
        from trail_hazard_map.data.manifest import load

        cfg = self.cfg
        dem = Dem.load(cfg)
        trails = Trails(download(cfg["trails"]["url"], cfg["trails"]["path"]), check_same_thread=False)
        peaks = load_peaks(cfg)
        path = Path(cfg["register"]["folder"]) / "surface.json"
        surfaces = json.loads(path.read_text()) if path.exists() else {}
        scorer = TrailScorer(dem, cfg, load(cfg), surfaces)
        return dem, trails, peaks, scorer

    def covered(self, lat, lon):
        c = self.cfg["dem"]
        return min(c["lats"]) <= lat < max(c["lats"]) + 1 and min(c["lons"]) <= lon < max(c["lons"]) + 1

    def snow_photo(self, photo_id):
        with self.lock:
            return self.snow_photos.get(photo_id)

    def regional_landscape(self, lat, lon):
        cfg = self.cfg
        paths = cfg["trails"].get("regional_maps", [])
        radius = max(cfg["overlay"]["trail_radius_m"], cfg["terrain3d"]["half_m"] * math.sqrt(2))
        trails = RegionalTrails.load(paths, lon, lat, radius)
        if trails is None:
            return None

        dem = RegionalDem(cfg["dem"])
        if dem.tile(math.floor(lat), math.floor(lon)) is None:
            raise OSError("Copernicus DEM has no tile at the photo location.")
        scorer = TrailScorer(dem, cfg, trails=trails)
        return dem, trails, [], scorer

    def __call__(self, data, lat=None, lon=None, compass=None):
        image = Image.open(io.BytesIO(data))
        found = exif_of(image)
        image = ImageOps.exif_transpose(image).convert("RGB")
        lat = found["lat"] if lat is None else lat
        lon = found["lon"] if lon is None else lon
        compass = found["compass"] if compass is None else compass
        if lat is None or lon is None:
            return {"need": "location"}
        if not (-90 < lat < 90 and -180 <= lon < 180):
            return {"error": "Enter a valid latitude and longitude."}
        regional = not self.covered(lat, lon)
        small = image.copy()
        small.thumbnail((self.cfg["max_side"], self.cfg["max_side"]))
        rgb = np.asarray(small, np.float32) / 255.0
        height, width = rgb.shape[:2]
        ratio = found["focal35"] / 36.0 if found["focal35"] else self.cfg["focal_ratio"]
        camera = default_camera(width, height, ratio)
        with self.lock:
            try:
                if regional:
                    landscape = self.regional_landscape(lat, lon)
                else:
                    landscape = self.swiss_landscape
                    swiss_trails = landscape[1]
                    east, north = swiss_trails.project(lon, lat)
                    radius = self.cfg["overlay"]["trail_radius_m"]
                    if not swiss_trails.within(east, north, radius):
                        nearby_landscape = self.regional_landscape(lat, lon)
                        if nearby_landscape is not None:
                            landscape = nearby_landscape
                            regional = True
                if landscape is None:
                    return {"error": "No saved trail map covers this location."}

                dem, trails, peaks, scorer = landscape
                horizon = render(dem, lon, lat, self.cfg)
            except OSError as problem:
                self.log(f"upload: terrain unavailable: {problem}")
                return {"error": "The elevation data for this location could not be loaded."}

            try:
                sky_model, surface_model = self.models
            except FileNotFoundError:
                return {"error": "The server needs its sky model. Run trail-hazard-map all before uploading."}

            evidence_map = evidence(rgb, self.cfg, sky_model(rgb))
            result = align(evidence_map, camera, horizon, None if compass is None else np.radians(compass), self.cfg)
            if result is not None:
                result = refine(evidence_map, camera, horizon, result, self.cfg)
            surface = surface_model(rgb)
            pose, points, score = None, [], None
            if result is not None:
                yaw, pitch, roll = np.degrees(result["pose"])
                pose = [round(float(yaw), 3), round(float(pitch), 3), round(float(roll), 3), round(result["scale"], 4)]
                points, score = result["points"], result["score"]
            start = None if compass is None else [round(float(compass), 3), 0.0, 0.0, 1.0]
            photo_id = "upload-" + uuid4().hex
            trail_gps = []
            record = photo_record(
                self.cfg, dem, trails, peaks, scorer, lon, lat, camera, width, height,
                pose, start, points, surface, horizon=horizon, trail_gps=trail_gps,
            )
            self.snow_photos[photo_id] = {
                "lon": lon, "lat": lat, "capture_day": found["capture_day"], "trail_gps": trail_gps,
            }
            if len(self.snow_photos) > 128:
                self.snow_photos.popitem(last=False)
            terrain = None
            if regional:
                terrain = region(dem, trails, peaks, scorer, lat, lon, self.cfg)
        shown = image.copy()
        shown.thumbnail((self.cfg["app"]["image_width"], self.cfg["app"]["image_width"]))
        packed = io.BytesIO()
        shown.save(packed, "JPEG", quality=85)
        good = score is not None and score >= self.cfg["register"]["min_score"]
        meta = {"id": photo_id, "seq": photo_id, "lat": lat, "lon": lon, "source": "skyline" if good else "none", "good": good, "label": None, "level": surface["score"] if surface["found"] else None, "ground": record["ground"]}
        reply = {"meta": meta, "data": record, "image": "data:image/jpeg;base64," + base64.b64encode(packed.getvalue()).decode()}
        if terrain is not None:
            reply["terrain"] = terrain
        return reply


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, registrar=None, snow_service=None, **kwargs):
        self.registrar = registrar
        self.snow_service = snow_service
        super().__init__(*args, **kwargs)

    def translate_path(self, path):
        name = urlsplit(path).path.lstrip("/") or "index.html"
        if "/" not in name and (web_directory / name).is_file():
            return str(web_directory / name)
        return super().translate_path(path)

    def reply(self, status, body):
        payload = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self):
        if self.path == "/api/snow" and self.snow_service is not None:
            return self.reply_snow()
        if self.path != "/api/register" or self.headers.get("Content-Type") != "application/json":
            return self.reply(404, {"error": "not found"})
        length = int(self.headers.get("Content-Length", 0))
        if not 0 < length <= upload_limit:
            return self.reply(413, {"error": "The photo is too large."})
        try:
            body = json.loads(self.rfile.read(length))
            data = base64.b64decode(body["image"])
            number = lambda key: None if body.get(key) is None else float(body[key])
            result = self.registrar(data, number("lat"), number("lon"), number("compass"))
        except Exception as problem:
            self.log_error("upload failed: %r", problem)
            return self.reply(400, {"error": "That file could not be read as a photo."})
        self.reply(200, result)

    def reply_snow(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            if self.headers.get_content_type() != "application/json" or not 0 < length <= 4096:
                raise ValueError
            body = json.loads(self.rfile.read(length))
            start_id = body["start_photo_id"]
            region = body.get("terrain_region")
            if region is not None and (type(region) is not int or region < 0):
                raise ValueError
            view_id = body["view_photo_id"] if region is None else None
        except (ValueError, TypeError, KeyError):
            return self.reply(400, {"error": "Expected start_photo_id and view_photo_id."})

        try:
            from .snow import SnowUnavailable
        except ModuleNotFoundError:
            return self.reply(503, {"error": "Install the project's snow extra on the server."})
        try:
            service = self.snow_service()
            if region is None:
                flags = service.flags(start_id, view_id)
            else:
                path = Path(self.directory) / "terrain" / f"{region}.js"
                terrain = path.read_text()
                prefix = f"TG.region({region},"
                if not terrain.startswith(prefix) or not terrain.endswith(");"):
                    raise ValueError

                data = json.loads(terrain[len(prefix):-2])
                lat, lon = data["lat"], data["lon"]
                metres_per_degree_lon = 111320 * math.cos(math.radians(lat))
                runs = [
                    [
                        (lon + x / metres_per_degree_lon, lat + y / 111320)
                        for x, y in zip(line["p"][::3], line["p"][1::3])
                    ]
                    for line in data["trails"]
                ]
                flags = service.flags_for_runs(service.photo(start_id), runs)

            return self.reply(200, {"snow": flags})
        except FileNotFoundError:
            return self.reply(404, {"error": "Photo snow metadata is missing. Rebuild the app or upload the photo again."})
        except SnowUnavailable as problem:
            return self.reply(503, {"error": str(problem)})
        except ValueError:
            return self.reply(400, {"error": "Invalid photo ID or snow input."})
        except (OSError, RuntimeError) as problem:
            self.log_error("snow lookup failed: %s", type(problem).__name__)
            return self.reply(503, {"error": "Could not read the local satellite imagery or run the snow model."})


def serve(cfg, port, lan):
    registrar = Registrar(cfg)
    made = {}
    snow_lock = threading.Lock()

    def snow_service():
        from .snow import SnowService

        with snow_lock:
            if "snow" not in made:
                made["snow"] = SnowService(cfg, upload_photo=registrar.snow_photo)
            return made["snow"]

    handler = functools.partial(Handler, directory=str(cfg["app"]["folder"]), registrar=registrar,
                                snow_service=snow_service)
    host = "0.0.0.0" if lan else "127.0.0.1"
    with http.server.ThreadingHTTPServer((host, port), handler) as server:
        print(f"TrailGuard on http://{'<this computer>' if lan else host}:{port}", flush=True)
        server.serve_forever()
