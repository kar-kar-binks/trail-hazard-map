"""Configuration for Continental U.S. trail-hazard dataset expansion.

Mirrors the Mattertal / pan-European schema while keeping raw U.S. label
sources explicit (`terrain_class_source`) so cross-region label
standardization can be performed cleanly downstream.
"""

from pathlib import Path

from trail_hazard_map.data.config_swiss import (
    BEARING_TOL_DEG,
    CRS_WGS84,
    DATA,
    INTERIM,
    JOIN_BUFFER_M,
    MANIFESTS,
    MATCH_DIST_M,
    MIN_SEQ_ON_CORRIDOR,
    OSM_HIGHWAYS,
    OVERPASS_MIRRORS,
    PROCESSED,
    RAW,
    SAC_TO_ORDINAL,
    SEGMENT_MAX_M,
)

# NAD83 / Conus Albers Equal Area (meters)
CRS_US_METRIC = "EPSG:5070"

US_RAW = RAW / "us"
US_INTERIM = INTERIM / "us"
US_PHOTOS_DIR = PROCESSED / "us_photos"

# ArcGIS REST & public API endpoints (no keys required except optional NPS Alerts)
USFS_TRAILS_URL = (
    "https://apps.fs.usda.gov/ArcX/rest/services/EDW/"
    "EDW_TrailNFSPublishWithDataStatus_01/MapServer/0/query"
)
NPS_TRAILS_URL = (
    "https://mapservices.nps.gov/arcgis/rest/services/NationalDatasets/"
    "NPS_Public_Trails/FeatureServer/0/query"
)
NPS_ALERTS_URL = "https://developer.nps.gov/api/v1/alerts"

AVALANCHE_ORG_MAP_LAYER_URL = "https://api.avalanche.org/v2/public/products/map-layer"
CAIC_AVALANCHES_URL = "https://api.avalanche.state.co.us/api/v2/avalanche_observations"
CAIC_FIELD_REPORTS_URL = "https://api.avalanche.state.co.us/api/v2/observation_reports"

WIKIMEDIA_API_URL = "https://commons.wikimedia.org/w/api.php"

# Continental U.S. mountain & hiking AOIs: (west, south, east, north) in WGS84
US_AOIS = (
    {
        "aoi_id": "white_mountains_nh",
        "name": "White Mountains (NH/ME)",
        "state": "NH",
        "bbox": (-71.95, 43.85, -70.90, 44.55),
        "nps_codes": (),
    },
    {
        "aoi_id": "adirondacks_ny",
        "name": "Adirondack High Peaks (NY)",
        "state": "NY",
        "bbox": (-74.35, 43.95, -73.55, 44.45),
        "nps_codes": (),
    },
    {
        "aoi_id": "great_smoky_mtns",
        "name": "Great Smoky Mountains (NC/TN)",
        "state": "NC/TN",
        "bbox": (-84.00, 35.40, -83.00, 35.85),
        "nps_codes": ("grsm",),
    },
    {
        "aoi_id": "shenandoah_va",
        "name": "Shenandoah / Blue Ridge (VA)",
        "state": "VA",
        "bbox": (-78.90, 38.00, -78.10, 38.95),
        "nps_codes": ("shen",),
    },
    {
        "aoi_id": "front_range_co",
        "name": "Colorado Front Range / RMNP (CO)",
        "state": "CO",
        "bbox": (-106.05, 39.65, -105.15, 40.55),
        "nps_codes": ("romo",),
    },
    {
        "aoi_id": "san_juan_mtns_co",
        "name": "San Juan Mountains (CO)",
        "state": "CO",
        "bbox": (-108.10, 37.55, -107.25, 38.15),
        "nps_codes": (),
    },
    {
        "aoi_id": "wasatch_ut",
        "name": "Wasatch Range (UT)",
        "state": "UT",
        "bbox": (-111.95, 40.25, -111.35, 41.00),
        "nps_codes": (),
    },
    {
        "aoi_id": "tetons_wy",
        "name": "Grand Teton / Jackson Hole (WY)",
        "state": "WY",
        "bbox": (-111.05, 43.40, -110.35, 44.05),
        "nps_codes": ("grte", "yell"),
    },
    {
        "aoi_id": "glacier_mt",
        "name": "Glacier National Park (MT)",
        "state": "MT",
        "bbox": (-114.50, 48.20, -113.25, 49.00),
        "nps_codes": ("glac",),
    },
    {
        "aoi_id": "cascades_rainier_wa",
        "name": "Central Cascades & Mt Rainier (WA)",
        "state": "WA",
        "bbox": (-122.15, 46.65, -120.90, 47.75),
        "nps_codes": ("mora", "noca"),
    },
    {
        "aoi_id": "cascades_or",
        "name": "Mt Hood & Central Cascades (OR)",
        "state": "OR",
        "bbox": (-122.10, 43.95, -121.35, 45.55),
        "nps_codes": (),
    },
    {
        "aoi_id": "sierra_nevada_ca",
        "name": "Central & High Sierra Nevada (CA)",
        "state": "CA",
        "bbox": (-119.90, 36.50, -118.20, 38.05),
        "nps_codes": ("yose", "seki"),
    },
    {
        "aoi_id": "grand_canyon_az",
        "name": "Grand Canyon / Flagstaff (AZ)",
        "state": "AZ",
        "bbox": (-112.45, 35.10, -111.55, 36.35),
        "nps_codes": ("grca",),
    },
)

# Weather anchors for Continental U.S. AOIs (lat, lon, name)
US_WEATHER_ANCHORS = (
    (44.27, -71.30, "mt_washington_us"),
    (44.16, -71.68, "franconia_us"),
    (44.32, -71.00, "carter_us"),
    (45.90, -68.92, "katahdin_us"),
    (44.11, -73.92, "adirondacks_us"),
    (35.61, -83.49, "smokies_us"),
    (38.53, -78.44, "shenandoah_us"),
    (40.34, -105.68, "rmnp_co_us"),
    (37.81, -107.66, "san_juans_co_us"),
    (40.58, -111.65, "wasatch_ut_us"),
    (43.74, -110.80, "tetons_wy_us"),
    (48.70, -113.72, "glacier_mt_us"),
    (46.85, -121.76, "rainier_wa_us"),
    (45.37, -121.70, "mt_hood_or_us"),
    (37.75, -119.59, "yosemite_ca_us"),
    (36.58, -118.29, "whitney_ca_us"),
    (36.06, -112.14, "grand_canyon_az_us"),
)

# Provisional USFS/NPS Trail Class -> raw ordinal (1=minimally developed -> 2,
# 3=developed -> 1, 4-5=highly developed -> 0). Kept alongside raw string so
# label meaning can be standardized later.
USFS_CLASS_TO_ORDINAL = {
    "1": 2,
    "2": 2,
    "3": 1,
    "4": 0,
    "5": 0,
}

# Avalanche.org danger rating (1..5) matches SLF 1..5 scale.
AVY_DANGER_MIN = 1
AVY_DANGER_MAX = 5

# Mapillary / Wikimedia photo collection caps per AOI (tuned for continental run)
US_MAPILLARY_TILE_ZOOM = 14
US_MAPILLARY_MAX_IMAGES_PER_AOI = 25000
US_WIKIMEDIA_RADIUS_M = 10000
US_WIKIMEDIA_GRID_STEP_DEG = 0.14
US_WIKIMEDIA_MAX_PER_AOI = 2500
US_PHOTO_MAX_SIDE = 512
US_PHOTO_JPEG_QUALITY = 85
US_PHOTO_DOWNLOAD_MAX = 25000

__all__ = [
    "AVALANCHE_ORG_MAP_LAYER_URL",
    "AVY_DANGER_MAX",
    "AVY_DANGER_MIN",
    "BEARING_TOL_DEG",
    "CAIC_AVALANCHES_URL",
    "CAIC_FIELD_REPORTS_URL",
    "CRS_US_METRIC",
    "CRS_WGS84",
    "DATA",
    "INTERIM",
    "JOIN_BUFFER_M",
    "MANIFESTS",
    "MATCH_DIST_M",
    "MIN_SEQ_ON_CORRIDOR",
    "NPS_ALERTS_URL",
    "NPS_TRAILS_URL",
    "OSM_HIGHWAYS",
    "OVERPASS_MIRRORS",
    "PROCESSED",
    "RAW",
    "SAC_TO_ORDINAL",
    "SEGMENT_MAX_M",
    "USFS_CLASS_TO_ORDINAL",
    "USFS_TRAILS_URL",
    "US_AOIS",
    "US_INTERIM",
    "US_MAPILLARY_MAX_IMAGES_PER_AOI",
    "US_MAPILLARY_TILE_ZOOM",
    "US_PHOTOS_DIR",
    "US_PHOTO_DOWNLOAD_MAX",
    "US_PHOTO_JPEG_QUALITY",
    "US_PHOTO_MAX_SIDE",
    "US_RAW",
    "US_WEATHER_ANCHORS",
    "US_WIKIMEDIA_GRID_STEP_DEG",
    "US_WIKIMEDIA_MAX_PER_AOI",
    "US_WIKIMEDIA_RADIUS_M",
    "WIKIMEDIA_API_URL",
]
