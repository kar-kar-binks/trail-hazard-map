from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
MANIFESTS = DATA / "manifests"

VALAIS_WGS84 = (6.8, 45.8, 8.5, 46.7)
PILOT_WGS84 = (7.55, 45.95, 8.05, 46.25)
# Expanded Swiss photo/trail AOI (Mattertal pilot kept as PILOT_WGS84).
AOI_WGS84 = VALAIS_WGS84
AOI_NAME = "valais"

CRS_SWISS = "EPSG:2056"
CRS_WGS84 = "EPSG:4326"

SEGMENT_MAX_M = 50.0
JOIN_BUFFER_M = 15.0
BEARING_TOL_DEG = 35.0
MATCH_DIST_M = 25.0
MIN_SEQ_ON_CORRIDOR = 3

SWISS_ZIP_URL = (
    "https://data.geo.admin.ch/ch.swisstopo.swisstlm3d-wanderwege/"
    "swisstlm3d-wanderwege/swisstlm3d-wanderwege_2056_5728.gpkg.zip"
)
OVERPASS_MIRRORS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]

SWISS_CLASS_MAP = {
    "Wanderweg": 0,
    "Bergwanderweg": 1,
    "Alpinwanderweg": 2,
}

SAC_TO_ORDINAL = {
    "hiking": 0,
    "mountain_hiking": 0,
    "demanding_mountain_hiking": 1,
    "alpine_hiking": 2,
    "demanding_alpine_hiking": 2,
    "difficult_alpine_hiking": 2,
    "T1": 0,
    "T2": 0,
    "T3": 1,
    "T4": 2,
    "T5": 2,
    "T6": 2,
}

OSM_HIGHWAYS = ("path", "footway", "steps")

C2C_API = "https://api.camptocamp.org"
C2C_AREA_VALAIS = 14384
C2C_AREA_SWITZERLAND = 14067
C2C_ACTIVITIES_DETAIL = ("hiking", "snowshoeing")
C2C_ACTIVITIES_LIST = ("hiking", "snowshoeing", "skitouring")
C2C_PAGE_LIMIT = 100
C2C_DETAIL_SLEEP_S = 0.12

CONDITION_RATING_ORDINAL = {
    "excellent": 0,
    "good": 1,
    "average": 2,
    "poor": 3,
    "awful": 4,
}

SLF_WARNINGREGION_API = "https://aws.slf.ch/api/warningregion"
SLF_WARNREGION_DEF_ID = 21
ENVIDAT_D_QC_URLS = (
    (
        "data_2001-2002_2019-2020.csv",
        "https://www.envidat.ch/dataset/6fa1a7f9-dea0-4bf7-aa98-a9d5d1e41625/"
        "resource/b4197f26-0e2a-4831-85dc-f3e66bfffe92/download/"
        "dangerleveldataswitzerland_tidy_ft.csv",
    ),
    (
        "data_2020-2021_2022-2023.csv",
        "https://www.envidat.ch/dataset/6fa1a7f9-dea0-4bf7-aa98-a9d5d1e41625/"
        "resource/1f7aa436-aa12-488d-9897-217b8f467670/download/"
        "dangerlevel_tidy_2020-2021_2022-2023.csv",
    ),
    (
        "data_2023-2024.csv",
        "https://www.envidat.ch/dataset/6fa1a7f9-dea0-4bf7-aa98-a9d5d1e41625/"
        "resource/a6564128-022a-421e-bb43-7caefd92bcee/download/"
        "data_2023-2024.csv",
    ),
)
ENVIDAT_D_QC_CITATION = "Techel, Frank (2023). Re-analyzed regional avalanche danger levels in Switzerland. EnviDat. doi:10.16904/envidat.426"

OPEN_METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
C2C_NEAR_KM = 15.0
C2C_NEAR_DAYS = 3
MATTERTAL_SECTOR_IDS = (4222, 4223)
