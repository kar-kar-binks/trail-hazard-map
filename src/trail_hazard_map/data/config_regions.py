"""Region and source registries for expanded training data."""

from trail_hazard_map.data.config_swiss import (
    C2C_AREA_SWITZERLAND,
    C2C_AREA_VALAIS,
    PILOT_WGS84,
    VALAIS_WGS84,
)

# Active Swiss photo/trail AOI (expanded from Mattertal pilot toward Valais).
SWISS_PHOTO_AOI_NAME = "valais"
SWISS_PHOTO_AOI_WGS84 = VALAIS_WGS84
SWISS_PHOTO_PILOT_WGS84 = PILOT_WGS84

# Camptocamp country / admin areas to pull (hiking + snowshoeing details).
C2C_REGION_AREAS = (
    {"id": C2C_AREA_SWITZERLAND, "name": "Switzerland", "priority": 1},
    {"id": 14274, "name": "France", "priority": 1},
    {"id": 14270, "name": "Italy", "priority": 2},
    {"id": 14267, "name": "Spain", "priority": 2},
    {"id": 14109, "name": "Slovenia", "priority": 2},
    {"id": 14257, "name": "Austria", "priority": 3},
    {"id": C2C_AREA_VALAIS, "name": "Valais", "priority": 1},
)

C2C_DETAIL_ACTIVITIES = ("hiking", "snowshoeing")
C2C_LIST_EXTRA_ACTIVITIES = ("skitouring",)

# New England Trail Conditions
NETC_INDEX_URL = "https://www.newenglandtrailconditions.com/index.php"
NETC_VIEW_TMPL = "https://www.newenglandtrailconditions.com/{state}/viewreport.php?entryid={entry_id}"
NETC_STATES = ("nh", "me", "vt", "ma")
NETC_PAGE_SIZE = 50
NETC_MAX_PAGES = 200  # per state; ~10k reports/state upper bound
NETC_SLEEP_S = 0.2

# Surface-condition risk ordinal (higher = harder / higher hazard).
NETC_SURFACE_RISK = {
    "Dry Trail": 0,
    "Leaves - Significant/Slippery": 1,
    "Wet Trail": 1,
    "Mud - Minor/Avoidable": 1,
    "Wet/Slippery Rock": 2,
    "Standing/Running Water on Trail": 2,
    "Mud - Significant": 2,
    "Slush": 2,
    "Snow - Trace/Minimal Depth": 2,
    "Snow - Packed Powder/Loose Granular": 2,
    "Ice - Black": 3,
    "Ice - Blue": 3,
    "Ice - Breakable Crust": 3,
    "Snow/Ice - Frozen Granular": 3,
    "Snow/Ice - Small Patches": 3,
    "Snow - Unpacked Powder": 3,
    "Snow - Wet/Sticky": 3,
    "Snow - Spring Snow": 3,
    "Snow/Ice - Elevated Monorail (Stable)": 3,
    "Snow - Drifts": 4,
    "Snow/Ice - Elevated Monorail (Unstable)": 4,
    "Snow/Ice - Postholes": 4,
}

# Weather anchors worldwide (lat, lon, name)
WEATHER_ANCHORS_WORLD = (
    (46.02, 7.75, "zermatt_ch"),
    (46.11, 7.93, "saas_fee_ch"),
    (46.20, 7.55, "visp_ch"),
    (46.23, 7.36, "sion_ch"),
    (46.10, 7.65, "anniviers_ch"),
    (45.92, 6.87, "chamonix_fr"),
    (45.98, 7.66, "breuil_it"),
    (46.63, 8.04, "grindelwald_ch"),
    (46.50, 9.84, "st_moritz_ch"),
    (42.70, -0.03, "gavarnie_es"),
    (46.41, 13.85, "triglav_si"),
    (44.14, 7.26, "mercantour_fr"),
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

# White Mountains / NE peak centroids for NETC GPS join (name substring -> lat, lon)
NE_PEAK_COORDS = {
    "washington": (44.2705, -71.3036),
    "adams": (44.3203, -71.2919),
    "jefferson": (44.3042, -71.3181),
    "monroe": (44.2556, -71.3222),
    "madison": (44.3281, -71.2772),
    "lafayette": (44.1607, -71.6442),
    "lincoln": (44.1487, -71.6445),
    "flume": (44.1089, -71.6278),
    "liberty": (44.1159, -71.6420),
    "garfield": (44.1870, -71.6112),
    "twin": (44.1856, -71.5569),
    "bond": (44.1528, -71.5314),
    "bondcliff": (44.1409, -71.5409),
    "zealand": (44.1795, -71.5212),
    "carrigain": (44.0934, -71.4467),
    "moosilauke": (44.0242, -71.8308),
    "tecumsah": (43.9667, -71.5581),
    "tecumseh": (43.9667, -71.5581),
    "osceola": (43.9978, -71.5206),
    "passaconaway": (43.9545, -71.3809),
    "whiteface": (43.9337, -71.4059),
    "chameleon": (44.0500, -71.2500),
    "isolation": (44.2145, -71.3090),
    "jackson": (44.2037, -71.3756),
    "pierce": (44.2267, -71.3664),
    "eisenhower": (44.2406, -71.3503),
    "clinton": (44.2292, -71.3653),
    "field": (44.1962, -71.4345),
    "willey": (44.1828, -71.4220),
    "tom": (44.2103, -71.4456),
    "hale": (44.2217, -71.5120),
    "waumbek": (44.4128, -71.4167),
    "cabot": (44.5059, -71.4145),
    "owl's head": (44.1442, -71.6050),
    "owls head": (44.1442, -71.6050),
    "cannon": (44.1564, -71.6986),
    "wildcat": (44.2589, -71.2014),
    "carter": (44.2670, -71.1787),
    "moriah": (44.3403, -71.1317),
    "madison hut": (44.3278, -71.2783),
    "lafayette place": (44.1420, -71.6810),
    "crawford": (44.2187, -71.4117),
    "stairs mt": (44.1584, -71.3823),
    "stairs mountain": (44.1584, -71.3823),
    "stairs": (44.1584, -71.3823),
    "sandwich": (43.8995, -71.4981),
    "prospect": (43.7480, -71.5780),
    "cardigan": (43.6495, -71.9145),
    "avalon": (44.2067, -71.4178),
    "katahdin": (45.9044, -68.9213),
    "mansfield": (44.5438, -72.8143),
    "camel's hump": (44.3195, -72.8863),
    "camels hump": (44.3195, -72.8863),
    "killington": (43.6045, -72.8201),
    "equinox": (43.1659, -73.1204),
}
