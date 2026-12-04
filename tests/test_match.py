import struct

import numpy as np

from trail_hazard_map.data.match import classify
from trail_hazard_map.data.projection import wgs84_to_lv95
from trail_hazard_map.data.trails import linestring, point_to_line


def test_linestring_reads_geopackage_blob():
    points = [(2600000.0, 1100000.0, 1600.0), (2600010.0, 1100000.0, 1601.0)]
    blob = b"GP\x00\x01" + struct.pack("<i", 2056) + b"\x01" + struct.pack("<II", 1002, 2)
    blob += b"".join(struct.pack("<ddd", *p) for p in points)
    assert np.allclose(linestring(blob), [p[:2] for p in points])


def test_point_to_line_uses_segment_ends():
    line = np.array([[0.0, 0.0], [10.0, 0.0]])
    assert point_to_line(np.array([5.0, 3.0]), line) == 3.0
    assert point_to_line(np.array([13.0, 4.0]), line) == 5.0


def test_classify_rejects_far_and_ambiguous():
    easy, hard = (2.0, "Wanderweg", "a"), (4.0, "Bergwanderweg", "b")
    assert classify([easy], 10.0, 5.0) == easy
    assert classify([easy, hard], 10.0, 5.0) is None
    assert classify([(12.0, "Wanderweg", "a")], 10.0, 5.0) is None


def test_lv95_reference_point():
    east, north = wgs84_to_lv95(7.438632, 46.951083)
    assert abs(east - 2600000) < 2 and abs(north - 1200000) < 2
