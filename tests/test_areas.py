import math

import pytest
from shapely.geometry import box

from deepgravity.areas import (
    Zone,
    bbox_polygon,
    grid_zones,
    point_fallback_bbox,
    zone_bounds,
)
from deepgravity.overpass import iter_bbox_tiles


def test_bbox_polygon_validation():
    polygon = bbox_polygon(120.15, 30.24, 120.16, 30.25)
    assert polygon.bounds == pytest.approx((120.15, 30.24, 120.16, 30.25))
    with pytest.raises(ValueError):
        bbox_polygon(120.16, 30.24, 120.15, 30.25)
    with pytest.raises(ValueError):
        bbox_polygon(120.15, 30.25, 120.16, 30.24)
    with pytest.raises(ValueError):
        bbox_polygon(-181, 0, 1, 1)
    with pytest.raises(ValueError):
        bbox_polygon(0, 0, 1, 91)


def test_grid_zones_cover_bbox():
    bbox = (120.15, 30.24, 120.17, 30.26)
    target = bbox_polygon(*bbox)
    zones = grid_zones(target, target_zones=60)
    assert 20 <= len(zones) <= 100
    assert [zone.zone_id for zone in zones] == [
        f"Z{index:04d}" for index in range(1, len(zones) + 1)
    ]
    for zone in zones:
        assert zone.geometry.is_valid
        assert zone.area_m2 > 0
        assert zone.area_km2 == pytest.approx(zone.area_m2 / 1_000_000.0)
        minx, miny, maxx, maxy = zone.geometry.bounds
        assert minx >= bbox[0] - 1e-9 and maxx <= bbox[2] + 1e-9
        assert miny >= bbox[1] - 1e-9 and maxy <= bbox[3] + 1e-9
        assert zone.centroid_lon == pytest.approx(minx + (maxx - minx) / 2.0, abs=0.005)
    covered = sum(zone.area_km2 for zone in zones)
    target_area = abs(target.area) * 111.32 * 110.57 * math.cos(math.radians(30.25))
    assert covered == pytest.approx(target_area, rel=0.1)
    assert zone_bounds(zones) == pytest.approx(bbox, abs=1e-6)


def test_grid_zones_clips_to_target_polygon():
    bbox = (120.15, 30.24, 120.17, 30.26)
    half = box(120.15, 30.24, 120.16, 30.26)
    zones = grid_zones(half, target_zones=40)
    assert zones
    for zone in zones:
        assert zone.geometry.bounds[2] <= 120.16 + 1e-9
    total = sum(zone.area_km2 for zone in zones)
    full = grid_zones(bbox_polygon(*bbox), target_zones=40)
    assert total < sum(zone.area_km2 for zone in full) * 0.7


def test_grid_zones_with_explicit_cell_km_and_max_zones():
    target = bbox_polygon(120.15, 30.24, 120.17, 30.26)
    zones = grid_zones(target, cell_km=1.0)
    assert len(zones) == 6
    with pytest.raises(ValueError):
        grid_zones(target, target_zones=50, max_zones=5)
    with pytest.raises(ValueError):
        grid_zones(target, cell_km=-1)


def test_grid_zones_rejects_empty_target():
    from shapely.geometry import Polygon

    with pytest.raises(ValueError):
        grid_zones(Polygon(), target_zones=10)


def test_point_fallback_bbox_and_zone_helper():
    assert point_fallback_bbox(120.16, 30.25) == pytest.approx((120.11, 30.20, 120.21, 30.30))
    bounds = point_fallback_bbox(179.99, 0.0, half_deg=0.05)
    assert bounds[2] == 180.0
    zone = Zone(
        zone_id="Z0001",
        name="Z0001",
        geometry=box(0, 0, 1, 1),
        area_m2=10_000.0,
        centroid_lon=0.5,
        centroid_lat=0.5,
    )
    assert zone.centroid == [0.5, 0.5]
    assert zone.area_km2 == pytest.approx(0.01)


def test_iter_bbox_tiles():
    tiles = iter_bbox_tiles((0.0, 0.0, 0.1, 0.05), 0.05)
    assert len(tiles) == 2
    assert tiles[0] == pytest.approx((0.0, 0.0, 0.05, 0.05))
    assert tiles[1] == pytest.approx((0.05, 0.0, 0.1, 0.05))
    assert iter_bbox_tiles((0.0, 0.0, 0.1, 0.1), 0) == [(0.0, 0.0, 0.1, 0.1)]
