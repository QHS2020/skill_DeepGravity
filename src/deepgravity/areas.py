"""Target-area boundary resolution and grid-zone tessellation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from pyproj import Geod
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.validation import make_valid

from .overpass import OverpassLike, polygon_from_relation

MAX_ZONES_DEFAULT = 800
DEFAULT_TARGET_ZONES = 150
DEFAULT_MIN_OVERLAP_FRACTION = 0.1


class BoundaryError(RuntimeError):
    """A city boundary could not be resolved."""


@dataclass(frozen=True)
class Zone:
    zone_id: str
    name: str
    geometry: Polygon | MultiPolygon
    area_m2: float
    centroid_lon: float
    centroid_lat: float

    @property
    def centroid(self) -> list[float]:
        return [self.centroid_lon, self.centroid_lat]

    @property
    def area_km2(self) -> float:
        return self.area_m2 / 1_000_000.0


@dataclass
class CityBoundary:
    display_name: str
    osm_id: int
    admin_level: int | None
    geometry: Polygon | MultiPolygon
    source: str = "overpass_admin"
    notes: list[str] = field(default_factory=list)


def _polygonal(geometry: Any) -> Polygon | MultiPolygon | None:
    if geometry is None or geometry.is_empty:
        return None
    if geometry.geom_type in ("Polygon", "MultiPolygon"):
        return geometry
    if geometry.geom_type == "GeometryCollection":
        parts = [part for part in geometry.geoms if part.geom_type in ("Polygon", "MultiPolygon")]
        if parts:
            merged = parts[0]
            for part in parts[1:]:
                merged = merged.union(part)
            return _polygonal(merged)
    return None


def bbox_polygon(west: float, south: float, east: float, north: float) -> Polygon:
    if not all(math.isfinite(value) for value in (west, south, east, north)):
        raise ValueError("bbox coordinates must be finite numbers")
    if not (-180.0 <= west <= 180.0 and -180.0 <= east <= 180.0):
        raise ValueError("bbox longitudes must be between -180 and 180")
    if not (-90.0 <= south <= 90.0 and -90.0 <= north <= 90.0):
        raise ValueError("bbox latitudes must be between -90 and 90")
    if south >= north or west >= east:
        raise ValueError("bbox must satisfy west < east and south < north")
    return box(float(west), float(south), float(east), float(north))


def _target_area_km2(geometry: Polygon | MultiPolygon) -> float:
    geod = Geod(ellps="WGS84")
    area_m2 = abs(geod.geometry_area_perimeter(geometry)[0])
    return area_m2 / 1_000_000.0


def grid_zones(
    target_geometry: Polygon | MultiPolygon,
    *,
    target_zones: int = DEFAULT_TARGET_ZONES,
    cell_km: float | None = None,
    min_overlap_fraction: float = DEFAULT_MIN_OVERLAP_FRACTION,
    max_zones: int = MAX_ZONES_DEFAULT,
) -> list[Zone]:
    """Cover the target with a grid of square-ish cells clipped to its outline.

    When ``cell_km`` is omitted the cell side is chosen so that roughly
    ``target_zones`` cells cover the target area.  Cells with less than
    ``min_overlap_fraction`` of their area inside the target are dropped.
    """
    if target_zones <= 0:
        raise ValueError("--zones must be positive")
    target = _polygonal(target_geometry)
    if target is None:
        raise ValueError("target area is empty")
    if not target.is_valid:
        target = _polygonal(make_valid(target)) or target
    target_area_km2 = _target_area_km2(target)
    if target_area_km2 <= 0:
        raise ValueError("target area has zero area")
    if cell_km is None:
        cell_km = math.sqrt(target_area_km2 / target_zones)
    if cell_km <= 0:
        raise ValueError("--cell-km must be positive")

    minx, miny, maxx, maxy = target.bounds
    mid_lat = (miny + maxy) / 2.0
    steps_lat = max(1, math.ceil((maxy - miny) / (cell_km / 110.57)))
    steps_lon = max(
        1,
        math.ceil(
            (maxx - minx) / (cell_km / (111.32 * max(math.cos(math.radians(mid_lat)), 1e-6)))
        ),
    )
    dlat = (maxy - miny) / steps_lat
    dlon = (maxx - minx) / steps_lon

    geod = Geod(ellps="WGS84")

    clips: list[Polygon | MultiPolygon] = []
    for row in range(steps_lat):
        y_min = miny + row * dlat
        y_max = y_min + dlat
        for col in range(steps_lon):
            x_min = minx + col * dlon
            x_max = x_min + dlon
            rect = box(x_min, y_min, x_max, y_max)
            clipped = rect if target.contains(rect) else rect.intersection(target)
            polygonal = _polygonal(clipped)
            if polygonal is None or polygonal.is_empty:
                continue
            if polygonal.area < min_overlap_fraction * rect.area:
                continue
            clips.append(polygonal)
            if len(clips) > max_zones:
                raise ValueError(
                    f"grid produces more than {max_zones} zones; increase --cell-km "
                    "or reduce --zones / the target area"
                )

    zones: list[Zone] = []
    for index, clipped in enumerate(clips, start=1):
        if clipped.is_empty:
            continue
        center = clipped.centroid
        area_m2 = abs(geod.geometry_area_perimeter(clipped)[0])
        zone_id = f"Z{index:04d}"
        zones.append(
            Zone(
                zone_id=zone_id,
                name=zone_id,
                geometry=clipped,
                area_m2=float(area_m2),
                centroid_lon=float(center.x),
                centroid_lat=float(center.y),
            )
        )
    if not zones:
        raise ValueError("grid produced no zones inside the target area")
    return zones


def _normalize_name(text: str) -> str:
    return " ".join(text.replace("_", " ").casefold().split())


def _name_score(tags: dict[str, Any], query: str) -> int:
    wanted = _normalize_name(query)
    if not wanted:
        return 0
    values: list[str] = []
    for key, value in tags.items():
        if key in ("name", "name:en", "int_name", "official_name", "alt_name") or key.startswith(
            "name:"
        ):
            for part in str(value).split(";"):
                values.append(_normalize_name(part))
    if not values:
        return 0
    if wanted in values:
        return 2
    for value in values:
        tokens = value.replace(",", " ").replace("(", " ").replace(")", " ").split()
        if wanted in tokens:
            return 1
        if len(wanted) >= 4 and wanted in value:
            return 1
    return 0


def find_city_boundary(
    overpass: OverpassLike,
    *,
    name: str,
    lat: float,
    lon: float,
    radius_m: int = 25_000,
) -> CityBoundary | None:
    """Find the OSM administrative boundary relation for a geocoded city name."""
    for radius in (radius_m, radius_m * 2):
        query = (
            "[out:json][timeout:60];"
            'rel["boundary"="administrative"]'
            '["admin_level"~"^(3|4|5|6|7|8|9|10)$"]'
            f"(around:{radius},{lat},{lon});"
            "out tags center;"
        )
        payload = overpass.query(query)
        scored: list[tuple[int, int, dict[str, Any]]] = []
        for element in payload.get("elements", []):
            if element.get("type") != "relation":
                continue
            tags = element.get("tags") or {}
            score = _name_score(tags, name)
            if score <= 0:
                continue
            try:
                level = int(tags.get("admin_level", "99"))
            except (TypeError, ValueError):
                level = 99
            scored.append((score, level, element))
        scored.sort(key=lambda item: (-item[0], item[1], int(item[2].get("id", 0))))
        for _score, level, element in scored:
            relation_id = int(element["id"])
            geometry_payload = overpass.query(
                f"[out:json][timeout:120];rel({relation_id});out geom;"
            )
            relation = next(
                (
                    item
                    for item in geometry_payload.get("elements", [])
                    if item.get("type") == "relation" and int(item.get("id", -1)) == relation_id
                ),
                None,
            )
            if relation is None:
                continue
            geometry = polygon_from_relation(relation)
            if geometry is None or geometry.is_empty:
                continue
            tags = relation.get("tags") or element.get("tags") or {}
            display = str(tags.get("name:en") or tags.get("name") or name)
            return CityBoundary(
                display_name=display,
                osm_id=relation_id,
                admin_level=level if level != 99 else None,
                geometry=geometry,
            )
    return None


def point_fallback_bbox(
    lon: float, lat: float, half_deg: float = 0.05
) -> tuple[float, float, float, float]:
    """Small box around a geocoded point, used when no admin boundary is found."""
    west = max(-180.0, lon - half_deg)
    east = min(180.0, lon + half_deg)
    south = max(-90.0, lat - half_deg)
    north = min(90.0, lat + half_deg)
    return (west, south, east, north)


def zone_bounds(zones: list[Zone]) -> tuple[float, float, float, float]:
    minx = min(zone.geometry.bounds[0] for zone in zones)
    miny = min(zone.geometry.bounds[1] for zone in zones)
    maxx = max(zone.geometry.bounds[2] for zone in zones)
    maxy = max(zone.geometry.bounds[3] for zone in zones)
    return (minx, miny, maxx, maxy)
