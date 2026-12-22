"""Compute the 18 OSM-derived features per zone.

The categories, feature order and scaling follow the DeepGravity-Hangzhou
preparation script so that features are comparable with the checkpoint's
training convention:

* land-use and road measures in WGS84 degrees (areas in degree^2, lengths in
  degrees) are divided by the zone area in square metres; POI and facility
  polygon counts are raw counts.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from shapely.geometry import LineString, Point
from shapely.strtree import STRtree

from .areas import Zone
from .inputs import FEATURE_NAMES, N_FEATURES
from .overpass import (
    OverpassLike,
    iter_bbox_tiles,
    line_from_way,
    polygon_from_relation,
    polygon_from_way,
)

LANDUSE_INDEX = {"commercial": 0, "industrial": 5, "residential": 9, "retail": 11}
NATURAL_LANDUSE = {
    "allotments",
    "basin",
    "cemetery",
    "conservation",
    "farmland",
    "farmyard",
    "forest",
    "grass",
    "greenfield",
    "meadow",
    "orchard",
    "plant_nursery",
    "recreation_ground",
    "reservoir",
    "salt_pond",
    "village_green",
    "vineyard",
}
MAIN_HIGHWAYS = {
    "motorway",
    "motorway_link",
    "trunk",
    "trunk_link",
    "primary",
    "primary_link",
    "secondary",
    "secondary_link",
    "tertiary",
    "tertiary_link",
}
FOOD_AMENITIES = {
    "bar",
    "biergarten",
    "cafe",
    "fast_food",
    "food_court",
    "ice_cream",
    "pub",
    "restaurant",
}
FOOD_SHOPS = {
    "alcohol",
    "bakery",
    "beverages",
    "butcher",
    "confectionery",
    "convenience",
    "deli",
    "dairy",
    "farm",
    "food",
    "frozen_food",
    "greengrocer",
    "seafood",
    "tea",
}
HEALTH_AMENITIES = {
    "clinic",
    "dentist",
    "doctors",
    "hospital",
    "nursing_home",
    "pharmacy",
    "veterinary",
}
EDUCATION_AMENITIES = {
    "college",
    "driving_school",
    "kindergarten",
    "language_school",
    "library",
    "music_school",
    "school",
    "university",
}
TRANSPORT_AMENITIES = {
    "bicycle_parking",
    "bus_station",
    "car_rental",
    "car_sharing",
    "charging_station",
    "ferry_terminal",
    "fuel",
    "parking",
    "parking_entrance",
    "taxi",
}
TRANSPORT_RAILWAY = {"halt", "station", "subway_entrance", "tram_stop"}
RETAIL_BUILDINGS = {"commercial", "department_store", "kiosk", "retail", "shop", "supermarket"}

NODE_COUNT_INDEX = {"food": 1, "health": 3, "retail": 12, "education": 14, "transport": 16}
AREA_COUNT_INDEX = {"food": 2, "health": 4, "retail": 13, "education": 15, "transport": 17}

AMENITY_RE = "|".join(
    sorted(
        FOOD_AMENITIES
        | HEALTH_AMENITIES
        | EDUCATION_AMENITIES
        | TRANSPORT_AMENITIES
        | {"marketplace"}
    )
)
LANDUSE_RE = "|".join(sorted(set(LANDUSE_INDEX) | NATURAL_LANDUSE))
BUILDING_RE = "|".join(sorted(RETAIL_BUILDINGS))
RAILWAY_RE = "|".join(sorted(TRANSPORT_RAILWAY))

DEFAULT_TILE_DEG = 0.15
OVERPASS_TIMEOUT_S = 120


def facility_categories(tags: dict[str, str]) -> set[str]:
    """Classify an OSM element into the five facility categories (same as reference)."""
    categories: set[str] = set()
    amenity = tags.get("amenity", "")
    shop = tags.get("shop", "")
    if amenity in FOOD_AMENITIES or shop in FOOD_SHOPS:
        categories.add("food")
    if amenity in HEALTH_AMENITIES or "healthcare" in tags:
        categories.add("health")
    if amenity in EDUCATION_AMENITIES:
        categories.add("education")
    if (
        amenity in TRANSPORT_AMENITIES
        or tags.get("highway") == "bus_stop"
        or "public_transport" in tags
        or tags.get("railway") in TRANSPORT_RAILWAY
        or "aeroway" in tags
    ):
        categories.add("transport")
    if (
        (shop and shop not in {"no", "vacant"})
        or amenity == "marketplace"
        or tags.get("building") in RETAIL_BUILDINGS
    ):
        categories.add("retail")
    return categories


def _area_tags_relevant(tags: dict[str, str]) -> bool:
    landuse = tags.get("landuse")
    is_natural = "natural" in tags or landuse in NATURAL_LANDUSE
    return landuse in LANDUSE_INDEX or is_natural or bool(facility_categories(tags))


def _road_feature_index(highway: str) -> int:
    if highway in {"residential", "living_street"}:
        return 10
    if highway in MAIN_HIGHWAYS:
        return 6
    return 8


class FeatureBuilder:
    """Accumulates the 18 features of every zone from OSM elements."""

    def __init__(self, zones: Sequence[Zone]) -> None:
        self.zones = [zone.geometry for zone in zones]
        self.tree = STRtree(self.zones)
        self.zone_area_m2 = np.array([zone.area_m2 for zone in zones], dtype=float)
        self.values = np.zeros((len(zones), N_FEATURES), dtype=float)
        self.stats: dict[str, int] = {"nodes": 0, "roads": 0, "areas": 0, "geometry_errors": 0}
        self._seen: set[tuple[Any, ...]] = set()

    def _first_time(self, key: tuple[Any, ...] | None) -> bool:
        if key is None:
            return True
        if key in self._seen:
            return False
        self._seen.add(key)
        return True

    def _point_zone(self, point: Point) -> int | None:
        indices = self.tree.query(point, predicate="within")
        if len(indices):
            return int(indices[0])
        indices = self.tree.query(point, predicate="intersects")
        return int(indices[0]) if len(indices) else None

    def add_node(
        self,
        tags: dict[str, str],
        lon: float,
        lat: float,
        *,
        key: tuple[Any, ...] | None = None,
    ) -> None:
        categories = facility_categories(tags)
        if not categories:
            return
        if not (math.isfinite(lon) and math.isfinite(lat)):
            return
        if not self._first_time(key):
            return
        index = self._point_zone(Point(lon, lat))
        if index is None:
            return
        for category in categories:
            self.values[index, NODE_COUNT_INDEX[category]] += 1.0
        self.stats["nodes"] += 1

    def add_road(
        self,
        tags: dict[str, str],
        coords: Sequence[tuple[float, float]],
        *,
        key: tuple[Any, ...] | None = None,
    ) -> None:
        highway = tags.get("highway")
        if not highway or highway in {"construction", "proposed", "raceway"}:
            return
        if len(coords) < 2:
            return
        if not self._first_time(key):
            return
        line = LineString(list(coords))
        feature_index = _road_feature_index(highway)
        for index in self.tree.query(line, predicate="intersects"):
            clipped = line.intersection(self.zones[int(index)])
            if clipped.is_empty:
                continue
            self.values[int(index), feature_index] += clipped.length / self.zone_area_m2[int(index)]
        self.stats["roads"] += 1

    def add_area(
        self,
        tags: dict[str, str],
        geometry: Any,
        *,
        key: tuple[Any, ...] | None = None,
    ) -> None:
        if not _area_tags_relevant(tags):
            return
        if geometry is None or geometry.is_empty:
            return
        if geometry.geom_type not in ("Polygon", "MultiPolygon"):
            return
        if not self._first_time(key):
            return
        landuse = tags.get("landuse")
        is_natural = "natural" in tags or landuse in NATURAL_LANDUSE
        categories = facility_categories(tags)
        if landuse in LANDUSE_INDEX or is_natural:
            target_indices: list[int] = []
            if landuse in LANDUSE_INDEX:
                target_indices.append(LANDUSE_INDEX[landuse])
            if is_natural:
                target_indices.append(7)
            for index in self.tree.query(geometry, predicate="intersects"):
                clipped = geometry.intersection(self.zones[int(index)])
                if clipped.is_empty:
                    continue
                for feature_index in target_indices:
                    self.values[int(index), feature_index] += (
                        clipped.area / self.zone_area_m2[int(index)]
                    )
        if categories:
            index = self._point_zone(geometry.representative_point())
            if index is not None:
                for category in categories:
                    self.values[index, AREA_COUNT_INDEX[category]] += 1.0
        self.stats["areas"] += 1

    def add_element(self, element: dict[str, Any]) -> None:
        """Add one element from an Overpass ``out geom``/``out body`` JSON payload."""
        tags = {str(key): str(value) for key, value in (element.get("tags") or {}).items()}
        etype = element.get("type")
        element_id = element.get("id")
        if etype == "node":
            lat, lon = element.get("lat"), element.get("lon")
            if lat is None or lon is None:
                return
            self.add_node(tags, float(lon), float(lat), key=("node", element_id))
        elif etype == "way":
            if tags.get("highway"):
                line = line_from_way(element)
                if line is None:
                    self.stats["geometry_errors"] += 1
                else:
                    coords = [(float(point[0]), float(point[1])) for point in line.coords]
                    self.add_road(tags, coords, key=("road", "way", element_id))
            raw_geometry = element.get("geometry") or []
            is_closed = (
                len(raw_geometry) >= 4
                and raw_geometry[0].get("lat") == raw_geometry[-1].get("lat")
                and raw_geometry[0].get("lon") == raw_geometry[-1].get("lon")
            )
            if is_closed and _area_tags_relevant(tags):
                polygon = polygon_from_way(element)
                if polygon is None:
                    self.stats["geometry_errors"] += 1
                else:
                    self.add_area(tags, polygon, key=("area", "way", element_id))
        elif etype == "relation":
            if _area_tags_relevant(tags):
                polygon = polygon_from_relation(element)
                if polygon is None:
                    self.stats["geometry_errors"] += 1
                else:
                    self.add_area(tags, polygon, key=("area", "relation", element_id))

    def as_dict(self, zones: Sequence[Zone]) -> dict[str, list[float]]:
        return {
            zone.zone_id: [float(value) for value in self.values[index].tolist()]
            for index, zone in enumerate(zones)
        }


def _bbox_text(bbox: tuple[float, float, float, float]) -> str:
    west, south, east, north = bbox
    return f"{south},{west},{north},{east}"


def feature_queries_for_bbox(
    bbox: tuple[float, float, float, float],
    *,
    timeout: int = OVERPASS_TIMEOUT_S,
) -> list[str]:
    """Five Overpass queries that together cover every feature category."""
    box = _bbox_text(bbox)
    return [
        # 1) POI nodes (five facility categories)
        (
            f"[out:json][timeout:{timeout}];("
            f'node["amenity"~"^({AMENITY_RE})$"]({box});'
            f'node["shop"]["shop"!~"^(no|vacant)$"]({box});'
            f'node["healthcare"]({box});'
            f'node["highway"="bus_stop"]({box});'
            f'node["public_transport"]({box});'
            f'node["railway"~"^({RAILWAY_RE})$"]({box});'
            f'node["aeroway"]({box});'
            ");out body;"
        ),
        # 2) roads
        (
            f'[out:json][timeout:{timeout}];way["highway"]'
            f'["highway"!~"^(construction|proposed|raceway)$"]({box});out geom;'
        ),
        # 3) landuse and natural polygons (ways + multipolygon relations)
        (
            f"[out:json][timeout:{timeout}];("
            f'way["landuse"~"^({LANDUSE_RE})$"]({box});'
            f'relation["landuse"~"^({LANDUSE_RE})$"]({box});'
            f'way["natural"]({box});'
            f'relation["natural"]({box});'
            ");out geom;"
        ),
        # 4) facility polygons: amenity / shop / healthcare
        (
            f"[out:json][timeout:{timeout}];("
            f'way["amenity"~"^({AMENITY_RE})$"]({box});'
            f'relation["amenity"~"^({AMENITY_RE})$"]({box});'
            f'way["shop"]["shop"!~"^(no|vacant)$"]({box});'
            f'relation["shop"]["shop"!~"^(no|vacant)$"]({box});'
            f'way["healthcare"]({box});'
            f'relation["healthcare"]({box});'
            ");out geom;"
        ),
        # 5) facility polygons: building / railway / aeroway / public_transport
        (
            f"[out:json][timeout:{timeout}];("
            f'way["building"~"^({BUILDING_RE})$"]({box});'
            f'relation["building"~"^({BUILDING_RE})$"]({box});'
            f'way["railway"~"^({RAILWAY_RE})$"]({box});'
            f'relation["railway"~"^({RAILWAY_RE})$"]({box});'
            f'way["aeroway"]({box});'
            f'relation["aeroway"]({box});'
            f'way["public_transport"]({box});'
            f'relation["public_transport"]({box});'
            ");out geom;"
        ),
    ]


def _cached_query(
    overpass: OverpassLike,
    query: str,
    cache_dir: Path | None,
) -> dict[str, Any]:
    """Run an Overpass query, reusing a disk-cached response when present."""
    if cache_dir is None:
        return overpass.query(query, retries=2)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / (hashlib.sha256(query.encode("utf-8")).hexdigest() + ".json")
    if path.is_file():
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cached = None
        if isinstance(cached, dict) and isinstance(cached.get("elements"), list):
            return cached
    payload = overpass.query(query, retries=2)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)
    return payload


def compute_features_overpass(
    zones: Sequence[Zone],
    bbox: tuple[float, float, float, float],
    overpass: OverpassLike,
    *,
    tile_deg: float = DEFAULT_TILE_DEG,
    timeout: int = OVERPASS_TIMEOUT_S,
    progress: Callable[[str], None] | None = None,
    cache_dir: str | Path | None = None,
) -> tuple[dict[str, list[float]], dict[str, Any]]:
    """Fetch OSM data tile by tile via Overpass and compute per-zone features."""
    builder = FeatureBuilder(zones)
    tiles = iter_bbox_tiles(bbox, tile_deg) if tile_deg and tile_deg > 0 else [bbox]
    cache_path = Path(cache_dir) if cache_dir is not None else None
    queries = 0
    for tile_number, tile in enumerate(tiles, start=1):
        if progress is not None:
            progress(f"OSM tile {tile_number}/{len(tiles)}: {tile}")
        for query in feature_queries_for_bbox(tile, timeout=timeout):
            payload = _cached_query(overpass, query, cache_path)
            queries += 1
            for element in payload.get("elements", []):
                builder.add_element(element)
    stats: dict[str, Any] = dict(builder.stats)
    stats.update({"tiles": len(tiles), "queries": queries})
    return builder.as_dict(zones), stats


def compute_features_from_pbf(
    zones: Sequence[Zone],
    pbf_path: str | Path,
    *,
    progress: Callable[[str], None] | None = None,
) -> tuple[dict[str, list[float]], dict[str, Any]]:
    """Parse a local ``.osm.pbf`` with pyosmium and compute per-zone features."""
    try:
        import osmium
        from shapely import from_wkb
    except ImportError as exc:  # pragma: no cover - osmium is a declared dependency
        raise RuntimeError(
            "pyosmium is required for --osm-pbf (install the osmium package)"
        ) from exc

    builder = FeatureBuilder(zones)

    class _Handler(osmium.SimpleHandler):
        def __init__(self) -> None:
            super().__init__()
            self.factory = osmium.geom.WKBFactory()

        @staticmethod
        def _tags(obj: Any) -> dict[str, str]:
            return {str(tag.k): str(tag.v) for tag in obj.tags}

        def node(self, node: Any) -> None:
            if not node.location.valid():
                return
            tags = self._tags(node)
            if tags:
                builder.add_node(
                    tags, node.location.lon, node.location.lat, key=("node", int(node.id))
                )

        def way(self, way: Any) -> None:
            tags = self._tags(way)
            if not tags or not tags.get("highway"):
                return
            try:
                line = from_wkb(bytes.fromhex(self.factory.create_linestring(way)))
            except Exception:
                builder.stats["geometry_errors"] += 1
                return
            coords = [(float(point[0]), float(point[1])) for point in line.coords]
            builder.add_road(tags, coords, key=("road", "way", int(way.id)))

        def area(self, area: Any) -> None:
            tags = self._tags(area)
            if not tags or not _area_tags_relevant(tags):
                return
            key = ("area", "way" if area.from_way() else "relation", int(area.orig_id()))
            try:
                geometry = from_wkb(bytes.fromhex(self.factory.create_multipolygon(area)))
            except Exception:
                builder.stats["geometry_errors"] += 1
                return
            builder.add_area(tags, geometry, key=key)

    if progress is not None:
        progress(f"Parsing OSM PBF: {pbf_path}")
    _Handler().apply_file(str(pbf_path), locations=True)
    stats: dict[str, Any] = dict(builder.stats)
    stats.update({"source": "pbf"})
    return builder.as_dict(zones), stats


__all__ = [
    "DEFAULT_TILE_DEG",
    "FEATURE_NAMES",
    "FeatureBuilder",
    "compute_features_from_pbf",
    "compute_features_overpass",
    "facility_categories",
    "feature_queries_for_bbox",
]
