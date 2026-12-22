"""Minimal Overpass API client with mirror failover and Overpass-geometry helpers."""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Sequence
from typing import Any, Protocol, cast

import httpx
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.ops import linemerge, polygonize, unary_union
from shapely.validation import make_valid

DEFAULT_URLS: tuple[str, ...] = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.openstreetmap.fr/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
)
# Regional Overpass instances backed by Geofabrik continent extracts.
# (url, lon_min, lat_min, lon_max, lat_max); conservative boxes so a regional
# endpoint is only preferred when the target clearly lies inside it.
REGIONAL_ENDPOINTS: tuple[tuple[str, float, float, float, float], ...] = (
    ("https://ovp.dresel.systems/api-as/interpreter", 60.0, -10.0, 180.0, 60.0),
    ("https://ovp.dresel.systems/api/interpreter", -10.0, 36.0, 35.0, 65.0),
    ("https://ovp.dresel.systems/api-af/interpreter", -15.0, -30.0, 45.0, 30.0),
    ("https://ovp.dresel.systems/api-na/interpreter", -125.0, 25.0, -65.0, 60.0),
    ("https://ovp.dresel.systems/api-sa/interpreter", -80.0, -50.0, -35.0, 12.0),
    ("https://ovp.dresel.systems/api-oc/interpreter", 115.0, -45.0, 175.0, -10.0),
    ("https://ovp.dresel.systems/api-ca/interpreter", -92.0, 8.0, -80.0, 20.0),
)
DEFAULT_USER_AGENT = "deepgravity/0.1 (mobility model skill)"


def regional_url_for(lat: float, lon: float) -> str | None:
    """Return a regional Overpass endpoint for a location, if one is known."""
    for url, lon_min, lat_min, lon_max, lat_max in REGIONAL_ENDPOINTS:
        if lon_min <= lon <= lon_max and lat_min <= lat <= lat_max:
            return url
    return None


def default_urls(*, lat: float | None = None, lon: float | None = None) -> list[str]:
    """``OVERPASS_URLS`` if set, else regional endpoint (when located) + global mirrors."""
    env_urls = os.environ.get("OVERPASS_URLS", "").strip()
    if env_urls:
        return [url.strip() for url in env_urls.split(",") if url.strip()]
    urls: list[str] = []
    if lat is not None and lon is not None:
        regional = regional_url_for(lat, lon)
        if regional:
            urls.append(regional)
    for url in DEFAULT_URLS:
        if url not in urls:
            urls.append(url)
    return urls


class OverpassError(RuntimeError):
    """Every configured Overpass endpoint failed."""


class OverpassLike(Protocol):
    def query(self, ql: str, *, retries: int = 1) -> dict[str, Any]: ...

    def close(self) -> None: ...


def _is_valid_payload(payload: Any) -> bool:
    if not isinstance(payload, dict) or not isinstance(payload.get("elements"), list):
        return False
    remark = payload.get("remark")
    if isinstance(remark, str) and "error" in remark.lower():
        return False
    return True


class OverpassClient:
    def __init__(
        self,
        urls: Sequence[str] | None = None,
        *,
        timeout: float = 180.0,
        user_agent: str = DEFAULT_USER_AGENT,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        candidates = (
            [url.strip() for url in urls if url.strip()] if urls is not None else default_urls()
        )
        if not candidates:
            raise ValueError("at least one Overpass URL is required")
        self.urls = candidates
        self._index = 0
        self._sleep = sleep
        self._http = httpx.Client(
            timeout=httpx.Timeout(timeout, connect=20.0),
            headers={"User-Agent": user_agent, "Accept": "application/json"},
            transport=transport,
        )

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> OverpassClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def query(self, ql: str, *, retries: int = 1) -> dict[str, Any]:
        """Run an Overpass QL query, rotating mirrors until one returns valid JSON."""
        errors: list[str] = []
        rounds = max(1, retries + 1)
        for attempt in range(rounds):
            for offset in range(len(self.urls)):
                index = (self._index + offset) % len(self.urls)
                url = self.urls[index]
                try:
                    response = self._http.post(url, data={"data": ql})
                except httpx.HTTPError as exc:
                    errors.append(f"{url}: {type(exc).__name__}: {exc}")
                    continue
                if response.status_code != 200:
                    errors.append(f"{url}: HTTP {response.status_code}")
                    continue
                try:
                    payload = response.json()
                except ValueError:
                    errors.append(f"{url}: non-JSON response")
                    continue
                if not _is_valid_payload(payload):
                    errors.append(f"{url}: Overpass error payload")
                    continue
                self._index = index
                return payload
            if attempt + 1 < rounds:
                self._sleep(2.0 * (attempt + 1))
        raise OverpassError("all Overpass endpoints failed: " + " | ".join(errors[-4:]))


def _coords(geometry: Sequence[dict[str, Any]] | None) -> list[tuple[float, float]]:
    if not geometry:
        return []
    result: list[tuple[float, float]] = []
    for point in geometry:
        lon, lat = point.get("lon"), point.get("lat")
        if lon is not None and lat is not None:
            result.append((float(lon), float(lat)))
    return result


def _polygonal(geometry: Any) -> Polygon | MultiPolygon | None:
    if geometry is None or geometry.is_empty:
        return None
    if geometry.geom_type in ("Polygon", "MultiPolygon"):
        return geometry
    if geometry.geom_type == "GeometryCollection":
        parts = [part for part in geometry.geoms if part.geom_type in ("Polygon", "MultiPolygon")]
        if parts:
            merged = unary_union(parts)
            if merged.geom_type in ("Polygon", "MultiPolygon"):
                return cast(Polygon | MultiPolygon, merged)
    return None


def line_from_way(element: dict[str, Any]) -> LineString | None:
    coords = _coords(element.get("geometry"))
    return LineString(coords) if len(coords) >= 2 else None


def polygon_from_way(element: dict[str, Any]) -> Polygon | MultiPolygon | None:
    coords = _coords(element.get("geometry"))
    if len(coords) < 4:
        return None
    if coords[0] != coords[-1]:
        coords = [*coords, coords[0]]
    polygon: Any = Polygon(coords)
    if not polygon.is_valid:
        polygon = make_valid(polygon)
    return _polygonal(polygon)


def _ring_polygons(lines: Sequence[LineString]) -> Any:
    if not lines:
        return None
    merged = linemerge(list(lines))
    polygons = list(polygonize(merged))
    if not polygons:
        polygons = list(polygonize(unary_union(list(lines))))
    return unary_union(polygons) if polygons else None


def polygon_from_relation(element: dict[str, Any]) -> Polygon | MultiPolygon | None:
    """Assemble an OSM multipolygon relation from Overpass ``out geom`` members."""
    outer: list[LineString] = []
    inner: list[LineString] = []
    for member in element.get("members") or []:
        if member.get("type") != "way":
            continue
        coords = _coords(member.get("geometry"))
        if len(coords) < 2:
            continue
        role = member.get("role") or "outer"
        (inner if role == "inner" else outer).append(LineString(coords))
    outer_geometry = _ring_polygons(outer)
    if outer_geometry is None:
        return None
    inner_geometry = _ring_polygons(inner)
    geometry = (
        outer_geometry if inner_geometry is None else outer_geometry.difference(inner_geometry)
    )
    if not geometry.is_valid:
        geometry = make_valid(geometry)
    return _polygonal(geometry)


def iter_bbox_tiles(
    bbox: tuple[float, float, float, float],
    tile_deg: float,
) -> list[tuple[float, float, float, float]]:
    """Split ``(west, south, east, north)`` into tiles of at most ``tile_deg`` per side."""
    west, south, east, north = bbox
    if tile_deg <= 0:
        return [bbox]
    steps_lon = max(1, int(-(-(east - west) // tile_deg))) if east > west else 1
    steps_lat = max(1, int(-(-(north - south) // tile_deg))) if north > south else 1
    width = (east - west) / steps_lon
    height = (north - south) / steps_lat
    tiles: list[tuple[float, float, float, float]] = []
    for row in range(steps_lat):
        tile_south = south + row * height
        tile_north = tile_south + height
        for col in range(steps_lon):
            tile_west = west + col * width
            tile_east = tile_west + width
            tiles.append((tile_west, tile_south, tile_east, tile_north))
    return tiles
