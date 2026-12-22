"""City-name geocoding via Photon (OpenStreetMap), with candidate disambiguation."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

DEFAULT_PHOTON_URL = "https://photon.komoot.io"
DEFAULT_USER_AGENT = "deepgravity/0.1 (mobility model skill)"
MIN_INTERVAL_S = 0.5


class GeocodeError(RuntimeError):
    """The geocoder could not be reached or returned an invalid response."""


class CityNotFoundError(LookupError):
    def __init__(self, query: str) -> None:
        super().__init__(f"no city matched {query!r}")
        self.query = query


class AmbiguousCityError(LookupError):
    def __init__(self, query: str, candidates: list[PlaceCandidate]) -> None:
        super().__init__(f"{len(candidates)} candidates matched {query!r}")
        self.query = query
        self.candidates = candidates

    def payload(self) -> dict[str, Any]:
        return {
            "error": "ambiguous_city",
            "message": (
                f"{len(self.candidates)} candidates matched {self.query!r}; "
                "re-run with --pick N or add --country CC"
            ),
            "candidates": [candidate.to_summary() for candidate in self.candidates],
        }


@dataclass(frozen=True)
class PlaceCandidate:
    index: int
    name: str
    display_name: str
    country_code: str | None = None
    country: str | None = None
    state: str | None = None
    lat: float | None = None
    lon: float | None = None
    osm_type: str | None = None
    osm_id: int | None = None
    osm_key: str | None = None
    osm_value: str | None = None
    source: str = "photon"

    def to_summary(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "display_name": self.display_name,
            "source": self.source,
            "country_code": self.country_code,
            "country": self.country,
            "state": self.state,
            "lat": self.lat,
            "lon": self.lon,
            "osm_type": self.osm_type,
            "osm_id": self.osm_id,
            "osm_key": self.osm_key,
            "osm_value": self.osm_value,
        }


class GeocoderLike(Protocol):
    def search(
        self,
        query: str,
        *,
        country_code: str | None = None,
        limit: int = 5,
    ) -> list[PlaceCandidate]: ...

    def close(self) -> None: ...


def _to_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.lstrip("-").isdigit():
        return int(value)
    return None


def _candidate_from_photon(feature: dict[str, Any], index: int) -> PlaceCandidate:
    raw_props = feature.get("properties")
    props: dict[str, Any] = raw_props if isinstance(raw_props, dict) else {}
    raw_geom = feature.get("geometry")
    geom: dict[str, Any] = raw_geom if isinstance(raw_geom, dict) else {}
    coords = geom.get("coordinates") if geom.get("type") == "Point" else None
    lon = lat = None
    if isinstance(coords, list) and len(coords) >= 2:
        lon, lat = _to_float(coords[0]), _to_float(coords[1])

    name = str(props.get("name") or "").strip()
    parts = [
        name,
        props.get("city"),
        props.get("county"),
        props.get("state"),
        props.get("country"),
    ]
    seen: list[str] = []
    for part in parts:
        if part and str(part) not in seen:
            seen.append(str(part))
    display_name = ", ".join(seen) or name
    return PlaceCandidate(
        index=index,
        name=name or display_name,
        display_name=display_name,
        country_code=str(props.get("countrycode") or "").upper() or None,
        country=props.get("country") or None,
        state=props.get("state") or None,
        lat=lat,
        lon=lon,
        osm_type=props.get("osm_type") or None,
        osm_id=_to_int(props.get("osm_id")),
        osm_key=props.get("osm_key") or None,
        osm_value=props.get("osm_value") or None,
    )


class PhotonGeocoder:
    def __init__(
        self,
        *,
        base_url: str = DEFAULT_PHOTON_URL,
        user_agent: str = DEFAULT_USER_AGENT,
        timeout: float = 15.0,
        min_interval: float = MIN_INTERVAL_S,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.min_interval = min_interval
        self._sleep = sleep
        self._clock = clock
        self._last_call: float | None = None
        self._http = httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout, connect=min(timeout, 10.0)),
            headers={"User-Agent": user_agent, "Accept": "application/json"},
            transport=transport,
        )

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> PhotonGeocoder:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _throttle(self) -> None:
        if self.min_interval <= 0:
            return
        if self._last_call is not None:
            wait = self.min_interval - (self._clock() - self._last_call)
            if wait > 0:
                self._sleep(wait)
        self._last_call = self._clock()

    def search(
        self,
        query: str,
        *,
        country_code: str | None = None,
        limit: int = 5,
    ) -> list[PlaceCandidate]:
        self._throttle()
        fetch_limit = min(max(limit * 2, 10), 20) if country_code else limit
        # ``layer=city`` hides Chinese place=city entries typed as "district"
        # (e.g. Yiwu / 义乌市), so filter on the OSM place key instead.
        params: dict[str, Any] = {
            "q": query,
            "limit": fetch_limit,
            "lang": "en",
            "osm_tag": "place",
        }
        try:
            response = self._http.get("/api/", params=params)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise GeocodeError(f"Photon request failed: {exc}") from exc
        try:
            data = response.json()
        except ValueError as exc:
            raise GeocodeError("Photon returned non-JSON content") from exc
        features = data.get("features") if isinstance(data, dict) else None
        if not isinstance(features, list):
            raise GeocodeError("Photon returned an unexpected payload")
        candidates: list[PlaceCandidate] = []
        wanted = country_code.upper() if country_code else None
        for feature in features:
            if not isinstance(feature, dict):
                continue
            candidate = _candidate_from_photon(feature, 0)
            if wanted and candidate.country_code != wanted:
                continue
            candidates.append(candidate)
            if len(candidates) >= limit:
                break
        return [
            PlaceCandidate(**{**candidate.__dict__, "index": index})
            for index, candidate in enumerate(candidates, start=1)
        ]


SETTLEMENT_RANK: dict[str, int] = {
    "city": 0,
    "municipality": 0,
    "town": 1,
    "village": 2,
    "hamlet": 3,
    "suburb": 4,
    "quarter": 5,
    "locality": 6,
}


def _match_rank(name: str, wanted: str) -> int:
    normalized = name.strip().casefold()
    if normalized == wanted:
        return 0
    tokens = normalized.replace(",", " ").replace("(", " ").replace(")", " ").split()
    if wanted in tokens or (len(wanted) >= 4 and wanted in normalized):
        return 1
    return 2


def select_candidate(
    candidates: list[PlaceCandidate],
    query: str,
    pick: int | None = None,
) -> PlaceCandidate:
    """Pick the best candidate: name match, then settlement class, then Photon rank.

    Photon returns candidates in relevance order. When several places share the
    query name (e.g. "Yiwu" in Zhejiang, Xinjiang, Yunnan, ...), the
    highest-ranked exact-name settlement is selected; the pipeline lists the
    alternatives in its notes and ``--pick N`` overrides the choice.
    """
    if not candidates:
        raise CityNotFoundError(query)
    if pick is not None:
        if pick < 1 or pick > len(candidates):
            raise ValueError(f"--pick must be between 1 and {len(candidates)} (got {pick})")
        return candidates[pick - 1]
    if len(candidates) == 1:
        return candidates[0]
    wanted = query.split(",", 1)[0].strip().casefold()
    return min(
        candidates,
        key=lambda item: (
            _match_rank(item.name, wanted),
            SETTLEMENT_RANK.get((item.osm_value or "").casefold(), 9),
            item.index,
        ),
    )
