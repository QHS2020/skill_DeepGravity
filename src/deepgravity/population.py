"""WorldPop population totals per zone via the WorldPop API v3 /batch endpoint."""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Sequence
from typing import Any, Protocol

import httpx
from shapely.geometry import mapping

from .areas import Zone

DEFAULT_WORLDPOP_URL = "https://api.worldpop.org/v3"
DEFAULT_USER_AGENT = "deepgravity/0.1 (mobility model skill)"
MAX_BATCH_FEATURES = 1000
MAX_CHUNK_AREA_KM2 = 90_000.0
DEFAULT_TIMEOUT_S = 90.0
MAX_RETRY_AFTER_S = 30.0


class PopulationError(RuntimeError):
    """WorldPop API failure."""


class PopulationClientLike(Protocol):
    def batch_population(self, zones: Sequence[Zone], year: int) -> dict[str, float]: ...

    def close(self) -> None: ...


class WorldPopClient:
    def __init__(
        self,
        *,
        base_url: str = DEFAULT_WORLDPOP_URL,
        api_key: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_S,
        max_chunk_features: int = MAX_BATCH_FEATURES,
        max_chunk_area_km2: float = MAX_CHUNK_AREA_KM2,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get("WORLDPOP_API_KEY") or None
        self.max_chunk_features = max_chunk_features
        self.max_chunk_area_km2 = max_chunk_area_km2
        self._sleep = sleep
        headers = {"Accept": "application/json", "User-Agent": DEFAULT_USER_AGENT}
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        self._http = httpx.Client(
            base_url=self.base_url + "/",
            headers=headers,
            timeout=httpx.Timeout(timeout, connect=15.0),
            transport=transport,
        )

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> WorldPopClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _chunks(self, zones: Sequence[Zone]) -> list[list[Zone]]:
        chunks: list[list[Zone]] = []
        current: list[Zone] = []
        current_area = 0.0
        for zone in zones:
            too_many = len(current) >= self.max_chunk_features
            too_large = current and (current_area + zone.area_km2) > self.max_chunk_area_km2
            if too_many or too_large:
                chunks.append(current)
                current = []
                current_area = 0.0
            current.append(zone)
            current_area += zone.area_km2
        if current:
            chunks.append(current)
        return chunks

    def _post_batch(self, payload: dict[str, Any]) -> dict[str, Any]:
        attempts = 0
        while True:
            try:
                response = self._http.post("batch", json=payload)
            except httpx.HTTPError as exc:
                raise PopulationError(f"WorldPop request failed: {exc}") from exc
            if response.is_success:
                try:
                    data = response.json()
                except ValueError as exc:
                    raise PopulationError("WorldPop API returned non-JSON content") from exc
                if not isinstance(data, dict):
                    raise PopulationError("WorldPop API returned unexpected JSON")
                return data
            if response.status_code == 429 and attempts < 2:
                raw = response.headers.get("Retry-After", "1")
                try:
                    wait = float(raw)
                except ValueError:
                    wait = 1.0
                if wait <= MAX_RETRY_AFTER_S:
                    attempts += 1
                    self._sleep(wait)
                    continue
            code = f"http_{response.status_code}"
            message = response.reason_phrase or f"HTTP {response.status_code}"
            details: Any = None
            try:
                body = response.json()
            except ValueError:
                body = None
            if isinstance(body, dict):
                code = str(body.get("error") or code)
                message = str(body.get("message") or message)
                details = body.get("details")
            raise PopulationError(
                f"WorldPop API error ({response.status_code}): {code}: {message}"
                + (f" {details}" if details is not None else "")
            )

    def batch_population(self, zones: Sequence[Zone], year: int) -> dict[str, float]:
        """Return ``{zone_id: total_population}`` for every zone (missing -> 0.0)."""
        result: dict[str, float] = {zone.zone_id: 0.0 for zone in zones}
        for chunk in self._chunks(zones):
            features = [
                {
                    "type": "Feature",
                    "id": zone.zone_id,
                    "properties": {"id": zone.zone_id, "name": zone.name},
                    "geometry": mapping(zone.geometry),
                }
                for zone in chunk
            ]
            payload = {
                "year": year,
                "features": {"type": "FeatureCollection", "features": features},
            }
            data = self._post_batch(payload)
            answered = data.get("features")
            if not isinstance(answered, list):
                raise PopulationError("WorldPop /batch response has no 'features' list")
            for position, item in enumerate(answered):
                if not isinstance(item, dict):
                    continue
                zone_id = str(item.get("id", position if position < len(chunk) else ""))
                if zone_id not in result and position < len(chunk):
                    zone_id = chunk[position].zone_id
                value = item.get("total_population")
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    result[zone_id] = max(float(value), 0.0)
                elif isinstance(value, str):
                    try:
                        result[zone_id] = max(float(value), 0.0)
                    except ValueError:
                        result[zone_id] = 0.0
                else:
                    result[zone_id] = 0.0
        return result
