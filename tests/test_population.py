import json

import httpx
import pytest
from shapely.geometry import box

from deepgravity.areas import Zone
from deepgravity.population import PopulationError, WorldPopClient


def make_zones(count: int) -> list[Zone]:
    return [
        Zone(
            zone_id=f"Z{index + 1:04d}",
            name=f"Z{index + 1:04d}",
            geometry=box(index * 0.01, 0.0, (index + 1) * 0.01, 0.01),
            area_m2=1_000_000.0,
            centroid_lon=index * 0.01 + 0.005,
            centroid_lat=0.005,
        )
        for index in range(count)
    ]


def test_batch_population_maps_ids():
    requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v3/batch"
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "data_year": 2020,
                "features": [
                    {"id": "Z0002", "total_population": 20.0},
                    {"id": "Z0001", "total_population": 10.0},
                ],
            },
        )

    client = WorldPopClient(
        base_url="https://api.worldpop.org/v3",
        transport=httpx.MockTransport(handler),
    )
    zones = make_zones(2)
    result = client.batch_population(zones, 2020)
    client.close()
    assert result == {"Z0001": 10.0, "Z0002": 20.0}
    assert len(requests) == 1
    body = requests[0]
    assert body["year"] == 2020
    collection = body["features"]
    assert collection["type"] == "FeatureCollection"
    assert [feature["id"] for feature in collection["features"]] == ["Z0001", "Z0002"]
    assert collection["features"][0]["geometry"]["type"] == "Polygon"


def test_batch_population_chunks_by_feature_count():
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        features = [
            {"id": feature["id"], "total_population": 5.0}
            for feature in body["features"]["features"]
        ]
        return httpx.Response(200, json={"data_year": 2020, "features": features})

    client = WorldPopClient(
        transport=httpx.MockTransport(handler),
        max_chunk_features=2,
    )
    zones = make_zones(5)
    result = client.batch_population(zones, 2020)
    client.close()
    assert len(bodies) == 3
    chunk_sizes = [len(body["features"]["features"]) for body in bodies]
    assert chunk_sizes == [2, 2, 1]
    assert result == {zone.zone_id: 5.0 for zone in zones}


def test_batch_population_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(422, json={"error": "validation_error", "message": "bad polygons"})

    client = WorldPopClient(transport=httpx.MockTransport(handler))
    with pytest.raises(PopulationError) as excinfo:
        client.batch_population(make_zones(1), 2020)
    client.close()
    assert "validation_error" in str(excinfo.value)
    assert "bad polygons" in str(excinfo.value)


def test_batch_population_retries_short_429():
    slept: list[float] = []
    state = {"calls": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        state["calls"] += 1
        if state["calls"] == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": "2"},
                json={"error": "minute_limit_exceeded", "message": "wait"},
            )
        return httpx.Response(
            200, json={"data_year": 2020, "features": [{"id": "Z0001", "total_population": 7.0}]}
        )

    client = WorldPopClient(transport=httpx.MockTransport(handler), sleep=slept.append)
    result = client.batch_population(make_zones(1), 2020)
    client.close()
    assert result == {"Z0001": 7.0}
    assert slept == [2.0]
    assert state["calls"] == 2
