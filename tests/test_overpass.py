import json

import httpx
import pytest
from shapely.geometry import Polygon

from deepgravity.overpass import (
    OverpassClient,
    OverpassError,
    default_urls,
    line_from_way,
    polygon_from_relation,
    polygon_from_way,
    regional_url_for,
)


def test_overpass_client_failover():
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if "first" in request.url.host:
            return httpx.Response(502, text="bad gateway")
        return httpx.Response(200, json={"elements": []})

    client = OverpassClient(
        urls=["https://first.example/api", "https://second.example/api"],
        transport=httpx.MockTransport(handler),
        sleep=lambda _: None,
    )
    assert client.query("[out:json];out;") == {"elements": []}
    assert any("first.example" in url for url in calls)
    assert any("second.example" in url for url in calls)
    calls.clear()
    client.query("[out:json];out;")
    assert all("second.example" in url for url in calls)
    client.close()


def test_overpass_client_rejects_error_payloads():
    responses = iter(
        [
            httpx.Response(200, text="<html>error</html>"),
            httpx.Response(200, json={"elements": [], "remark": "runtime error: timeout"}),
            httpx.Response(200, json={"elements": [{"type": "node", "id": 1}]}),
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return next(responses)

    client = OverpassClient(
        urls=["https://only.example/api"],
        transport=httpx.MockTransport(handler),
        sleep=lambda _: None,
    )
    assert client.query("[out:json];out;", retries=2)["elements"] == [{"type": "node", "id": 1}]
    client.close()


def test_overpass_client_raises_when_all_fail():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="nope")

    client = OverpassClient(
        urls=["https://a.example/api", "https://b.example/api"],
        transport=httpx.MockTransport(handler),
        sleep=lambda _: None,
    )
    with pytest.raises(OverpassError):
        client.query("[out:json];out;")
    client.close()


def test_line_and_polygon_from_way():
    way = {
        "type": "way",
        "id": 1,
        "geometry": [
            {"lat": 0.0, "lon": 0.0},
            {"lat": 0.0, "lon": 1.0},
            {"lat": 1.0, "lon": 1.0},
            {"lat": 1.0, "lon": 0.0},
            {"lat": 0.0, "lon": 0.0},
        ],
    }
    line = line_from_way(way)
    assert line is not None
    assert line.length == pytest.approx(4.0)
    polygon = polygon_from_way(way)
    assert isinstance(polygon, Polygon)
    assert polygon.area == pytest.approx(1.0)
    unclosed = {**way, "geometry": way["geometry"][:4]}
    unclosed_polygon = polygon_from_way(unclosed)
    assert unclosed_polygon is not None
    assert unclosed_polygon.area == pytest.approx(1.0)
    assert polygon_from_way({"geometry": []}) is None


def test_polygon_from_relation_assembles_split_ring_and_hole():
    outer_a = [{"lat": 0.0, "lon": 0.0}, {"lat": 0.0, "lon": 2.0}]
    outer_b = [{"lat": 0.0, "lon": 2.0}, {"lat": 2.0, "lon": 2.0}, {"lat": 2.0, "lon": 0.0}]
    outer_c = [{"lat": 2.0, "lon": 0.0}, {"lat": 0.0, "lon": 0.0}]
    inner = [
        {"lat": 0.5, "lon": 0.5},
        {"lat": 0.5, "lon": 1.0},
        {"lat": 1.0, "lon": 1.0},
        {"lat": 1.0, "lon": 0.5},
        {"lat": 0.5, "lon": 0.5},
    ]
    relation = {
        "type": "relation",
        "id": 9,
        "members": [
            {"type": "way", "ref": 1, "role": "outer", "geometry": outer_a},
            {"type": "way", "ref": 2, "role": "outer", "geometry": outer_b},
            {"type": "way", "ref": 3, "role": "outer", "geometry": outer_c},
            {"type": "way", "ref": 4, "role": "inner", "geometry": inner},
            {"type": "node", "ref": 5, "role": "admin_centre"},
        ],
    }
    polygon = polygon_from_relation(relation)
    assert polygon is not None
    assert polygon.area == pytest.approx(4.0 - 0.25)
    assert polygon_from_relation({"members": []}) is None


def test_overpass_payload_json_serialisable():
    # sanity guard for the helper responses used in tests
    json.dumps({"elements": []})


def test_regional_overpass_endpoint_selection(monkeypatch):
    monkeypatch.delenv("OVERPASS_URLS", raising=False)
    assert regional_url_for(29.3, 120.07) == "https://ovp.dresel.systems/api-as/interpreter"
    assert regional_url_for(48.85, 2.35) == "https://ovp.dresel.systems/api/interpreter"
    assert regional_url_for(40.7, -74.0) == "https://ovp.dresel.systems/api-na/interpreter"
    assert regional_url_for(-70.0, 0.0) is None  # outside all regional boxes

    asia = default_urls(lat=29.3, lon=120.07)
    assert asia[0] == "https://ovp.dresel.systems/api-as/interpreter"
    assert "https://overpass-api.de/api/interpreter" in asia

    plain = default_urls()
    assert all(not url.startswith("https://ovp.dresel.systems") for url in plain)


def test_overpass_urls_env_override(monkeypatch):
    monkeypatch.setenv("OVERPASS_URLS", "https://one.example/api, https://two.example/api")
    assert default_urls(lat=29.3, lon=120.07) == [
        "https://one.example/api",
        "https://two.example/api",
    ]
    client = OverpassClient(sleep=lambda _: None)
    assert client.urls == ["https://one.example/api", "https://two.example/api"]
    client.close()
