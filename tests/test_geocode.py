import httpx
import pytest

from deepgravity.geocode import (
    CityNotFoundError,
    GeocodeError,
    PhotonGeocoder,
    select_candidate,
)


def feature(name: str, country_code: str, lat: float, lon: float) -> dict:
    return {
        "type": "Feature",
        "properties": {
            "osm_type": "N",
            "osm_id": 123,
            "osm_key": "place",
            "osm_value": "city",
            "name": name,
            "city": "Hangzhou",
            "state": "Zhejiang",
            "country": "China",
            "countrycode": country_code,
        },
        "geometry": {"type": "Point", "coordinates": [lon, lat]},
    }


def test_photon_search_sends_english_query_and_parses():
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "type": "FeatureCollection",
                "features": [
                    feature("Hangzhou", "CN", 30.25, 120.20),
                    feature("Hangzhou", "US", 39.0, -95.0),
                ],
            },
        )

    geocoder = PhotonGeocoder(
        transport=httpx.MockTransport(handler),
        min_interval=0,
    )
    candidates = geocoder.search("Hangzhou", country_code="CN", limit=5)
    geocoder.close()
    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.name == "Hangzhou"
    assert candidate.country_code == "CN"
    assert candidate.lat == pytest.approx(30.25)
    assert candidate.lon == pytest.approx(120.20)
    assert candidate.index == 1
    assert candidate.osm_value == "city"
    params = requests[0].url.params
    assert params["q"] == "Hangzhou"
    assert params["lang"] == "en"
    assert params["osm_tag"] == "place"
    assert "layer" not in params


def test_photon_search_http_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="down")

    geocoder = PhotonGeocoder(transport=httpx.MockTransport(handler), min_interval=0)
    with pytest.raises(GeocodeError):
        geocoder.search("Hangzhou")
    geocoder.close()


def test_select_candidate_rules():
    from dataclasses import replace

    from deepgravity.geocode import _candidate_from_photon

    def candidate(name: str, osm_value: str, index: int, country: str = "CN"):
        base = feature(name, country, 30.25, 120.20)
        base["properties"]["osm_value"] = osm_value
        return _candidate_from_photon(base, index)

    first = candidate("Hangzhou", "city", 1)
    second = candidate("Hangzhou", "city", 2)
    town = candidate("Yiwu", "town", 1)
    city = candidate("Yiwu", "city", 4)
    county = candidate("Yiwu", "county", 2)
    partial = candidate("Hangzhou City", "city", 1)

    assert select_candidate([first], "Hangzhou") is first
    assert select_candidate([second, first], "Hangzhou", pick=1) is second
    # several same-name cities: highest-ranked (lowest index) wins automatically
    assert select_candidate([first, second], "Hangzhou") is first
    # settlement class beats a town/village/county even if ranked earlier
    assert select_candidate([town, county, city], "Yiwu") is city
    # an exact name match beats a partial match
    assert select_candidate([partial, first], "Hangzhou") is first
    with pytest.raises(CityNotFoundError):
        select_candidate([], "Nowhere")
    with pytest.raises(ValueError):
        select_candidate([first], "Hangzhou", pick=2)
    assert select_candidate([replace(partial, osm_value="city")], "Hangzhou") is not None
