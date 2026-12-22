import json

import numpy as np
import pandas as pd
import pytest

from deepgravity.geocode import PlaceCandidate
from deepgravity.pipeline import InputError, run_prediction

CANNED_ELEMENTS = [
    {"type": "node", "id": 10, "lat": 30.245, "lon": 120.155, "tags": {"amenity": "cafe"}},
    {"type": "node", "id": 11, "lat": 30.246, "lon": 120.156, "tags": {"amenity": "school"}},
    {"type": "node", "id": 12, "lat": 30.247, "lon": 120.157, "tags": {"highway": "bus_stop"}},
    {
        "type": "way",
        "id": 20,
        "tags": {"highway": "primary"},
        "geometry": [{"lat": 30.24, "lon": 120.15}, {"lat": 30.24, "lon": 120.16}],
    },
    {
        "type": "way",
        "id": 21,
        "tags": {"landuse": "residential"},
        "geometry": [
            {"lat": 30.243, "lon": 120.153},
            {"lat": 30.243, "lon": 120.157},
            {"lat": 30.247, "lon": 120.157},
            {"lat": 30.247, "lon": 120.153},
            {"lat": 30.243, "lon": 120.153},
        ],
    },
]

RELATION_ELEMENT = {
    "type": "relation",
    "id": 3221112,
    "tags": {
        "name": "杭州市",
        "name:en": "Hangzhou City",
        "admin_level": "5",
        "boundary": "administrative",
    },
    "members": [
        {
            "type": "way",
            "ref": 1,
            "role": "outer",
            "geometry": [
                {"lat": 30.23, "lon": 120.14},
                {"lat": 30.23, "lon": 120.17},
                {"lat": 30.26, "lon": 120.17},
                {"lat": 30.26, "lon": 120.14},
                {"lat": 30.23, "lon": 120.14},
            ],
        }
    ],
}


class FakeOverpass:
    def __init__(self, elements=None, with_boundary: bool = False) -> None:
        self.elements = elements if elements is not None else CANNED_ELEMENTS
        self.with_boundary = with_boundary
        self.queries: list[str] = []

    def query(self, ql: str, *, retries: int = 1) -> dict:
        self.queries.append(ql)
        if self.with_boundary and "out tags center" in ql:
            return {
                "elements": [
                    {
                        "type": "relation",
                        "id": 3221112,
                        "tags": RELATION_ELEMENT["tags"],
                        "center": {"lat": 30.245, "lon": 120.155},
                    }
                ]
            }
        if self.with_boundary and "rel(3221112)" in ql:
            return {"elements": [RELATION_ELEMENT]}
        return {"elements": self.elements}

    def close(self) -> None:
        pass


class FakePopulation:
    def __init__(self, population: float = 1234.5) -> None:
        self.population = population
        self.calls: list[tuple[int, int]] = []

    def batch_population(self, zones, year: int) -> dict[str, float]:
        self.calls.append((len(zones), year))
        return {zone.zone_id: self.population for zone in zones}

    def close(self) -> None:
        pass


class FakeGeocoder:
    def __init__(self, candidates: list[PlaceCandidate]) -> None:
        self.candidates = candidates
        self.closed = False

    def search(self, query: str, *, country_code=None, limit: int = 5):
        return self.candidates

    def close(self) -> None:
        self.closed = True


def test_run_prediction_bbox_end_to_end(tmp_path):
    out_dir = tmp_path / "out"
    overpass = FakeOverpass()
    population = FakePopulation()
    result = run_prediction(
        bbox=(120.15, 30.24, 120.16, 30.25),
        target_zones=9,
        out_dir=out_dir,
        overpass=overpass,
        population_client=population,
        osm_tile_deg=1.0,
        top_n=2,
        seed=7,
    )
    summary = result.summary
    zone_count = summary["zones"]["count"]
    assert zone_count >= 4
    frame = pd.read_csv(result.probabilities_csv)
    assert len(frame) == zone_count * zone_count
    assert list(frame.columns) == [
        "tile",
        "origin",
        "origin_name",
        "destination",
        "destination_name",
        "probability",
        "rank_within_origin",
    ]
    sums = frame.groupby("origin")["probability"].sum()
    assert np.allclose(sums.to_numpy(), 1.0, atol=1e-5)
    assert (frame["probability"] >= 0).all()
    assert set(frame["rank_within_origin"]) <= set(range(1, zone_count + 1))

    zones_data = json.loads(result.zones_geojson.read_text(encoding="utf-8"))
    assert zones_data["type"] == "FeatureCollection"
    assert len(zones_data["features"]) == zone_count
    properties = zones_data["features"][0]["properties"]
    assert {"oa_ID", "name", "population", "area_km2", "centroid_lon", "centroid_lat"} <= set(
        properties
    )
    assert "food_point" in properties and "main_road_line" in properties

    features_frame = pd.read_csv(out_dir / "features_named.csv")
    assert features_frame["food_point"].sum() == 1.0
    assert features_frame["education_point"].sum() == 1.0
    assert features_frame["transport_point"].sum() == 1.0
    assert features_frame["main_road_line"].sum() > 0.0
    assert features_frame["residential_landuse"].sum() > 0.0

    population_frame = pd.read_csv(out_dir / "population.csv")
    assert len(population_frame) == zone_count
    assert population_frame["population"].sum() == pytest.approx(1234.5 * zone_count)

    assert summary["status"] == "ok"
    assert summary["boundary"]["source"] == "bbox"
    assert summary["input"]["bbox"] == [120.15, 30.24, 120.16, 30.25]
    assert summary["population"]["total"] == pytest.approx(1234.5 * zone_count)
    assert summary["od"]["rows"] == zone_count * zone_count
    assert summary["od"]["probability_sum_min_by_origin"] == pytest.approx(1.0, abs=1e-5)
    assert summary["model"]["input_width"] == 39
    assert summary["model"]["checkpoint"] == "model_DG_new_york.pt"
    assert len(summary["model"]["checkpoint_sha256"]) == 64
    assert summary["osm_features"]["tiles"] == 1
    assert summary["osm_features"]["queries"] == 5
    assert summary["osm_features"]["nodes"] == 3
    assert summary["osm_features"]["roads"] == 1
    assert summary["osm_features"]["areas"] == 1

    assert len(result.plot_paths) == 4
    for path in result.plot_paths:
        assert path.exists()
        assert path.stat().st_size > 5000
    assert result.summary_json.exists()
    assert json.loads(result.summary_json.read_text(encoding="utf-8"))["status"] == "ok"

    notes = " ".join(summary["notes"])
    assert "not calibrated local flow counts" in notes
    assert "square grid clipped" in notes
    assert population.calls == [(zone_count, 2020)]
    assert len(overpass.queries) == 5
    assert "citation" in summary and "model" in summary["citation"]


def test_run_prediction_city_with_boundary_relation(tmp_path):
    candidate = PlaceCandidate(
        index=1,
        name="Hangzhou",
        display_name="Hangzhou, Zhejiang, China",
        country_code="CN",
        lat=30.245,
        lon=120.155,
    )
    geocoder = FakeGeocoder([candidate])
    overpass = FakeOverpass(with_boundary=True)
    result = run_prediction(
        city="Hangzhou",
        country="CN",
        target_zones=9,
        out_dir=tmp_path / "city",
        geocoder=geocoder,
        overpass=overpass,
        population_client=FakePopulation(),
        osm_tile_deg=1.0,
        top_n=2,
    )
    boundary = result.summary["boundary"]
    assert boundary["source"] == "overpass_admin"
    assert boundary["osm_id"] == 3221112
    assert boundary["admin_level"] == 5
    assert boundary["display_name"] == "Hangzhou City"
    assert boundary["geocoder"]["display_name"] == "Hangzhou, Zhejiang, China"
    assert not geocoder.closed  # caller-owned dependency is not closed
    assert len(result.dataframe) == result.summary["zones"]["count"] ** 2
    assert any("geocoded 'Hangzhou'" in note for note in result.summary["notes"])


def test_run_prediction_city_falls_back_to_box_when_no_boundary(tmp_path):
    candidate = PlaceCandidate(
        index=1,
        name="Nowhere",
        display_name="Nowhere, Somewhere",
        country_code="XX",
        lat=30.245,
        lon=120.155,
    )
    result = run_prediction(
        city="Nowhere",
        out_dir=tmp_path / "fallback",
        geocoder=FakeGeocoder([candidate]),
        overpass=FakeOverpass(with_boundary=False),
        population_client=FakePopulation(),
        osm_tile_deg=1.0,
    )
    assert result.summary["boundary"]["source"] == "point_fallback_bbox"
    assert any("no administrative boundary" in note for note in result.summary["notes"])


def test_run_prediction_auto_selects_top_candidate(tmp_path):
    candidates = [
        PlaceCandidate(
            index=1,
            name="Springfield",
            display_name="Springfield, Illinois",
            country_code="US",
            lat=39.80,
            lon=-89.65,
            osm_value="city",
        ),
        PlaceCandidate(
            index=2,
            name="Springfield",
            display_name="Springfield, Missouri",
            country_code="US",
            lat=37.20,
            lon=-93.29,
            osm_value="city",
        ),
    ]
    result = run_prediction(
        city="Springfield",
        target_zones=4,
        out_dir=tmp_path / "auto",
        geocoder=FakeGeocoder(candidates),
        overpass=FakeOverpass(with_boundary=False),
        population_client=FakePopulation(),
        osm_tile_deg=1.0,
        top_n=1,
    )
    geocoder_info = result.summary["boundary"]["geocoder"]
    assert geocoder_info["display_name"] == "Springfield, Illinois"
    assert geocoder_info["candidate_index"] == 1
    assert geocoder_info["candidate_count"] == 2
    notes = " ".join(result.summary["notes"])
    assert "auto-selected candidate 1 of 2" in notes
    assert "Springfield, Missouri" in notes


def test_run_prediction_input_validation(tmp_path):
    with pytest.raises(InputError):
        run_prediction(out_dir=tmp_path)
    with pytest.raises(InputError):
        run_prediction(city="X", bbox=(0, 0, 1, 1), out_dir=tmp_path)
    with pytest.raises(InputError):
        run_prediction(bbox=(0, 0, 1, 1), year=2031, out_dir=tmp_path)
    with pytest.raises(InputError):
        run_prediction(bbox=(0, 0, 1, 1), top_n=0, out_dir=tmp_path)
    with pytest.raises(InputError):
        run_prediction(bbox=(0, 0, 1, 1), out_dir=tmp_path, osm_pbf=tmp_path / "missing.osm.pbf")


def test_run_prediction_invalid_origin(tmp_path):
    with pytest.raises(ValueError):
        run_prediction(
            bbox=(120.15, 30.24, 120.16, 30.25),
            target_zones=4,
            out_dir=tmp_path / "bad",
            overpass=FakeOverpass(),
            population_client=FakePopulation(),
            osm_tile_deg=1.0,
            origin="NOPE",
        )
