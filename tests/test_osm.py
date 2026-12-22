import pytest
from shapely.geometry import box

from deepgravity.areas import Zone
from deepgravity.osm import (
    FeatureBuilder,
    compute_features_from_pbf,
    compute_features_overpass,
    facility_categories,
    feature_queries_for_bbox,
)


def make_zone(zone_id: str, x0: float, y0: float, x1: float, y1: float, area_m2: float):
    return Zone(
        zone_id=zone_id,
        name=zone_id,
        geometry=box(x0, y0, x1, y1),
        area_m2=area_m2,
        centroid_lon=(x0 + x1) / 2.0,
        centroid_lat=(y0 + y1) / 2.0,
    )


def two_zones():
    return [
        make_zone("Z0001", 0.0, 0.0, 1.0, 1.0, 1000.0),
        make_zone("Z0002", 1.0, 0.0, 2.0, 1.0, 1000.0),
    ]


def test_facility_categories():
    assert facility_categories({"amenity": "cafe"}) == {"food"}
    assert facility_categories({"shop": "bakery"}) == {"food", "retail"}
    assert facility_categories({"shop": "supermarket"}) == {"retail"}
    assert facility_categories({"shop": "vacant"}) == set()
    assert facility_categories({"amenity": "hospital"}) == {"health"}
    assert facility_categories({"healthcare": "centre"}) == {"health"}
    assert facility_categories({"amenity": "school"}) == {"education"}
    assert facility_categories({"highway": "bus_stop"}) == {"transport"}
    assert facility_categories({"railway": "station"}) == {"transport"}
    assert facility_categories({"amenity": "marketplace"}) == {"retail"}
    assert facility_categories({"building": "retail"}) == {"retail"}
    assert facility_categories({"name": "nothing"}) == set()


def test_feature_builder_nodes_roads_areas():
    zones = two_zones()
    builder = FeatureBuilder(zones)
    builder.add_node({"amenity": "cafe"}, 0.5, 0.5, key=("node", 1))
    builder.add_node({"amenity": "cafe"}, 0.5, 0.5, key=("node", 1))  # duplicate ignored
    builder.add_node({"amenity": "cafe"}, 9.0, 9.0, key=("node", 2))  # outside zones
    builder.add_node({"shop": "supermarket"}, 1.5, 0.5, key=("node", 3))
    builder.add_node({"highway": "bus_stop"}, 0.5, 0.5, key=("node", 4))
    builder.add_node({"amenity": "hospital"}, 0.5, 0.5, key=("node", 5))
    builder.add_node({"amenity": "school"}, 0.5, 0.5, key=("node", 6))
    builder.add_road({"highway": "primary"}, [(0.0, 0.0), (1.0, 0.0)], key=("road", "w1"))
    builder.add_road({"highway": "residential"}, [(0.0, 0.5), (1.0, 0.5)], key=("road", "w2"))
    builder.add_road({"highway": "service"}, [(0.0, 0.25), (1.0, 0.25)], key=("road", "w3"))
    builder.add_road({"highway": "construction"}, [(0.0, 0.1), (1.0, 0.1)], key=("road", "w4"))
    builder.add_area(
        {"landuse": "residential"},
        box(0.25, 0.25, 0.75, 0.75),
        key=("area", "way", 9),
    )
    builder.add_area({"natural": "wood"}, box(0.25, 0.25, 0.75, 0.75), key=("area", "way", 10))
    builder.add_area({"amenity": "school"}, box(0.1, 0.1, 0.2, 0.2), key=("area", "way", 11))

    first = builder.values[0]
    second = builder.values[1]
    assert first[1] == 1.0  # food_point
    assert first[3] == 1.0  # health_point
    assert first[12] == 0.0
    assert second[9 + 3] == 1.0  # retail_point in Z0002
    assert first[16] == 1.0  # transport_point
    assert first[14] == 1.0  # education_point
    assert first[6] == pytest.approx(1.0 / 1000.0)  # main road length / area
    assert first[10] == pytest.approx(1.0 / 1000.0)  # residential road
    assert first[8] == pytest.approx(1.0 / 1000.0)  # other road
    assert first[9] == pytest.approx(0.25 / 1000.0)  # residential landuse
    assert first[7] == pytest.approx(0.25 / 1000.0)  # natural landuse
    assert first[15] == 1.0  # education_polygon
    assert builder.stats == {"nodes": 5, "roads": 3, "areas": 3, "geometry_errors": 0}


def test_feature_builder_overpass_elements_and_dedupe():
    zones = two_zones()
    elements = [
        {"type": "node", "id": 10, "lat": 0.5, "lon": 0.5, "tags": {"amenity": "cafe"}},
        {
            "type": "way",
            "id": 20,
            "tags": {"highway": "primary"},
            "geometry": [{"lat": 0.0, "lon": 0.0}, {"lat": 0.0, "lon": 1.0}],
        },
        {
            "type": "way",
            "id": 21,
            "tags": {"landuse": "residential"},
            "geometry": [
                {"lat": 0.25, "lon": 0.25},
                {"lat": 0.25, "lon": 0.75},
                {"lat": 0.75, "lon": 0.75},
                {"lat": 0.75, "lon": 0.25},
                {"lat": 0.25, "lon": 0.25},
            ],
        },
        {
            "type": "relation",
            "id": 30,
            "tags": {"landuse": "forest", "type": "multipolygon"},
            "members": [
                {
                    "type": "way",
                    "ref": 31,
                    "role": "outer",
                    "geometry": [
                        {"lat": 0.25, "lon": 0.25},
                        {"lat": 0.25, "lon": 0.75},
                        {"lat": 0.75, "lon": 0.75},
                        {"lat": 0.75, "lon": 0.25},
                        {"lat": 0.25, "lon": 0.25},
                    ],
                }
            ],
        },
    ]
    builder = FeatureBuilder(zones)
    for _ in range(2):  # duplicate delivery must not double count
        for element in elements:
            builder.add_element(element)
    first = builder.values[0]
    assert first[1] == 1.0
    assert first[6] == pytest.approx(1.0 / 1000.0)
    assert first[9] == pytest.approx(0.25 / 1000.0)
    assert first[7] == pytest.approx(0.25 / 1000.0)
    assert builder.stats["nodes"] == 1
    assert builder.stats["roads"] == 1
    assert builder.stats["areas"] == 2


def test_feature_queries_bbox_cover_categories_and_shop_filter():
    queries = feature_queries_for_bbox((120.15, 30.24, 120.16, 30.25))
    assert len(queries) == 5
    joined = "\n".join(queries)
    assert "30.24,120.15,30.25,120.16" in joined
    assert 'node["shop"]["shop"!~"^(no|vacant)$"]' in joined
    assert 'way["shop"]["shop"!~"^(no|vacant)$"]' in joined
    # a bare negated regex would match every element: every shop filter needs the existence tag
    assert 'node["shop"!~' not in joined
    assert 'way["shop"!~' not in joined
    assert 'relation["shop"!~' not in joined
    assert 'way["highway"]' in joined
    assert 'node["amenity"~' in joined
    assert 'relation["landuse"~' in joined
    assert 'way["building"~' in joined


class FakeOverpass:
    def __init__(self):
        self.queries: list[str] = []

    def close(self) -> None:
        pass

    def query(self, ql: str, *, retries: int = 1):
        self.queries.append(ql)
        return {
            "elements": [
                {"type": "node", "id": 10, "lat": 0.5, "lon": 0.5, "tags": {"amenity": "cafe"}},
                {
                    "type": "way",
                    "id": 20,
                    "tags": {"highway": "primary"},
                    "geometry": [{"lat": 0.0, "lon": 0.0}, {"lat": 0.0, "lon": 1.0}],
                },
            ]
        }


def test_compute_features_overpass_single_tile():
    zones = two_zones()
    fake = FakeOverpass()
    features, stats = compute_features_overpass(zones, (0.0, 0.0, 2.0, 1.0), fake, tile_deg=5.0)
    assert len(fake.queries) == 5
    assert stats["tiles"] == 1
    assert stats["queries"] == 5
    assert stats["nodes"] == 1
    assert stats["roads"] == 1
    assert features["Z0001"][1] == 1.0
    assert features["Z0001"][6] == pytest.approx(1.0 / 1000.0)
    assert len(features["Z0002"]) == 18


def test_compute_features_overpass_tiles():
    zones = two_zones()
    fake = FakeOverpass()
    features, stats = compute_features_overpass(zones, (0.0, 0.0, 2.0, 1.0), fake, tile_deg=1.0)
    assert stats["tiles"] == 2
    assert stats["queries"] == 10
    assert features["Z0001"][1] == 1.0


def test_compute_features_from_pbf_missing_file():
    with pytest.raises(RuntimeError):
        compute_features_from_pbf(two_zones(), "/nonexistent/file.osm.pbf")


def test_compute_features_from_pbf_toy_file(tmp_path):
    import osmium

    path = tmp_path / "toy.osm.pbf"
    writer = osmium.SimpleWriter(str(path))

    def add_node(node_id: int, lon: float, lat: float, tags: dict | None = None) -> None:
        writer.add_node(
            osmium.osm.mutable.Node(
                id=node_id,
                location=osmium.osm.Location(lon, lat),
                tags=tags or {},
            )
        )

    add_node(1, 0.5, 0.5, {"amenity": "cafe"})
    add_node(2, 0.25, 0.25)
    add_node(3, 0.75, 0.25)
    add_node(4, 0.75, 0.75)
    add_node(5, 0.25, 0.75)
    add_node(6, 0.0, 0.0)
    add_node(7, 1.0, 0.0)
    writer.add_way(
        osmium.osm.mutable.Way(id=20, nodes=[2, 3, 4, 5, 2], tags={"landuse": "residential"})
    )
    writer.add_way(osmium.osm.mutable.Way(id=21, nodes=[6, 7], tags={"highway": "primary"}))
    writer.close()

    features, stats = compute_features_from_pbf(two_zones(), path)
    assert stats["nodes"] == 1
    assert stats["roads"] == 1
    assert stats["areas"] == 1
    assert stats["source"] == "pbf"
    assert features["Z0001"][1] == 1.0  # food_point
    assert features["Z0001"][6] == pytest.approx(1.0 / 1000.0)  # main_road_line
    assert features["Z0001"][9] == pytest.approx(0.25 / 1000.0)  # residential_landuse


def test_compute_features_overpass_uses_disk_cache(tmp_path):
    zones = two_zones()
    cache_dir = tmp_path / "osm_cache"
    first = FakeOverpass()
    features_a, _ = compute_features_overpass(
        zones, (0.0, 0.0, 2.0, 1.0), first, tile_deg=5.0, cache_dir=cache_dir
    )
    assert len(first.queries) == 5
    assert len(list(cache_dir.glob("*.json"))) == 5

    second = FakeOverpass()
    features_b, stats = compute_features_overpass(
        zones, (0.0, 0.0, 2.0, 1.0), second, tile_deg=5.0, cache_dir=cache_dir
    )
    assert second.queries == []  # all five responses served from disk
    assert features_b == features_a
    assert stats["queries"] == 5
