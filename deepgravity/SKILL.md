---
name: deepgravity
description: "Use when the user asks to predict or model mobility flows, commuting/travel probabilities, or origin-destination (OD) flows between zones of a city or bounding box with DeepGravity. Builds the zone grid, fetches WorldPop population and OpenStreetMap features, runs the shipped New York checkpoint, and writes a probability CSV plus map/flow plots."
license: MIT
metadata:
  version: "0.1"
  author: "QHS2020"
  maintainer: "QHS2020"
  copyright: "Copyright (c) 2026 QHS2020"
---

# DeepGravity

Predict destination probabilities for a city or a lon/lat bounding box with the
DeepGravity neural network (New York checkpoint). The input is only a city name
or a bounding box: the CLI resolves the target area, builds zones, fetches
WorldPop population and OSM data, computes the 18-dimensional zone features,
runs the checkpoint, and writes a probability CSV, GeoJSON, summary and four
plots.

**Predictions are transfer probabilities from the New York-trained checkpoint,
not calibrated local flow counts.** Always tell the user this.

## How to run

The repository root is the parent of this `deepgravity/` folder.

```bash
uv sync        # first run only; installs dependencies (CPU torch)
uv run deepgravity --help
```

From another directory: `uv run --project <repository-root> deepgravity ...`.
If the environment is already created, `uv run --no-sync deepgravity ...`
skips dependency syncing. If `deepgravity` is already installed on PATH, call
it directly.

## Commands

Run from the repository root:

```bash
# a city: geocoded -> OSM administrative boundary -> clipped grid zones
uv run deepgravity predict --city "Hangzhou" --country CN --year 2020 --zones 150 --out hangzhou_out

# a bounding box (west south east north)
uv run deepgravity predict --bbox 120.15 30.24 120.16 30.25 --zones 9 --out demo_out

# large city/region: use a local .osm.pbf extract instead of the Overpass API
uv run deepgravity predict --city "Hangzhou" --country CN --osm-pbf zhejiang-latest.osm.pbf --out hangzhou_out
```

Options:

- `--zones N` (default 150): target number of grid cells covering the area;
  `--cell-km K` sets the cell side instead.
- `--year Y` (default 2020): WorldPop population year (2015-2030).
- `--country CC`, `--pick N`: constrain / disambiguate city geocoding.
- `--origin ZONE_ID`: origin used in the map/flow plots (default: most populated zone).
- `--top-n N` (default 10): destinations highlighted in the plots.
- `--osm-pbf PATH`: parse a local OSM PBF with pyosmium instead of Overpass
  (recommended for large cities; Overpass is slow over large areas).
- `--osm-tile-deg DEG` (default 0.15): Overpass query tile size (larger = fewer requests for city-sized areas).
- `--max-zones N` (default 800): refuse larger grids (N² probabilities).
- `--out DIR` (default `deepgravity_output`): output directory.

## Pipeline

1. **Resolve the target.** `--bbox` is used directly. `--city` is geocoded with
   Photon (`lang=en`, `osm_tag=place`) and matched to an OSM
   `boundary=administrative` relation (preferring exact name matches and admin
   levels 5-10). When several places share the name (e.g. Yiwu in Zhejiang,
   Xinjiang, Yunnan), the top-ranked exact-name settlement is chosen
   automatically and the alternatives are listed in `summary.json` notes; use
   `--pick N` to override. If no boundary is found, an ~11 km box around the
   geocoded point is used and noted in `summary.json`; pass `--bbox` for a
   controlled extent.
2. **Build zones.** A square grid (about `--zones` cells) clipped to the
   boundary/bbox; cells with less than 10% of their area inside are dropped.
   Zone IDs are `Z0001...`.
3. **Fetch population.** WorldPop API v3 `POST /batch` polygon totals per zone
   for `--year`. Zero-population zones are floored at 1e-6 inside `log(pop)`.
4. **Fetch OSM and build the 18 features per zone** (same recipe as the
   reference Hangzhou preparation: land-use area and road length in WGS84
   degrees divided by zone area in m²; POI and facility polygon counts raw).
   Overpass queries run per `--osm-tile-deg` tile with mirror failover (a regional
   Geofabrik-backed endpoint is preferred when the target lies in its region, then
   the global mirrors; `OVERPASS_URLS` overrides) and
   per-query disk caching (`$XDG_CACHE_HOME/deepgravity/osm`, override with
   `DEEPGRAVITY_OSM_CACHE`), so an interrupted run resumes where it stopped;
   `--osm-pbf` parses a local extract with pyosmium instead.
5. **Run the checkpoint.** 39 inputs per OD pair =
   `[log(pop_origin), 18 features_origin, log(pop_destination), 18 features_destination, distance]`.
   The distance uses the reference implementation's exact convention (centroids
   are `[lon, lat]` but the original `earth_distance` treats them as `(lat, lng)`);
   do not "fix" it or predictions will not match the checkpoint's training scale.
6. **Softmax over destinations** for each origin, so probabilities sum to 1 per
   origin.

## Outputs (in `--out`)

- `probabilities.csv` - `tile, origin, origin_name, destination, destination_name, probability, rank_within_origin` (one row per OD pair).
- `zones.geojson` - zones with `population`, `area_km2`, centroid and the 18 named features.
- `population.csv`, `features_named.csv` - per-zone inputs.
- `summary.json` - boundary source, zone/population/OSM stats, checkpoint SHA-256, probability sums, citations, notes.
- `population.png` - zone population choropleth (log colour scale).
- `origin_probabilities.png` - destination probabilities from the plot origin with top-N numbered markers and a zoomed panel.
- `od_flows.png` - top-N links from the origin, line width proportional to probability.
- `probability_heatmap.png` - log10 probability matrix.

## Presenting results

- Report that these are **destination probabilities** (sum to 1 per origin) from
  the New York-trained DeepGravity checkpoint, **not** observed or calibrated
  flow counts.
- Mention the zone definition (a clipped ~grid, N zones) and the boundary
  source (`summary.json` -> `boundary.source`).
- Include the citations: Simini et al. 2021 (DeepGravity); WorldPop (CC BY 4.0,
  DOI 10.5258/SOTON/WP00839); © OpenStreetMap contributors (ODbL).
- Note that population is modelled WorldPop data, not a census.

## Limits and gotchas

- The Overpass API is public and rate-limited; large areas are slow (minutes to
  hours). For large cities use `--osm-pbf` with a regional extract, or `--bbox`
  a smaller area. Overpass mirrors are tried automatically; set `OVERPASS_URLS`
  (comma-separated) to override.
- WorldPop `/batch` accepts up to 1000 polygons per request (the CLI chunks
  automatically); anonymous limits are about 1000 requests/day.
  `WORLDPOP_API_KEY` raises limits.
- Photon geocoder: set `PHOTON_BASE_URL` to override; Nominatim is not used.
- The model input width is fixed (39). Adding or removing features breaks the
  checkpoint.
- Zone definitions differ from the Hangzhou reference (191 OSM admin polygons);
  the tests validate the checkpoint and input pipeline against the reference
  fixture, but zone-level probabilities are not directly comparable.
- Overpass mirrors: a regional Geofabrik-backed endpoint is preferred when the
  target is inside a known region box (e.g.
  `https://ovp.dresel.systems/api-as/interpreter` for Asia); override with
  `OVERPASS_URLS`. If all mirrors fail, retry later or use `--osm-pbf`.
- City names shared by several places are resolved to the top-ranked exact-name
  settlement automatically (alternatives are listed in `summary.json` notes);
  use `--pick N` to choose a different candidate.
- Exit codes: 0 ok; 2 invalid input / ambiguous city / unknown origin; 1
  upstream or network failure.

## Author, maintainer and copyright

- Model and methodology: upstream DeepGravity paper (Simini et al., 2021, DOI 10.1038/s41467-021-26752-4)
- Checkpoint: New York checkpoint trained by the maintainer QHS2020 following the upstream methodology
- Author / maintainer: QHS2020 (https://github.com/QHS2020) - 18337736+QHS2020@users.noreply.github.com
- Repository: https://github.com/QHS2020/skill_DeepGravity
- Copyright (c) 2026 QHS2020. Code licence: MIT (see `LICENSE`); third-party attribution in `NOTICE.md`.
