# DeepGravity — mobility-flow prediction for any city or bounding box

> **For teaching purpose ONLY.** This repository and its outputs are intended for
> teaching and demonstration. Do not use them for operational, commercial or policy
> decisions without independent validation.

An agent skill + Python CLI (`deepgravity`) that predicts origin→destination
mobility probabilities for a city name or a lon/lat bounding box. It combines
the **DeepGravity** neural network with WorldPop population data and
OpenStreetMap: the only input is a place name or a bounding box.

> These are destination probabilities from the **New York-trained DeepGravity
> checkpoint transferred to the target area** — not calibrated local flow
> counts. Read them as modelled relative attractiveness, not as observations.

## Provenance and scope

- **The model comes from the upstream paper.** The DeepGravity network
  architecture, feature design, training procedure and the training data (New
  York mobility/commuting observations and their geospatial features) originate
  from the upstream DeepGravity work: Simini, Barlacchi, Luca, Pappalardo
  (2021), *Nature Communications*, DOI 10.1038/s41467-021-26752-4, and the
  original implementation https://github.com/scikit-mobility/DeepGravity. No new
  model architecture or training dataset is proposed here.
- **The checkpoint was trained by the maintainer.** The shipped checkpoint
  `src/deepgravity/data/model_DG_new_york.pt` (SHA-256 `6d4c7885...`) was
  trained by the repository maintainer, QHS2020, following the upstream paper's
  methodology and using the upstream New York training data. The checkpoint
  author is the same as the repository maintainer: QHS2020.
- **This repository wraps the trained checkpoint into a reproducible skill.**
  Around the checkpoint it adds: city geocoding and OSM boundary/grid zones,
  WorldPop population lookup, OSM 18-feature extraction (Overpass or local
  PBF), batched CPU inference, probability CSV, GeoJSON/summary and plots.
- The Hangzhou reference fixture (`tests/fixtures/hangzhou_reference.json`)
  comes from the DeepGravity-Hangzhou transfer-inference project (the New York
  checkpoint applied to Hangzhou) and is used only as a numerical regression
  test.

## Paper and citation

- Simini, F., Barlacchi, G., Luca, M., Pappalardo, L. (2021).
  **A Deep Gravity model for mobility flows generation.**
  *Nature Communications*. DOI: [10.1038/s41467-021-26752-4](https://doi.org/10.1038/s41467-021-26752-4)
  - Publisher page: https://www.nature.com/articles/s41467-021-26752-4
  - Preprint: https://arxiv.org/abs/2012.00489
- Original implementation: https://github.com/scikit-mobility/DeepGravity

If you use this skill or its outputs, please cite the paper above, WorldPop
(DOI 10.5258/SOTON/WP00839) and OpenStreetMap.

## What it does

Given only `--city NAME` or `--bbox W S E N`:

1. **Resolve the area** — geocodes the city (Photon, English names) and matches
   an OSM `boundary=administrative` relation, or uses the bounding box as-is.
2. **Build zones** — a square grid (~`--zones` cells, default 150) clipped to
   the target area.
3. **Fetch population** — WorldPop R2025A (100 m) totals per zone for
   `--year` (default 2020) via the WorldPop API v3 `/batch` endpoint.
4. **Fetch OSM and compute 18 features per zone** — land use, road lengths,
   POIs and facility polygons, using the same categories, ordering and scaling
   as the reference DeepGravity preparation.
5. **Run the checkpoint** — 39-input vector per origin-destination pair
   `[log(pop_o), 18 features_o, log(pop_d), 18 features_d, distance]`, softmax
   over destinations for each origin.
6. **Write results** — a probability CSV, a zones GeoJSON, a summary and four
   plots.

## Install and run

Requires Python ≥ 3.11 and [uv](https://docs.astral.sh/uv/). From the repository
root (the directory containing this README):

```bash
uv sync                 # first run only; installs dependencies incl. CPU torch
uv run deepgravity --help
```

Examples:

```bash
# a city: geocoded -> OSM administrative boundary -> clipped grid zones
uv run deepgravity predict --city "Yiwu" --country CN --year 2020 --zones 150 --out Yiwu_out

# a bounding box (west south east north)
uv run deepgravity predict --bbox 120.15 30.24 120.16 30.25 --zones 9 --out demo_out

# large city/region: use a local .osm.pbf extract instead of the Overpass API
uv run deepgravity predict --city "Hangzhou" --country CN --osm-pbf zhejiang-latest.osm.pbf --out hangzhou_out
```

Useful options:

| Option | Meaning |
| --- | --- |
| `--country CC` | ISO 3166-1 alpha-2 country code to constrain city geocoding |
| `--pick N` | choose a different same-name candidate (the top-ranked settlement is auto-selected; alternatives are listed in `summary.json`) |
| `--zones N` / `--cell-km K` | target number of grid cells / explicit grid cell side |
| `--year Y` | WorldPop year, 2015-2030 (default 2020) |
| `--origin ZONE_ID` | origin used for the map and flow plots (default: most populated zone) |
| `--top-n N` | destinations highlighted in the plots (default 10) |
| `--osm-pbf PATH` | parse a local OSM PBF with pyosmium instead of Overpass (best for large areas) |
| `--osm-tile-deg DEG` | Overpass tile size (default 0.15) |
| `--out DIR` | output directory (default `deepgravity_output`) |

Runtime notes:

- A cold city run queries the public Overpass API and can take ~15-25 minutes;
  OSM responses are cached per query under `$XDG_CACHE_HOME/deepgravity/osm`
  (override with `DEEPGRAVITY_OSM_CACHE`), so an interrupted run resumes and
  later runs are fast. For large regions use `--osm-pbf`.
- Overpass mirrors are tried automatically, preferring a regional
  Geofabrik-backed endpoint (e.g. `https://ovp.dresel.systems/api-as/interpreter`
  for Asia) before the global mirrors; set `OVERPASS_URLS` to override.
- WorldPop `/batch` is limited to 1000 polygons per request (chunked
  automatically); anonymous use is rate-limited, `WORLDPOP_API_KEY` raises it.

## Outputs

Written into `--out`:

- `probabilities.csv` — `tile, origin, origin_name, destination, destination_name, probability, rank_within_origin` (one row per OD pair; probabilities sum to 1 per origin).
- `zones.geojson` — zones with population, area, centroid and the 18 named features.
- `population.csv` — population per zone.
- `features_named.csv` — the 18 OSM features per zone.
- `summary.json` — boundary source, zone/population/OSM statistics, checkpoint SHA-256, probability sums, citations and notes.
- `population.png` — zone population choropleth (log scale).
- `origin_probabilities.png` — destination probabilities from the plot origin, with top-N markers and a zoomed panel.
- `od_flows.png` — top destination links from the origin (line width ∝ probability).
- `probability_heatmap.png` — log10 OD probability matrix.

## The skill

`deepgravity/SKILL.md` is the agent-facing definition (trigger description,
workflow, outputs, limits and gotchas). Install it into an agent's skill
directory by symlinking or copying the `deepgravity/` folder so that
`deepgravity/SKILL.md` is discoverable.

## Tests

```bash
uv run pytest
```

The suite includes a numerical regression against the DeepGravity-Hangzhou
reference inferences (checkpoint + 39-dimensional input pipeline, max
difference < 1e-5), OSM feature construction (Overpass and toy PBF), geometry,
population client, plots, CLI and pipeline tests.

## Attribution, licence and maintainer

- **DeepGravity model and methodology** — Simini et al. (2021), CC-BY-4.0 (see
  `NOTICE.md`). The shipped checkpoint
  `src/deepgravity/data/model_DG_new_york.pt` was trained by the maintainer
  QHS2020 following the upstream methodology; the checkpoint author is the same
  as the repository maintainer.
- **WorldPop** — CC BY 4.0, DOI 10.5258/SOTON/WP00839.
- **OpenStreetMap** — © OpenStreetMap contributors, ODbL 1.0.
- **Project code** — MIT licence, see `LICENSE`; third-party attribution in
  `NOTICE.md`.
- **Author / maintainer** — QHS2020 (https://github.com/QHS2020),
  `18337736+QHS2020@users.noreply.github.com`.
- **Copyright** — Copyright (c) 2026 QHS2020.
