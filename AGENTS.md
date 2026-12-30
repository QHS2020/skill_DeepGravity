# AGENTS.md - deepgravity

Guidance for AI agents working on this repository (the `deepgravity` CLI and its
`deepgravity` skill). Read this before editing code.

## What this repo is

- Python package `deepgravity` with console script `deepgravity`; the skill lives
  in `deepgravity/SKILL.md` (frontmatter name `deepgravity`).
- Predicts destination probabilities for a city or lon/lat bbox with the
  New York DeepGravity checkpoint (shipped at
  `src/deepgravity/data/model_DG_new_york.pt`, SHA-256 `6d4c7885...`); the
  model architecture/methodology is from the upstream paper (Simini et al.
  2021) and the checkpoint was trained by the maintainer, QHS2020.
- Data: WorldPop API v3 `/batch` population per zone; OpenStreetMap 18 features
  (Overpass tiles or `--osm-pbf` with pyosmium); Photon geocoder.

## Commands

```bash
uv run --no-sync deepgravity --help          # local .venv exists; or `uv sync` first
uv run --no-sync pytest                      # 49 tests
uv run --no-sync python -m ruff check src tests
```

Runtime notes: a fresh city run via Overpass takes ~15-25 min cold (80 queries
for ~6 km bbox at tile 0.15); OSM responses are disk-cached per query under
`$XDG_CACHE_HOME/deepgravity/osm` (override `DEEPGRAVITY_OSM_CACHE`), so runs
resume. Use `--osm-pbf` for large regions.

## Layout

- `model.py` - clean PyTorch port of the original `NN_MultinomialRegression`
  (`linear1..linear15`, `linear_out` attribute names match the checkpoint's
  `model_state_dict`; loads with `torch.load(..., weights_only=True)` and
  `strict=True`). 455,041 parameters, input width 39.
- `inputs.py` - `FEATURE_NAMES` (18 OSM features in fixed order), input builder
  `[log(pop_o), 18f_o, log(pop_d), 18f_d, distance]`, `predict_probabilities`
  (softmax over destinations per origin), `build_probability_frame`, and
  `reference_distance`.
- `osm.py` - exact 18-feature recipe (categories, scaling: degree area/length
  divided by zone area in m^2; raw POI/facility counts), Overpass queries per
  tile (5 queries) with cache, `compute_features_from_pbf` (osmium).
- `areas.py` / `geocode.py` - Photon (`lang=en`, `osm_tag=place`), candidate
  auto-selection (name match, settlement class, index), `find_city_boundary`
  (OSM relation via Overpass, ring assembly), clipped square grid zones.
- `population.py` - WorldPop `/batch` client (chunks by 1000 features / 90,000 km^2).
- `overpass.py` - mirror failover (`OVERPASS_URLS` override; regional
  `ovp.dresel.systems` endpoint preferred by location box), optional `close`.
- `plots.py` - 4 notebook-style PNGs; `pipeline.py` - orchestration; `cli.py` -
  `deepgravity predict` (exit 0 ok, 2 input/ambiguous/not-found, 1 upstream).
- `tests/fixtures/hangzhou_reference.json` - 191 zones + reference probabilities
  from DeepGravity-Hangzhou; `tests/test_reference.py` is the regression guard.

## Invariants (do not break)

- **Distance convention**: `reference_distance` replays the reference
  implementation's quirk (centres stored `[lon, lat]` but treated as `(lat, lng)`).
  Using a "correct" haversine changes probabilities by up to ~0.53 and fails the
  reference regression test. Keep it; it is documented in SKILL.md.
- **Feature order/recipe** in `inputs.FEATURE_NAMES` and `osm.py` must match
  `data/feature_schema.json` and `tests/test_reference.py`; any change needs a
  checkpoint retrain and a new fixture.
- **Zero population** is floored at `1e-6` inside `log(pop)`.
- The checkpoint and `tests/fixtures/hangzhou_reference.json` are provenance
  artifacts - do not regenerate/replace casually. `tests/test_reference.py`
  requires max |diff| < 1e-5; hard-coded reference values win over refactors.
- Geocoding: multiple same-name candidates are auto-selected (notes record
  "auto-selected candidate k of N" and alternatives; `--pick N` overrides).
  Preserve this note so users can audit the choice.
- Overpass responses cached per query; changing query text invalidates cache.
  Keep queries deterministic (no timestamps).
- No absolute local paths or personal emails; author contact is the GitHub
  noreply address in `pyproject.toml`.
- Outputs go to `--out` (default `deepgravity_output/`, gitignored). Never commit
  outputs, `.venv`, caches.

## Common changes

- Add/modify OSM query logic: edit `osm.py` feature queries + `FeatureBuilder`;
  rerun `tests/test_osm.py`, `tests/test_reference.py` (must stay green).
- Change geocoder: `geocode.py` (`GEOMETRY_KINDS` etc.) + pipeline notes; keep
  `--pick` and `notes` alternatives.
- Adjust tiling/defaults: `DEFAULT_TILE_DEG` in `osm.py` (0.15) and CLI default
  reference it; keep the cache directory under XDG.
- New dataset/vintage: checkpoint is fixed at 39 inputs; feature semantics cannot
  change without retraining. WorldPop year is CLI `--year` (default 2020).
