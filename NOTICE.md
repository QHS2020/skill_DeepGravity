# Third-party notices and attribution

This project is an independent CLI/skill wrapper. It redistributes a trained
checkpoint and reuses the DeepGravity model recipe; please respect the terms
below.

## DeepGravity model (code architecture) and checkpoint

- Simini, F., Barlacchi, G., Luca, M., Pappalardo, L. (2021).
  *A Deep Gravity model for mobility flows generation.* Nature Communications.
  https://www.nature.com/articles/s41467-021-26752-4
- Original implementation: https://github.com/scikit-mobility/DeepGravity
  (cited licence: CC-BY-4.0, see its `CITATION.cff`).
- The network definition (`DeepGravityNet`) is a clean PyTorch port of the
  original `NN_MultinomialRegression` from the upstream work; the model
  architecture and methodology remain under the attribution terms of the
  original work.
- The shipped checkpoint `src/deepgravity/data/model_DG_new_york.pt` (SHA-256
  `6d4c78854e98e602f5da4f48d3f6ed27beb186a75382d95723cd1e659e01ba2a`) was
  trained by the maintainer, QHS2020, following the upstream methodology on the
  New York training data. The checkpoint author is the repository maintainer.

## Hangzhou reference data

- `tests/fixtures/hangzhou_reference.json` is a subset of the prepared Hangzhou
  dataset and reference predictions from the DeepGravity-Hangzhou project
  (https://github.com/DSL020101/DeepGravity-Hangzhou), used only as a
  numerical regression fixture.

## Population data (fetched at runtime)

- WorldPop Global2, release R2025A v1 (100 m grid), CC BY 4.0,
  DOI 10.5258/SOTON/WP00839 — https://hub.worldpop.org/doi/10.5258/SOTON/WP00839.
  Figures are modelled estimates, not census counts.

## OpenStreetMap data (fetched at runtime)

- © OpenStreetMap contributors, available under the Open Database License
  (ODbL) 1.0 — https://www.openstreetmap.org/copyright.
  Overpass API mirrors, Photon geocoder and GeoJSON polygons/features are
  derived from OpenStreetMap data.

## Feature convention

- The 18 OSM feature categories, ordering and scaling follow the
  DeepGravity-Hangzhou data preparation script, which mirrors the original
  DeepGravity New York input convention.

## Maintainer and copyright

- Maintainer: QHS2020 (https://github.com/QHS2020) - 18337736+QHS2020@users.noreply.github.com
- Copyright (c) 2026 QHS2020. The project's own code and documentation are released under the MIT licence (`LICENSE`); the third-party components listed above retain their respective terms.
