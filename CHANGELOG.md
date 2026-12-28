# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Chunk policy auto-detection: `open_zarr_dataset` now reads stored chunk policy from Zarr attrs and warns if it differs from configured policy, using stored chunks for optimal read performance
- `DEFAULT_CHUNK_POLICY` constant exported from `cleo.unification.store_io`
- `__version__` attribute accessible via `cleo.__version__`
- `CITATION.cff` for academic citation support
- Additional packaged turbine models: `Enercon.E126.3500`, `Vestas.V136.4200`, `Vestas.V162.5600`, and `Vestas.V162.7200`
- Smoke tests in `tests/smoke/` for import verification
- GDAL/PROJ installation instructions in README (Ubuntu, macOS, Conda)
- Troubleshooting section in README covering common issues (GDAL setup, CLC auth, memory, GWA downloads, chunk warnings)
- This changelog
- `atlas.landscape.add_dataarray(name, data, *, categorical=False, if_exists="error")` for in-memory raster ingestion without user-managed temp files; aligned rasters stage directly, metadata-rich rasters align onto the active atlas grid, CLEO records a canonical cached raster source with canonical CRS-based identity so manifest-backed materialization and `noop` matching remain consistent, and prepared staged rasters are realized once and reused cleanly without leaking merge-conflicting raster metadata into `atlas.landscape.data`

### Changed
- Turbine-dependent metrics without `turbines=` or a persistent selection now use the turbines from `atlas.configure_turbines(...)` instead of raising; the `selected_turbines` docstring no longer claims `None` means all turbines
- GWA auto-download log messages now name the missing files, each downloaded file with its size or failure reason, and the count downloaded
- README: grid derivation and resampling, how to query the grid, data sources with licences, and rasterizing a local CORINE vector file
- Dependency floors are now tested minimums: a new CI job installs every direct dependency at exactly its declared floor and runs the tests. Floors raised by Dependabot are lowered again (e.g. pandas 2.2.2, rasterio 1.3.10, pyproj 3.4, requests 2.30, certifi 2023.5.7, pint 0.24.4), and floors that could not work with NumPy 2 or Zarr v3 are raised (scipy 1.13, xarray 2025.6, dask 2024.12.1, zarr 3.1, geopandas 0.14.4, shapely 2.0.4, netCDF4 1.7.1.post1). Every comment states the actual reason
- CI tests Python 3.11 to 3.14; CI's ruff version now matches the `[dev]` pin (0.15.8); Dependabot no longer raises dependency floors unless a release falls outside the allowed range
- `requirements-lock.txt` regenerated
- Analysis exports (`export_analysis_dataset_zarr`) now carry `spatial_ref` as a single coordinate instead of the prefixed data variables `wind__spatial_ref`/`landscape__spatial_ref`; `ANALYSIS_EXPORT_SCHEMA_VERSION` is now 2
- Wind metrics compute on spatial blocks of at most 256×256 pixels, split from the store's chunks, so country-scale capacity factors no longer exhaust memory when evaluated with many threads. Storage chunking and store identity are unchanged
- The stored-chunk-policy warning now explains that a new `Atlas(..., chunk_policy=...)` plus `build()` rebuilds the store (dropping materialized variables) instead of advising manual deletion
- Rebuilding a wind or landscape store (base or area) because its inputs changed now logs a warning naming the materialized variables that are dropped
- Capacity-factor integration over the wind-speed grid is now one vectorized `np.trapezoid` call per block instead of a per-pixel Python loop. Results agree to floating-point rounding (identical for dask-backed inputs in the tests). Measured for Austria with one turbine: 2.9–3.2× faster single-threaded and 5.7× faster with 4 threads; peak memory rises by about 2–3%
- README: how to read a materialized result, why evaluating `compute(...).data` yourself bypasses `compute_backend`/`compute_workers`, and `consolidated=False` for opening stores directly
- Tightened packaging and static-type metadata: `pyproject.toml` now uses an SPDX-style `MIT` license string compatible with current setuptools guidance, and the tracked mypy configuration now reflects the current passing maintainer-tool state with the obsolete `misc` suppression removed while retaining the error-code families still needed by the checked toolchain
- Tightened complexity check threshold from Grade E (CC > 30) to Grade D (CC > 20)
- Refactored turbine selection/configuration validation onto a neutral internal helper module so `WindDomain.select()` keeps its `list|tuple` contract, `Atlas.configure_turbines()` still accepts general `Sequence[str]`, and both paths share the same turbine-ID normalization rules
- Minimum supported Python version is now 3.11 because the required stable Zarr v3 releases are not available for Python 3.10
- README and API-adjacent documentation now give a clearer first-time-user path: a minimal top-level badge row for CI, coverage, supported Python, and license, plus source-checkout installation, first-run download expectations, defined CLC/NUTS terminology, optional CLC setup, persistent CLMS environment configuration for library and IDE workflows, Europe-focused scope notes, remote-only `build_clc(url=...)`, a more common-path-first API section, the full `configure_economics(...)` option list including `grid_connect_cost_eur_per_kw`, and complete public docstrings for the remaining Atlas and dask utility surfaces
- CI now generates a dedicated full-suite coverage report artifact and uploads it to Codecov when `CODECOV_TOKEN` is configured, so repository coverage can be tracked and surfaced publicly
- Generated coverage reports such as `coverage.xml` are now git-ignored to keep repository status clean when coverage is run locally
- Tracked IDE metadata has been removed from the repository so ignored local `.idea/` files do not appear on GitHub
- The coverage workflow now gates Codecov upload through a job environment variable so GitHub Actions accepts the workflow when `CODECOV_TOKEN` is configured
- `atlas.wind.compute("min_lcoe_turbine", ...)` now masks invalid pixels at the public API boundary instead of surfacing the internal `-1` nodata sentinel
- Wind public API now uses explicit wind-assessment method vocabulary:
  `capacity_factors` accepts `method`/`interpolation` instead of legacy `mode`,
  `.materialize()` uses `allow_method_change`, and CF provenance is stored via
  `cleo:cf_method` / `cleo:interpolation`
- `atlas.wind.compute("wind_speed", ...)` is now the public wind-speed selector:
  `method="height_weibull_mean"` yields `mean_wind_speed(height,y,x)` and
  `method="rotor_equivalent"` yields `rotor_equivalent_wind_speed(turbine,y,x)`
- Rotor-aware wind assessment methods now accept explicit interpolation
  selection (`ak_logz` or `mu_cv_loglog`) while preserving `auto` as the
  behavior-preserving default mapping
- Added type hints to key public methods: `Atlas.__init__`, `Atlas.build`, `Atlas.flatten`, `Atlas.export_analysis_dataset_zarr`
- Extracted parameter validation helpers in `configure_economics()` for more consistent error messages
- Improved wind-capacity-factor validation coverage with a new internal rotor-inflow seam test suite (`tests/unit/assess/test_rotor_inflow.py`) while preserving public API and metric semantics
- Refactored wind capacity-factor internals to use a unified inflow-based integration pipeline across the four public method families with parity-preserving outputs
- Consolidated duplicate direct/momentmatch turbine helper paths onto the same inflow-seam implementation, improving maintainability with unchanged public metric semantics
- Refactored wind capacity-factor internals to prepare explicit vertical profiles before rotor approximation, preserving current public method behavior while clarifying the computation pipeline
- Unified hub-height and rotor-aware capacity-factor families onto one policy-backed vertical evaluation framework, preserving current outputs while making the interpolation backend explicit internally
- Unified height-based wind-speed evaluation onto the same internal vertical evaluator used by wind assessment methods, preserving public behavior while removing duplicated interpolation logic
- Simplified internal wind-metric orchestration by reusing shared wind-store input resolution helpers and removing redundant internal compute parameters, with unchanged public behavior
- Unit conversion now requires the canonical `units` attr, and current wind stores are treated as canonical `weibull_A` / `weibull_k` datasets without legacy alias tolerance
- Simplified internal unification orchestration so incremental landscape registration/materialization routes directly to its owning materializer helpers while preserving Atlas workflows and canonical unification behavior
- Simplified internal wind metric dispatch plumbing so `WindDomain.compute(...)` now consumes the canonical wind-metric registry directly, removing boundary wrapper helpers while preserving grouped spec behavior, CF reuse semantics, and metric outputs
- Narrowed the remaining internal wind-compute helper chain by folding tiny single-use validation wrappers into one compute-kwarg validator, preserving grouped spec behavior, CF reuse, timebase injection, and metric outputs
- Simplified internal result persistence and materialization plumbing by sharing atlas I/O evaluation policy, centralizing result-store attr preparation, and using one canonical turbine-alignment representation inside the results slice while preserving result-store semantics, export behavior, and active-store alignment behavior

### Removed
- Developer benchmark helpers are no longer shipped in the runtime package as `cleo.bench`; maintainer benchmarking now lives under `tools/bench.py`

### Fixed
- `Enercon.E101.3050`: the packaged power curve was that of the E-115 and implied a power coefficient of 0.63, above the Betz limit of 0.593. It now follows Enercon's data sheet D0390053-4 (1,200 instead of 1,575 kW at 8 m/s). Capacity factors of this turbine fall (by about 13 % at windy sites in eastern Austria), and its LCOE rises. An existing workdir keeps its own copy of the turbine file: delete `resources/Enercon.E101.3050.yml` there before the next `build()`, which then drops the stored wind results
- Domain data (`atlas.wind.data`, `atlas.landscape.data`) and computed wind results now carry their CRS and transform, so `.rio.crs` works and `.rio.to_raster(...)` writes georeferenced GeoTIFFs (README recipe). Previously the grid mapping was a plain data variable and computed results lost it
- `flatten(domain="landscape")` no longer fails on the `spatial_ref` variable
- `flatten(domain="wind")` and `flatten(domain="both")` no longer fail on built wind stores: variables without spatial dimensions (`turbine_*`, `power_curve`) are skipped instead of raising
- Landscape layers added with `landscape.add(...)` or `landscape.add_dataarray(...)` are no longer lost when a later `Atlas` session writes to the same store. Each write used to overwrite the store's `inputs_id`, so the next session saw changed inputs and rebuilt `landscape.zarr`, and any area store derived from it, dropping the added layers. `inputs_id` now identifies only the inputs of the build. A base landscape store whose `inputs_id` was already overwritten by an earlier write is rebuilt once more, dropping its added layers, the next time its build is checked; an area store is then recreated only if its recorded link does not match the rebuilt base store
- Selecting an area before the first build of a session no longer rebuilds the base stores: the selected area used to enter the base `inputs_id`, crop the base wind store to the area and, with a local elevation GeoTIFF, clip the base elevation, so the base stores and the area stores linked to them were rebuilt, dropping materialized variables. Selecting an area no longer triggers a base rebuild, and base stores are always country-wide. Base stores built while an area was selected are rebuilt once by the next build; if `build_clc()` was run on such a workdir, rerun it with `force_prepare=True`, because the prepared CLC raster still covers only the old area
- Opening the same workdir under another path spelling (relative vs absolute, symlink) no longer rebuilds `landscape.zarr` and drops its layers: with a local elevation GeoTIFF, the path entered the store's `inputs_id`. It is no longer part of it (the file fingerprint still is). As a one-time consequence, a landscape store built from a local elevation file is rebuilt on its next build, dropping the layers materialized into it, and linked area stores are recreated (with their layers) when next built
- Reopening an up-to-date workdir no longer recomputes elevation: the landscape build used to read the local elevation file or mosaic all CopDEM tiles (measured 7–49 s for Austria to Italy) before finding the store unchanged. The identity is now checked first; tiles are still resolved, so a change in available tiles still triggers a rebuild
- An area passed to `Atlas(..., area=...)` is applied by `build()`. Reading or writing `atlas.wind` / `atlas.landscape` data before that now raises and asks for `build()`; previously writes silently landed in the country-wide base stores while `atlas.area` already reported the area. An explicit `select(..., inplace=True)` before `build()` now replaces the constructor area instead of being undone by `build()`
- `valid_mask` and `elevation` can no longer be overwritten: `landscape.add`, `add_dataarray`, `rasterize`, `add_clc_category` and `compute` reject them as output names (previously `if_exists="replace"` replaced the canonical mask or elevation), and landscape writes no longer store non-dimension coordinates of the input, which could overwrite existing variables of the same name
- Contract §B2 no longer claims an area-shape fingerprint in area-store identity; it states what the identity contains and that after a NUTS source change area stores must be removed with `clean_areas(...)`, which also deletes their materialized variables
- Building `landscape.zarr` from Copernicus DEM tiles no longer runs out of memory for large countries. The tiles used to be mosaicked for the whole country bbox at native 30 m resolution (Romania about 7 GB, Italy about 12 GB per copy) before resampling; the wind grid is now filled in blocks of 512 x 512 cells, each from a mosaic of only the tiles around it, on the same pixel grid and extent as the whole-country mosaic. Measured peaks for the elevation step: Romania 1.6 GB, Italy 1.8 GB (about 1.3 GB of that is the Python process). Elevation values differ slightly from earlier builds because GDAL's resampling weights depend on the source extent and, where tiles have different resolutions (above 50° N), a block's mosaic may pick a neighbouring source pixel: against stores built by the old code, mean absolute differences of 0.15–0.37 m with no bias, up to 19 m in single cells in steep terrain (Austria, Czechia, Hungary). Existing stores keep their `inputs_id` and are not rebuilt
- `build_clc()` finds the CORINE file again: the CLMS search endpoint no longer returns `downloadable_files`, so CLEO now reads them from the CLC 2018 dataset's full record. The lookup is restricted to that dataset, so other CORINE inventories and change products in the search results can no longer be selected
- `build_clc()` prepares the Europe-wide CORINE raster from the window around the country grid instead of converting the whole raster (about 12 GB as float32) first, which got the process killed. For Austria it now peaks at about 0.6 GB, and the result is cell-for-cell identical to a reference prepared from a GDAL window of the same source. A CLC source whose extent misses the wind grid (plus a two-cell margin) now raises an error instead of producing an all-NaN raster
- Minimum NumPy version raised to 2.0: CLEO uses `np.trapezoid`, which earlier NumPy versions lack
- Hardened atlas dataset interoperability and stale-area diagnostics: datasets opened through the Atlas/store I/O path now normalize boolean root attrs to NetCDF-safe integer scalars for direct `to_netcdf(...)` export, and wind metrics now raise a targeted error instructing users to rebuild the current area when `landscape.valid_mask` is not boolean
- Landscape vector rasterization now caches canonical vector intermediates as GPKG instead of GeoJSON, avoids internal GeoJSON cache failures on very large dissolved geometries, and refreshes older vector manifest entries onto the new cache path without treating the source as changed
- Fixed subset-based wind economics materialization so `min_lcoe_turbine` is remapped onto the active-store turbine axis, turbine-list attrs match the stored axis after alignment, and `optimal_energy` aligns reused capacity-factor tensors to the LCOE turbine labels instead of selecting by stale full-store positions
- Restored safe reuse of compatible materialized `capacity_factors` for subset LCOE-family computations by preserving which turbine slices were actually computed before full-axis alignment and only reusing requested subsets backed by that stored provenance
- Clarified and hardened `atlas.export_analysis_dataset_zarr(..., compute=...)`: `compute=False` is now documented and regression-tested as "skip explicit precompute, still write synchronously", combined exports now reject zero-variable selections, one-sided prefixed selections still work when only one domain is exported, and exports that include both wind and landscape variables fail fast on mismatched `x`/`y` grids instead of silently widening the export grid
- Fixed CI test execution to stop referencing the removed internal compat test directory.
- Normalize test-suite formatting so Ruff format checks pass in CI
- Pin Ruff to `0.15.2` in dev dependencies and CI so local and GitHub formatting checks use the same version
- Stabilized the phase-3 materialization golden test by pinning its turbine inventory so packaged turbine additions do not spuriously change the expected wind `inputs_id`
- Removed transient rollout wording from internal prose, renamed integration test modules to stable names, and replaced legacy runtime/provenance labels with canonical identifiers
- Clarified and regression-tested chunked dask selection for `optimal_power` and `optimal_energy`, confirming the current economics path avoids unsupported fancy indexing
- `compute_backend="processes"` now fails fast in console-style entrypoints without an importable `__main__` script, avoiding stray multiprocessing shutdown `sys.excepthook` noise and directing users to `threads`/`serial` or a guarded script entrypoint
- `atlas.build_clc(url=None)` now accepts current Copernicus service-key JSON files for CLMS authentication, follows the current `land.copernicus.eu/api` prepackaged-download flow through finished-request lookup, normalizes CLMS artifact URLs to the documented machine-download path, and raises clearer errors when an unreadable cached CLC source must be refreshed
- `atlas.build_clc(...)` now masks the prepared CLC GeoTIFF to the canonical landscape validity mask and normalizes compact CLMS raster class ids back to canonical CLC codes so `land_cover` values and `add_clc_category(311)` style selections match the documented CORINE code vocabulary
- Area landscape stores now preserve `valid_mask` as boolean during polygon masking and rebuild automatically when an older area store contains the broken float/NaN mask representation

### Security
- Added a pinned `detect-secrets` workflow with a shared `tools/secret_scan.sh` entrypoint for CI and optional local maintainer checks, replacing the invalid CI `audit --baseline` flow and removing dependence on an activated shell for local pre-commit runs
- Added Dependabot for automated dependency updates (conservative settings)
- Hardened `.gitignore` with secret file patterns
- Added security documentation for CLMS authentication in `cleo/clc.py`

## [0.0.1] - 2024-12-01

### Added
- **Core Atlas API**
  - `Atlas` class as single public entry point
  - Area selection with NUTS region support (`atlas.select(area=...)`)
  - Turbine configuration (`atlas.configure_turbines(...)`)
  - Timebase configuration (`atlas.configure_timebase(...)`)
  - Economics configuration (`atlas.configure_economics(...)`)

- **Wind Domain**
  - `atlas.wind.data` primary data interface
  - `atlas.wind.compute(metric=...)` unified compute API
  - Metrics: `capacity_factors`, `mean_wind_speed`, `rews_mps`, `lcoe`, `min_lcoe_turbine`, `optimal_power`, `optimal_energy`
  - Grouped dependency specs for composed metrics (`cf={...}`, `economics={...}`)
  - Turbine selection via `atlas.wind.select(turbines=...)` or `atlas.wind.select(turbine_indices=...)`
  - Multiple CF computation modes: `direct_cf_quadrature`, `momentmatch_weibull`, `hub`, `rews`

- **Landscape Domain**
  - `atlas.landscape.data` primary data interface
  - `atlas.landscape.add(...)` for raster ingestion
  - `atlas.landscape.rasterize(...)` for vector-to-raster conversion
  - `atlas.landscape.compute(metric="distance", ...)` for distance transforms
  - CLC (CORINE Land Cover) integration via `atlas.build_clc(...)`

- **Materialization System**
  - Idempotent `atlas.build()` for base store creation
  - `wind.zarr` and `landscape.zarr` canonical stores
  - Area-scoped derived stores under `areas/<area_id>/`
  - Manifest-based provenance tracking
  - Single-writer lock enforcement for concurrent safety

- **Results API**
  - `DomainResult` wrapper with `.data`, `.materialize()`, `.persist()`
  - `atlas.persist(...)` for result storage
  - `atlas.open_result(...)` for result retrieval
  - `atlas.export_result_netcdf(...)` for NetCDF export
  - `atlas.export_analysis_dataset_zarr(...)` for schema-versioned exports

- **Data Export**
  - `atlas.flatten(...)` for tabular DataFrame export
  - Schema-versioned Zarr exports with provenance tracking
  - NetCDF export with CF-compliant handling

- **Cleanup APIs**
  - `atlas.clean_results(...)` for result store cleanup
  - `atlas.clean_areas(...)` for area store cleanup

- **Unit System**
  - Canonical unit registry in `cleo/units.py`
  - Unit conversion utilities (`convert_dataarray`, `conversion_factor`)
  - Domain-level `convert_units()` method

- **Infrastructure**
  - Dask-native lazy computation with multi-backend support (`serial`, `threads`, `processes`, `distributed`)
  - Automatic GWA data download for missing wind rasters
  - Automatic NUTS shapefile download
  - CopDEM tile download and mosaic for elevation data
  - CLMS API integration for CLC data download

- **Quality Assurance**
  - Comprehensive test suite (877+ unit tests)
  - CI pipeline with lint, test, and build jobs
  - Cyclomatic complexity enforcement (no Grade E functions)
  - Architecture boundary enforcement via static analysis
  - Schema versioning for external exports

- **Documentation**
  - Contract-driven design (`docs/CONTRACT_UNIFIED_ATLAS.md`)
  - MkDocs-based documentation site
  - Domain guides for wind and landscape workflows
  - Canonical workflow guide

### Technical Details
- Python 3.11+ required
- Built on xarray, dask, rasterio, geopandas ecosystem
- Zarr v3 compatible storage (no string arrays, no consolidated metadata dependency)
- 5-layer architecture: orchestration, materialization, computation, boundaries, policies

[Unreleased]: https://github.com/sebwehrle/cleo/compare/v0.0.1...HEAD
[0.0.1]: https://github.com/sebwehrle/cleo/releases/tag/v0.0.1
