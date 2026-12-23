# CLEO

[![CI](https://github.com/sebwehrle/cleo/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/sebwehrle/cleo/actions/workflows/ci.yml)
[![Coverage](https://codecov.io/gh/sebwehrle/cleo/branch/master/graph/badge.svg)](https://codecov.io/gh/sebwehrle/cleo)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://github.com/sebwehrle/cleo/blob/master/pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/sebwehrle/cleo/blob/master/LICENSE.md)

CLEO is an `xarray`-based package for wind resource assessment with Global Wind Atlas (GWA) inputs.
It creates Zarr datasets on disk, computes wind and energy metrics, and can persist or export results.

CLEO prepares analysis-ready wind rasters, optional landscape rasters, and tabular exports. It does not support downstream data analysis beyond preparing and exporting these datasets.
It is currently focused on European workflows, with NUTS region support, CORINE Land Cover integration, and EUR-based economics defaults.

## Supported Environment

- **Python**: 3.11+ (CI tests 3.11–3.14, and the declared minimum dependency versions on 3.11)
- **OS**: Linux (primary), macOS (secondary)
- **System deps**: GDAL/PROJ (via rasterio/pyproj), HDF5/NetCDF

For detailed environment requirements and dependency policies, see `docs/CONTRACT_UNIFIED_ATLAS.md` Section C.

## Installation

### System Dependencies (GDAL/PROJ)

CLEO requires GDAL and PROJ system libraries for geospatial operations. Install these before installing CLEO:

**Ubuntu/Debian:**
```bash
sudo apt-get update
sudo apt-get install -y libgdal-dev gdal-bin libproj-dev proj-bin
```

**macOS (Homebrew):**
```bash
brew install gdal proj
```

**Conda (any platform):**
```bash
conda install -c conda-forge gdal proj
```

**Verify installation:**
```bash
gdalinfo --version   # Should show GDAL version
proj                 # Should show PROJ usage
```

### Package Installation

```bash
python -m pip install .
```

CLEO is currently installed from a repository checkout. Run the command above from the repo root. CLEO is not yet published on PyPI or Conda.

Dependencies are defined in `pyproject.toml`. A `requirements-lock.txt` is available for reproducible maintainer installs.

## First Run Notes

- Your `workdir` is the directory where CLEO stores downloaded inputs, Zarr datasets, and results.
- `atlas.build()` creates the main `wind.zarr` and `landscape.zarr` stores in that workdir.
- On first run, CLEO may automatically download required GWA rasters and NUTS boundaries if they are missing.
  NUTS is the EU regional boundary system used for area selection.
- `atlas.build_clc()` is optional. It prepares CORINE Land Cover (CLC) data aligned to the atlas grid for land-cover workflows.
- `atlas.build_clc(url=...)` expects an HTTP(S) download URL. It does not accept local filesystem paths.
- If you only need wind metrics, you do not need to run `atlas.build_clc()`.

## Quick Start

```python
from cleo import Atlas

atlas = Atlas(
    "/path/to/workdir",  # directory CLEO will use for data, stores, and results
    country="AUT",  # ISO-3166 alpha-3
    crs="EPSG:3035",
)

# Optional: restrict turbines materialized into wind.zarr
atlas.configure_turbines(["Enercon.E40.500", "Vestas.V100.2000"])

# Build/update canonical stores (wind.zarr + landscape.zarr)
atlas.build()

# Optional: select turbines for turbine-dependent metrics (default: the configured turbines)
atlas.wind.select(turbines=["Enercon.E40.500"])

# Compute + materialize into active wind store
atlas.wind.compute(
    "capacity_factors",
    method="rotor_node_average",
    interpolation="auto",
    air_density=True,
).materialize()
cf = atlas.wind.data["capacity_factors"]  # materialized result, dims ("turbine","y","x")

# Compute another metric (lazy result)
mean_ws = atlas.wind.compute(
    "wind_speed",
    method="height_weibull_mean",
    height=100,
).data
# mean_ws name: "mean_wind_speed", dims: ("height","y","x")
```

Typical workflow:

1. Construct an `Atlas` pointing to a workdir and country/CRS.
2. Run `atlas.build()` to create the main datasets on disk.
3. Select turbines and optionally an area.
4. Call `atlas.wind.compute(...)` for wind metrics, and use `atlas.landscape.compute(...)` only if you need landscape-derived variables.
5. Continue working with `atlas.wind.data` / `atlas.landscape.data`, or materialize and persist results.

## Workspace Layout

After materialization, CLEO uses:

- `<workdir>/wind.zarr`
- `<workdir>/landscape.zarr`
- `<workdir>/areas/<area_id>/wind.zarr` (after area selection/materialization)
- `<workdir>/areas/<area_id>/landscape.zarr`
- `<workdir>/results/<run_id>/<metric_name>.zarr` (after `persist`)
- `<workdir>/resources/*.yml`
- `<workdir>/data/raw/<ISO3>/*.tif`
- `<workdir>/data/nuts/*`
- `<workdir>/data/clc/*` (only if you use optional CLC preparation)

The base stores `<workdir>/{wind,landscape}.zarr` always cover the whole country, whichever area is selected.
An area store is a copy of the base stores, cropped and masked to the area, made by `build()` once the area is selected.
It keeps the variables you materialize into it until the base stores are rebuilt because their inputs changed
(e.g. GWA or elevation files, CRS, turbines, `chunk_policy`); then it is recreated and those variables are lost, with a
warning. Variables added to a base store later do not appear in existing area stores; add them to the area store too.

## Grid and Data Sources

**Analysis grid.** CLEO reprojects the GWA 100 m Weibull-A layer to the target CRS and uses it as the reference grid for every other layer. The reprojection uses bilinear resampling and passes no resolution, so GDAL chooses the pixel size: Austria in EPSG:3035 comes out at about 199 m, not the GWA's nominal 250 m.

| Layer | How it is aligned to the grid |
|---|---|
| GWA Weibull A/k and air density (all heights) | bilinear (`reproject_match` to the reference) |
| Elevation (local GeoTIFF or Copernicus DEM tiles) | bilinear |
| CORINE Land Cover (optional) | nearest neighbour (categorical) |

Query the grid after `build()`:

```python
ds = atlas.wind.data
ds.rio.crs, ds.rio.resolution(), ds.rio.bounds(), ds.rio.transform(), (ds.sizes["y"], ds.sizes["x"])
```

**Data sources.** Downloaded automatically when missing (CLC only on request):

| Data | Source | Licence / terms |
|---|---|---|
| Wind climate: Weibull A/k, air density | [Global Wind Atlas](https://globalwindatlas.info) GIS API | CC BY 4.0 (per the [World Bank data catalog entry](https://datacatalog.worldbank.org/search/dataset/0038643)) |
| Elevation | [Copernicus DEM GLO-30](https://registry.opendata.aws/copernicus-dem/) tiles, AWS bucket `copernicus-dem-30m` | Free for the public under the [Copernicus DEM licence](https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM) |
| NUTS boundaries | [Eurostat GISCO](https://ec.europa.eu/eurostat/web/gisco/geodata/statistical-units/territorial-units-statistics) | Eurostat copyright notice plus dataset-specific GISCO rules, stated on the GISCO download pages |
| CORINE Land Cover (optional) | [Copernicus Land Monitoring Service](https://land.copernicus.eu) | Full, open and free access; credit "European Union's Copernicus Land Monitoring Service information" ([data policy](https://land.copernicus.eu/en/data-policy)) |

Check each provider's terms before redistributing data or derived products.

**Local CORINE vector data.** `build_clc()` downloads CLC rasters; it does not take local files. A CORINE polygon file (e.g. a national clip) can be rasterized onto the grid instead. Its class code is usually a string, so map it to integers first, then build masks with xarray:

```python
import geopandas as gpd

clc = gpd.read_file("clc_clip.shp")
clc["code"] = clc["CODE_18"].astype(int)  # CLC2018 code field; adjust to your file's field name
atlas.landscape.rasterize(clc, name="clc_code", column="code").materialize()
forest = atlas.landscape.data["clc_code"].isin([311, 312, 313])
```

## Public API

Public API boundary:

- Supported entry point: `from cleo import Atlas, __version__`.
- `__version__` provides runtime version access.
- Public behavior is defined by the `Atlas`, `WindDomain`, `LandscapeDomain`, and `DomainResult` contracts below.
- Internal modules (for example `cleo.assess`, `cleo.loaders`, `cleo.unification.*`, `cleo.clc`) are implementation details and may change without notice.
- If you are new to CLEO, the main path is: `Atlas(...)` -> `build()` -> `wind.select(...)` -> `wind.compute(...)` -> `.materialize()` or `.persist()`.
- For the full method/option matrix, see `docs/reference/knobs-and-methods.md`.

```python
from cleo import __version__

print(__version__)  # e.g., "0.0.1"
```

### Atlas Construction

```python
Atlas(
    path,
    country,
    crs,
    *,
    chunk_policy: dict[str, int] | None = None,
    compute_backend: str = "serial",
    compute_workers: int | None = None,
    area: str | None = None,
    results_root: Path | None = None,
    fingerprint_method: str = "path_mtime_size",
)
```

Common arguments:

- `path`: workspace root for datasets, resources, and results.
- `country`: ISO3 country code.
- `crs`: projected CRS used for atlas datasets.

Less common arguments:

- `chunk_policy`: chunk sizes for `y/x` when opening Zarr datasets.
- `compute_backend`: backend used when CLEO evaluates and writes computed results (`"serial"|"threads"|"processes"|"distributed"`).
  `processes` requires running from a normal Python script entrypoint; interactive consoles and `python -` should use `threads` or `serial`.
- `compute_workers`: optional worker cap for local backends (`threads`/`processes`).
  Must be `None` or `1` for `serial`; must be `None` for `distributed`.
- `area`: optional initial area selection, applied on `build()` (or replaced by an earlier `select(..., inplace=True)`). Call `build()` before reading or writing `atlas.wind` / `atlas.landscape` data; until then CLEO raises instead of using the country-wide stores.
- `results_root`: optional custom results directory.
- `fingerprint_method`: internal change-detection policy. Leave the default unless you have a specific reason to change it.

### Lifecycle and Selection

Most users only need `build()` and optionally `select(...)`.

- `atlas.build()`
  - Ensures the base datasets exist and, when an area is selected, creates area-specific datasets.
  - If required GWA wind rasters are missing under
    `<workdir>/data/raw/<ISO3>/`, attempts automatic download of the required
    GWA layers/heights before failing.
  - If area-aware paths require NUTS boundaries (EU regional boundary files) and no local NUTS shapefile
    exists under `<workdir>/data/nuts/`, attempts automatic NUTS
    download/extract before failing.
- `atlas.build_canonical()`
  - Ensures only the base datasets exist (`wind.zarr`, `landscape.zarr`).
- `atlas.select(area=..., nuts_level=None, inplace=False)`
  - `area`: area name or `None` to clear selection.
  - `nuts_level`: optional NUTS level disambiguation (`0|1|2|3`).
    - `0` selects the country-border area (NUTS level 0).
  - `inplace=False` returns a selected clone; `inplace=True` mutates current atlas.
- `atlas.area`
  - current selected area name, or `None`.
- `atlas.nuts_areas`, `atlas.nuts_areas_level(level)`
  - discover available area names.

### Domains and Data Access

The two main datasets are `atlas.wind.data` and `atlas.landscape.data`.

- `atlas.wind`, `atlas.landscape`
  - main accessors for wind and landscape data.
- `atlas.wind_data`, `atlas.landscape_data`
  - direct shortcuts to `atlas.wind.data` / `atlas.landscape.data`.
- `atlas.configure_turbines(turbines)`
  - configure turbines used for wind materialization.
- `atlas.turbines_configured`
  - configured materialization turbine set or `None`.
- `atlas.configure_timebase(hours_per_year)`
  - configure timebase assumptions for annualized metrics (LCOE-family).
  - default is 8766.0 hours/year when not configured.
- `atlas.timebase_configured`
  - configured timebase dict (`{"hours_per_year": float}`) or `None`.
- `atlas.configure_economics(discount_rate, lifetime_a, om_fixed_eur_per_kw_a, om_variable_eur_per_kwh, bos_cost_share, grid_connect_cost_eur_per_kw)`
  - configure baseline economics assumptions for LCOE-family metrics.
  - all parameters are optional; multiple calls merge values.
  - `grid_connect_cost_eur_per_kw` defaults to `50.0` when not configured; set it to `0.0` to exclude grid-connection costs, or to the name of a landscape variable that holds the rate per pixel in EUR/kW.
  - per-call overrides via `economics={...}` take precedence over baseline.
- `atlas.economics_configured`
  - configured economics dict or `None`.
- `atlas.flatten(domain="wind"|"landscape"|"both", digits=5, exclude_template=True, include_domain_prefix=True, cast_binary_to_int=False, include_only=None)`
  - turns domain data into a tabular `pandas.DataFrame`.
  - variables without spatial dimensions (turbine metadata such as `turbine_capacity`, `power_curve`) are left out.
- `Atlas.validate_flatten_schema(df, required_columns)`
  - raises if required flattened columns are missing.

### WindDomain

If you only use wind metrics, this is the main section to learn.

- `atlas.wind.turbines`
  - available turbine IDs in active wind store.
- `atlas.wind.selected_turbines`
  - persistent selection or `None` (all turbines).
- `atlas.wind.select(turbines=[...] | None, turbine_indices=[...] | None)`
  - set persistent turbine selection by IDs (`turbines`) or by positional indices into `atlas.wind.turbines` (`turbine_indices`).
  - exactly one of `turbines` or `turbine_indices` must be provided.
  - mutates selection in place and returns `None`.
  - example: `atlas.wind.select(turbine_indices=[1, 3, 4])`
- `atlas.wind.clear_selection()`
  - clear persistent selection; returns `None`.
- `atlas.wind.clear_computed()`
  - clear transient computed overlays from `atlas.wind.data`; returns `None`.
- `atlas.wind.convert_units(variable, to_unit, *, from_unit=None, inplace=False)`
  - convert a wind variable to a different unit.
  - `variable`: variable name in `atlas.wind.data`.
  - `to_unit`: target unit string (e.g., `"km/h"`, `"MW"`).
  - `from_unit`: source unit override; if `None`, reads from variable's `units` attr.
  - `inplace=True` stages the converted DataArray; `inplace=False` returns it.
  - conversion is dask-friendly (lazy arrays stay lazy).
- `atlas.wind.compute(metric, **kwargs)`
  - single entry point for all wind metrics.
  - rejects materialize-only kwargs `overwrite` and `allow_method_change`; pass those to `.materialize(...)`.
  - adds the computed variable to `atlas.wind.data[<resolved_variable_name>]` before any store write.
  - these staged wind variables are cleared by `atlas.select(...)`, `atlas.build()`, `atlas.build_canonical()`, and `atlas.build_clc()`.

`compute(...)` returns `DomainResult`:

- `.data`
  - computed `xarray.DataArray` (lazy when backed by dask).
- `.materialize(overwrite=True, allow_method_change=False)`
  - writes the metric to the current wind dataset on disk and reloads the domain state.
  - `allow_method_change` is required to replace existing `capacity_factors` with a different `cleo:cf_method`.
  - `mean_wind_speed` writes one height slice at a time into the aggregated
    `mean_wind_speed(height,y,x)` variable.
  - `overwrite=False` for `mean_wind_speed` blocks only if that requested height slice already has data; other heights can still be added.
  - existing legacy `mean_wind_speed(y,x)` variables fail with an explicit
    migration error.
- `.persist(run_id=None, params=None, metric_name=None)`
  - writes standalone result artifact under `results_root`.

### Supported Wind Metrics

The most common starting points are `wind_speed`, `capacity_factors`, and `lcoe`.

- `wind_speed`
  - Single wind-speed API. The output variable depends on `method`.
  - `method="height_weibull_mean"`
    - Required: `height`
    - Output variable: `mean_wind_speed`
    - Output dims: `("height","y","x")`
    - Repeated `.materialize()` calls at different heights aggregate into one
      `mean_wind_speed(height,y,x)` variable in active wind store.
  - `method="rotor_equivalent"`
    - Requires turbines: `turbines=[...]`, else the persistent selection, else the turbines from `configure_turbines(...)`
    - Output variable: `rotor_equivalent_wind_speed`
    - Output dims: `("turbine","y","x")`
    - Options: `rews_n`, `air_density`, `interpolation="auto"|"ak_logz"|"mu_cv_loglog"`
    - `auto` resolves to `mu_cv_loglog`; explicit `ak_logz` is allowed and
      preserves no-extrapolation semantics across the rotor heights.
- `capacity_factors`
  - Requires turbines: `turbines=[...]`, else the persistent selection, else the turbines from `configure_turbines(...)`
  - Options:
    - `method="rotor_node_average"|"rotor_moment_matched_weibull"|"hub_height_weibull"|"hub_height_weibull_rews_scaled"`
    - `interpolation="auto"|"ak_logz"|"mu_cv_loglog"`
    - `auto` resolves by method family: hub-height methods -> `ak_logz`,
      rotor-aware methods -> `mu_cv_loglog`
    - explicit `ak_logz` keeps no-extrapolation semantics and may raise if a
      requested rotor node falls outside the available GWA height range
    - `rews_n`, `air_density`, `loss_factor`
  - Example:
    ```python
    atlas.wind.select(turbines=["Enercon.E40.500"])
    cf = atlas.wind.compute(
        "capacity_factors",
        method="rotor_node_average",
        interpolation="ak_logz",
        rews_n=12,
    ).data
    ```
- `lcoe`
  - Requires turbines: `turbines=[...]`, else the persistent selection, else the turbines from `configure_turbines(...)`
  - Uses grouped spec API:
    - `cf={...}`: CF parameters. Keys: `method`, `interpolation`, `air_density`, `rews_n`, `loss_factor`.
      Defaults: `method="rotor_node_average"`, `interpolation="auto"`, `air_density=False`, `rews_n=12`, `loss_factor=1.0`.
    - `economics={...}`: Economics parameters. Required: `discount_rate`, `lifetime_a`,
      `om_fixed_eur_per_kw_a`, `om_variable_eur_per_kwh`. Optional: `bos_cost_share` (default 0.0),
      `grid_connect_cost_eur_per_kw` (default 50.0; use 0.0 to exclude grid-connection costs, or a landscape variable name for a rate per pixel in EUR/kW).
    - Economics can be pre-configured at Atlas level via `atlas.configure_economics(...)`.
  - Timebase (`hours_per_year`) is configured at Atlas level via `atlas.configure_timebase(...)`.
  - Example:
    ```python
    atlas.configure_economics(
        discount_rate=0.05,
        lifetime_a=25,
        grid_connect_cost_eur_per_kw=50.0,
    )
    atlas.wind.compute(
        "lcoe",
        cf={"method": "hub_height_weibull"},
        economics={"om_fixed_eur_per_kw_a": 20, "om_variable_eur_per_kwh": 0.008},
    )
    ```
- `min_lcoe_turbine`
  - Same grouped spec API as `lcoe`
  - Returns the minimum-LCOE turbine index on valid pixels; invalid pixels are masked
- `optimal_power`
  - Same grouped spec API as `lcoe`
- `optimal_energy`
  - Same grouped spec API as `lcoe`

### LandscapeDomain

Skip this section if you only need wind metrics.

- `atlas.landscape.data`
  - current landscape dataset.
- `atlas.landscape.compute(metric, **kwargs)`
  - single entry point for landscape metrics.
  - currently supported metric:
    - `metric="distance"` with:
      - `source`: one source variable name or a list/tuple of source variable names.
      - `name`: optional output name or list/tuple of output names; default is `distance_<source>`.
      - `if_exists`: `"error"|"replace"|"noop"`.
  - distance sources must be store-backed landscape variables (not staged-only overlays).
  - returns a result object with:
    - `.data`: staged `xr.Dataset` containing computed distance variables.
    - `.materialize(if_exists=None)`: writes staged distance variables into the active landscape store and returns materialized `xr.Dataset`.
- `valid_mask` and `elevation` are built with the landscape store; `add`, `add_dataarray`, `rasterize`, `add_clc_category` and `compute` reject them as output names. Only the variable itself is written; extra coordinates of an input DataArray are dropped.
- `atlas.landscape.add(name, source_path, *, kind="raster", params=None, if_exists="error")`
  - stages a raster variable and returns `LandscapeAddResult`.
  - `add(...)` is raster-only (`kind` must be `"raster"`); use `rasterize(...)` for vector sources.
  - staged variables are visible in `atlas.landscape.data` before store writes.
  - `if_exists`: `"error"|"replace"|"noop"`.
- `atlas.landscape.add_dataarray(name, data, *, categorical=False, if_exists="error")`
  - stages an in-memory raster variable and returns `LandscapeAddResult`.
  - `data` must be one raster `xarray.DataArray` on the active landscape grid, or carry enough spatial metadata for CLEO to align it safely.
  - exact-grid inputs are preferred; if `x`/`y` coordinates already match the active atlas grid exactly, CLEO can infer the active CRS when the input has no CRS metadata.
  - `categorical=True` uses nearest-neighbor alignment semantics; `categorical=False` uses continuous-raster resampling semantics.
  - staging writes a CLEO-managed cached raster artifact under `intermediates/raster_sources/`, stages the prepared overlay into `atlas.landscape.data`, and materialization reuses the normal manifest-backed landscape source path.
  - `if_exists`: `"error"|"replace"|"noop"`.
- `atlas.landscape.rasterize(shape, *, name, column=None, all_touched=False, if_exists="error")`
  - converts vector data to a raster on the atlas grid and returns `LandscapeAddResult`.
  - `shape` accepts path-like vector sources or a `geopandas.GeoDataFrame`.
  - `column=None` burns binary coverage (`1.0`); otherwise burns numeric values from `column`.
  - staged variables are visible in `atlas.landscape.data` before store writes.
  - `if_exists`: `"error"|"replace"|"noop"`.
- `atlas.landscape.clear_staged()`
  - clears staged (not yet materialized) landscape overlays.
- `atlas.landscape.convert_units(variable, to_unit, *, from_unit=None, inplace=False)`
  - convert a landscape variable to a different unit.
  - `variable`: variable name in `atlas.landscape.data`.
  - `to_unit`: target unit string (e.g., `"km"`, `"ft"`).
  - `from_unit`: source unit override; if `None`, reads from variable's `units` attr.
  - `inplace=True` stages the converted DataArray; `inplace=False` returns it.
  - conversion is dask-friendly (lazy arrays stay lazy).
- `atlas.build_clc(source="clc2018", url=None, force_download=False, force_prepare=False)`
  - optional helper for land-cover workflows; prepares CORINE Land Cover (CLC) data aligned to the wind/GWA grid.
  - with `url=None`, CLC2018 auto-download uses the CLMS API prepackaged-download workflow and expects CLMS auth via
    `CLEO_CLMS_ACCESS_TOKEN` or service key envs (`CLEO_CLMS_SERVICE_KEY_JSON`, `CLEO_CLMS_SERVICE_KEY_PATH`, `CLMS_API_SERVICE_KEY`).
  - the prepared CLC GeoTIFF is masked to the canonical landscape `valid_mask`, and CLMS raster packages that encode categories as compact ids `1..44` are normalized to canonical CLC codes such as `311` and `312`.
  - multiband rendered inputs (for example RGB/RGBA imagery) are rejected; CLEO expects single-band categorical CLC class rasters.
- `atlas.landscape.add_clc_category(categories, *, name=None, source="clc2018", if_exists="error")`
  - `categories="all"`: full categorical layer (`land_cover` default name).
  - `categories=int`: single binary CLC-code mask.
  - `categories=list[int]`: combined binary mask (requires `name`).
  - returns `LandscapeAddResult`.

#### CLC Authentication Setup (CLMS)

This section is only relevant if you want to use optional CORINE Land Cover (CLC) data.

When `atlas.build_clc(url=None)` needs to download CLC automatically, CLEO authenticates against the Copernicus Land Monitoring Service (CLMS) API.

Get credentials (service key) from CLMS:

1. Sign in at the Copernicus Land Monitoring Service portal (`https://land.copernicus.eu`).
2. Open your profile/settings page and create an API token/service key.
3. Save the downloaded JSON key file (or copy its JSON payload).

Inject credentials into CLEO (choose one method):

- Method 1: pass an existing bearer token (short-lived)

```bash
export CLEO_CLMS_ACCESS_TOKEN="<access-token>"
```

- Method 2: point CLEO to a service-key JSON file

```bash
export CLEO_CLMS_SERVICE_KEY_PATH="/absolute/path/to/clms_service_key.json"
# equivalent alias also supported:
export CLMS_API_SERVICE_KEY="/absolute/path/to/clms_service_key.json"
```

- Method 3: provide service-key JSON inline (for ephemeral environments/CI)

```bash
export CLEO_CLMS_SERVICE_KEY_JSON='{"service_name":"...","secret":"...","username":"..."}'
```

These variables are process configuration, not command-line-only flags. CLEO is a library, so you normally set them in whatever starts Python for your workflow: a shell startup file, IDE run configuration, notebook kernel, service manager, or another application-level environment loader.

Persistent local setup for regular library use:

- Recommended: keep the downloaded service-key JSON in a private file and point `CLEO_CLMS_SERVICE_KEY_PATH` at it.
- For a source checkout, a path under `.local/secrets/` works well because `.local/` is git-ignored.
- For an installed dependency, keep the file in your application's private config/secrets location; the path does not need to live inside the CLEO package.

Example shell startup config:

```bash
export CLEO_CLMS_SERVICE_KEY_PATH="$HOME/.config/cleo/copernicus_service_key.json"
```

Example source-checkout layout:

```bash
export CLEO_CLMS_SERVICE_KEY_PATH="/absolute/path/to/your/repo/.local/secrets/copernicus_token.json"
```

If you launch Python from an IDE, set the same environment variable in the run/debug configuration instead of a shell profile. Once that variable is present, your Python code stays unchanged:

Then run:

```python
atlas.build_clc(source="clc2018")
```

Notes:

- If both are set, `CLEO_CLMS_ACCESS_TOKEN` is used first.
- File-based and inline service-key auth accept both supported CLMS schemas:
  - legacy keys with `service_name`, `secret`, and `username`
  - current Copernicus keys with `client_id`, `private_key`, `user_id`, `key_id`, and `token_uri`
- Current Copernicus service keys are exchanged for a bearer token automatically before the CLMS download request, and CLEO resolves the CLC package through the current `land.copernicus.eu/api` search/data-request endpoints, including the documented finished-request lookup for pre-packaged artifacts.
- If no CLMS credential env var is set and `url=None`, `build_clc` raises an explicit authentication error.
- You can always bypass CLMS auth by passing an explicit `url=...` to `build_clc`.
- CLMS references: `https://land.copernicus.eu/en/how-to-guides/how-to-download-spatial-data/how-to-download-m2m` and `https://eea.github.io/clms-api-docs/authentication.html`.

`LandscapeAddResult`:

- `.data`
  - staged `xarray.DataArray` candidate.
- `.materialize(if_exists=None)`
  - commits the staged variable to the active landscape store.
  - staged landscape overlays are cleared by `atlas.select(...)`, `atlas.build()`, `atlas.build_canonical()`, and `atlas.build_clc()`.

Distance compute example:

```python
run = atlas.landscape.compute(
    "distance",
    source=["roads_mask", "water_mask"],
    name=["distance_roads", "distance_water"],
    if_exists="replace",
)
ds_stage = run.data
ds_mat = run.materialize()
```

Notes:
- Distance outputs are in meters (`units="m"`), based on projected metric CRS and exact atlas grid spacing.
- `if_exists="noop"` skips existing distance variables only when their stored distance spec matches the requested source/algorithm; otherwise it raises and requires `if_exists="replace"`.
- Distance variables materialized in area stores are area-local artifacts and may disappear when area stores are rebuilt from base stores.

Vector rasterization example:

```python
op = atlas.landscape.rasterize(
    "/path/to/stays.geojson",
    name="overnight_stays",
    column="overnight_stays",
    all_touched=False,
    if_exists="replace",
)
da = op.materialize()
```

In-memory raster example:

```python
slope = atlas.landscape.data["elevation"].differentiate("y").rename("slope")
op = atlas.landscape.add_dataarray("slope", slope, if_exists="replace")
da = op.materialize()
```

### Unit Conversion

Wind and landscape domains support unit conversion via `convert_units()`:

```python
# Convert wind speed from m/s to km/h (in-place, visible in atlas.wind.data)
atlas.wind.convert_units("mean_wind_speed", "km/h", inplace=True)

# Get converted DataArray without modifying store
power_mw = atlas.wind.convert_units("optimal_power", "MW")

# Convert distance from m to km
atlas.landscape.convert_units("distance_roads", "km", inplace=True)

# Override source unit (useful for data with missing/wrong unit attr)
dist_ft = atlas.landscape.convert_units("elevation", "ft", from_unit="m")
```

Unit metadata is stored in the `units` attr. Conversion is dask-friendly (lazy arrays stay lazy).

**Note:** Currency units (e.g., `EUR/MWh`) are stored as string labels but cannot be converted by pint.
For LCOE unit changes, export and post-process manually.

### Results and Cleanup

Domain data (`atlas.wind.data`, `atlas.landscape.data`) and computed wind results carry their CRS and transform (a `spatial_ref` coordinate), so a materialized result can be written to GeoTIFF directly with rioxarray:

```python
atlas.wind.compute("capacity_factors", turbines=["Vestas.V162.7200"]).materialize()
atlas.wind.data["capacity_factors"].sel(turbine="Vestas.V162.7200").rio.to_raster("cf.tif")
```

- `atlas.new_run_id(prefix=None)`
  - creates sortable run ID with optional safe prefix.
- `atlas.persist(metric_name, obj, run_id=None, params=None)`
  - low-level persistence API; `DomainResult.persist(...)` is preferred.
- `atlas.open_result(run_id, metric_name)`
  - open persisted result store lazily.
- `atlas.export_result_netcdf(run_id, metric_name, out_path, encoding=None)`
  - export persisted result store to `.nc`.
- `atlas.clean_results(run_id=None, older_than=None, metric_name=None)`
  - cleanup persisted result stores.
- `atlas.clean_areas(area=None, older_than=None, include_incomplete=True)`
  - cleanup area materialization stores.

Example:

```python
run = atlas.wind.compute("capacity_factors", method="hub_height_weibull", air_density=True)
store_path = run.persist(run_id="baseline")
opened = atlas.open_result(store_path.parent.name, "capacity_factors")
atlas.export_result_netcdf(store_path.parent.name, "capacity_factors", "cf.nc")
```

## Dask and Chunking

CLEO does not expose a `DaskConfig` object in the public API.
Chunking and execution behavior are controlled through `chunk_policy`, dataset chunking, and `compute_backend`.

- Dask-backed arrays can stay lazy until materialization paths (`materialize`, `persist`, export).
- Local backend worker cap is controlled by `compute_workers`.
- `compute_backend="distributed"` requires an active `dask.distributed.Client`.
- `compute_backend="processes"` requires an importable Python script entrypoint (`if __name__ == "__main__":` for scripts). Use `threads` or `serial` in Python consoles, notebooks, and `python -`.
- `compute(...).data` is lazy. If you evaluate it yourself, for example with `.values` or `.rio.to_raster(...)`, Dask's global scheduler runs it rather than `compute_backend`/`compute_workers`. By default that is one thread per CPU core, which can need far more memory than CLEO's own evaluation. Prefer `.materialize()` and then read `atlas.wind.data[...]`, or limit the threads explicitly:
  ```python
  import dask

  with dask.config.set(scheduler="threads", num_workers=4):
      cf = atlas.wind.compute("capacity_factors").data.compute()
  ```
- To open a store directly, pass `consolidated=False`, e.g. `xr.open_zarr("<workdir>/wind.zarr", consolidated=False)`. CLEO does not write consolidated Zarr metadata (Zarr v3), so omitting the argument makes xarray warn and fall back.

```python
atlas = Atlas(..., compute_backend="processes", compute_workers=4)
```

```python
from dask.distributed import Client

Client()
atlas = Atlas(..., compute_backend="distributed")
```

## Benchmarking

Benchmark helpers are maintainer tooling and are not part of the shipped runtime package.
In a source checkout, use `tools/bench.py` directly for side-by-side metric or callable comparisons.

## Testing

```bash
python -m pytest -q
```

## Development Commands

Maintainer commands are kept separate from the user workflow:

```bash
# install dev + docs dependencies
python -m pip install -e ".[dev,docs]"

# format/lint
python -m ruff format --check .
python -m ruff check .

# secret scan
tools/secret_scan.sh --all

# test suite
python -m pytest -q tests/unit
python -m pytest -q tests/integration
python -m pytest -q tests/smoke

# developer benchmark helpers
python -m pytest -q tests/unit/bench

# build + import verification
python -m pip install build
python -m build
python -m pip install dist/*.whl
python -c "from cleo import __version__; print(f'cleo {__version__}')"

# docs build
python -m mkdocs build --strict
python -m mkdocs serve
```

Optional local cleanup:

```bash
find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
rm -rf build/ dist/ 2>/dev/null || true
```

## Troubleshooting

### GDAL/PROJ Installation Issues

**Error: `rasterio` or `pyproj` fails to install**

Ensure GDAL/PROJ system libraries are installed before pip install:
```bash
# Ubuntu/Debian
sudo apt-get install -y libgdal-dev gdal-bin libproj-dev proj-bin

# macOS
brew install gdal proj

# Then retry
pip install rasterio pyproj
```

**Error: `GDAL not found` or `Could not find PROJ`**

Set environment variables to help pip find the libraries:
```bash
# Find GDAL config
export GDAL_CONFIG=$(which gdal-config)

# On macOS with Homebrew
export CFLAGS="-I$(brew --prefix)/include"
export LDFLAGS="-L$(brew --prefix)/lib"
```

### CLC Authentication Issues

**Error: `CLMS authentication cannot be resolved`**

CLEO needs CLMS credentials only when downloading optional CLC data. See the [CLC Authentication Setup](#clc-authentication-setup-clms) section.

Quick fix: Set one of these environment variables:
```bash
export CLEO_CLMS_SERVICE_KEY_PATH="/path/to/clms_service_key.json"
# or
export CLEO_CLMS_ACCESS_TOKEN="<your-access-token>"
```

For regular library use, set the variable in the environment that launches Python, such as your IDE run configuration, notebook kernel, service manager, or shell startup file.

If CLEO reports that a cached CLC source is unreadable, replace that stale cache entry by retrying with valid CLMS credentials or with `force_download=True`.

**Alternative: provide an explicit download URL**

If you already know the remote CLC file URL, pass it explicitly:
```python
atlas.build_clc(url="https://example.org/path/to/clc_raster.tif")
```

`build_clc(url=...)` does not currently accept local filesystem paths.

### Memory Issues

**Error: `MemoryError` or system becomes unresponsive during `build()` or `compute()`**

CLEO processes large rasters. For memory-constrained systems:

1. **Limit parallelism when evaluating results yourself** (see [Dask and Chunking](#dask-and-chunking)). Wind metrics already compute on 256-pixel blocks, whatever the storage chunk size.

2. **Process by area instead of full country:**
   ```python
   atlas.select(area="Wien", inplace=True)
   atlas.build()
   ```

3. **Use processes backend for better memory isolation:**
   ```python
   atlas = Atlas(..., compute_backend="processes", compute_workers=2)
   ```
   Use this from a normal Python script, not from a console session.

### GWA Download Issues

**Error: `Required GWA file not found`**

CLEO auto-downloads missing GWA data on first `build()`. If download fails:

1. Check internet connectivity
2. Verify the country code is valid (ISO 3166-1 alpha-3)
3. Manual download: Get GWA data from [Global Wind Atlas](https://globalwindatlas.info/en/download/gis-files) and place in `<workdir>/data/raw/<ISO3>/`

### Chunk Policy Warnings

**Warning: `Stored chunk policy {...} differs from configured policy`**

This warning appears when an `Atlas` is configured with a different `chunk_policy` than the store was written with. CLEO reads with the stored chunks. Options:

1. **Ignore it or match it:** pass the stored policy, e.g. `Atlas(..., chunk_policy={"y": 512, "x": 512})`, to silence the warning.
2. **Store with the new policy:** call `build()` on a new `Atlas` created with the desired `chunk_policy`. `chunk_policy` is part of the store identity, so this rebuilds `wind.zarr`/`landscape.zarr` automatically, without manual deletion. Variables materialized into the old store, such as `capacity_factors`, are dropped and must be materialized again; CLEO logs a warning naming them.

## Citation

If you use CLEO in your research, please cite:

```bibtex
@article{wehrle2024inferring,
  title={Inferring local social cost from renewable zoning decisions. Evidence from Lower Austria's wind power zoning},
  author={Wehrle, Sebastian and Regner, Peter and Morawetz, Ulrich B. and Schmidt, Johannes},
  journal={Energy Economics},
  volume={139},
  pages={107865},
  year={2024},
  publisher={Elsevier},
  doi={10.1016/j.eneco.2024.107865}
}
```

See `CITATION.cff` for machine-readable citation metadata.
