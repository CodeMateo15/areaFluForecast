"""A city's forecast as a one-file dashboard, like Boston Flu Outlook.

    import areafluforecast as af
    from areafluforecast.dashboard import CityInfo, dashboard

    city = af.City.from_files("rates.csv", areas="areas.geojson", id_col="NAME")
    bt = af.backtest(city)
    fc = af.forecast(city, backtest=bt, save_models=True)
    dashboard(city, fc, bt, areas="areas.geojson", id_col="NAME",
              info=CityInfo(label="Springfield", area_word="district",
                            unit="ED visits for flu-like illness per 100,000",
                            unit_short="visits per 100k"),
              out="springfield_flu.html")

The file opens offline in any browser: a map you can play forward week by week,
each area's next weeks with forecast ranges, the backtest against "same as last
week", severity lines from the city's own past seasons (when it has enough of
them), and what drove the graph model's forecast (when its models were saved).

Needs the `dashboard` extra (pip install "areaFluForecast[dashboard]"): the
pages are built with Shiny's HTML helpers, though no Shiny server runs.
"""

from __future__ import annotations

import tempfile
import warnings
from pathlib import Path

import pandas as pd

from .info import CityInfo


def _measure_wording(info: CityInfo, city) -> CityInfo:
    """Fill the unit wording from what the city's numbers measure, unless it was given,
    so a dashboard never calls confirmed cases "ED visits" or the reverse."""
    from dataclasses import fields, replace

    from .. import measures as ms

    defaults = {f.name: f.default for f in fields(CityInfo)}
    changes = {}
    if info.unit == defaults["unit"]:
        changes["unit"] = city.measure_label
    if info.unit_short == defaults["unit_short"]:
        changes["unit_short"] = ms.unit_short(city.measure, city.measure_note)
    if city.measure == "confirmed_rate" and info.illness == defaults["illness"]:
        changes["illness"] = "lab-confirmed flu"
    return replace(info, **changes) if changes else info

__all__ = ["CityInfo", "dashboard"]

INSTALL_HINT = 'The dashboard needs shiny: pip install "areaFluForecast[dashboard]"'


def _need_shiny() -> None:
    try:
        import shiny  # noqa: F401
    except ImportError:
        raise ImportError(INSTALL_HINT) from None


def _models_dir(forecast, models_dir) -> Path | None:
    """Where the forecast's graph models were saved (forecast(save_models=True))."""
    if models_dir is not None:
        return Path(models_dir)
    for path in forecast.meta.get("saved_models") or []:
        path = Path(path)
        if path.name.startswith("gnn_st_h") and path.exists():
            return path.parent
    return None


def _with_reference_and_average(city, forecast, backtest, progress: bool):
    """The forecast table with "persistence" (the yardstick every page compares
    with) and the "avg" ensemble added, and the backtest rescored with the
    ensemble, as the live Boston site shows them."""
    from ..configs import DEFAULT_MODELS
    from ..ensemble import ENSEMBLE, backtest_with_average, with_average
    from ..errors import TrustWarning
    from ..forecast import _trust
    from ..forecast import forecast as run_forecast

    table = forecast.table.copy()
    notes = list(forecast.warnings)
    horizons = sorted(int(h) for h in table["horizon"].unique())
    present = set(table["model"])
    members = [m for m in DEFAULT_MODELS if m in present]
    if ENSEMBLE not in present and len(members) >= 2 \
            and set(members) <= set(backtest.predictions["model"]):
        table = with_average(table, members)
        backtest = backtest_with_average(backtest, members)
        trust, avg_notes = _trust(backtest, [ENSEMBLE], horizons)
        avg = table["model"] == ENSEMBLE
        table.loc[avg, "trust"] = table.loc[avg, "horizon"].map(trust.set_index("horizon")["trust"])
        notes += avg_notes
    if "persistence" not in present:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", TrustWarning)
            ref = run_forecast(city, ("persistence",), horizons=horizons, backtest=None,
                               out_dir=None, progress=False)
        table = pd.concat([table, ref.table.assign(trust="reference")], ignore_index=True)
    out = type(forecast)(city=forecast.city, table=table, history=forecast.history,
                         trust=forecast.trust, warnings=notes, meta=forecast.meta,
                         path=forecast.path)
    return out, backtest


def dashboard(city, forecast, backtest, *, areas=None, id_col: str | None = None,
              info: CityInfo | None = None, explain: bool = True, models_dir=None,
              n_perm: int = 256, out: str | Path = "dashboard.html",
              data_dir: str | Path | None = None, preview: bool = False,
              progress: bool = True) -> Path:
    """Write `city`'s dashboard as one self-contained HTML file and return its path.

    forecast   af.forecast(city, ...) with the graph model (gnn_st) among its models
    backtest   af.backtest(city, ...) of the same models: the Track record tab, and
               the trust badges on every page
    areas      the boundary file (GeoJSON path or dict) for the maps; without one,
               each area is drawn as a dot at its centroid
    id_col     the GeoJSON property holding the area names (guessed if omitted)
    info       how to name the city, its areas and its unit (CityInfo)
    explain    add the "What's driving it" tab: explains the graph model's forecast,
               which needs its saved models (forecast(save_models=True), or
               models_dir). About a second per area per week ahead.
    data_dir   also keep the staged data folder there (default: a temporary one)
    preview    mark every page as preview numbers (for quick test runs)
    """
    _need_shiny()
    from ..errors import DataError
    from . import export, stage

    if backtest is None:
        raise ValueError("The dashboard needs a backtest of this city: bt = af.backtest(city).")
    info = _measure_wording(info or CityInfo(label=city.label or city.name), city)
    if "gnn_st" not in set(forecast.table["model"]):
        raise ValueError("The dashboard is built around the graph model; forecast with gnn_st "
                         "among the models.")
    forecast, backtest = _with_reference_and_average(city, forecast, backtest, progress)

    if areas is not None:
        geo = stage.geo_from_geojson(areas, city.areas, id_col)
    elif city.centroids:
        geo = stage.geo_from_centroids(city.centroids, city.areas)
    else:
        raise ValueError("The maps need a boundary file (areas=) or area centroids on the city.")

    drivers = None
    if explain:
        folder = _models_dir(forecast, models_dir)
        if folder is None:
            warnings.warn("No saved graph models, so the dashboard has no \"What's driving it\" "
                          "tab. Forecast with save_models=True (or pass models_dir) to add it.",
                          stacklevel=2)
        else:
            from dataclasses import asdict

            from ..configs import from_json
            from ..drivers import explain as explain_forecast
            horizons = sorted(int(h) for h in forecast.table["horizon"].unique())
            # The settings the graph model was saved with (quick runs, --seeds, ...).
            saved = (forecast.meta.get("configs") or {}).get(f"gnn_st|{horizons[0]}")
            config = asdict(from_json(saved)) if saved else None
            try:
                drivers = explain_forecast(city, folder, horizons=horizons, n_perm=n_perm,
                                           config=config)
            except (DataError, ValueError) as error:
                warnings.warn(f"Could not explain the graph model ({error}); the dashboard has "
                              "no \"What's driving it\" tab.", stacklevel=2)

    extra = {"quick": bool(preview)}
    if data_dir is not None:
        folder = stage.stage(city, forecast, backtest, data_dir, geo=geo, drivers=drivers,
                             label=info.label, extra_meta=extra)
        return export.write_html(folder, info.as_dict(), out)
    with tempfile.TemporaryDirectory(prefix="areaflu_dashboard_") as tmp:
        folder = stage.stage(city, forecast, backtest, tmp, geo=geo, drivers=drivers,
                             label=info.label, extra_meta=extra)
        return export.write_html(folder, info.as_dict(), out)
