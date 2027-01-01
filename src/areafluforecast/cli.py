"""Command line: areaflu check | backtest | forecast | dashboard.

    areaflu check    --rates rates.csv --areas areas.geojson --id-col name
    areaflu backtest --rates rates.csv --areas areas.geojson --id-col name --weather
    areaflu forecast --rates rates.csv --areas areas.geojson --id-col name --weather
    areaflu backtest --sample boston --seasons 1 --quick       # try it on bundled data

One offline HTML dashboard (needs pip install "areaFluForecast[dashboard]"):
    areaflu dashboard --rates rates.csv --areas areas.geojson --id-col name --weather \
        --measure ed_ili_rate --label Springfield --area-word district \
        --html springfield_flu.html

The city can also come from a JSON file of `City.from_files` arguments (paths in
it are relative to the JSON file):
    areaflu forecast --city city.json

Say what the numbers are (ED ILI visits per 100,000 is assumed otherwise), and
add public weekly series from places outside the city as context nodes:
    areaflu backtest --rates rates.csv --areas areas.geojson --id-col name \
        --measure confirmed_rate --context neighbours.csv

Start from the bundled Boston models (transfer to a city with a short history):
    areaflu backtest --city city.json --weather --pretrained boston --zero-shot
    areaflu forecast --city city.json --weather --pretrained boston --zero-shot

Exit codes: 0 success, 2 bad command-line arguments or settings, 3 a problem
with the input data or files (the message says what to fix).
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

from .configs import DEFAULT_MODELS
from .measures import MEASURES

QUICK = {"n_seeds": 1, "epochs": 5, "mc_samples": 4}
EXIT_USAGE, EXIT_DATA = 2, 3
PATH_KEYS = ("rates", "areas", "edges", "weather", "static", "centroids", "context")


class UsageError(Exception):
    """A command-line argument is wrong."""


def _city(args):
    from .city import City
    from .datasets import load_sample

    if args.sample:
        city = load_sample(args.sample)
    elif args.city:
        spec_path = Path(args.city)
        spec = json.loads(spec_path.read_text())
        for key in PATH_KEYS:
            if spec.get(key) is not None and not Path(spec[key]).is_absolute():
                spec[key] = str(spec_path.parent / spec[key])
        for key in ("measure", "measure_note", "context"):
            if getattr(args, key, None):
                spec[key] = getattr(args, key)
        city = City.from_files(**spec)
    else:
        if not args.rates:
            raise UsageError("give the data: --rates (with --areas or --edges), --city, or --sample.")
        city = City.from_files(args.rates, areas=args.areas, edges=args.edges, id_col=args.id_col,
                               name=args.name, flu_months=_months(args.flu_months),
                               week_col=args.week_col, area_col=args.area_col,
                               rate_col=args.rate_col, anchors=args.anchors or (),
                               static=args.static, weather=args.weather_csv,
                               centroids=args.centroids, measure=args.measure,
                               measure_note=args.measure_note or "", context=args.context)
    if getattr(args, "weather", False) and not city.has_weather:
        city.fetch_weather()
    return city


def _months(text: str):
    try:
        return tuple(int(m) for m in text.split(","))
    except ValueError:
        raise UsageError(f"--flu-months takes comma-separated month numbers, got {text!r}.") from None


def _configs(args) -> dict:
    overrides = {}
    learned = [m for m in args.models if m not in ("persistence", "seasonal_naive", "arima")]
    if args.pretrained or args.init_from:
        learned.append("pretrained")
    if args.quick:
        for model in learned:
            overrides[model] = {k: v for k, v in QUICK.items()
                                if not (k == "mc_samples" and model.startswith(("lstm", "colagnn")))}
    if args.seeds is not None:
        for model in learned:
            overrides.setdefault(model, {})["n_seeds"] = args.seeds
    return overrides


def _init_from(args):
    """--pretrained NAME, or --init-from PATH / --init-from H=PATH (repeatable)."""
    from .checkpoint import pretrained

    if args.pretrained and args.init_from:
        raise UsageError("use --pretrained or --init-from, not both.")
    if args.pretrained:
        return pretrained(args.pretrained, horizons=args.horizons)
    if not args.init_from:
        return None
    if len(args.init_from) == 1 and "=" not in args.init_from[0]:
        return args.init_from[0]
    mapping = {}
    for item in args.init_from:
        horizon, sep, path = item.partition("=")
        if not sep or not horizon.isdigit():
            raise UsageError(f"--init-from takes PATH, or H=PATH per horizon; got {item!r}.")
        mapping[int(horizon)] = path
    return mapping


def _parser() -> argparse.ArgumentParser:
    from . import __version__

    parser = argparse.ArgumentParser(prog="areaflu", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=f"areaflu {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="command")
    helps = {"check": "read the data and summarise it",
             "backtest": "would the models have worked here? score past seasons",
             "forecast": "forecast the weeks after the last observation, with a trust check",
             "dashboard": "backtest, forecast and write one offline HTML dashboard"}
    for name in ("check", "backtest", "forecast", "dashboard"):
        p = sub.add_parser(name, help=helps[name], description=helps[name].capitalize() + ".")
        data = p.add_argument_group("data")
        data.add_argument("--rates", help="CSV of weekly rates, long (week, area, rate) or wide")
        data.add_argument("--areas", help="GeoJSON boundary file; neighbours are derived from it")
        data.add_argument("--edges", help="CSV edge list (alternative to --areas)")
        data.add_argument("--id-col", help="GeoJSON property holding the area id")
        data.add_argument("--week-col", default="week", help="week column in a long rates CSV")
        data.add_argument("--area-col", default="area", help="area column in the CSVs")
        data.add_argument("--rate-col", default="rate", help="rate column in a long rates CSV")
        data.add_argument("--name", help="city name (default: the rates file's name)")
        data.add_argument("--flu-months", default="10,11,12,1,2,3",
                          help="months of flu season, comma-separated (default 10,11,12,1,2,3)")
        data.add_argument("--anchors", nargs="*", metavar="NAME",
                          help="boundary areas without data that border yours")
        data.add_argument("--static", help="CSV of numeric area characteristics (area column)")
        data.add_argument("--weather-csv", help="long CSV of weekly weather per area")
        data.add_argument("--centroids", help="CSV of area, lat, lon (to fetch weather "
                                              "without a boundary file)")
        data.add_argument("--measure", choices=list(MEASURES),
                          help="what the rates are: ed_ili_rate (ED visits for influenza-like "
                               "illness per 100,000; assumed if not given), confirmed_rate "
                               "(lab-confirmed per 100,000), confirmed_count (refused: convert "
                               "to rates), or other with --measure-note")
        data.add_argument("--measure-note", help="what the numbers are, for --measure other")
        data.add_argument("--context", help="CSV of public weekly series from places outside "
                                            "the city (nearby towns, county, state, other "
                                            "cities): graph-model inputs, never forecast")
        data.add_argument("--city", help="JSON file of City.from_files arguments")
        data.add_argument("--sample", choices=["boston", "chicago"], help="use a bundled sample")
        if name == "check":
            continue
        data.add_argument("--weather", action="store_true", help="fetch weather from Open-Meteo")
        run = p.add_argument_group("models")
        run.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS),
                         help=f"models to run (default: {' '.join(DEFAULT_MODELS)})")
        run.add_argument("--horizons", nargs="+", type=int, default=[1, 2, 3, 4],
                         help="weeks ahead (default: 1 2 3 4)")
        run.add_argument("--seeds", type=int, help="ensemble size per model (default 10)")
        run.add_argument("--seed", type=int, help="derive every random seed from this number")
        run.add_argument("--tune", action="store_true",
                         help="choose each model's settings from 12 candidates (12x slower)")
        run.add_argument("--quick", action="store_true",
                         help="tiny models, to try the pipeline (results mean nothing)")
        run.add_argument("--pretrained", choices=["boston"],
                         help="also run a bundled pretrained model, as 'pretrained'")
        run.add_argument("--init-from", nargs="+", metavar="CHECKPOINT",
                         help="also run a saved model, as 'pretrained': PATH for one horizon, "
                              "or H=PATH for each")
        run.add_argument("--zero-shot", action="store_true",
                         help="apply the pretrained model without training it here")
        run.add_argument("--device", help="cpu (default) or e.g. cuda")
        out = p.add_argument_group("output")
        out.add_argument("--out", default="areaflu_runs",
                         help="folder for the saved run (default: areaflu_runs)")
        out.add_argument("--no-progress", action="store_true", help="no progress bar")
        if name in ("backtest", "dashboard"):
            seasons = run.add_mutually_exclusive_group()
            seasons.add_argument("--seasons", type=int, default=2,
                                 help="backtest the last N complete seasons (default 2)")
            seasons.add_argument("--season-years", nargs="+", type=int, metavar="YEAR",
                                 help="backtest these seasons (2023 = the season scored "
                                      "June 2023 - May 2024 for an Oct-Mar city)")
        if name == "forecast":
            out.add_argument("--save-models", action="store_true",
                             help="save each trained model in the run folder")
            out.add_argument("--backtest", metavar="FOLDER",
                             help="the backtest folder to check trust against (default: the "
                                  "newest matching one in --out); 'none' skips the check")
        if name == "dashboard":
            out.add_argument("--backtest", metavar="FOLDER",
                             help="reuse this backtest folder (default: the newest matching one "
                                  "in --out, else run a new backtest)")
            out.add_argument("--html", help="the HTML file to write (default: "
                                            "<city name>_dashboard.html)")
            out.add_argument("--no-explain", action="store_true",
                             help="leave out the \"What's driving it\" tab (saves about a "
                                  "second per area per week ahead)")
            words = p.add_argument_group("wording (how the page names the city and its numbers)")
            words.add_argument("--info", help="JSON file of CityInfo fields (label, area_word, "
                                              "unit, unit_short, source, ...)")
            words.add_argument("--label", help="the city's name (default: --name)")
            words.add_argument("--area-word", help="one area: neighborhood, ZIP code, district "
                                                   "(default: area)")
            words.add_argument("--areas-word", help="several areas (default: area word + s)")
            words.add_argument("--unit", help="the full unit, used in sentences")
            words.add_argument("--unit-short", help="the unit on axes and in tooltips")
            words.add_argument("--source", help="where the weekly numbers come from")
    return parser


WORDING = ("label", "area_word", "areas_word", "unit", "unit_short", "source")


def _info(args, city):
    from dataclasses import replace

    from .dashboard.info import CityInfo

    if args.info:
        info = CityInfo.from_json(args.info)
    elif args.sample:
        info = CityInfo.for_sample(args.sample)
    else:
        info = CityInfo(label=city.label or city.name)
    changes = {k: getattr(args, k) for k in WORDING if getattr(args, k) is not None}
    if "area_word" in changes and "areas_word" not in changes:
        changes["areas_word"] = changes["area_word"] + "s"
    return replace(info, **changes) if changes else info


def _boundaries(args) -> tuple[str | None, str | None]:
    """The boundary file and its id column, from the flags or the --city file."""
    if args.city and not args.areas:
        spec_path = Path(args.city)
        spec = json.loads(spec_path.read_text())
        areas = spec.get("areas")
        if areas and not Path(areas).is_absolute():
            areas = str(spec_path.parent / areas)
        return areas, args.id_col or spec.get("id_col")
    return args.areas, args.id_col


def _dashboard(args, city, common) -> None:
    try:
        import shiny  # noqa: F401
    except ImportError:
        raise UsageError('the dashboard needs shiny: pip install "areaFluForecast[dashboard]"') \
            from None
    from .backtest import BacktestResult, backtest, latest_backtest
    from .dashboard import dashboard
    from .errors import TrustWarning
    from .forecast import forecast

    if "gnn_st" not in args.models:
        raise UsageError("the dashboard is built around the graph model; keep gnn_st in --models.")
    info = _info(args, city)
    areas, id_col = _boundaries(args)
    if areas is None and not city.centroids:
        raise UsageError("the maps need a boundary file (--areas), or --centroids.")
    if args.backtest:
        bt = BacktestResult.load(args.backtest)
    else:
        bt = latest_backtest(city, args.out)
        if bt is not None:
            print(f"Reusing the backtest in {bt.path}")
    if bt is None:
        seasons = args.season_years or args.seasons
        bt = backtest(city, args.models, seasons=seasons, zero_shot=args.zero_shot, **common)
    warnings.simplefilter("ignore", TrustWarning)
    fc = forecast(city, args.models, zero_shot=args.zero_shot, backtest=bt, save_models=True,
                  **common)
    html = Path(args.html or f"{city.name}_dashboard.html")
    path = dashboard(city, fc, bt, areas=areas, id_col=id_col, info=info,
                     explain=not args.no_explain, out=html, preview=args.quick,
                     progress=not args.no_progress)
    print(f"Dashboard: {path} ({path.stat().st_size / 1e6:.1f} MB); open it in any browser.")


def _run(args) -> None:
    city = _city(args)
    if args.command == "check":
        print(city.summary())
        return
    if (city.context_nodes and args.command in ("backtest", "dashboard")
            and "gnn_st" in args.models and "gnn_st_nocontext" not in args.models):
        # The backtest shows whether the outside places help: same model, with and without.
        args.models = [*args.models, "gnn_st_nocontext"]
    common = dict(horizons=args.horizons, configs=_configs(args), tune=args.tune,
                  out_dir=args.out, init_from=_init_from(args), seed=args.seed,
                  progress=not args.no_progress, device=args.device)
    if args.command == "dashboard":
        _dashboard(args, city, common)
        return
    if args.command == "backtest":
        from .backtest import backtest
        seasons = args.season_years or args.seasons
        backtest(city, args.models, seasons=seasons, zero_shot=args.zero_shot, **common)
        return
    from .forecast import forecast
    chosen = args.backtest or "latest"
    if chosen.lower() == "none":
        chosen = None
    # The trust check is printed below; don't repeat each note as a warning.
    from .errors import TrustWarning
    warnings.simplefilter("ignore", TrustWarning)
    result = forecast(city, args.models, zero_shot=args.zero_shot, backtest=chosen,
                      save_models=args.save_models, **common)
    print(result.summary().to_string(index=False))
    if result.warnings:
        print("\nTrust check:\n" + "\n".join(f"  - {w}" for w in result.warnings))


def main(argv=None) -> int:
    from .errors import DataError

    parser = _parser()
    args = parser.parse_args(argv)
    try:
        with warnings.catch_warnings():
            _run(args)
    except UsageError as error:
        parser.print_usage(sys.stderr)
        print(f"areaflu: error: {error}", file=sys.stderr)
        return EXIT_USAGE
    except (DataError, FileNotFoundError, IsADirectoryError, json.JSONDecodeError) as error:
        print(f"areaflu: error: {error}", file=sys.stderr)
        return EXIT_DATA
    except ValueError as error:
        print(f"areaflu: error: {error}", file=sys.stderr)
        return EXIT_USAGE
    return 0


if __name__ == "__main__":
    sys.exit(main())
