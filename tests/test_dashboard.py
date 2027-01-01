"""The one-file dashboard: wording, maps, the staged folder and the HTML."""

import json
import re
import warnings
from importlib import resources

import numpy as np
import pandas as pd
import pytest

import areafluforecast as af
from areafluforecast import cli
from areafluforecast.dashboard import CityInfo
from areafluforecast.dashboard import stage as st

pytest.importorskip("shiny")

TINY = {"gnn_st": {"n_seeds": 1, "epochs": 2, "mc_samples": 4},
        "lstm": {"n_seeds": 1, "epochs": 2}}


# --- fast: no models -------------------------------------------------------------

def test_assets_ship_with_the_package():
    assets = resources.files("areafluforecast.dashboard") / "assets"
    assert (assets / "styles.css").is_file() and (assets / "app.js").is_file()


def test_city_info_defaults_and_checks():
    info = CityInfo(label="Springfield", area_word="district")
    assert info.areas_word == "districts" and info.title == "Springfield Flu Outlook"
    assert "cap" not in info.as_dict() and "fixed_levels" not in info.as_dict()
    assert CityInfo.chicago().as_dict()["fixed_levels"] == (4.0, 6.0, 8.0)
    with pytest.raises(ValueError, match="three increasing"):
        CityInfo(label="x", fixed_levels=(6, 4, 8))
    with pytest.raises(ValueError, match="fmt"):
        CityInfo(label="x", fmt="{:.1f} {:.1f}")


def test_city_info_json_round_trip(tmp_path):
    info = CityInfo(label="Springfield", unit_short="visits per 100k",
                    short_names={"North End": "N. End"})
    back = CityInfo.from_json(info.to_json(tmp_path / "info.json"))
    assert back == info
    (tmp_path / "bad.json").write_text(json.dumps({"label": "x", "colour": "red"}))
    with pytest.raises(ValueError, match="colour"):
        CityInfo.from_json(tmp_path / "bad.json")


def _squares():
    def square(x, y, name, kind="area"):
        ring = [[x, y], [x + 0.01, y], [x + 0.01, y + 0.01], [x, y + 0.01], [x, y]]
        return {"type": "Feature", "properties": {"NAME": name, "kind": kind},
                "geometry": {"type": "Polygon", "coordinates": [ring]}}
    return {"type": "FeatureCollection",
            "features": [square(-71.0, 42.0, "a"), square(-70.99, 42.0, "b"),
                         square(-71.0, 42.01, "lake", "context")]}


def test_geo_from_geojson_draws_areas_and_context():
    geo = st.geo_from_geojson(_squares(), ["a", "b"], "NAME")
    assert set(geo["areas"]) == {"a", "b"}
    assert geo["areas"]["a"]["d"].startswith("M") and geo["context"]
    ax, _ = geo["areas"]["a"]["c"]
    bx, _ = geo["areas"]["b"]["c"]
    assert ax < bx  # west to east
    assert st.geo_from_geojson(_squares(), ["a", "b"], None)["areas"].keys() == {"a", "b"}
    with pytest.raises(st.StageError, match="No boundary"):
        st.geo_from_geojson(_squares(), ["a", "c"], "NAME")


def test_geo_from_centroids_is_one_dot_per_area():
    geo = st.geo_from_centroids({"a": (42.0, -71.0), "b": (42.0, -70.9), "c": (42.1, -71.0)},
                                ["a", "b", "c"])
    assert set(geo["areas"]) == {"a", "b", "c"} and geo["context"] == ""
    with pytest.raises(st.StageError, match="centroid"):
        st.geo_from_centroids({"a": (42.0, -71.0)}, ["a", "b"])


def test_cli_dashboard_needs_the_graph_model(capsys):
    code = cli.main(["dashboard", "--sample", "boston", "--models", "lstm", "--quick"])
    assert code == cli.EXIT_USAGE
    assert "graph model" in capsys.readouterr().err


def test_missing_shiny_gives_the_install_hint(monkeypatch):
    import sys

    from areafluforecast import dashboard as dash
    monkeypatch.setitem(sys.modules, "shiny", None)
    with pytest.raises(ImportError, match=r"areaFluForecast\[dashboard\]"):
        dash._need_shiny()


# --- slow: tiny models on the Boston sample ------------------------------------------

@pytest.fixture(scope="module")
def run(tmp_path_factory):
    city = af.load_sample("boston")
    runs = tmp_path_factory.mktemp("runs")
    models = ("gnn_st", "lstm")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bt = af.backtest(city, models, seasons=[2024], horizons=(1, 2), configs=TINY,
                         out_dir=runs, progress=False)
        fc = af.forecast(city, models, horizons=(1, 2), configs=TINY, backtest=bt,
                         out_dir=runs, save_models=True, progress=False)
    return city, fc, bt


def _tabs(html: str) -> set[str]:
    return set(re.findall(r'class="nav-link[^"]*"[^>]*data-value="(\w+)"', html)
               + re.findall(r'data-value="(\w+)"[^>]*class="nav-link', html))


@pytest.mark.slow
def test_dashboard_end_to_end(run, tmp_path):
    from areafluforecast.dashboard import dashboard
    city, fc, bt = run
    out = dashboard(city, fc, bt, info=CityInfo.boston(), out=tmp_path / "boston.html",
                    data_dir=tmp_path / "staged", n_perm=8, preview=True)
    html = out.read_text()
    assert {"outlook", "detail", "drivers", "severity", "all", "record", "table", "how"} \
        <= _tabs(html)
    assert "Boston Flu Outlook" in html and "Preview numbers." in html
    # Nothing fetched from anywhere: the file opens from disk or an email attachment.
    assert not re.findall(r'<(?:script|link|img|iframe)\b[^>]*\b(?:src|href)="(?!#|data:)', html)
    staged = tmp_path / "staged"
    meta = json.loads((staged / "meta.json").read_text())
    assert meta["ensemble"]["members"] == ["gnn_st", "lstm"] and meta["horizons"] == [1, 2]
    forecast = (staged / "forecast.csv").read_text()
    assert ",avg," in forecast and ",persistence," in forecast
    assert (staged / "drivers.csv").exists() and (staged / "backtest_area_scores.csv").exists()


@pytest.mark.slow
def test_tabs_drop_out_when_their_data_is_missing(run, tmp_path):
    from areafluforecast.dashboard import dashboard
    city, fc, bt = run
    # No completed seasons on or after first_reference: no severity lines, so no
    # Severity tab, no levels and no "Severity lines" switch.
    info = CityInfo(label="Testville", first_reference="2090-91")
    html = dashboard(city, fc, bt, info=info, explain=False,
                     out=tmp_path / "t.html").read_text()
    tabs = _tabs(html)
    assert "severity" not in tabs and "drivers" not in tabs and "outlook" in tabs
    assert 'id="basis"' not in html
    assert "Testville Flu Outlook" in html


def _city_data(history, info=None):
    from areafluforecast.dashboard.data import CityData

    empty = pd.DataFrame()
    return CityData(key="t", info=info or {}, meta={"origin": str(history.index.max().date())},
                    forecast=empty, history=history, comparison=empty, bt_scores=empty,
                    live_scores=None, trust_notes=[], geo={}, edges=[])


def test_seasons_without_summer_weeks_still_count():
    """Surveillance that runs October to May gives about 33 weeks a season."""
    weeks = pd.date_range("2021-08-01", "2024-12-15", freq="7D")
    history = pd.DataFrame({"a": 10.0, "b": 20.0}, index=weeks)
    summer = history.index.month.isin([6, 7, 8, 9])
    october_to_may = _city_data(history[~summer].reindex(weeks))
    assert list(october_to_may.past_seasons()) == ["2021-22", "2022-23", "2023-24"]
    # A season first seen in January has lost its rise and maybe its peak.
    late = history.copy()
    late.loc[:"2022-01-01"] = np.nan
    assert list(_city_data(late).past_seasons()) == ["2022-23", "2023-24"]
