"""What a city's numbers measure: ED ILI per 100,000 (the validated one), lab-confirmed
per 100,000, or another measure the city describes. Counts are never model input."""

import warnings
from dataclasses import replace

import pandas as pd
import pytest

import areafluforecast as af
from areafluforecast import City, DataError, DataWarning
from areafluforecast.checkpoint import trained_measure
from areafluforecast.measures import MEASURES, check_init_measure, describe


def test_unstated_measure_warns_and_assumes_ed_ili(rates, line_edges):
    with pytest.warns(DataWarning, match="Measure not stated"):
        city = City(name="t", rates=rates, edges=line_edges)
    assert city.measure == "ed_ili_rate"
    assert any("Measure not stated" in n for n in city.notes)
    assert "emergency-department visits for influenza-like illness" in city.summary()


def test_stated_measure_is_quiet_and_shown(rates, line_edges):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DataWarning)
        city = City(name="t", rates=rates, edges=line_edges, measure="confirmed_rate")
        city.with_rates(city.rates)               # copies don't warn again
    assert "lab-confirmed influenza cases per 100,000" in city.summary()
    assert "not the measure the package's published evidence used" in city.summary()


def test_counts_are_refused_with_the_conversion(rates, line_edges):
    with pytest.raises(DataError, match="rates_from_counts"):
        City(name="t", rates=rates, edges=line_edges, measure="confirmed_count")


def test_other_needs_a_description(rates, line_edges):
    with pytest.raises(DataError, match="measure_note"):
        City(name="t", rates=rates, edges=line_edges, measure="other")
    city = City(name="t", rates=rates, edges=line_edges, measure="other",
                measure_note="percent of ED visits for ILI")
    assert city.measure_label == "percent of ED visits for ILI"


def test_unknown_measure_is_refused(rates, line_edges):
    with pytest.raises(DataError, match="not one of"):
        City(name="t", rates=rates, edges=line_edges, measure="hospitalizations")


def test_samples_state_their_measure():
    assert af.load_sample("boston").measure == "ed_ili_rate"
    chicago = af.load_sample("chicago")
    assert chicago.measure == "other" and "activity level" in chicago.measure_label


def test_measure_survives_save_and_load(tmp_path, rates, line_edges):
    city = City(name="t", rates=rates, edges=line_edges, measure="confirmed_rate")
    back = af.load_city(af.save_city(city, tmp_path / "c"))
    assert back.measure == "confirmed_rate"


def test_vocabulary():
    assert MEASURES["ed_ili_rate"].validated
    assert not MEASURES["confirmed_rate"].validated
    assert not MEASURES["confirmed_count"].model_input
    assert describe("other", "ILI level 1-10") == "ILI level 1-10"


def test_bundled_models_count_as_ed_ili():
    weights = af.pretrained("boston", horizons=(1,))
    assert trained_measure(weights[1]) == "ed_ili_rate"


def test_pretrained_on_another_measure_warns():
    with pytest.warns(DataWarning, match="trained on emergency-department"):
        check_init_measure("confirmed_rate", {1: "ed_ili_rate"})
    with warnings.catch_warnings():
        warnings.simplefilter("error", DataWarning)
        check_init_measure("ed_ili_rate", {1: "ed_ili_rate", 2: None})


def test_forecast_and_backtest_record_the_measure(rates, line_edges):
    city = City(name="t", rates=rates, edges=line_edges, measure="confirmed_rate")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bt = af.backtest(city, [], seasons=[2022], horizons=(1,), out_dir=None, progress=False)
        fc = af.forecast(city, ["persistence"], horizons=(1,), backtest=bt, out_dir=None,
                         progress=False)
    assert bt.meta["measure"] == fc.meta["measure"] == "confirmed_rate"
    assert "lab-confirmed" in fc.meta["measure_label"]


def test_dashboard_unit_follows_the_measure(rates, line_edges):
    pytest.importorskip("shiny")
    from areafluforecast.dashboard import CityInfo, _measure_wording

    city = City(name="t", rates=rates, edges=line_edges, measure="confirmed_rate")
    info = _measure_wording(CityInfo(label="T"), city)
    assert info.unit == "lab-confirmed influenza cases per 100,000 residents"
    assert info.unit_short == "confirmed cases per 100k"
    assert info.illness == "lab-confirmed flu"
    given = _measure_wording(replace(CityInfo(label="T"), unit_short="cases/100k"), city)
    assert given.unit_short == "cases/100k"


def test_rates_from_counts_still_converts():
    counts = pd.DataFrame({"a": [10.0, 20.0], "b": [30.0, 0.0]})
    rates = af.rates_from_counts(counts, {"a": 1000, "b": 2000}, per=100_000)
    assert rates.loc[0, "a"] == pytest.approx(1000.0)
