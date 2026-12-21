"""Context nodes: places outside the city whose public weekly data feeds the graph model
without being forecast or scored."""

import warnings

import numpy as np
import pandas as pd
import pytest
import torch

import areafluforecast as af
from areafluforecast import City, DataError, DataWarning
from areafluforecast.backtest import data_fingerprint
from areafluforecast.configs import resolve, to_json
from areafluforecast.engine import gnn_inputs, make_split, make_window
from areafluforecast.graphs import REGIONAL_WEIGHT, lead_correlation

CPU = torch.device("cpu")


def _context(rates: pd.DataFrame) -> pd.DataFrame:
    """A bordering town that leads area "a" by two weeks, and a state series in
    different units with no border (a regional signal)."""
    return pd.DataFrame({"Town": rates["a"].shift(-2).bfill().ffill() * 1.1,
                         "State": rates.mean(axis=1) / 50}, index=rates.index)


@pytest.fixture
def city(rates, line_edges):
    return City(name="t", rates=rates, edges=line_edges, measure="ed_ili_rate",
                context=_context(rates), context_edges=[("a", "Town")],
                context_measures={"State": "other"})


def _inputs(city, model="gnn_st", year=2022):
    config = resolve(model)
    start, end = city.season_window(year)
    window = make_window(config, 1, start, end)
    split = make_split(city.rates.index, window)
    return gnn_inputs(city, config, city.rates, window, split, CPU), split


def test_city_knows_its_context(city):
    assert city.context_nodes == ["Town", "State"]
    assert city.regional_context == ["State"]
    assert city.context_measure("State") == "other"
    assert city.context_measure("Town") == "ed_ili_rate"
    assert "2 context nodes" in city.summary()
    assert any("regional" in n for n in city.notes)


def test_graph_has_context_nodes_after_areas(city):
    inputs, _ = _inputs(city)
    graph = inputs.graph
    assert graph.n_neigh == 4 and graph.n_context == 2 and graph.n_anchors == 0
    assert graph.node_names[graph.context_slice] == ["Town", "State"]
    town, state = graph.node_names.index("Town"), graph.node_names.index("State")
    assert graph.W[0, town] >= 1.0                       # border to area "a"
    assert all(graph.W[i, state] >= REGIONAL_WEIGHT for i in range(4))
    assert graph.counts["context_borders"] == 1
    # Targets stay the areas only.
    assert inputs.samples.y.shape[1] == 4 and inputs.samples.X.shape[1] == 6


def test_context_rows_are_filled_and_scaled_on_their_own(city):
    inputs, split = _inputs(city)
    X, graph = inputs.samples.X, inputs.graph
    lag0 = X[:, graph.context_slice, 0]
    assert np.abs(lag0).sum() > 0
    # Scaled by each node's own training mean and std: the state's tiny units don't
    # make its features tiny.
    train_rows = [inputs.samples.positions.index(p) for p in split.train]
    assert 0.3 < lag0[train_rows, 1].std() < 3.0


def test_no_leakage_from_future_context(city):
    inputs, split = _inputs(city)
    origin = split.test[len(split.test) // 2]
    changed = city.context.copy()
    changed.iloc[origin + 1:] = changed.iloc[origin + 1:] * 5 + 9
    other = City(name="t", rates=city.rates, edges=city.edges, measure="ed_ili_rate",
                 context=changed, context_edges=city.context_edges,
                 context_measures=city.context_measures)
    again, _ = _inputs(other)
    row = inputs.samples.positions.index(origin)
    assert np.allclose(inputs.samples.X[row], again.samples.X[row])
    assert np.allclose(inputs.graph.W, again.graph.W)


def test_nocontext_variant_drops_them(city):
    inputs, _ = _inputs(city, "gnn_st_nocontext")
    assert inputs.graph.n_context == 0 and inputs.samples.X.shape[1] == 4
    assert to_json(resolve("gnn_st_nocontext"))["context"] is False


def test_cities_without_context_are_unchanged(rates, line_edges):
    plain = City(name="t", rates=rates, edges=line_edges, measure="ed_ili_rate")
    inputs, _ = _inputs(plain)
    assert inputs.graph.n_context == 0
    # Saved settings from 1.3 still match: the new field is left out at its default.
    assert "context" not in to_json(resolve("gnn_st"))
    with_ctx = City(name="t", rates=rates, edges=line_edges, measure="ed_ili_rate",
                    context=_context(rates), context_edges=[("a", "Town")])
    end = rates.index[150]
    assert data_fingerprint(plain, end) != data_fingerprint(with_ctx, end)
    plain_again = City(name="t", rates=rates, edges=line_edges, measure="ed_ili_rate")
    assert data_fingerprint(plain, end) == data_fingerprint(plain_again, end)


def test_lead_correlation_finds_a_leading_series():
    index = pd.date_range("2020-01-05", periods=120, freq="7D")
    wave = pd.Series(np.sin(np.arange(120) / 6.0) + 1.5, index=index)
    leader = wave.shift(-3)              # moves three weeks earlier
    assert lead_correlation(wave, leader) > 0.99
    assert lead_correlation(wave, leader) > wave.corr(leader)


@pytest.mark.parametrize("kwargs, message", [
    (dict(context_edges=[("a", "Nowhere")]), "must join an area to a context node"),
    (dict(context_edges=[("Town", "a")]), "must join an area"),
    (dict(context_measures={"Town": "confirmed_count"}), "rates_from_counts"),
    (dict(context_measures={"Ghost": "ed_ili_rate"}), "not a context column"),
])
def test_bad_context_is_explained(rates, line_edges, kwargs, message):
    with pytest.raises(DataError, match=message):
        City(name="t", rates=rates, edges=line_edges, measure="ed_ili_rate",
             context=_context(rates), **kwargs)


def test_context_names_cannot_be_areas(rates, line_edges):
    with pytest.raises(DataError, match="also areas or anchors"):
        City(name="t", rates=rates, edges=line_edges, measure="ed_ili_rate",
             context=rates[["a"]].rename(columns={"a": "a"}))


def test_context_on_other_weekdays_is_refused(rates, line_edges):
    shifted = _context(rates)
    shifted.index = shifted.index + pd.Timedelta(days=1)
    with pytest.raises(DataError, match="week"):
        City(name="t", rates=rates, edges=line_edges, measure="ed_ili_rate", context=shifted)


def test_stale_context_warns(rates, line_edges):
    stale = _context(rates)
    stale.iloc[-6:] = np.nan
    with pytest.warns(DataWarning, match="ends"):
        City(name="t", rates=rates, edges=line_edges, measure="ed_ili_rate", context=stale)


def test_from_files_reads_context_and_its_borders(tmp_path, rates, line_edges):
    rates.rename_axis("week").to_csv(tmp_path / "rates.csv")
    _context(rates).rename_axis("week").to_csv(tmp_path / "context.csv")
    pd.DataFrame(line_edges + [("a", "Town")], columns=["a", "b"]).to_csv(
        tmp_path / "edges.csv", index=False)
    city = City.from_files(tmp_path / "rates.csv", edges=tmp_path / "edges.csv",
                           context=tmp_path / "context.csv", measure="ed_ili_rate")
    assert city.context_edges == [("a", "Town")] and city.regional_context == ["State"]
    assert ("a", "Town") not in city.edges

    saved = af.save_city(city, tmp_path / "saved")
    back = af.load_city(saved)
    assert back.context_nodes == city.context_nodes and back.context_edges == city.context_edges


def test_from_frames_takes_borders_from_the_boundary_file(rates):
    def square(x, name):
        ring = [[x, 0], [x + 1, 0], [x + 1, 1], [x, 1], [x, 0]]
        return {"type": "Feature", "properties": {"id": name},
                "geometry": {"type": "Polygon", "coordinates": [ring]}}
    polygons = [square(i, n) for i, n in enumerate(["a", "b", "c", "d", "Town"])]
    city = City.from_frames("t", rates, polygons=polygons, id_col="id", measure="ed_ili_rate",
                            context=_context(rates))
    assert city.context_edges == [("d", "Town")]
    assert city.regional_context == ["State"]


@pytest.mark.slow
def test_backtest_with_and_without_context(city, tmp_path):
    tiny = {m: {"n_seeds": 1, "epochs": 2, "mc_samples": 4} for m in ("gnn_st", "gnn_st_nocontext")}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bt = af.backtest(city, ["gnn_st", "gnn_st_nocontext"], seasons=[2022], horizons=(1,),
                         configs=tiny, out_dir=tmp_path, progress=False)
    assert {"gnn_st", "gnn_st_nocontext", "persistence"} <= set(bt.predictions["model"])
    assert set(bt.predictions["area"]) == set(city.areas)     # context never scored
    assert bt.meta["context"] == {"Town": "ed_ili_rate", "State": "other"}
    assert bt.meta["measure"] == "ed_ili_rate"
