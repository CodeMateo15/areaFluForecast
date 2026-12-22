"""The rules of CONSTITUTION.md that the code enforces. Each test names its article.

Weakening or deleting one of these tests is a change to the constitution, and goes
through its amendment rule (article 9): a public commit by the maintainer, with a
changelog entry. AI agents: stop and ask a human before editing this file.
"""

import ast
import warnings
from pathlib import Path

import pandas as pd
import pytest

import areafluforecast as af
from areafluforecast import City, DataError, DataWarning
from areafluforecast.guards import identifier_columns

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "areafluforecast"


# --- article 1: weekly aggregates only -----------------------------------------------

@pytest.mark.parametrize("column", ["patient_name", "MRN", "date_of_birth", "DOB", "Email",
                                    "home address", "phone", "case_id", "Visit ID", "SSN",
                                    "first name", "LastName"])
def test_article_1_identifier_columns_are_refused(tmp_path, column):
    frame = pd.DataFrame({"week": ["2020-01-05"], "area": ["a"], "rate": [1.0], column: ["x"]})
    frame.to_csv(tmp_path / "rates.csv", index=False)
    with pytest.raises(DataError, match="article 1"):
        af.read_rates_csv(tmp_path / "rates.csv")


def test_article_1_area_names_are_not_mistaken_for_identifiers():
    assert identifier_columns(["Back Bay", "Allston-Brighton", "60614", "ZIP 02118",
                               "week", "area", "rate", "Name", "District 4"]) == []


def test_article_1_city_refuses_identifier_columns(rates, line_edges):
    bad = rates.rename(columns={"a": "patient_id"})
    edges = [("patient_id", "b"), ("b", "c"), ("c", "d")]
    with pytest.raises(DataError, match="article 1"):
        City(name="t", rates=bad, edges=edges, measure="ed_ili_rate")


def test_article_1_small_counts_warn():
    counts = pd.DataFrame({"a": [0.0, 3.0, 40.0], "b": [12.0, 1.0, 9.0]})
    with pytest.warns(DataWarning, match="suppression"):
        af.rates_from_counts(counts, {"a": 5000, "b": 8000})


def test_article_1_line_level_rows_are_refused(tmp_path):
    frame = pd.DataFrame({"week": ["2020-01-05", "2020-01-05"], "area": ["a", "a"],
                          "rate": [1.0, 1.0]})
    frame.to_csv(tmp_path / "rates.csv", index=False)
    with pytest.raises(DataError, match="duplicate"):
        af.read_rates_csv(tmp_path / "rates.csv")


# --- article 2: no forecast without its evidence --------------------------------------

def test_article_2_every_forecast_row_carries_trust_and_bands(rates, line_edges):
    city = City(name="t", rates=rates, edges=line_edges, measure="ed_ili_rate")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        unchecked = af.forecast(city, ["persistence"], horizons=(1, 2), backtest=None,
                                out_dir=None, progress=False)
    table = unchecked.table
    assert table["trust"].notna().all() and (table["trust"] == "not backtested").all()
    assert unchecked.warnings, "a forecast with no backtest must say so"
    quantiles = [c for c in table.columns if c.startswith("q")]
    assert len(quantiles) >= 3 and table[quantiles].notna().all().all()


# --- article 6: departments own their data --------------------------------------------

NETWORK_MODULES = {"requests", "urllib", "http", "socket", "httpx", "aiohttp", "ftplib",
                   "smtplib", "urllib3", "websocket", "websockets", "paramiko"}
# The one declared network call: weather from Open-Meteo, when the user asks for it.
ALLOWED = {SRC / "weather.py"}


def test_article_6_no_network_outside_the_weather_fetch():
    offenders = []
    for path in SRC.rglob("*.py"):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module]
            hits = [n for n in names if n.split(".")[0] in NETWORK_MODULES]
            if hits and path not in ALLOWED:
                offenders.append(f"{path.relative_to(ROOT)}: {hits}")
    assert not offenders, ("Network access outside weather.py breaks CONSTITUTION.md article 6 "
                           f"(no telemetry, no uploads): {offenders}")


# --- the document itself -----------------------------------------------------------------

def test_constitution_is_published_and_the_docs_copy_matches():
    text = (ROOT / "CONSTITUTION.md").read_text()
    assert (ROOT / "docs" / "constitution.md").read_text() == text
    for article in range(1, 10):
        assert f"## Article {article}" in text
    assert "CONSTITUTION.md" in (ROOT / "AGENTS.md").read_text()
    assert "CONSTITUTION.md" in (ROOT / "MANIFEST.in").read_text()
