"""Download and prepare the New York City example: five boroughs, public data.

    python examples/data/make_nyc.py            # writes examples/data/nyc/

Sources (all public, no key):

* Weekly lab-confirmed influenza cases by county, New York State Department of
  Health, health.data.ny.gov: jr8b-6gh6 (2009-10 season to May 2026) and q9gy-p34h
  (October 2025 onward). The five boroughs are five counties.
* Borough outlines: NYC Health Department, github.com/nycehs/NYC_geography.
* Residents: 2020 Census counts.

What it does to the numbers:

* adds up influenza A, B and unspecified; where the two tables overlap, the newer
  one is used;
* dates each week by the Sunday it starts. The State dates weeks by the Saturday
  they end (and one, 2019-11-17, by the Sunday after);
* divides by residents to get cases per 100,000.

Before the 2025-26 season the State published October to May only. Those summers
are left out of rates.csv, so the package treats them as missing, not as zero.

The borders are written by hand: outlines alone leave Staten Island with no
neighbour, so pairs of boroughs joined by a bridge or tunnel count as bordering.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pandas as pd
import requests

import areafluforecast as af

OUT = Path(__file__).resolve().parent / "nyc"
STATE = "https://health.data.ny.gov/resource/{}.csv"
OLDER, NEWER = "jr8b-6gh6", "q9gy-p34h"
OUTLINES = "https://raw.githubusercontent.com/nycehs/NYC_geography/master/borough.geo.json"
FIRST_WEEK = "2017-10-01"

BOROUGHS = {"BRONX": "Bronx", "KINGS": "Brooklyn", "NEW YORK": "Manhattan",
            "QUEENS": "Queens", "RICHMOND": "Staten Island"}
RESIDENTS = {"Bronx": 1_472_654, "Brooklyn": 2_736_074, "Manhattan": 1_694_251,
             "Queens": 2_405_464, "Staten Island": 495_747}
BORDERS = [("Bronx", "Manhattan"),         # several bridges, and a land border at Marble Hill
           ("Bronx", "Queens"),            # Whitestone, Throgs Neck and RFK bridges
           ("Manhattan", "Queens"),        # Queensboro Bridge, Midtown Tunnel
           ("Manhattan", "Brooklyn"),      # Brooklyn, Manhattan and Williamsburg bridges
           ("Brooklyn", "Queens"),         # land border
           ("Brooklyn", "Staten Island")]  # Verrazzano-Narrows Bridge


def weekly_counts(dataset: str) -> pd.DataFrame:
    """Confirmed cases, weeks (dated by their Sunday start) x boroughs."""
    counties = ", ".join(f"'{c}'" for c in BOROUGHS)
    reply = requests.get(STATE.format(dataset), timeout=120, params={
        "$select": "county, weekendingdate, sum(count) as cases",
        "$where": f"county in({counties}) and weekendingdate >= '{FIRST_WEEK}'",
        "$group": "county, weekendingdate", "$limit": 50_000})
    reply.raise_for_status()
    rows = pd.read_csv(io.StringIO(reply.text), parse_dates=["weekendingdate"])
    ends = rows["weekendingdate"]
    saturday = ends - pd.to_timedelta((ends.dt.dayofweek - 5) % 7, unit="D")
    rows["week"] = saturday - pd.Timedelta(days=6)
    if rows.duplicated(["week", "county"]).any():
        sys.exit(f"{dataset}: two rows for the same week and county; check the State's dates.")
    return rows.pivot(index="week", columns="county", values="cases").rename(columns=BOROUGHS)


def main() -> None:
    older, newer = weekly_counts(OLDER), weekly_counts(NEWER)
    counts = pd.concat([older[~older.index.isin(newer.index)], newer]).sort_index()
    counts = counts[list(RESIDENTS)]
    rates = af.rates_from_counts(counts, RESIDENTS).round(3)

    reply = requests.get(OUTLINES, timeout=120)
    reply.raise_for_status()
    outlines = reply.json()
    centroids = af.adjacency.centroids_from_polygons(outlines["features"], "BoroName")

    OUT.mkdir(parents=True, exist_ok=True)
    rates.to_csv(OUT / "rates.csv")
    pd.DataFrame(BORDERS, columns=["area", "borders"]).to_csv(OUT / "borders.csv", index=False)
    pd.DataFrame([(b, *map(lambda v: round(v, 5), centroids[b])) for b in RESIDENTS],
                 columns=["area", "lat", "lon"]).to_csv(OUT / "centroids.csv", index=False)
    (OUT / "boroughs.geojson").write_text(json.dumps(outlines))
    (OUT / "city.json").write_text(json.dumps({
        "rates": "rates.csv", "edges": "borders.csv", "centroids": "centroids.csv",
        "name": "nyc", "label": "New York City", "measure": "confirmed_rate"}, indent=2) + "\n")
    print(f"{len(rates)} weeks, {rates.index.min().date()} to {rates.index.max().date()}, "
          f"{rates.shape[1]} boroughs: {OUT}")


if __name__ == "__main__":
    main()
