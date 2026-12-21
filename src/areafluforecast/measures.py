"""What a city's weekly numbers measure.

The package was built, and its published evidence was gathered, on one measure:
**emergency-department visits for influenza-like illness (ED ILI) per 100,000
residents**. Many health departments have something else, most often
lab-confirmed influenza, as counts or as rates per 100,000. Those behave
differently. Confirmed cases depend on how much testing is done, are reported
later, and are small numbers in small areas. So a city says which measure it
has, and every output carries it.

    city = af.City.from_files("rates.csv", areas="areas.geojson", id_col="name",
                              measure="confirmed_rate")

Counts are never model input. Areas differ in population, so 10 cases is a lot
in one area and nothing in another. Convert first:
`af.rates_from_counts(counts, population)`.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

from .errors import DataError, DataWarning

DEFAULT_MEASURE = "ed_ili_rate"


@dataclass(frozen=True)
class Measure:
    key: str
    label: str                 # what the numbers are, in a sentence fragment
    unit_short: str            # for chart axes and tables
    validated: bool            # covered by the package's published evidence
    model_input: bool = True   # usable as rates by the models


MEASURES: dict[str, Measure] = {m.key: m for m in (
    Measure("ed_ili_rate",
            "emergency-department visits for influenza-like illness per 100,000 residents",
            "ED ILI visits per 100k", validated=True),
    Measure("confirmed_rate", "lab-confirmed influenza cases per 100,000 residents",
            "confirmed cases per 100k", validated=False),
    Measure("confirmed_count", "lab-confirmed influenza case counts", "confirmed cases",
            validated=False, model_input=False),
    Measure("other", "another weekly influenza measure", "rate", validated=False),
)}

COUNT_HINT = ("Counts can't be forecast across areas of different sizes. Convert them "
              "to rates per 100,000 with af.rates_from_counts(counts, population) and pass "
              "measure='confirmed_rate'.")


def check_measure(measure: str, note: str = "", *, what: str = "the rates") -> Measure:
    """The Measure for `measure`, or a DataError saying what to pass."""
    if measure not in MEASURES:
        raise DataError(f"measure={measure!r} for {what} is not one of "
                        f"{', '.join(MEASURES)}. Use 'other' with measure_note='...' for "
                        "anything else.")
    found = MEASURES[measure]
    if not found.model_input:
        raise DataError(f"{what} are {found.label}. {COUNT_HINT}")
    if measure == "other" and not note.strip():
        raise DataError("measure='other' needs measure_note describing the numbers, e.g. "
                        "'ILI activity level, 1-10' or 'percent of ED visits for ILI'.")
    return found


def describe(measure: str, note: str = "") -> str:
    """One line for summaries, reports and dashboards."""
    if measure == "other":
        return note.strip() or MEASURES["other"].label
    return MEASURES[measure].label


def unit_short(measure: str, note: str = "") -> str:
    if measure == "other":
        return note.strip() or MEASURES["other"].unit_short
    return MEASURES[measure].unit_short


def unstated_note() -> str:
    return ("Measure not stated, so ED ILI visits per 100,000 is assumed. Pass "
            "measure= ('ed_ili_rate', 'confirmed_rate' or 'other').")


def warn_unstated(stacklevel: int = 3) -> None:
    warnings.warn(unstated_note(), DataWarning, stacklevel=stacklevel)


def check_init_measure(city_measure: str, init_measures: dict[int, str | None]) -> None:
    """Warn when saved weights were trained on a different measure than the city's."""
    others = {m for m in init_measures.values() if m and m != city_measure}
    if others:
        warnings.warn(
            f"The saved models were trained on {', '.join(describe(m) for m in sorted(others))}, "
            f"but this city's numbers are {describe(city_measure)}. Backtest before trusting "
            "them.", DataWarning, stacklevel=3)
