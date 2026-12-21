"""Checks that enforce areaFluForecast's constitution (CONSTITUTION.md).

The package takes weekly aggregates per area and nothing else (article 1). These
checks refuse data that looks like person- or visit-level records. They also
warn about small counts, which can identify people once published.
tests/test_constitution.py locks them in. Weakening one is a change to the
constitution, and goes through its amendment rule.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Iterable

import numpy as np
import pandas as pd

from .errors import DataError, DataWarning

ARTICLE_1 = ("areaFluForecast takes weekly aggregates per area only, never records about "
             "people or visits (CONSTITUTION.md, article 1).")

# Column names that only a person- or visit-level record has. Tokens are matched
# after lower-casing and splitting on anything that isn't a letter or digit.
IDENTIFIER_TOKENS = frozenset({
    "patient", "mrn", "dob", "ssn", "phone", "telephone", "email", "address",
    "surname", "firstname", "lastname", "fullname", "birthdate", "encounter",
})
IDENTIFIER_PHRASES = (
    ("first", "name"), ("last", "name"), ("full", "name"), ("patient", "name"),
    ("date", "of", "birth"), ("birth", "date"), ("medical", "record"), ("social", "security"),
    ("case", "id"), ("visit", "id"), ("person", "id"), ("record", "id"), ("encounter", "id"),
)

SMALL_COUNT = 5     # a common small-cell suppression limit; departments' own rules vary


def _tokens(name: object) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", str(name).lower()) if t]


def identifier_columns(columns: Iterable[object]) -> list[str]:
    """The column names that look like they identify a person or a visit."""
    found = []
    for column in columns:
        tokens = _tokens(column)
        joined = "".join(tokens)
        hit = bool(set(tokens) & IDENTIFIER_TOKENS) or joined in IDENTIFIER_TOKENS or any(
            all(word in tokens for word in phrase) for phrase in IDENTIFIER_PHRASES)
        if hit:
            found.append(str(column))
    return found


def refuse_identifiers(columns: Iterable[object], where: str = "the rates") -> None:
    """DataError if `columns` include identifier-like names (article 1)."""
    found = identifier_columns(columns)
    if found:
        raise DataError(f"{where} has columns that look like they identify people or visits: "
                        f"{found}. {ARTICLE_1} Aggregate to one rate per area per week first, "
                        "and leave these columns out.")


def warn_small_counts(counts: pd.DataFrame, limit: int = SMALL_COUNT) -> int:
    """Warn when non-zero counts below `limit` appear; return how many area-weeks."""
    values = counts.to_numpy(dtype=float)
    small = int(np.sum((values > 0) & (values < limit)))
    if small:
        warnings.warn(
            f"{small} area-weeks have between 1 and {limit - 1} cases. Small counts can "
            "identify people once published. Apply your department's suppression rule "
            "before sharing these rates or a dashboard made from them, and leave suppressed "
            "weeks blank (CONSTITUTION.md, article 1).", DataWarning, stacklevel=3)
    return small
