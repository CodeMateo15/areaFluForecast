"""What a dashboard says about its city: names, units and sources.

Everything here is wording, not modelling. The numbers come from the backtest and
the forecast; `CityInfo` only says how to talk about them ("neighborhood" or "ZIP
code", "visits per 100k" or "activity level", whose data it is).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


@dataclass
class CityInfo:
    """How the dashboard names the city, its areas and its numbers.

    label         the city's name, as in "Flu-like illness in Springfield is ..."
    area_word     one area: "neighborhood", "ZIP code", "district"
    areas_word    several areas (default: area_word + "s")
    unit          the full unit, used in sentences
    unit_short    the unit on axes and in tooltips
    fmt           how a value prints ("{:.1f}")
    min_change    a rise must also be at least this big to count as rising
                  (useful on coarse scales, such as a 1-10 activity level)
    cap           the top of a capped scale (values never exceed it), or None
    fixed_levels  three cut points (moderate, high, very high) the city publishes,
                  used instead of severity lines fitted on its history
    source        where the weekly numbers come from, for the "Data" notes
    disclaimer    text the data's terms of use require, shown under the sources
    short_names   shorter display names for long area names
    id_prefix     put before an area's id when it is a bare code ("ZIP ")
    title         the page title (default: "<label> Flu Outlook")
    credit        the footer line (default: a generic research-forecast notice)
    first_reference  the first season severity lines are fitted on; earlier
                  seasons (and the COVID-19 ones) are left out, as in the paper
    flusight_target  the target name in the FluSight-format download
    illness       what the numbers count, as in "Flu-like illness in Springfield is ..."
                  (default: from the city's measure)
    """

    label: str
    area_word: str = "area"
    areas_word: str | None = None
    unit: str = "weekly flu-like illness rate"
    unit_short: str = "rate"
    fmt: str = "{:.1f}"
    min_change: float = 0.0
    cap: float | None = None
    fixed_levels: tuple[float, float, float] | None = None
    source: str = ""
    disclaimer: str = ""
    short_names: dict[str, str] = field(default_factory=dict)
    id_prefix: str = ""
    title: str | None = None
    credit: str | None = None
    first_reference: str = "2022-23"
    covid_seasons: tuple[str, ...] = ("2019-20", "2020-21", "2021-22")
    flusight_target: str = "wk inc flu rate"
    illness: str = "flu-like illness"

    def __post_init__(self) -> None:
        self.areas_word = self.areas_word or self.area_word + "s"
        self.title = self.title or f"{self.label} Flu Outlook"
        if self.fixed_levels is not None:
            levels = tuple(float(v) for v in self.fixed_levels)
            if len(levels) != 3 or list(levels) != sorted(levels):
                raise ValueError("fixed_levels takes three increasing cut points "
                                 "(moderate, high, very high).")
            self.fixed_levels = levels  # type: ignore[assignment]
        self.covid_seasons = tuple(self.covid_seasons)
        try:
            self.fmt.format(1.0)
        except (ValueError, IndexError, KeyError) as error:
            raise ValueError(f"fmt {self.fmt!r} is not a format for one number: {error}") from None

    def as_dict(self) -> dict:
        """The keys the layout reads; unset optional ones are left out, so
        `"cap" in info` means the scale is capped."""
        out = asdict(self)
        for key in ("cap", "fixed_levels"):
            if out[key] is None:
                del out[key]
        return out

    def to_json(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n")
        return path

    @classmethod
    def from_json(cls, path: str | Path) -> CityInfo:
        spec = json.loads(Path(path).read_text())
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(spec) - known)
        if unknown:
            raise ValueError(f"{path}: unknown CityInfo field(s) {', '.join(unknown)}; "
                             f"known: {', '.join(sorted(known))}.")
        return cls(**spec)

    # --- the two cities the package ships samples for ------------------------------
    @classmethod
    def boston(cls) -> CityInfo:
        return cls(
            label="Boston", area_word="neighborhood",
            unit="emergency-department visits for flu-like illness per 100,000 residents",
            unit_short="visits per 100k", min_change=2.0,
            source="Boston Public Health Commission, public influenza dashboard (weekly ED "
                   "visits for influenza-like illness by neighborhood)",
            short_names={"Back Bay/Beacon Hill/Downtown/North End/West End": "Back Bay & Downtown",
                         "Allston/Brighton": "Allston-Brighton"})

    @classmethod
    def chicago(cls) -> CityInfo:
        return cls(
            label="Chicago", area_word="ZIP code",
            unit="flu-like illness activity level, 1 (minimal) to 10 (very high)",
            unit_short="activity level", cap=10,
            # CDC's ILI activity-level bands (minimal 1-3, low 4-5, moderate 6-7,
            # high 8-10), shifted onto the four names the dashboard uses everywhere.
            fixed_levels=(4, 6, 8), min_change=1.0, id_prefix="ZIP ",
            flusight_target="wk ili activity level",
            source="Chicago Department of Public Health, “Influenza Risk Level by ZIP Code” "
                   "on the City of Chicago Data Portal (Illinois ESSENCE ED data)",
            # Required by the City of Chicago Data Portal terms of use.
            disclaimer="This site provides applications using data that has been modified for "
                       "use from its original source, www.cityofchicago.org, the official website "
                       "of the City of Chicago. The City of Chicago makes no claims as to the "
                       "content, accuracy, timeliness, or completeness of any of the data provided "
                       "at this site. The data provided at this site is subject to change at any "
                       "time. It is understood that the data provided at this site is being used "
                       "at one's own risk.")

    @classmethod
    def for_sample(cls, name: str) -> CityInfo:
        presets = {"boston": cls.boston, "chicago": cls.chicago}
        if name not in presets:
            raise ValueError(f"no CityInfo preset for {name!r}; known: {', '.join(presets)}")
        return presets[name]()
