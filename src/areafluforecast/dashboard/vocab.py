"""Wording per audience, and which tabs each one sees.

Public is the default: anyone checking on flu near them. Plain words, no
scoring jargon. Briefing is for a health-department lead deciding what to say
this week: plain words, the graph model up front. Analyst keeps the same pages
and adds the numbers behind them (scores, p-values, the full forecast table).
"""

MODES = {"public": "Public", "briefing": "Health department", "analyst": "Analyst"}
DEFAULT_MODE = "public"

TABS = {
    "public": ["outlook", "detail", "drivers", "severity", "all", "record", "how"],
    "briefing": ["outlook", "detail", "drivers", "severity", "all", "record", "how"],
    "analyst": ["outlook", "detail", "drivers", "severity", "all", "record", "table", "how"],
}


def tab_titles(area_word: str, areas_word: str) -> dict[str, str]:
    return {
        "outlook": "This week", "detail": area_word.capitalize(), "drivers": "What's driving it",
        "severity": "Severity", "all": f"All {areas_word}", "record": "Track record",
        "table": "Forecast table", "how": "How it works",
    }


# Plain-language verdicts from the backtest, keyed by the package's verdict text.
VERDICT = {
    "better than persistence": ("Beats “same as last week”", "good", "✓"),
    "not clearly better than persistence": ("Slightly better, not clearly", "warning", "~"),
    "no better than persistence": ("No better than “same as last week”", "critical", "✕"),
    "worse than persistence": ("Worse than “same as last week”", "critical", "✕"),
    "not enough data": ("Not enough data", "warning", "?"),
    "not backtested": ("Not checked yet", "warning", "?"),
    "reference": ("Reference", "warning", "•"),
}

# What pushed a forecast up or down: (name, short column name, what it means).
DRIVER_LABELS = {
    "level": ("This week's reading", "This week",
              "The rate reported for the latest week, against a usual week at this "
              "time of year."),
    "trend": ("The three weeks before", "Recent weeks",
              "Whether the weeks just before the latest one were climbing or falling."),
    "history": ("Earlier weeks", "Earlier",
                "Weeks 4 to 15 back: how this season has built up so far."),
    "weather": ("Weather", "Weather",
                "Temperature, humidity, rain and wind in the latest week."),
    "calendar": ("Time of year", "Calendar",
                 "Where the forecast week sits on the usual seasonal curve, against the "
                 "weeks the comparison is made with."),
    "context": ("Places outside the city", "Outside",
                "Recent weeks in nearby towns, the region or other cities whose public "
                "data feeds the model; it never forecasts them."),
    "neighbor": ("Neighboring areas", "Neighbors",
                 "What the model picks up from the other areas' recent weeks, "
                 "through the network of bordering areas."),
    "adjust": ("Averaging model runs", "Averaging",
               "The published median averages many randomized runs of the model; this is the "
               "small gap to the single averaged run explained here."),
}
BASE_LABEL = "A usual week at this time of year"
