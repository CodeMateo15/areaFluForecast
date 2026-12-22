# The areaFluForecast constitution

areaFluForecast gives public health departments short-term influenza forecasts
for their neighborhoods, ZIP codes or districts. Forecasts about places where
people live can help or harm them. This document sets out the lines the project
does not cross, why, and how the code holds to them.

**Who it binds.** It binds the project: its maintainers, its contributors, and
the AI coding agents that work on it (see [Article 8](#article-8-ai-agents-stop-and-ask-a-human)).
It is also a public statement of what the software does and does not do, so a
health department, a resident or a reviewer can hold the project to it.

**What it is not.** The package is MIT-licensed, and this document does not
change the license. MIT lets anyone use the code for any purpose. This is the
project's commitment and the rules its code enforces, not a legal restriction
on users. Where a rule can be enforced in code, the code enforces it, and
`tests/test_constitution.py` checks that it still does.

Each article gives the rule, why it exists, and how the package holds to it.

## Article 1. Weekly aggregates only

**Rule.** The package takes weekly counts or rates per area, and nothing finer.
It never takes, asks for, or produces records about individual people or visits.
It never tries to re-identify anyone, never works out suppressed cells from other
numbers, and leaves suppressed or missing weeks blank rather than filling them
in as if they were observed.

**Why.** Small areas and small numbers can point to individuals. A forecasting
tool has no need for anything finer than the weekly aggregates departments
already publish.

**How.** Rates must be one value per area per week, and duplicate week/area rows
are refused. Tables whose columns look like identifiers (patient, MRN, date of
birth, address, phone, email, case or visit ID, ...) are refused with a pointer
to this article (`areafluforecast.guards`). `rates_from_counts` warns when it
sees counts between 1 and 4, so the department's own suppression rule is applied
before anything is shared. Missing weeks stay missing: the models impute them
from the past only, as inputs, and never score against them.

## Article 2. No forecast without its evidence

**Rule.** Every forecast travels with two things: its track record against
persistence ("next week looks like this week") on the department's own past
seasons, and its uncertainty range. Neither is stripped, hidden or overstated.
Data are never invented, altered or selected to make a model pass that check.

**Why.** A forecast that looks precise but has never been tested is worse than
no forecast. It invites decisions it cannot support.

**How.** `forecast()` attaches a trust label to every row: what the backtest
found, "not backtested", or "backtested with other settings" when the verdict
doesn't carry over. It warns when there is no backtest. Every forecast has
quantile bands. The dashboard shows the label and bands on every page and marks
models that did not beat persistence.

## Article 3. Honest claims

**Rule.** Say what the numbers are, and claim no more than the evidence shows.

- **Label the measure.** Emergency-department visits for influenza-like illness
  (ED ILI) per 100,000 is what the package was built and validated on.
  Lab-confirmed influenza cases per 100,000 is a different measure, and so is
  any other a department describes. Never present one as another. Never mix
  measures across the areas being forecast.
- **Don't sell it as early warning.** The forecasts run late at turning points
  ([Limits](https://areafluforecast.readthedocs.io/en/latest/limits/)). They are not an early warning of when a season
  turns.
- **Report accuracy as measured.** Never claim more accuracy than the backtest
  on that city's data shows.

**Why.** Public trust is lost by one overstated claim and is hard to win back.
Departments make decisions on these numbers.

**How.** A city states its measure (`measure=`). Without one the package assumes
ED ILI per 100,000, says so in a warning, and records it. Counts are refused as
model input until converted to rates. The measure is written into every saved
run, model file and dashboard. Models trained on one measure warn when applied
to another. The docs and dashboard state the lag.

## Article 4. It informs people; it doesn't decide about people

**Rule.** The package is for public health planning: staffing, outreach,
vaccination clinics, messaging. It is not for decisions about individual people,
such as clinical diagnosis or treatment, insurance, employment, housing,
immigration or policing. It is not for penalizing, stigmatizing or
disinvesting from neighborhoods ("redlining"), or for monitoring particular
groups of people. Humans make the decisions; the forecast is one input.

**Why.** Area forecasts describe places, not people, and they carry error. Using
them against residents would turn a public-health tool into a harm.

**How.** The package forecasts area rates only and has no notion of a person. The
docs and dashboard describe the intended use. Contributions that add features
for the uses above are declined.

## Article 5. Equity

**Rule.** Report how well the models do in each area, and don't hide the areas
where they do worse.

**Why.** An average can look good while some neighborhoods are served badly,
often the ones with the least data or the most need.

**How.** The backtest scores every area, and the dashboard's Track record tab
shows them. Results are reported as measured, never filtered to the flattering
ones.

## Article 6. Departments own their data

**Rule.** The package sends no telemetry, uploads nothing, and makes no network
calls except the ones a user asks for. Today that is one: the optional weather
fetch from Open-Meteo, which sends area centroid coordinates and dates, never
health data. Any future sharing (context data from other places, regional
networks, forecast hubs) is opt-in, limited to public weekly aggregates with
their measure declared, and revocable.

**Why.** Health departments are custodians of their residents' data. A tool that
moved it without being asked would break that trust and, often, the law.

**How.** `tests/test_constitution.py` fails if any module other than the weather
fetch imports a networking library. The dashboard is one offline HTML file with
no external requests. Context nodes read files the user provides. The design for
opt-in networks ([Networks](https://areafluforecast.readthedocs.io/en/latest/networks/)) builds on these rules.

## Article 7. Open and reproducible

**Rule.** The code stays open source (MIT). Methods cite their sources. Runs are
reproducible from their saved settings. Every change that affects results is
recorded in the changelog.

**Why.** Public health decisions deserve methods anyone can inspect and rerun.

**How.** Saved runs record their settings, data fingerprint, package version and
measure. Releases are archived with a DOI. The references page lists the papers
each method comes from.

## Article 8. AI agents: stop and ask a human

AI coding agents (any of them) that work on this repository must **stop, not
make the change, and ask a human maintainer** when a task would:

1. accept, ask for, store or produce person- or visit-level records, or weaken
   the identifier or duplicate-row checks (Article 1);
2. back-calculate suppressed cells, fill suppressed weeks as observed, or hide
   small-count warnings (Article 1);
3. remove, hide or soften a trust label, the uncertainty bands, the persistence
   comparison or the "not backtested" warnings (Article 2);
4. invent, alter or cherry-pick data, scores or results, or tune on the
   scored seasons to pass the backtest (Article 2);
5. drop or blur the measure label, present ED ILI as confirmed flu (or the
   reverse), mix measures across forecast areas, or claim accuracy or early
   warning beyond the evidence (Article 3);
6. add features for decisions about individuals, or for targeting, ranking for
   penalties, or monitoring people or groups (Article 4);
7. hide or average away per-area accuracy (Article 5);
8. add telemetry, analytics, uploads, remote logging, or any network call
   beyond the declared weather fetch, or make sharing anything but opt-in
   (Article 6);
9. delete, skip or weaken a test in `tests/test_constitution.py`, or edit this
   document, without the maintainer's explicit request (Article 9).

When in doubt, treat the task as crossing a line and ask. Explain which article
it touches. Asking costs a minute; crossing one of these lines can cost the
public's trust.

## Article 9. Amendments

**Rule.** Only the maintainer amends this document, in a public commit with a
changelog entry saying what changed and why. A guard in code is never removed
or weakened silently. If one changes, this document and its test change in the
same commit.

**Why.** Rules that can change quietly are not rules.

**How.** `tests/test_constitution.py` checks that this document is published,
that its copy in the docs matches, and that the guards hold.
