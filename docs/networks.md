# Networks: places outside your city

Flu doesn't stop at a city line. It moves along commuting and travel links
(Viboud et al. 2006), so a rise in one place can come before a rise in another.
This page covers what the package does about that today, and what a wider
network of cities would take.

## The question

> When cases go up in San Diego, can that help forecast Boston, Washington,
> Austin or Miami?

**Possibly, and the package can now test it on your data.** Places outside your
city can feed your forecasts as **context nodes**. The graph model reads their
recent weeks, and the backtest shows whether that helps. What it can't promise
is that it *will* help. The order in which cities rise changes from season to
season. Nearby places usually say more than distant ones, and a state or
national series often already carries most of what distant cities would add.
On Boston's data, none of the outside places we tried helped reliably (see
[What we found on Boston](#what-we-found-on-boston-no-reliable-gain-so-far)).

## What works today

### Neighbours with the same measure: add them as areas

If a neighbouring town reports the same measure in the same way, the simplest
option is to make it one of your areas. Put its column in the rates and its
polygon in the boundary file. It is then forecast and scored like the others,
and its borders with your areas come from the shared boundary file.

### Everything else: context nodes

A **context node** is a place whose public weekly series feeds the graph model
but is **never forecast or scored**. Use one when:
- the place reports a **different measure** (a state's ILI percentage, a
  county's lab-confirmed rate), or
- you want its signal without taking responsibility for forecasting it, or
- it's **far away** and shares no border (another city, a region, the state).

```python
city = af.City.from_files(
    "rates.csv", areas="areas.geojson", id_col="NAME", measure="ed_ili_rate",
    context="context.csv",                              # weeks x places, like the rates
    context_measures={"Massachusetts": "other", "San Diego": "confirmed_rate"})
bt = af.backtest(city, ["gnn_st", "gnn_st_nocontext"])  # with and without them
bt.comparison
```

```bash
areaflu backtest --rates rates.csv --areas areas.geojson --id-col NAME \
    --context context.csv           # adds gnn_st_nocontext to compare automatically
```

**How they connect:**
- **Bordering places** come from the boundary file, when it includes their
  polygons, or from the edge list. They are linked to the areas they touch.
- **Places with no border** (a state, a region, a distant city) are *regional*
  signals, linked to every area.
- **Lead-aware correlation.** With correlation edges on (the default), a context
  place is also linked to each area its curve *leads*. The link uses the best
  correlation between the area at week *t* and the place at *t* − *k*, for *k*
  from 0 to 4 weeks, computed on pre-scoring weeks only. This is the San Diego
  case: if San Diego's past seasons ran a few weeks ahead of an area, that area
  is linked to it.

**What the model sees.** It reads each context place's last 16 weeks.

- **Units don't have to match.** Each place's series is scaled by its own
  training mean and spread, so a state's percentage can sit next to your rates
  per 100,000.
- **Measures are recorded,** in the backtest, the forecast and the dashboard.
- **No peeking ahead.** Only weeks up to the forecast origin are used, and the
  scaling stops where training stops, as it does for your own areas.
- **Other models ignore context:** the LSTM, Cola-GNN, ARIMA and persistence.

**Reporting delays matter.** A context series is only useful if its latest week
is in hand when you forecast. If it ends more than a week before your data, the
package warns: its missing weeks are filled from the past, so it says little
about now.

**Is it helping?** Compare `gnn_st` with `gnn_st_nocontext` in the backtest. If
the version with context doesn't beat the one without on your past seasons,
leave the context out. The dashboard's "What's driving it" tab shows how much
"Places outside the city" moved each forecast.

### What we found on Boston: no reliable gain so far

We tried three kinds of outside place on the bundled Boston data.
- **Setup:** Charlestown, East Boston and Roxbury were taken out of the forecast
  areas, so the forecasts covered the other 11 neighbourhoods.
- **Comparison:** the graph model with and without the outside place.
- **Seasons and settings:** the 2023–24 and 2024–25 seasons, with 3 training
  repeats and the same random seed throughout.

| Outside place | 1 week ahead | 2 weeks | 4 weeks |
|---|---|---|---|
| Without outside places (baseline error) | 4.44 | 5.37 | 6.57 |
| Charlestown, East Boston and Roxbury, bordering the others | 0.2% worse | 1.5% better | 3.2% worse |
| Chicago, citywide % of ED visits for ILI ([7ce8-bpr6](https://data.cityofchicago.org/d/7ce8-bpr6)), regional | 1.7% worse | 2.5% worse | 1.1% worse |
| Chicago, average of its ZIP-code ILI activity levels 1–10 ([8vvr-jv2g](https://data.cityofchicago.org/d/8vvr-jv2g)), regional | 2.5% worse | 1.0% better | 4.2% better |

The baseline row is the weighted interval score (WIS, lower is better); the other
rows are the change from it.

**What this means.**
- **No gain beyond noise.** The changes go both ways and are about as large as
  the variation between training runs, so none of the three helped reliably.
- **A neighbourhood's own neighbours already carry the signal.** Boston's
  neighbourhoods move together, and the model already sees them.
- **Chicago is not ahead of Boston by much.** Its % of ED visits for ILI is
  closest to Boston's measure and tracks Boston closely: the correlation is 0.76
  in the same week and 0.78 one week later. With so little lead, it adds little
  the model didn't already have.
- **A distant place helps only if its epidemic reliably arrives weeks earlier.**
  Places that tend to peak earlier, such as southern states or CDC regional
  series, are the ones worth testing. We have not tested them yet.

Two seasons is a small test, and other cities may differ. This is why the
package always runs the comparison with and without outside places instead of
assuming they help.

## A network of many cities

**One giant model for the whole country is the wrong shape.**
- The graph model learns a link between every pair of areas, so its size grows
  with the square of the number of areas.
- Cities measure flu differently.
- Cities report on different delays.
- Each department's data has its own owner and rules.

**Many city models that read each other's public series is the right shape:**

1. Each department runs its own model on its own data, as now.
2. Departments that choose to publish their weekly aggregates to a shared hub
   do so, with the measure declared (below).
3. Each department pulls the other places it cares about from the hub as
   context nodes, and backtests whether they help.

That gives the "waves" you'd hope for. When San Diego's rate climbs, the climb
reaches Boston's, Austin's and Miami's forecasts through their context nodes the
next time each forecasts, weighted by how much San Diego has led them before.
Each city still decides, on its own backtest, whether to listen.

A later step could share **forecasts** as well as observations, for example
San Diego's 1-week forecast as an input to Boston. Archived forecasts, as issued
at the time, would keep that free of hindsight.

## Opting in to share

A department joining such a network would need to be **verified, not
self-authorized.** Anyone could claim to be a health department and post
numbers under its name, so a hub needs maintainers who confirm who is
submitting, for example through an official domain email or a signed letter.
Each submission would declare:

| field | why |
|---|---|
| **measure**: `ed_ili_rate`, `confirmed_rate`, or `other` with a description | ED ILI and lab-confirmed flu behave differently. A hub pools like with like, and every user sees which is which |
| case definition | e.g. the ILI syndrome definition, or which lab tests count |
| denominator | the population source and year behind "per 100,000" |
| week definition | which weekday starts the week |
| reporting lag | how many weeks late each week arrives, and whether it is revised |
| suppression rule | the small-count threshold applied before publishing |
| license and contact | who may reuse it, and who answers questions |

**Rules for the data:**
- **Public weekly aggregates only.** Counts are shared as rates per 100,000, or
  with their population so the hub can compute rates, and only above the
  suppression limit.
- **Withdrawal is always possible.** A department can withdraw its data at any
  time.

**Use an existing hub format.** CDC's FluSight already runs on the open
[Hubverse](https://hubverse.io) format. Building on it would beat inventing a
new server.

**Not built yet.** The package doesn't publish or download anything today
([constitution, article 6](constitution.md#article-6-departments-own-their-data)).
A future `areaflu export-hub` could write a department's public aggregates in
the hub's format for the department to submit, and a matching reader could turn
hub series into context nodes. Both would follow the constitution: opt-in,
public aggregates only, the measure declared, and revocable.
