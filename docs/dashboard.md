# A dashboard for your city

Once the backtest and forecast work for your data, `areaflu dashboard` turns them
into **one HTML file** that anyone can open in a browser: no server, no install,
no internet connection. Email it, put it on a shared drive, or post it as a
static page. It is the same layout as
[Boston Flu Outlook](https://codemateo15-boston-flu-outlook.share.connect.posit.cloud/),
with your city's names, units and numbers.

```bash
pip install "areaFluForecast[dashboard]"
```

The extra adds [Shiny for Python](https://shiny.posit.co/py/), whose HTML helpers
and stylesheet build the pages. No Shiny server runs, at build time or when the
page is opened.

## From the shell

```bash
areaflu dashboard --rates rates.csv --areas districts.geojson --id-col NAME --weather \
    --measure ed_ili_rate --label Springfield --area-word district \
    --source "Springfield Health Department, weekly ED syndromic surveillance" \
    --html springfield_flu.html
```

It runs, in order:

1. **the backtest** (`--seasons`, default 2). It reuses the newest matching
   backtest in `--out` if there is one, or the folder you name with `--backtest`,
   so building again next week does not redo it;
2. **the forecast**, saving the models so the graph model can be explained;
3. **"same as last week"** and **the average** of the models, the way the Boston
   site shows them;
4. **the explanation** of the graph model's forecast (about a second per area per
   week ahead; `--no-explain` skips it);
5. **the page**.

Try it on bundled data first. With `--quick` the models are tiny, so the numbers
mean nothing, and every page says so:

```bash
areaflu dashboard --sample boston --quick --seasons 1 --html boston_sample.html
```

The samples have no boundary file, so their maps draw each area as a dot at its
centroid. Give `--areas` for real outlines.

## From Python

```python
import areafluforecast as af
from areafluforecast.dashboard import CityInfo, dashboard

city = af.City.from_files("rates.csv", areas="districts.geojson", id_col="NAME")
city.fetch_weather()
bt = af.backtest(city)
fc = af.forecast(city, backtest=bt, save_models=True)

info = CityInfo(label="Springfield", area_word="district",
                unit="emergency-department visits for flu-like illness per 100,000",
                unit_short="visits per 100k",
                source="Springfield Health Department, weekly ED syndromic surveillance")
dashboard(city, fc, bt, areas="districts.geojson", id_col="NAME", info=info,
          out="springfield_flu.html")
```

`save_models=True` is what makes the "What's driving it" tab possible: only saved
models can be explained exactly.

## What's on the page

| Tab | Shows | Needs |
|---|---|---|
| This week | A map you can step forward week by week, a ranked list, the citywide forecast with its ranges | always |
| *Area* (named after `area_word`) | One area's next weeks, with a model toggle, and this season against every past one | always |
| What's driving it | The graph model's forecast split into this week's reading, recent weeks, weather, the time of year and each neighbouring area | the graph model's saved models |
| Severity | CDC's moving-epidemic-method lines worked out from your own past seasons, every season against them, the chance of crossing each | at least two completed seasons since `first_reference` (2022-23), and an uncapped scale |
| All *areas* | Every area's recent weeks and forecast side by side | always |
| Track record | The backtest against "same as last week": scores, a badge per model, and whether the 50% and 95% ranges held | always |
| Forecast table | Every number (Analyst view) | always |
| How it works | The area network, data sources, caveats and the CSV / FluSight downloads | always |

A tab whose data is missing is left out rather than shown empty. An "I am viewing
as" switch picks plain language (Public, Health department) or the scores behind
each verdict (Analyst).

## Naming your city: `CityInfo`

Everything the page says about the city comes from `CityInfo`. Only `label` is
required:

| Field | Default | Used for |
|---|---|---|
| `label` | | "Flu-like illness in Springfield is ..." |
| `area_word`, `areas_word` | "area", "areas" | tab names and sentences ("district", "ZIP code") |
| `unit`, `unit_short` | from the city's `measure` (e.g. "ED ILI visits per 100k", "confirmed cases per 100k") | sentences; axes and tooltips. Give them only to reword; never to call one measure another |
| `illness` | from the city's `measure` ("flu-like illness", "lab-confirmed flu") | what the numbers count, in the headline and the map's title |
| `fmt` | `"{:.1f}"` | how values print |
| `source`, `disclaimer` | empty | the data notes and footer (terms of use often require a disclaimer) |
| `short_names`, `id_prefix` | none | shorter display names; a prefix for bare codes (`"ZIP "`) |
| `fixed_levels` | none | three published cut points (moderate, high, very high) used instead of fitted severity lines |
| `cap` | none | the top of a capped scale (no Severity tab then) |
| `min_change` | 0 | how big a rise must also be to count as rising |
| `first_reference`, `covid_seasons` | "2022-23", 2019-20 to 2021-22 | which past seasons the severity lines are fitted on |

Keep it in a JSON file and pass `--info springfield.json`; the flags override it.
`CityInfo.boston()` and `CityInfo.chicago()` are the settings of the two sample
cities.

## Each week

The page does not update itself. When the new week's data arrives, run the same
command again: the backtest is reused, the forecast is new, and the file is
replaced. Keep the old files if you want a record of what each week's forecast
said.

## Limits

- The dashboard is built around the graph model (`gnn_st`); keep it in `--models`.
- Seasons on the page run from 1 August (northern-hemisphere flu seasons).
- The page shows one forecast. The live Boston site also scores each week's
  archived forecast as the real numbers come in; that needs the weekly archive
  the Boston pipeline keeps, which a one-off run does not have.
- The file holds every view pre-rendered, so it grows with the number of areas:
  about 5 MB for 12-14 areas, more for 50+.
