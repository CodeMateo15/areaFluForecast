# Data and credits

## Bundled data

- **Boston sample** (`af.load_sample("boston")`): weekly emergency-department
  influenza-like-illness rates for 14 neighborhoods, from the Boston Public
  Health Commission's public dashboard. It also includes the borders between
  neighborhoods and 7 anchor nodes for surrounding towns and water.
- **Chicago sample** (`af.load_sample("chicago")`): weekly flu activity
  levels (1-10, not rates per 100,000) for 58 ZIP codes plus one anchor ZIP,
  2019-2026, from the Chicago Department of Public Health's *Influenza Risk
  Level by ZIP Code* (City of Chicago Data Portal), with borders derived from
  the City's *Boundaries - ZIP Codes*. The data are provisional, per the City's
  terms; the City of Chicago makes no claims as to their content, accuracy,
  timeliness or completeness, and they are used at one's own risk.
- **Weather** is by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0).
- **Pretrained Boston models** (`af.pretrained("boston")`) hold only model
  weights, trained on Boston Public Health Commission weekly neighborhood data.
  No case or visit data are in them.
- **Nothing else is bundled.** The package contains no data from any other
  health department.

## Data used in the examples

- **Riverton and Lakeside** (examples 2 and 3) are synthetic: no real place,
  no real data.
- **Chicago** (example 5) is downloaded fresh from the City of Chicago's open
  data portal:
    - *Influenza Risk Level by ZIP Code*, from the Chicago Department of Public
      Health and Illinois ESSENCE
    - *Boundaries - ZIP Codes*

  All Chicago data are provisional, per the City's terms.
- **New York City** (example 6) is prepared by `examples/data/make_nyc.py`:
    - *Influenza Laboratory-Confirmed Cases by County*, from the New York State
      Department of Health ([jr8b-6gh6](https://health.data.ny.gov/d/jr8b-6gh6)
      to May 2026, [q9gy-p34h](https://health.data.ny.gov/d/q9gy-p34h) from
      October 2025). These are weekly case counts as the State publishes them,
      divided by 2020 Census residents. They are lab-confirmed cases, not ED
      visits, and recent weeks can be revised
    - borough outlines from the NYC Health Department's
      [NYC_geography](https://github.com/nycehs/NYC_geography)

## Data in the accompanying paper

The paper's data availability statement describes the Columbus data:
- Columbus weekly area-level counts are public in the
  [research repository](https://github.com/CodeMateo15/GNN-Influenza-Boston).
- Columbus Public Health's visit-level extracts are available from them on
  request.

## Credits

This work was supported by the Boston Public Health Commission, Columbus Public
Health, the PEAK Trailblazer fellowship, and Prof. Ariel Hamlin (Northeastern
University).

The papers whose methods the package implements are listed in
[References](references.md).

## Citing

Please cite the version you used. The citation details are in
[`CITATION.cff`](https://github.com/CodeMateo15/areaFluForecast/blob/main/CITATION.cff),
and GitHub's **Cite this repository** button formats them as APA or BibTeX.
Each release is archived on [Zenodo](https://zenodo.org/), which gives it a DOI.
