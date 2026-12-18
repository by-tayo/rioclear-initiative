# RioClear Initiative

**Live dashboard:** https://rioclear-initiative.streamlit.app

RioClear Initiative maps drinking-water compliance and surface-water contamination across the 13 Texas counties along the Rio Grande, and ranks where action should start first.

## The problem

Data on drinking-water compliance and river water quality is split across separate federal and state databases. No single view shows where both problems overlap.

## What it does

- **County map** of the 13 border counties, from El Paso to Cameron
- **Sampling-site dots** for E. coli, nitrate, and total dissolved solids, colored by safety level (grey = fewer than 5 samples, too few to judge)
- **Key findings** computed live from the data
- **Where to act first:** a transparent 0-100 priority score for each county, with adjustable weights
- **Rain and E. coli:** each site is labeled storm-driven (high only after rain), chronic (high in dry weather too) or clean, with wet vs dry geometric means and a wet/dry-colored history chart
- **Community context:** county poverty rate and median household income (Census ACS) next to the ranking
- **Violation detail:** what the drinking-water violations are for (germs, lead and copper, disinfection byproducts, nitrate, metals, chemicals, paperwork), past 3 years or current, by system
- **River site detail:** pick a site to see its full history, a rising / falling / no-clear-trend flag, and a CSV download
- **English / Spanish** toggle for the whole dashboard
- **Data freshness** line and a monthly GitHub Action that refreshes the data

## Key findings

- 23 drinking-water systems serving about 86,000 people carry health-based violation flags.
- 18 of the 34 river sites with at least 5 samples have typical E. coli levels above 126 per 100 mL, the EPA/Texas level for safe swimming and wading (24 of all 57 sites).
- The Rio Grande below Laredo had a typical E. coli level of 8,172 over 9 samples, about 65 times that level.
- Only 2 sites have enough history to show a clear E. coli trend: rising at Brownsville, falling at the Kickapoo boat ramp (Maverick County). Most sites have too few samples to tell.
- Rain matters, but only 12 of the 57 E. coli sites have at least 3 wet-weather and 3 dry-weather samples, so only those can be labeled: **5 chronic, 2 storm-driven, 5 clean**. The Rio Grande below Laredo is chronic: about 45,000 per 100 mL after rain and still about 3,500 in dry weather. Storm-driven sites are the Rio Grande at El Jardin (Cameron) and at US 281 / International Blvd (Hidalgo).
- Starr (33.5% poverty), Zapata (38.4%) and Presidio (32.0%) have the highest poverty rates among the 13 counties (Census ACS 2024).
- Top priority counties: **Starr, Webb, Hidalgo** (default settings; Starr's river score rests on one site).
- Hudspeth and Kinney counties have no E. coli monitoring in the data since 2021.

High river bacteria levels do not mean tap water is unsafe. This is a screening tool, not an official water-quality assessment.

## Data sources

| Source | What we used |
| --- | --- |
| [EPA ECHO](https://echo.epa.gov/tools/data-downloads) | Compliance records for 509 public drinking-water systems |
| [Water Quality Portal](https://www.waterqualitydata.us/) (USGS + EPA) | E. coli, nitrate, and TDS samples from 68 sites, 2021-2026 |
| U.S. counties GeoJSON (Plotly) | County outlines, matched by FIPS code (13-county file bundled in `data/geo/`) |

## How it works

1. `setup_data.py` downloads EPA ECHO data and keeps the 509 systems in the 13 border counties.
2. `water_quality.py` queries both Water Quality Portal services (older + WQX3.0), fixes unit issues, removes 1,115 duplicate rows, and places each site in its county with a point-in-polygon test.
3. `rioclear_core.py` holds the cleaning, trend, scoring and translation logic (tested in `tests/`).
4. `fetch_rainfall.py` (Open-Meteo archive, free, no key) adds the rain in the 3 days up to each E. coli sample, and `fetch_census.py` (Census ACS 5-year, needs a free API key in the `CENSUS_API_KEY` environment variable) adds county poverty and income. Both are optional: the dashboard works without them and shows a hint.
5. `app.py` is a Streamlit dashboard that reads the cleaned files and draws the map, findings, ranking and site detail.

**Priority score (0-100):** the weighted average of up to five shares, each between 0% and 100%: systems with a health-based flag, serious violators, and river sites above the E. coli (126 per 100 mL), nitrate (10 mg/L as N) and salinity (500 mg/L) yardsticks. The score is absolute, so a county scores 0 only if nothing is flagged, whatever the other counties look like. Only river sites with 5+ samples count, counties with no monitoring for a signal are scored on the signals they have, and the table shows how many signals that was. Weights and "share of systems vs share of people served" can be changed in the sidebar.

**Data cleaning (shown in the sidebar):** nitrate reported "as NO3" is converted to "as N" (divided by 4.427); total-dissolved-solids rows reported as tons/day or tons per acre-foot are loads, not concentrations, and are dropped; E. coli rows with a blank unit are treated as per 100 mL.

**Trend:** a Mann-Kendall test on each site's samples (8+ samples, 90% confidence).

## Run it locally

```
python -m venv .venv
source .venv/Scripts/activate   
pip install -r requirements.txt
python setup_data.py            
python water_quality.py         
python fetch_rainfall.py        # optional: rain before each sample
export CENSUS_API_KEY=your_free_key   # https://api.census.gov/data/key_signup.html
python fetch_census.py          # optional: county poverty and income
streamlit run app.py
```

The cleaned data is already in `data/processed/`, so `streamlit run app.py` works right away.

Run the tests with `pip install -r requirements-dev.txt` and then `pytest -q`.

`.github/workflows/refresh-data.yml` re-downloads both datasets on the 3rd of each month and opens a pull request if anything changed (it can also be run by hand from the Actions tab).

## Limitations

- River data covers 68 sites and 1,056 results since 2021, many sites with only a handful of samples; trends are only shown where there is enough history.
- Nitrate has only 6 sites and no data after 2023; its yardstick is the drinking-water limit, applied to river water for screening.
- 45 of 57 E. coli sites have too few wet or dry samples to say whether their problem is storm-driven or chronic; about 20% of sample dates followed 5 mm or more of rain.
- Rain is a 3-day total from a gridded weather model at each site's coordinates, not a rain gauge reading; the 5 mm wet-weather cutoff is a screening choice (`WET_MM` in `rioclear_core.py`).
- Not included yet: a colonias layer and the Mexican side of the river.

## Future improvements

**Stronger findings**
- **More sampling history:** 45 of 57 river sites have too few wet or dry samples to label as storm-driven or chronic. Adding data from before 2021 would fix most of that and make trend flags more useful.
- **River flow:** USGS stream-gauge flow, together with rain, would explain E. coli better than rain alone.
- **Uncertainty on small counties:** a county's river score can rest on one or two sites (Starr rests on one). Show a confidence range, or pull tiny samples toward the regional average.

**More context**
- **Mexican side of the river:** IBWC border water-quality data.
- **Colonias layer:** unincorporated border communities with weak water infrastructure.
- **Drinking-water systems on the map:** plot the 509 systems next to the river sites.
- **Seasonal view:** month-by-month E. coli to see whether summer is worse.

**Reliability**
- Run `pytest` automatically on every pull request with a GitHub Action.
- Keep a dated copy of each raw download so results can be reproduced.

## Built with

Python, pandas, Streamlit, Folium, Leaflet

## Team

- Tania I. Ortiz ([@by-tayo](https://github.com/by-tayo))
- Rebecca M. Parra ([@beck0to100](https://github.com/beck0to100))
