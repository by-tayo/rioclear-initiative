"""
RioClear Initiative - who lives in each border county (poverty and income)
--------------------------------------------------------------------------
Source: U.S. Census Bureau, American Community Survey (ACS) 5-year estimates, county level.
        https://www.census.gov/data/developers/data-sets/acs-5year.html   (free, no key needed for this volume)

Saves data/processed/county_context.csv:
    county, fips, population, median_income, poverty_pct, acs_year

Run from the project folder:  python fetch_census.py
"""

import sys
from pathlib import Path

try:
    import pandas as pd
    import requests
except ImportError:
    sys.exit("Missing packages. Activate your venv and run: pip install -r requirements.txt")

from rioclear_core import COUNTIES

BASE = Path(__file__).resolve().parent
OUT = BASE / "data" / "processed" / "county_context.csv"
YEARS = [2024, 2023, 2022]       # newest first; the first one the Census has published is used
VARS = "NAME,B01003_001E,B19013_001E,B17001_001E,B17001_002E"
# B01003 total population | B19013 median household income | B17001 poverty status: total, below poverty


def parse_acs(rows, year):
    """Census returns [[header...], [row...], ...]. Negative codes (-666666666 etc.) mean 'not available'."""
    header, body = rows[0], rows[1:]
    df = pd.DataFrame(body, columns=header)
    for c in ["B01003_001E", "B19013_001E", "B17001_001E", "B17001_002E"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df.loc[df[c] < 0, c] = pd.NA
    df["fips"] = df["state"] + df["county"]
    df = df[df["fips"].isin(COUNTIES.values())]
    by_fips = {v: k for k, v in COUNTIES.items()}
    out = pd.DataFrame({
        "county": df["fips"].map(by_fips),
        "fips": df["fips"],
        "population": df["B01003_001E"],
        "median_income": df["B19013_001E"],
        "poverty_pct": (100 * df["B17001_002E"] / df["B17001_001E"]).round(1),
        "acs_year": year,
    })
    order = {c: i for i, c in enumerate(COUNTIES)}
    return out.sort_values("county", key=lambda s: s.map(order)).reset_index(drop=True)


def download(year, get=requests.get):
    """One ACS year. The query is written out by hand: the Census service is picky about how
    ':' and '*' are written, and the automatic encoding in requests can make it answer with an empty page."""
    url = f"https://api.census.gov/data/{year}/acs/acs5?get={VARS}&for=county:*&in=state:48"
    r = get(url, headers={"User-Agent": "Mozilla/5.0 (RioClear Initiative)", "Accept": "application/json"}, timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:150]!r}")
    try:
        return r.json()
    except ValueError:
        raise RuntimeError(f"the Census answered, but not with data. HTTP 200, first characters: {r.text[:150]!r}")


def main(get=requests.get):
    last_error = None
    for year in YEARS:
        try:
            out = parse_acs(download(year, get), year)
            break
        except Exception as e:
            last_error = e
            print(f"  ACS {year}: {e}")
    else:
        sys.exit(f"Could not download Census data ({last_error}).")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"Saved {OUT}: {len(out)} counties, ACS {out['acs_year'].iat[0]} 5-year estimates.")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
