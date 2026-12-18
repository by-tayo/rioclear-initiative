"""
RioClear Initiative - rainfall for each river sampling site
-----------------------------------------------------------
Why: E. coli spikes after storms (runoff, sewer overflows). Knowing whether a sample was taken
after rain tells a storm-driven problem (fix drainage / overflows) from a chronic one
(a steady source such as a failing septic or a plant discharge).

Source: Open-Meteo historical weather archive (free, no key, daily rain by latitude / longitude).
        https://open-meteo.com/en/docs/historical-weather-api

What this does:
  1. Reads data/processed/wq_sites.csv and wq_results.csv (made by water_quality.py).
  2. For every site with E. coli results, downloads daily rain (mm) from the first to the last sample date.
     Each site's download is cached in data/raw/rain/ so a re-run is quick.
  3. For every E. coli sample date, adds up the rain on that day and the 2 days before it.
  4. Saves data/processed/wq_rain.csv   (site_id, date, rain_mm)

Run from the project folder:  python fetch_rainfall.py        (add --refresh to re-download)
"""

import datetime
import sys
import time
from pathlib import Path

try:
    import pandas as pd
    import requests
except ImportError:
    sys.exit("Missing packages. Activate your venv and run: pip install -r requirements.txt")

from rioclear_core import RAIN_WINDOW_DAYS, antecedent_rain

BASE = Path(__file__).resolve().parent
PROC = BASE / "data" / "processed"
CACHE = BASE / "data" / "raw" / "rain"
URL = "https://archive-api.open-meteo.com/v1/archive"
REFRESH = "--refresh" in sys.argv


def fetch_daily_precip(lat, lon, start, end, retries=5, get=requests.get, sleep=time.sleep):
    """Daily rain in mm, as a Series indexed by date.

    Retries (waiting longer each time) when the service says 'slow down' (429), has a server error,
    or simply does not answer in time. The free service is shared, so some requests are slow.
    """
    params = {
        "latitude": round(float(lat), 4), "longitude": round(float(lon), 4),
        "start_date": str(start), "end_date": str(end),
        "daily": "precipitation_sum", "precipitation_unit": "mm", "timezone": "auto",
    }
    for attempt in range(retries):
        try:
            r = get(URL, params=params, timeout=120)
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError):
            sleep(5 * 2 ** attempt)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            sleep(5 * 2 ** attempt)
            continue
        r.raise_for_status()
        daily = r.json()["daily"]
        return pd.Series(daily["precipitation_sum"], index=pd.to_datetime(daily["time"]), dtype=float)
    raise RuntimeError(f"no answer from Open-Meteo after {retries} tries for {lat},{lon}")


def main():
    sites_f, res_f = PROC / "wq_sites.csv", PROC / "wq_results.csv"
    if not (sites_f.exists() and res_f.exists()):
        sys.exit("Run python water_quality.py first (it makes wq_sites.csv and wq_results.csv).")
    sites = pd.read_csv(sites_f, dtype={"site_id": str}).set_index("site_id")
    res = pd.read_csv(res_f, dtype={"site_id": str}, parse_dates=["date"])
    res = res[res["label"] == "E. coli"]
    CACHE.mkdir(parents=True, exist_ok=True)
    last_ok_day = datetime.date.today() - datetime.timedelta(days=2)   # the archive trails real time by a day or two

    out, skipped, ids = [], [], sorted(res["site_id"].unique())
    for i, sid in enumerate(ids, 1):
        g = res[res["site_id"] == sid]
        start = (g["date"].min() - pd.Timedelta(days=RAIN_WINDOW_DAYS)).date()
        end = min(g["date"].max().date(), last_ok_day)
        cache = CACHE / f"{sid.replace('/', '_')}.csv"
        if cache.exists() and not REFRESH:
            daily = pd.read_csv(cache, index_col=0, parse_dates=True)["precip_mm"]
        else:
            row = sites.loc[sid]
            try:
                daily = fetch_daily_precip(row["lat"], row["lon"], start, end)
            except Exception as e:      # keep going: one failed site should not lose the rest
                print(f"  [{i}/{len(ids)}] {sid}: skipped ({e})")
                skipped.append(sid)
                continue
            daily.rename("precip_mm").to_csv(cache)
            time.sleep(1.0)
        dates = g["date"].dt.normalize().drop_duplicates().sort_values()
        rain = antecedent_rain(daily, dates)
        out.append(pd.DataFrame({"site_id": sid, "date": dates.values, "rain_mm": rain.values}))
        print(f"  [{i}/{len(ids)}] {sid}: {len(dates)} sample dates")

    if not out:
        sys.exit("No rainfall could be downloaded. Check your internet connection and try again.")
    final = pd.concat(out, ignore_index=True)
    final["rain_mm"] = final["rain_mm"].round(1)
    final.to_csv(PROC / "wq_rain.csv", index=False)
    print(f"\nSaved {PROC / 'wq_rain.csv'}: {len(final):,} rows, {final['rain_mm'].notna().sum():,} with rain values.")
    if skipped:
        print(f"\n{len(skipped)} of {len(ids)} sites could not be downloaded this time (the free service was slow).")
        print("Just run the same command again: finished sites are remembered, so it only retries the missing ones.")
    else:
        print(f"All {len(ids)} sites done.")


if __name__ == "__main__":
    main()
