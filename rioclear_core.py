"""
RioClear Initiative - core logic (no Streamlit in here, so it can be tested).

Everything the dashboard computes that is not drawing lives in this file:
  - cleaning the surface-water results (units!)
  - per-site summaries and trend detection
  - the county priority score
  - the English / Spanish text
"""

from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Reference values used for SCREENING only (not an official assessment)
# ----------------------------------------------------------------------------
ECOLI_GEOMEAN_REF = 126      # per 100 mL: EPA / Texas geometric-mean criterion, primary contact recreation
ECOLI_SINGLE_REF = 399       # per 100 mL: Texas single-sample criterion, primary contact recreation
NITRATE_REF = 10.0           # mg/L as N: EPA drinking-water limit (MCL), used as a yardstick for river water
TDS_REF = 500.0              # mg/L: EPA secondary (taste / salinity) guideline for drinking water
MIN_SAMPLES = 5              # a site needs at least this many samples to be called "above" or "below"
NO3_TO_N = 4.427             # mg/L as NO3  ->  mg/L as N  (divide by this)

REF_BY_LABEL = {"Nitrate": NITRATE_REF, "Total dissolved solids": TDS_REF}
CONCENTRATION_UNITS_TDS = {"mg/l", "ppm"}   # tons/day and tons/acre-ft are loads, not concentrations


COUNTIES = {
    "El Paso": "48141", "Hudspeth": "48229", "Presidio": "48377", "Brewster": "48043",
    "Terrell": "48443", "Val Verde": "48465", "Kinney": "48271", "Maverick": "48323",
    "Webb": "48479", "Zapata": "48505", "Starr": "48427", "Hidalgo": "48215",
    "Cameron": "48061",
}
WET_MM = 5.0               # 3-day rain (mm) at or above this makes a sample "wet weather" (screening choice, about 0.2 in)
RAIN_WINDOW_DAYS = 3       # rain on the sample day and the 2 days before
MIN_EACH = 3               # a site needs this many wet AND dry samples to be classified

# ----------------------------------------------------------------------------
# 1. Cleaning
# ----------------------------------------------------------------------------
def _unit_key(u) -> str:
    return re.sub(r"\s+", "", str(u).lower()) if isinstance(u, str) else ""


def clean_results(res: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Put every measurement on one unit and drop rows that cannot be compared.

    Returns (clean_rows, notes) where notes counts what was changed so the
    dashboard can say so out loud.
    """
    res = res.copy()
    notes = {"negative_dropped": 0, "tds_load_dropped": 0, "nitrate_converted": 0, "ecoli_blank_unit": 0}

    neg = res["value"] < 0
    notes["negative_dropped"] = int(neg.sum())
    res = res[~neg].copy()

    key = res["unit"].map(_unit_key)

    # TDS: keep concentrations only
    tds = res["label"] == "Total dissolved solids"
    load = tds & ~key.isin(CONCENTRATION_UNITS_TDS)
    notes["tds_load_dropped"] = int(load.sum())
    res = res[~load].copy()
    key = res["unit"].map(_unit_key)
    res.loc[res["label"] == "Total dissolved solids", "unit"] = "mg/L"

    # Nitrate: everything to mg/L as N
    nit = res["label"] == "Nitrate"
    as_no3 = nit & key.str.contains("no3", na=False)
    res.loc[as_no3, "value"] = res.loc[as_no3, "value"] / NO3_TO_N
    notes["nitrate_converted"] = int(as_no3.sum())
    res.loc[nit, "unit"] = "mg/L as N"

    # E. coli: the portal often leaves the unit blank; it is reported per 100 mL
    ec = res["label"] == "E. coli"
    notes["ecoli_blank_unit"] = int((ec & res["unit"].isna()).sum())
    res.loc[ec, "unit"] = "per 100 mL"

    return res.reset_index(drop=True), notes


# ----------------------------------------------------------------------------
# 2. Trend (Mann-Kendall, no extra packages)
# ----------------------------------------------------------------------------
def mann_kendall(values) -> tuple[float, float]:
    """Return (S, two-sided p). Rank based, so log-scaling does not change it."""
    x = np.asarray(values, dtype=float)
    n = len(x)
    if n < 3:
        return 0.0, 1.0
    s = 0.0
    for i in range(n - 1):
        s += np.sign(x[i + 1:] - x[i]).sum()
    _, counts = np.unique(x, return_counts=True)
    var = (n * (n - 1) * (2 * n + 5) - (counts * (counts - 1) * (2 * counts + 5)).sum()) / 18.0
    if var <= 0:
        return float(s), 1.0
    z = (s - np.sign(s)) / math.sqrt(var) if s != 0 else 0.0
    p = math.erfc(abs(z) / math.sqrt(2))
    return float(s), float(p)


def classify_trend(dates: pd.Series, values: pd.Series, min_n: int = 8, alpha: float = 0.10) -> str:
    """'rising', 'falling', 'no clear trend' or 'too few samples'."""
    if len(values) < min_n:
        return "too few samples"
    order = np.argsort(dates.values)
    s, p = mann_kendall(values.values[order])
    if p < alpha:
        return "rising" if s > 0 else "falling"
    return "no clear trend"


# ----------------------------------------------------------------------------
# 3. Per-site summary
# ----------------------------------------------------------------------------
def summarize_sites(res: pd.DataFrame, sites: pd.DataFrame) -> pd.DataFrame | None:
    rows = []
    for (sid, label), g in res.groupby(["site_id", "label"]):
        v = g["value"]
        row = {
            "site_id": sid, "label": label, "n": len(v), "median": float(v.median()), "max": float(v.max()),
            "first": g["date"].min(), "latest": g["date"].max(),
            "unit": g["unit"].mode().iat[0] if g["unit"].notna().any() else "",
            "trend": classify_trend(g["date"], v),
            "enough": len(v) >= MIN_SAMPLES,
        }
        if label == "E. coli":
            pos = v.clip(lower=1)
            row["geomean"] = float(np.exp(np.log(pos).mean()))
            row["pct_over_single"] = round(100 * float((v > ECOLI_SINGLE_REF).mean()), 1)
            row["over_ref"] = row["geomean"] > ECOLI_GEOMEAN_REF
        else:
            ref = REF_BY_LABEL.get(label)
            row["pct_over_ref"] = round(100 * float((v > ref).mean()), 1) if ref else np.nan
            row["over_ref"] = bool(row["median"] > ref) if ref else False
        rows.append(row)
    if not rows:
        return None
    return pd.DataFrame(rows).merge(sites, on="site_id", how="inner")


# ----------------------------------------------------------------------------
# 4. County priority score
# ----------------------------------------------------------------------------
SIGNALS = ["health", "serious", "ecoli", "nitrate", "tds"]
DEFAULT_WEIGHTS = {"health": 1.0, "serious": 1.0, "ecoli": 1.0, "nitrate": 1.0, "tds": 0.5}


def county_priority(stats: pd.DataFrame, wq: pd.DataFrame | None, counties,
                    weights: dict | None = None, by_people: bool = False) -> pd.DataFrame:
    """Score each county 0-100 from absolute shares (not relative to the other counties).

    Every signal is a share between 0 and 1, so a county scores 0 only if nothing is wrong
    there, and 100 only if everything is. A county missing a signal (for example no E. coli
    monitoring) is scored on the signals it has, and the table says how many that was.

      health   : share of systems (or of people served) with a health-based violation flag
      serious  : share of systems listed as serious violators
      ecoli    : share of E. coli sites (>= MIN_SAMPLES samples) with geometric mean above 126
      nitrate  : share of nitrate sites (>= MIN_SAMPLES) with median above 10 mg/L as N
      tds      : share of TDS sites (>= MIN_SAMPLES) with median above 500 mg/L
    """
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    pr = stats.loc[list(counties)].copy()
    n = pr["systems"].where(pr["systems"] > 0)
    people = pr["population"].where(pr["population"] > 0)

    comp = pd.DataFrame(index=pr.index)
    comp["health"] = (pr["pop_health"] / people) if by_people else (pr["health_systems"] / n)
    comp["serious"] = pr["serious"] / n

    for key, label in (("ecoli", "E. coli"), ("nitrate", "Nitrate"), ("tds", "Total dissolved solids")):
        share, nsites, nover = {}, {}, {}
        if wq is not None:
            sub = wq[(wq["label"] == label) & wq["enough"]]
            for c, g in sub.groupby("county"):
                share[c] = g["over_ref"].mean()
                nsites[c], nover[c] = len(g), int(g["over_ref"].sum())
        comp[key] = pd.Series(share).reindex(pr.index)
        pr[f"{key}_sites"] = pd.Series(nsites).reindex(pr.index).fillna(0).astype(int)
        pr[f"{key}_over"] = pd.Series(nover).reindex(pr.index).fillna(0).astype(int)

    if wq is not None:
        ec_all = wq[wq["label"] == "E. coli"]
        pr["ecoli_all_sites"] = ec_all.groupby("county").size().reindex(pr.index).fillna(0).astype(int)
        pr["ecoli_worst"] = ec_all.groupby("county")["geomean"].max().reindex(pr.index)
    else:
        pr["ecoli_all_sites"], pr["ecoli_worst"] = 0, np.nan

    wvec = pd.Series({k: w[k] for k in SIGNALS})
    present = comp.notna() & (wvec > 0)
    weighted = comp.fillna(0) * wvec
    denom = (present * wvec).sum(axis=1)
    pr["score"] = (100 * weighted.where(present, 0).sum(axis=1) / denom.where(denom > 0)).fillna(0).round(0)
    pr["signals_used"] = present.sum(axis=1)
    contrib = weighted.where(present)
    pr["main_driver_key"] = contrib.idxmax(axis=1, skipna=True).where(contrib.max(axis=1) > 0, "none")
    for k in SIGNALS:
        pr[f"c_{k}"] = comp[k]
    return pr.sort_values(["score", "pop_health"], ascending=False)


# ----------------------------------------------------------------------------
# 4b. Rain: do high E. coli readings follow storms?
# ----------------------------------------------------------------------------
def antecedent_rain(daily: pd.Series, dates, window: int = RAIN_WINDOW_DAYS) -> pd.Series:
    """Rain (mm) summed over `window` days ending on each date. `daily` is indexed by calendar day.

    Returns NaN for a date when any day in its window is missing (for example the last few days
    before today, which the weather archive has not filled in yet).
    """
    daily = daily.copy()
    daily.index = pd.to_datetime(daily.index).normalize()
    daily = daily[~daily.index.duplicated()].asfreq("D")
    rolled = daily.rolling(window, min_periods=window).sum()
    return rolled.reindex(pd.to_datetime(pd.Index(dates)).normalize())


def wet_dry_summary(res: pd.DataFrame, rain: pd.DataFrame) -> pd.DataFrame:
    """Per E. coli site: geometric mean in wet vs dry weather, and what that suggests.

    res  : cleaned results (site_id, label, value, date)
    rain : site_id, date, rain_mm  (3-day rain ending on each sample date; made by fetch_rainfall.py)

    pattern: 'storm-driven' (above 126 only when it rained), 'chronic' (above 126 in dry weather too),
             'clean' (at or below 126 either way), 'not enough' (fewer than MIN_EACH wet or dry samples).
    """
    cols = ["site_id", "n_wet", "n_dry", "gm_wet", "gm_dry", "pattern"]
    if rain is None or rain.empty:
        return pd.DataFrame(columns=cols)
    ec = res[res["label"] == "E. coli"].copy()
    ec["date"] = pd.to_datetime(ec["date"]).dt.normalize()
    rn = rain.copy()
    rn["date"] = pd.to_datetime(rn["date"]).dt.normalize()
    m = ec.merge(rn.drop_duplicates(["site_id", "date"]), on=["site_id", "date"], how="inner").dropna(subset=["rain_mm"])
    rows = []
    for sid, g in m.groupby("site_id"):
        wet = g[g["rain_mm"] >= WET_MM]["value"].clip(lower=1)
        dry = g[g["rain_mm"] < WET_MM]["value"].clip(lower=1)
        gm = lambda v: float(np.exp(np.log(v).mean())) if len(v) else np.nan  # noqa: E731
        gm_w, gm_d = gm(wet), gm(dry)
        if len(wet) < MIN_EACH or len(dry) < MIN_EACH:
            pattern = "not enough"
        elif gm_d > ECOLI_GEOMEAN_REF:
            pattern = "chronic"
        elif gm_w > ECOLI_GEOMEAN_REF:
            pattern = "storm-driven"
        else:
            pattern = "clean"
        rows.append({"site_id": sid, "n_wet": len(wet), "n_dry": len(dry), "gm_wet": gm_w, "gm_dry": gm_d,
                     "pattern": pattern})
    return pd.DataFrame(rows, columns=cols)


# ----------------------------------------------------------------------------
# 5. What the drinking-water violations are for (from the ECHO "contaminants in violation" columns)
# ----------------------------------------------------------------------------
VIOLATION_COLS = {"3yr": "SDWA_CONTAMINANTS_IN_VIOL_3YR", "current": "SDWA_CONTAMINANTS_IN_CUR_VIOL"}
HEALTH_CATEGORIES = ["germs", "leadcopper", "dbp", "nitrate", "metals", "chemicals"]
CATEGORIES = HEALTH_CATEGORIES + ["paperwork", "other"]
_DBP_CODES = {2950, 2456, 999, 1008, 1009, 1011, 2920}        # TTHM, HAA5, chlorine, chlorine dioxide, chlorite, bromate, TOC
_GERM_CODES = {700, 8000, 100, 200, 300, 400, 500, 600, 110, 111}   # coliform, groundwater, surface-water-treatment rules
_PAPERWORK_CODES = {7000, 7500}                                # Consumer Confidence Rule, Public Notice


def parse_contaminants(text) -> list[tuple[int, str]]:
    """'1040=Nitrate; 5000=Lead and Copper Rule' -> [(1040, 'Nitrate'), (5000, 'Lead and Copper Rule')]."""
    out = []
    if not isinstance(text, str):
        return out
    for part in text.split(";"):
        code, _, name = part.strip().partition("=")
        if code.strip().isdigit():
            out.append((int(code), name.strip()))
    return out


def categorize(code: int, name: str = "") -> str:
    """Group an EPA violation code into a plain-language category."""
    low = name.lower()
    if code in _PAPERWORK_CODES:
        return "paperwork"
    if code in (5000, 5200) or "lead and copper" in low:
        return "leadcopper"
    if code in _DBP_CODES or "disinfect" in low:
        return "dbp"
    if code in _GERM_CODES or "coliform" in low or "e. coli" in low or "groundwater rule" in low or "water treatment rule" in low:
        return "germs"
    if code in (1040, 1041) or "nitrate" in low or "nitrite" in low:
        return "nitrate"
    if 1000 <= code < 2000 or 4000 <= code < 5000:
        return "metals"       # arsenic, barium, fluoride, uranium, radium, gross alpha, ...
    if 2000 <= code < 3000:
        return "chemicals"    # solvents, pesticides, benzene, ...
    return "other"


def violation_categories(df: pd.DataFrame, which: str = "3yr", county_col: str = "border_county") -> pd.DataFrame:
    """One row per (system, category) with a violation. Empty frame if the column is missing."""
    col = VIOLATION_COLS[which]
    cols = [county_col, "system_id", "system_name", "category", "contaminants"]
    if col not in df.columns:
        return pd.DataFrame(columns=cols)
    rows = []
    for _, r in df.iterrows():
        by_cat: dict[str, list[str]] = {}
        for code, name in parse_contaminants(r[col]):
            by_cat.setdefault(categorize(code, name), []).append(name)
        for cat, names in by_cat.items():
            rows.append({county_col: r[county_col], "system_id": r.get("PWSID"), "system_name": r.get("PWS_NAME"),
                         "category": cat, "contaminants": "; ".join(sorted(set(names)))})
    return pd.DataFrame(rows, columns=cols)


# ----------------------------------------------------------------------------
# 6. Text (English / Spanish)
# ----------------------------------------------------------------------------
STRINGS = {
    "en": {
        "lang_label": "Language / Idioma",
        "title": "💧 RioClear Initiative",
        "subtitle": "Drinking water compliance and river water quality across the 13 Texas counties along the Rio Grande, El Paso to Cameron.",
        "filters": "Filters",
        "counties": "Counties",
        "map_coloring": "Map coloring",
        "map_distinct": "Distinct color per county",
        "map_heat": "Heat scale by a metric",
        "color_by": "Color the map by",
        "m_systems": "Number of water systems",
        "m_pct_health": "% of systems with health-based violation flag",
        "m_pop_health": "People served by flagged systems",
        "m_serious": "Serious violators",
        "m_qtrs": "Quarters with violations (total)",
        "m_pop": "Total population served",
        "sw_header": "Surface water quality",
        "sw_missing": "Run `python water_quality.py` to add surface-water sampling sites.",
        "sw_show": "Show sampling sites",
        "sw_measure": "Measurement",
        "sw_hide_low": "Only sites with {n}+ samples",
        "map_height": "Map height (px)",
        "map_height_help": "Make the map taller for full-screen screenshots.",
        "cols_detected": "Detected data columns",
        "source_caption": "Source: EPA ECHO Drinking Water System Search dataset (SDWIS, refreshed quarterly).",
        "kpi_systems": "Water systems",
        "kpi_pop": "Population served",
        "kpi_health": "Systems with health-based flag",
        "kpi_serious": "Serious violators",
        "na": "n/a",
        "fresh": "Drinking-water data: EPA ECHO. River data through {latest} (portal download refreshed {stamp}).",
        "fresh_nostamp": "Drinking-water data: EPA ECHO. River data through {latest}.",
        "findings": "Key findings",
        "select_one": "Select at least one county.",
        "f_most_systems": "<b>{c}</b> has the most public water systems in this selection ({n}).",
        "f_worst_pct": "<b>{c}</b> has the highest share of systems carrying a health-based violation flag: <b>{p}%</b> ({h} of {n}).",
        "f_people": "About <b>{n}</b> people are served by systems with a health-based violation flag.",
        "f_serious": "<b>{n}</b> systems are listed as serious violators.",
        "f_ecoli": "<b>{over} of {tot}</b> river sampling sites with {minn}+ samples have an E. coli geometric mean above <b>{ref}</b> per 100 mL since 2021, the level used for safe swimming and wading.",
        "f_ecoli_worst": "Highest typical E. coli levels: <b>{c}</b> County (median of site geometric means).",
        "f_nitrate": "<b>{over} of {tot}</b> river sites with {minn}+ nitrate samples have a median above <b>{ref} mg/L as N</b> (the drinking-water limit, used here as a yardstick).",
        "f_trend": "E. coli is <b>rising</b> at <b>{up}</b> and <b>falling</b> at <b>{down}</b> sites with enough history to tell.",
        "findings_caption": "Drinking-water flags: EPA ECHO. River data (Rio Grande, tributaries and drains): Water Quality Portal. River comparisons are a screening view, not an official assessment.",
        "act": "Where to act first",
        "act_caption": "Each county gets a 0-100 score: the weighted average of up to five shares, each between 0% and 100%. A county scores 0 only if nothing is flagged and 100 only if everything is, so the score does not depend on how the other counties look. Signals: health-flagged systems, serious violators, and the share of river sites above the E. coli ({ec}), nitrate ({no}) and salinity ({td}) yardsticks. Only sites with {minn}+ samples count. Counties with no monitoring for a signal are scored on the signals they have.",
        "weights_title": "Score settings",
        "w_by": "Health flag measured by",
        "w_by_systems": "Share of systems",
        "w_by_people": "Share of people served",
        "w_health": "Weight: health-flagged systems",
        "w_serious": "Weight: serious violators",
        "w_ecoli": "Weight: E. coli",
        "w_nitrate": "Weight: nitrate",
        "w_tds": "Weight: salinity (TDS)",
        "score_word": "score",
        "driver": "Main driver",
        "drv_health": "Health-flagged systems",
        "drv_serious": "Serious violators",
        "drv_ecoli": "E. coli",
        "drv_nitrate": "Nitrate",
        "drv_tds": "Salinity (TDS)",
        "drv_none": "No standout signal",
        "a_health": "Follow up on the <b>{n}</b> drinking-water system(s) with health-based violation flags, serving about <b>{p}</b> people.",
        "a_serious": "Prioritize compliance support for <b>{n}</b> serious violator(s).",
        "a_ecoli": "Trace bacteria sources at <b>{o} of {s}</b> river sites above {ref} (worst geometric mean <b>{w}</b>).",
        "a_nitrate": "Check fertilizer and wastewater runoff at <b>{o} of {s}</b> river sites above the nitrate yardstick.",
        "a_gap": "No E. coli monitoring found here since 2021: a monitoring gap worth closing.",
        "a_thin": "E. coli sites here have fewer than {minn} samples each: too few to judge.",
        "a_none": "No drinking-water or river warning signals in this data.",
        "a_few_sites": "Note: the river part of this score rests on only {n} site(s), so it can swing a lot.",
        "viol_header": "What are the drinking-water violations for?",
        "viol_caption": "Number of water systems with at least one violation in each group, from EPA's list of rules and contaminants in violation. The first six groups are health-related; \"Notice and reporting\" is paperwork (late public notices or reports), not contamination.",
        "viol_period": "Time window",
        "viol_3yr": "Past 3 years",
        "viol_current": "Currently in violation",
        "viol_systems": "Systems",
        "viol_group": "Group",
        "viol_none": "No violations in this selection.",
        "viol_detail": "Systems and contaminants for one group",
        "viol_pick": "Show systems for",
        "cat_germs": "Germs and treatment failures",
        "cat_leadcopper": "Lead and copper",
        "cat_dbp": "Disinfection byproducts",
        "cat_nitrate": "Nitrate / nitrite",
        "cat_metals": "Arsenic, metals, radiation",
        "cat_chemicals": "Industrial chemicals, pesticides",
        "cat_paperwork": "Notice and reporting",
        "cat_other": "Other",
        "viol_name": "System",
        "viol_what": "Contaminants / rules",
        "viol_dl": "Download violation detail (CSV)",
        "rain_header": "Rain and E. coli",
        "rain_missing": "No rainfall file yet. Run `python fetch_rainfall.py` to see whether high E. coli follows storms.",
        "pat_storm-driven": "storm-driven",
        "pat_chronic": "chronic",
        "pat_clean": "clean",
        "pat_not enough": "not enough wet/dry samples",
        "pat_help": "Storm-driven: above 126 only after rain (runoff or overflows). Chronic: above 126 in dry weather too (a steady source). Wet = {mm} mm or more of rain in the 3 days up to the sample.",
        "f_rain": "Of the river sites with enough wet- and dry-weather samples, <b>{storm}</b> are <b>storm-driven</b> and <b>{chronic}</b> are <b>chronic</b> E. coli problems.",
        "site_wet": "E. coli after rain (geo. mean)",
        "site_dry": "E. coli in dry weather (geo. mean)",
        "site_pattern": "Pattern",
        "wet_word": "Wet weather",
        "dry_word": "Dry weather",
        "pop_pattern": "Pattern: {p}",
        "ctx_poverty": "Poverty rate {p}% &middot; median household income ${i}",
        "col_poverty": "Poverty rate",
        "col_income": "Median household income",
        "ctx_source": "Poverty and income: U.S. Census Bureau, American Community Survey 5-year estimates ({y}).",
        "col_county": "County",
        "col_score": "Priority score",
        "col_driver": "Main driver",
        "col_flag": "Systems w/ health flag",
        "col_serious": "Serious violators",
        "col_people": "People served by flagged systems",
        "col_ecoli": "E. coli sites above 126",
        "col_signals": "Signals used",
        "no_monitoring": "no monitoring",
        "dl_ranking": "Download ranking (CSV)",
        "dl_sites": "Download site summary (CSV)",
        "dl_results": "Download this site's samples (CSV)",
        "site_header": "River site detail",
        "site_pick": "Pick a sampling site",
        "site_none": "No sampling sites for this selection.",
        "site_trend": "Trend since {y}",
        "site_samples": "samples",
        "site_geomean": "Geometric mean",
        "site_median": "Median",
        "site_low": "Fewer than {n} samples: treat with caution.",
        "site_ref": "Yardstick: {ref} {unit}",
        "tr_rising": "rising",
        "tr_falling": "falling",
        "tr_no clear trend": "no clear trend",
        "tr_too few samples": "too few samples",
        "trend_help": "Mann-Kendall test on the site's samples, 8+ samples, 90% confidence.",
        "date": "Date",
        "value": "Value",
        "tbl_systems": "Water systems",
        "tbl_show": "Show systems in",
        "tbl_all": "All selected counties",
        "tbl_help": "Tip: click a county on the map to jump here.",
        "tbl_caption": "{n} systems shown, sorted by health-based flag, then violation quarters, then population.",
        "data_notes": "Data cleaning notes",
        "note_ecoli": "{n} E. coli results had no unit and are treated as per 100 mL, the standard way E. coli is reported.",
        "note_nitrate": "{n} nitrate results reported \"as NO3\" were converted to \"as N\" (divided by 4.427) so every value is comparable with the 10 mg/L limit.",
        "note_tds": "{n} total-dissolved-solids rows reported as tons/day or tons per acre-foot are loads, not concentrations, and were left out.",
        "note_neg": "{n} rows with negative values were removed.",
        "err_data": "Data file not found. Run `python setup_data.py` first, from this same folder.",
        "err_geo": "Could not load county shapes: {e}",
        "legend_ecoli_hi": "Geo. mean above {x}",
        "legend_mid": "{a}-{b}",
        "legend_lo": "At or below {x}",
        "legend_third_hi": "Highest third",
        "legend_third_mid": "Middle third",
        "legend_third_lo": "Lowest third",
        "legend_low_n": "Fewer than {n} samples",
        "legend_unit_ecoli": "per 100 mL, since 2021",
        "legend_unit_other": "site medians, since 2021",
        "tip_county": "County",
        "tip_systems": "Water systems",
        "tip_pop": "Population served",
        "tip_serious": "Serious violators",
        "pop_samples": "<b>{n}</b> samples, latest {d}",
        "pop_geo": "Geometric mean: <b>{v}</b> {u} ({band})",
        "pop_over": "Samples above {ref}: <b>{p}%</b>",
        "pop_median": "Median: <b>{v}</b> {u} ({band})",
        "pop_max": "Max: {v} {u}",
        "pop_trend": "Trend: {t}",
        "pop_county": "{c} County",
        "band_above": "above {x}",
        "band_hi3": "highest third of sites",
        "band_mid3": "middle third of sites",
        "band_lo3": "lowest third of sites",
        "band_low_n": "too few samples",
        "band_at_or_below": "at or below {x}",
    },
    "es": {
        "lang_label": "Language / Idioma",
        "title": "💧 Iniciativa RioClear",
        "subtitle": "Cumplimiento del agua potable y calidad del agua del río en los 13 condados de Texas a lo largo del Río Grande, de El Paso a Cameron.",
        "filters": "Filtros",
        "counties": "Condados",
        "map_coloring": "Colores del mapa",
        "map_distinct": "Un color distinto por condado",
        "map_heat": "Escala de calor por indicador",
        "color_by": "Colorear el mapa por",
        "m_systems": "Número de sistemas de agua",
        "m_pct_health": "% de sistemas con alerta de violación de salud",
        "m_pop_health": "Personas atendidas por sistemas con alerta",
        "m_serious": "Infractores graves",
        "m_qtrs": "Trimestres con violaciones (total)",
        "m_pop": "Población total atendida",
        "sw_header": "Calidad del agua superficial",
        "sw_missing": "Ejecute `python water_quality.py` para agregar sitios de muestreo de agua superficial.",
        "sw_show": "Mostrar sitios de muestreo",
        "sw_measure": "Medición",
        "sw_hide_low": "Solo sitios con {n}+ muestras",
        "map_height": "Altura del mapa (px)",
        "map_height_help": "Aumente la altura para capturas de pantalla completa.",
        "cols_detected": "Columnas de datos detectadas",
        "source_caption": "Fuente: base de datos ECHO de la EPA, búsqueda de sistemas de agua potable (SDWIS, se actualiza cada trimestre).",
        "kpi_systems": "Sistemas de agua",
        "kpi_pop": "Población atendida",
        "kpi_health": "Sistemas con alerta de salud",
        "kpi_serious": "Infractores graves",
        "na": "n/d",
        "fresh": "Agua potable: EPA ECHO. Datos del río hasta {latest} (descarga del portal actualizada {stamp}).",
        "fresh_nostamp": "Agua potable: EPA ECHO. Datos del río hasta {latest}.",
        "findings": "Hallazgos clave",
        "select_one": "Seleccione al menos un condado.",
        "f_most_systems": "<b>{c}</b> tiene más sistemas públicos de agua en esta selección ({n}).",
        "f_worst_pct": "<b>{c}</b> tiene la mayor proporción de sistemas con alerta de violación de salud: <b>{p}%</b> ({h} de {n}).",
        "f_people": "Aproximadamente <b>{n}</b> personas reciben agua de sistemas con alerta de violación de salud.",
        "f_serious": "<b>{n}</b> sistemas figuran como infractores graves.",
        "f_ecoli": "<b>{over} de {tot}</b> sitios del río con {minn}+ muestras tienen una media geométrica de E. coli superior a <b>{ref}</b> por 100 mL desde 2021, el nivel usado para nadar y vadear con seguridad.",
        "f_ecoli_worst": "Niveles típicos más altos de E. coli: condado de <b>{c}</b> (mediana de las medias geométricas de los sitios).",
        "f_nitrate": "<b>{over} de {tot}</b> sitios del río con {minn}+ muestras de nitrato tienen una mediana superior a <b>{ref} mg/L como N</b> (el límite del agua potable, usado aquí como referencia).",
        "f_trend": "La E. coli está <b>aumentando</b> en <b>{up}</b> y <b>disminuyendo</b> en <b>{down}</b> sitios con suficiente historial para saberlo.",
        "findings_caption": "Alertas de agua potable: EPA ECHO. Datos del río (Río Grande, afluentes y drenajes): Water Quality Portal. Las comparaciones del río son una vista de monitoreo, no una evaluación oficial.",
        "act": "Dónde actuar primero",
        "act_caption": "Cada condado recibe una puntuación de 0 a 100: el promedio ponderado de hasta cinco proporciones, cada una entre 0% y 100%. Un condado obtiene 0 solo si nada está marcado y 100 solo si todo lo está, así que la puntuación no depende de cómo estén los demás condados. Indicadores: sistemas con alerta de salud, infractores graves y la proporción de sitios del río por encima de las referencias de E. coli ({ec}), nitrato ({no}) y salinidad ({td}). Solo cuentan los sitios con {minn}+ muestras. Los condados sin monitoreo de un indicador se califican con los que sí tienen.",
        "weights_title": "Ajustes de la puntuación",
        "w_by": "La alerta de salud se mide por",
        "w_by_systems": "Proporción de sistemas",
        "w_by_people": "Proporción de personas atendidas",
        "w_health": "Peso: sistemas con alerta de salud",
        "w_serious": "Peso: infractores graves",
        "w_ecoli": "Peso: E. coli",
        "w_nitrate": "Peso: nitrato",
        "w_tds": "Peso: salinidad (SDT)",
        "score_word": "puntuación",
        "driver": "Factor principal",
        "drv_health": "Sistemas con alerta de salud",
        "drv_serious": "Infractores graves",
        "drv_ecoli": "E. coli",
        "drv_nitrate": "Nitrato",
        "drv_tds": "Salinidad (SDT)",
        "drv_none": "Sin señal destacada",
        "a_health": "Dar seguimiento a <b>{n}</b> sistema(s) de agua potable con alertas de violación de salud, que atienden a unas <b>{p}</b> personas.",
        "a_serious": "Priorizar apoyo de cumplimiento para <b>{n}</b> infractor(es) grave(s).",
        "a_ecoli": "Rastrear fuentes de bacterias en <b>{o} de {s}</b> sitios del río por encima de {ref} (peor media geométrica <b>{w}</b>).",
        "a_nitrate": "Revisar escurrimiento de fertilizantes y aguas residuales en <b>{o} de {s}</b> sitios del río por encima de la referencia de nitrato.",
        "a_gap": "No se encontró monitoreo de E. coli aquí desde 2021: una brecha que conviene cerrar.",
        "a_thin": "Los sitios de E. coli aquí tienen menos de {minn} muestras cada uno: muy pocas para juzgar.",
        "a_none": "No hay señales de alerta de agua potable ni del río en estos datos.",
        "a_few_sites": "Nota: la parte del río de esta puntuación se basa en solo {n} sitio(s), por lo que puede variar mucho.",
        "viol_header": "¿Por qué son las violaciones del agua potable?",
        "viol_caption": "Número de sistemas de agua con al menos una violación en cada grupo, según la lista de reglas y contaminantes en violación de la EPA. Los primeros seis grupos se relacionan con la salud; \"Avisos e informes\" es papeleo (avisos o informes tardíos), no contaminación.",
        "viol_period": "Periodo",
        "viol_3yr": "Últimos 3 años",
        "viol_current": "En violación actualmente",
        "viol_systems": "Sistemas",
        "viol_group": "Grupo",
        "viol_none": "No hay violaciones en esta selección.",
        "viol_detail": "Sistemas y contaminantes de un grupo",
        "viol_pick": "Mostrar sistemas de",
        "cat_germs": "Gérmenes y fallas de tratamiento",
        "cat_leadcopper": "Plomo y cobre",
        "cat_dbp": "Subproductos de la desinfección",
        "cat_nitrate": "Nitrato / nitrito",
        "cat_metals": "Arsénico, metales, radiación",
        "cat_chemicals": "Químicos industriales, pesticidas",
        "cat_paperwork": "Avisos e informes",
        "cat_other": "Otros",
        "viol_name": "Sistema",
        "viol_what": "Contaminantes / reglas",
        "viol_dl": "Descargar detalle de violaciones (CSV)",
        "rain_header": "Lluvia y E. coli",
        "rain_missing": "Aún no hay archivo de lluvia. Ejecute `python fetch_rainfall.py` para ver si la E. coli alta sigue a las tormentas.",
        "pat_storm-driven": "por tormentas",
        "pat_chronic": "crónico",
        "pat_clean": "limpio",
        "pat_not enough": "muestras insuficientes (lluvia/seco)",
        "pat_help": "Por tormentas: sobre 126 solo después de lluvia (escurrimiento o desbordes). Crónico: sobre 126 también en tiempo seco (una fuente constante). Húmedo = {mm} mm o más de lluvia en los 3 días hasta la muestra.",
        "f_rain": "De los sitios del río con suficientes muestras en tiempo húmedo y seco, <b>{storm}</b> tienen problemas de E. coli <b>por tormentas</b> y <b>{chronic}</b> <b>crónicos</b>.",
        "site_wet": "E. coli después de lluvia (media geom.)",
        "site_dry": "E. coli en tiempo seco (media geom.)",
        "site_pattern": "Patrón",
        "wet_word": "Tiempo húmedo",
        "dry_word": "Tiempo seco",
        "pop_pattern": "Patrón: {p}",
        "ctx_poverty": "Tasa de pobreza {p}% &middot; ingreso mediano del hogar ${i}",
        "col_poverty": "Tasa de pobreza",
        "col_income": "Ingreso mediano del hogar",
        "ctx_source": "Pobreza e ingresos: Oficina del Censo de EE. UU., estimaciones a 5 años de la Encuesta sobre la Comunidad Estadounidense ({y}).",
        "col_county": "Condado",
        "col_score": "Puntuación de prioridad",
        "col_driver": "Factor principal",
        "col_flag": "Sistemas con alerta de salud",
        "col_serious": "Infractores graves",
        "col_people": "Personas atendidas por sistemas con alerta",
        "col_ecoli": "Sitios de E. coli sobre 126",
        "col_signals": "Indicadores usados",
        "no_monitoring": "sin monitoreo",
        "dl_ranking": "Descargar clasificación (CSV)",
        "dl_sites": "Descargar resumen de sitios (CSV)",
        "dl_results": "Descargar muestras de este sitio (CSV)",
        "site_header": "Detalle del sitio del río",
        "site_pick": "Elija un sitio de muestreo",
        "site_none": "No hay sitios de muestreo para esta selección.",
        "site_trend": "Tendencia desde {y}",
        "site_samples": "muestras",
        "site_geomean": "Media geométrica",
        "site_median": "Mediana",
        "site_low": "Menos de {n} muestras: interprete con cautela.",
        "site_ref": "Referencia: {ref} {unit}",
        "tr_rising": "en aumento",
        "tr_falling": "en descenso",
        "tr_no clear trend": "sin tendencia clara",
        "tr_too few samples": "muy pocas muestras",
        "trend_help": "Prueba de Mann-Kendall con las muestras del sitio, 8+ muestras, 90% de confianza.",
        "date": "Fecha",
        "value": "Valor",
        "tbl_systems": "Sistemas de agua",
        "tbl_show": "Mostrar sistemas en",
        "tbl_all": "Todos los condados seleccionados",
        "tbl_help": "Consejo: haga clic en un condado del mapa para llegar aquí.",
        "tbl_caption": "{n} sistemas mostrados, ordenados por alerta de salud, luego trimestres con violaciones y después población.",
        "data_notes": "Notas de limpieza de datos",
        "note_ecoli": "{n} resultados de E. coli no tenían unidad y se tratan como por 100 mL, la forma estándar de reportarla.",
        "note_nitrate": "{n} resultados de nitrato reportados \"como NO3\" se convirtieron a \"como N\" (divididos entre 4.427) para poder compararlos con el límite de 10 mg/L.",
        "note_tds": "{n} filas de sólidos disueltos totales en toneladas/día o toneladas por acre-pie son cargas, no concentraciones, y se excluyeron.",
        "note_neg": "Se eliminaron {n} filas con valores negativos.",
        "err_data": "No se encontró el archivo de datos. Ejecute primero `python setup_data.py` desde esta misma carpeta.",
        "err_geo": "No se pudieron cargar las formas de los condados: {e}",
        "legend_ecoli_hi": "Media geom. sobre {x}",
        "legend_mid": "{a}-{b}",
        "legend_lo": "En {x} o menos",
        "legend_third_hi": "Tercio más alto",
        "legend_third_mid": "Tercio medio",
        "legend_third_lo": "Tercio más bajo",
        "legend_low_n": "Menos de {n} muestras",
        "legend_unit_ecoli": "por 100 mL, desde 2021",
        "legend_unit_other": "medianas por sitio, desde 2021",
        "tip_county": "Condado",
        "tip_systems": "Sistemas de agua",
        "tip_pop": "Población atendida",
        "tip_serious": "Infractores graves",
        "pop_samples": "<b>{n}</b> muestras, la más reciente {d}",
        "pop_geo": "Media geométrica: <b>{v}</b> {u} ({band})",
        "pop_over": "Muestras sobre {ref}: <b>{p}%</b>",
        "pop_median": "Mediana: <b>{v}</b> {u} ({band})",
        "pop_max": "Máx.: {v} {u}",
        "pop_trend": "Tendencia: {t}",
        "pop_county": "Condado de {c}",
        "band_above": "sobre {x}",
        "band_hi3": "tercio más alto de sitios",
        "band_mid3": "tercio medio de sitios",
        "band_lo3": "tercio más bajo de sitios",
        "band_low_n": "muy pocas muestras",
        "band_at_or_below": "en {x} o menos",
    },
}


def tr(lang: str, key: str, **kw) -> str:
    s = STRINGS.get(lang, STRINGS["en"]).get(key) or STRINGS["en"][key]
    return s.format(**kw) if kw else s
