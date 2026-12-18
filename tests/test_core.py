"""Tests for rioclear_core.py. Run:  pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rioclear_core import (  # noqa: E402
    NO3_TO_N, STRINGS, categorize, parse_contaminants, violation_categories, classify_trend, clean_results, county_priority, mann_kendall, summarize_sites, tr,
)


def results(rows):
    return pd.DataFrame(rows, columns=["site_id", "label", "value", "unit", "date"]).assign(
        date=lambda d: pd.to_datetime(d["date"]))


# ---- cleaning ---------------------------------------------------------------
def test_nitrate_as_no3_is_converted_to_as_n():
    r = results([("a", "Nitrate", 44.27, "mg/l asNO3", "2022-01-01"),
                 ("a", "Nitrate", 10.0, "mg/l as N", "2022-02-01")])
    out, notes = clean_results(r)
    assert notes["nitrate_converted"] == 1
    assert out.loc[0, "value"] == pytest.approx(44.27 / NO3_TO_N)
    assert out.loc[1, "value"] == 10.0
    assert set(out["unit"]) == {"mg/L as N"}


def test_tds_loads_are_dropped_but_ppm_and_mgl_kept():
    r = results([("a", "Total dissolved solids", 900, "mg/l", "2022-01-01"),
                 ("a", "Total dissolved solids", 900, "ppm", "2022-01-02"),
                 ("a", "Total dissolved solids", 5000, "tons/day", "2022-01-03"),
                 ("a", "Total dissolved solids", 1.2, "tons/ac ft", "2022-01-04")])
    out, notes = clean_results(r)
    assert len(out) == 2 and notes["tds_load_dropped"] == 2


def test_ecoli_blank_unit_counted_and_labeled():
    r = results([("a", "E. coli", 100, None, "2022-01-01")])
    out, notes = clean_results(r)
    assert notes["ecoli_blank_unit"] == 1 and out.loc[0, "unit"] == "per 100 mL"


def test_negative_values_dropped():
    out, notes = clean_results(results([("a", "E. coli", -1, None, "2022-01-01")]))
    assert out.empty and notes["negative_dropped"] == 1


# ---- trend ------------------------------------------------------------------
def test_mann_kendall_detects_monotonic_series():
    s, p = mann_kendall(list(range(12)))
    assert s > 0 and p < 0.001


def test_trend_labels():
    d = pd.Series(pd.date_range("2021-01-01", periods=12, freq="MS"))
    assert classify_trend(d, pd.Series(np.arange(12.0))) == "rising"
    assert classify_trend(d, pd.Series(np.arange(12.0)[::-1])) == "falling"
    assert classify_trend(d, pd.Series([5.0, 1, 6, 2, 5, 1, 6, 2, 5, 1, 6, 2])) == "no clear trend"
    assert classify_trend(d[:5], pd.Series(np.arange(5.0))) == "too few samples"


# ---- site summary + score ---------------------------------------------------
def make_wq():
    rows = []
    # site A (El Paso): 6 samples, all clearly bad. site B (Webb): 6 clean samples. site C (Webb): 2 bad samples only.
    for i in range(6):
        rows.append(("A", "E. coli", 1000.0, None, f"2022-0{i + 1}-01"))
        rows.append(("B", "E. coli", 10.0, None, f"2022-0{i + 1}-01"))
    for i in range(2):
        rows.append(("C", "E. coli", 5000.0, None, f"2022-0{i + 1}-01"))
    res, _ = clean_results(results(rows))
    sites = pd.DataFrame({"site_id": ["A", "B", "C"], "site_name": ["a", "b", "c"], "org": "x",
                          "lat": 1.0, "lon": 1.0, "county": ["El Paso", "Webb", "Webb"]})
    return summarize_sites(res, sites)


def make_stats():
    return pd.DataFrame({
        "systems": [10, 10], "population": [1000, 1000], "health_systems": [0, 0],
        "pop_health": [0, 0], "serious": [0, 0], "qtrs": [0, 0], "pct_health": [0.0, 0.0],
    }, index=["El Paso", "Webb"])


def test_site_summary_flags_low_sample_sites():
    wq = make_wq().set_index("site_id")
    assert wq.loc["A", "enough"] and wq.loc["B", "enough"] and not wq.loc["C", "enough"]
    assert wq.loc["A", "over_ref"] and not wq.loc["B", "over_ref"]


def test_score_is_absolute_not_relative():
    """Old score gave the least-bad county 0 even when everything was bad; now 0 means nothing flagged."""
    st_ = make_stats()
    st_["health_systems"] = [5, 5]; st_["pop_health"] = [500, 500]
    pr = county_priority(st_, None, ["El Paso", "Webb"])
    assert set(pr["score"]) == {25.0}   # (0.5 health + 0 serious) / 2 signals
    clean = county_priority(make_stats(), None, ["El Paso", "Webb"])
    assert (clean["score"] == 0).all()


def test_low_sample_sites_do_not_count_toward_score():
    pr = county_priority(make_stats(), make_wq(), ["El Paso", "Webb"])
    assert pr.loc["El Paso", "ecoli_over"] == 1 and pr.loc["El Paso", "ecoli_sites"] == 1
    assert pr.loc["Webb", "ecoli_over"] == 0 and pr.loc["Webb", "ecoli_sites"] == 1   # site C ignored (n=2)
    assert pr.loc["El Paso", "score"] > pr.loc["Webb", "score"]


def test_weights_and_missing_signals():
    pr = county_priority(make_stats(), make_wq(), ["El Paso", "Webb"], weights={"ecoli": 0, "health": 0, "serious": 1})
    assert (pr["score"] == 0).all()
    pr2 = county_priority(make_stats(), None, ["El Paso"])
    assert pr2.loc["El Paso", "signals_used"] == 2        # no river data: only the two drinking-water signals


def test_by_people_uses_population_share():
    st_ = make_stats()
    st_["health_systems"] = [1, 1]; st_["pop_health"] = [900, 100]
    by_sys = county_priority(st_, None, ["El Paso", "Webb"], by_people=False)
    by_pop = county_priority(st_, None, ["El Paso", "Webb"], by_people=True)
    assert by_sys["score"].nunique() == 1
    assert by_pop.loc["El Paso", "score"] > by_pop.loc["Webb", "score"]


# ---- text -------------------------------------------------------------------
def test_spanish_covers_every_english_key():
    assert set(STRINGS["en"]) == set(STRINGS["es"])


def test_every_string_formats_with_same_placeholders():
    import re
    for k, en in STRINGS["en"].items():
        assert sorted(re.findall(r"{(\w+)}", en)) == sorted(re.findall(r"{(\w+)}", STRINGS["es"][k])), k


def test_tr_falls_back_to_english():
    assert tr("fr", "kpi_systems") == STRINGS["en"]["kpi_systems"]


# ---- violation detail -------------------------------------------------------
def test_parse_contaminants():
    assert parse_contaminants("1040=Nitrate; 5000=Lead and Copper Rule") == [(1040, "Nitrate"), (5000, "Lead and Copper Rule")]
    assert parse_contaminants(None) == [] and parse_contaminants("") == []


@pytest.mark.parametrize("code,name,cat", [
    (1040, "Nitrate", "nitrate"), (5200, "LEAD AND COPPER RULE REVISIONS", "leadcopper"),
    (8000, "Revised Total Coliform Rule", "germs"), (3100, "E. COLI", "germs"), (700, "Groundwater Rule", "germs"),
    (2950, "TTHM", "dbp"), (999, "Chlorine", "dbp"), (1005, "Arsenic", "metals"),
    (4010, "Combined Radium (-226 and -228)", "metals"), (2990, "Benzene", "chemicals"),
    (7500, "Public Notice", "paperwork"), (7000, "Consumer Confidence Rule", "paperwork"),
])
def test_categorize(code, name, cat):
    assert categorize(code, name) == cat


def test_violation_categories_one_row_per_system_and_group():
    df = pd.DataFrame({
        "border_county": ["Webb", "Starr"], "PWSID": ["T1", "T2"], "PWS_NAME": ["A", "B"],
        "SDWA_CONTAMINANTS_IN_VIOL_3YR": ["2950=TTHM; 2456=Total Haloacetic Acids (HAA5); 7500=Public Notice", None],
        "SDWA_CONTAMINANTS_IN_CUR_VIOL": [None, None],
    })
    vc = violation_categories(df, "3yr")
    assert sorted(vc["category"]) == ["dbp", "paperwork"] and (vc["system_id"] == "T1").all()
    assert "HAA5" in vc.loc[vc["category"] == "dbp", "contaminants"].iat[0]
    assert violation_categories(df, "current").empty
    assert violation_categories(df.drop(columns=["SDWA_CONTAMINANTS_IN_VIOL_3YR"]), "3yr").empty
