"""
RioClear Initiative - interactive dashboard
-------------------------------------------
Layout:  sidebar (filters)  |  map (left)  +  key findings (right)  |  priority ranking
         |  river site detail  |  water-system table

Data:
  - data/processed/tx_border_water_systems.csv   (made by setup_data.py, EPA ECHO SDWA)
  - data/processed/wq_sites.csv, wq_results.csv  (made by water_quality.py, Water Quality Portal)
  - data/geo/tx_border_counties.geojson          (13 county outlines, bundled with the repo)

All scoring, unit cleaning, trend and text logic lives in rioclear_core.py (and is tested in tests/).

Run:  streamlit run app.py
"""

import json
import re
import urllib.request
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import folium
import branca.colormap as cm
from streamlit_folium import st_folium

from rioclear_core import (
    ECOLI_GEOMEAN_REF, ECOLI_SINGLE_REF, MIN_SAMPLES, NITRATE_REF, TDS_REF, REF_BY_LABEL,
    DEFAULT_WEIGHTS, CATEGORIES, WET_MM, clean_results, summarize_sites, county_priority, violation_categories,
    wet_dry_summary, tr,
)

# ----------------------------------------------------------------------------
# Paths and constants
# ----------------------------------------------------------------------------
BASE = Path(__file__).resolve().parent
DATA_CSV = BASE / "data" / "processed" / "tx_border_water_systems.csv"
GEO_FILE = BASE / "data" / "geo" / "tx_border_counties.geojson"
GEO_CACHE = BASE / "data" / "raw" / "us_counties.geojson"      # fallback only
GEO_URL = "https://raw.githubusercontent.com/plotly/datasets/master/geojson-counties-fips.json"
WQ_SITES = BASE / "data" / "processed" / "wq_sites.csv"
WQ_RESULTS = BASE / "data" / "processed" / "wq_results.csv"
STAMP_FILE = BASE / "data" / "processed" / "last_updated.txt"
RAIN_FILE = BASE / "data" / "processed" / "wq_rain.csv"                 # made by fetch_rainfall.py (optional)
CONTEXT_FILE = BASE / "data" / "processed" / "county_context.csv"       # made by fetch_census.py (optional)

# Texas counties along the Rio Grande (upstream -> Gulf) with their 5-digit FIPS codes
COUNTIES = {
    "El Paso": "48141", "Hudspeth": "48229", "Presidio": "48377", "Brewster": "48043",
    "Terrell": "48443", "Val Verde": "48465", "Kinney": "48271", "Maverick": "48323",
    "Webb": "48479", "Zapata": "48505", "Starr": "48427", "Hidalgo": "48215",
    "Cameron": "48061",
}

# Palette: geographic blue / green / yellow
BLUE, GREEN, YELLOW, ORANGE, GREY = "#1f5f99", "#3a9d5d", "#e8c547", "#d95f02", "#9e9e9e"
SCALE = ["#fdf6c3", YELLOW, "#8cc37a", GREEN, "#2b8cbe", BLUE]

# One color per county, alternating blue / green / yellow so neighbors never match
COUNTY_COLORS = {
    "El Paso": "#1f5f99", "Hudspeth": "#3a9d5d", "Presidio": "#e8c547",
    "Brewster": "#5aa9e6", "Terrell": "#7fbf3f", "Val Verde": "#f2a93b",
    "Kinney": "#2b8cbe", "Maverick": "#1b7a4b", "Webb": "#d4b106",
    "Zapata": "#0f4c81", "Starr": "#9bd18b", "Hidalgo": "#f6d55c",
    "Cameron": "#4f9da6",
}

st.set_page_config(page_title="RioClear Initiative", page_icon="💧", layout="wide")

st.markdown(
    f"""
    <style>
      .block-container {{ padding-top: 1.5rem; }}
      h1 {{ color: {BLUE}; }}
      .finding {{ border-left: 5px solid {GREEN}; background: rgba(58,157,93,0.08);
                  padding: 0.6rem 0.9rem; margin-bottom: 0.6rem; border-radius: 4px; }}
      .finding.alert {{ border-left-color: {YELLOW}; background: rgba(232,197,71,0.15); }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Language (first thing in the sidebar so every label can use it)
# ----------------------------------------------------------------------------
lang_choice = st.sidebar.radio("Language / Idioma", ["English", "Español"], horizontal=True)
LANG = "es" if lang_choice == "Español" else "en"


def t(key, **kw):
    return tr(LANG, key, **kw)


# ----------------------------------------------------------------------------
# Column detection (ECHO column names are discovered, not assumed)
# ----------------------------------------------------------------------------
def norm(s):
    return re.sub(r"[^A-Z0-9]", "", str(s).upper())


def detect(cols, prefer, contains):
    normed = {c: norm(c) for c in cols}
    for p in prefer:
        for c, n in normed.items():
            if n == norm(p):
                return c
    for c, n in normed.items():
        if norm(contains) in n:
            return c
    return None


def as_flag(series):
    """Turn a Y/N or numeric column into True/False."""
    nums = pd.to_numeric(series, errors="coerce")
    if nums.notna().mean() > 0.5:
        return nums.fillna(0) > 0
    return series.fillna("").astype(str).str.strip().str.upper().isin({"Y", "YES", "TRUE", "T", "1"})


@st.cache_data
def load_systems():
    if not DATA_CSV.exists():
        return None, {}
    df = pd.read_csv(DATA_CSV, dtype=str)
    cols = list(df.columns)
    found = {
        "id": detect(cols, ["PWSId", "PWS_ID", "PWSID"], "PWSID"),
        "name": detect(cols, ["PWSName", "PWS_NAME"], "NAME"),
        "cities": detect(cols, ["CitiesServed", "CITIES_SERVED"], "CITIES"),
        "population": detect(cols, ["PopulationServedCount", "POPULATION_SERVED_COUNT"], "POPULATION"),
        "type": detect(cols, ["PWSTypeDesc", "PWS_TYPE_DESC", "PWSTypeCode"], "TYPE"),
        "source": detect(cols, ["PrimarySourceDesc", "PRIMARY_SOURCE_DESC"], "SOURCE"),
        "health": detect(cols, ["HealthFlag", "HEALTH_FLAG"], "HEALTH"),
        "serious": detect(cols, ["SeriousViolator", "SERIOUS_VIOLATOR"], "SERIOUS"),
        "qtrs_vio": detect(cols, ["QtrsWithVio", "QTRS_WITH_VIO"], "QTRSWITHVIO"),
    }
    if found["population"]:
        df["_pop"] = pd.to_numeric(df[found["population"]], errors="coerce").fillna(0)
    else:
        df["_pop"] = 0
    df["_health"] = as_flag(df[found["health"]]) if found["health"] else False
    df["_serious"] = as_flag(df[found["serious"]]) if found["serious"] else False
    df["_qtrs"] = pd.to_numeric(df[found["qtrs_vio"]], errors="coerce").fillna(0) if found["qtrs_vio"] else 0
    return df, found


@st.cache_data
def load_geo():
    """County outlines: the bundled 13-county file, or (fallback) a one-time download."""
    if GEO_FILE.exists():
        with open(GEO_FILE, encoding="utf-8") as f:
            return json.load(f)
    if not GEO_CACHE.exists():
        GEO_CACHE.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(GEO_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            GEO_CACHE.write_bytes(r.read())
    with open(GEO_CACHE, encoding="utf-8") as f:
        geo = json.load(f)
    wanted = set(COUNTIES.values())
    geo["features"] = [ft for ft in geo["features"] if str(ft.get("id")) in wanted]
    return geo


@st.cache_data
def load_water_quality():
    """Cleaned river results, per-site summaries and cleaning notes. (None, None, {}) if Step 3 is missing."""
    if not (WQ_SITES.exists() and WQ_RESULTS.exists()):
        return None, None, {}
    sites = pd.read_csv(WQ_SITES, dtype={"site_id": str})
    res = pd.read_csv(WQ_RESULTS, dtype={"site_id": str}, parse_dates=["date"])
    res, notes = clean_results(res)
    summ = summarize_sites(res, sites)
    return summ, res, notes


@st.cache_data
def load_rain():
    """3-day rain before each E. coli sample, or None if fetch_rainfall.py has not been run."""
    if not RAIN_FILE.exists():
        return None
    return pd.read_csv(RAIN_FILE, dtype={"site_id": str}, parse_dates=["date"])


@st.cache_data
def load_context():
    """County poverty / income from the Census, or None if fetch_census.py has not been run."""
    if not CONTEXT_FILE.exists():
        return None
    return pd.read_csv(CONTEXT_FILE, dtype={"fips": str}).set_index("county")


def data_stamp():
    try:
        return STAMP_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def county_stats(df):
    rows = []
    for county in COUNTIES:
        sub = df[df["border_county"] == county]
        n = len(sub)
        health = int(sub["_health"].sum())
        rows.append({
            "county": county,
            "systems": n,
            "population": int(sub["_pop"].sum()),
            "health_systems": health,
            "pct_health": round(100 * health / n, 1) if n else 0.0,
            "serious": int(sub["_serious"].sum()),
            "pop_health": int(sub.loc[sub["_health"], "_pop"].sum()),
            "qtrs": int(sub["_qtrs"].sum()),
        })
    return pd.DataFrame(rows).set_index("county")


# ----------------------------------------------------------------------------
# Load
# ----------------------------------------------------------------------------
df, found = load_systems()
if df is None:
    st.error(t("err_data"))
    st.stop()

try:
    geo = load_geo()
except Exception as e:
    st.error(t("err_geo", e=e))
    st.stop()

stats = county_stats(df)
wq, wq_res, wq_notes = load_water_quality()
rain = load_rain()
context = load_context()
if wq is not None and rain is not None:
    wd = wet_dry_summary(wq_res, rain)
    wq = wq.merge(wd, on="site_id", how="left")
    wq.loc[wq["label"] != "E. coli", ["n_wet", "n_dry", "gm_wet", "gm_dry", "pattern"]] = np.nan
elif wq is not None:
    wq = wq.assign(n_wet=np.nan, n_dry=np.nan, gm_wet=np.nan, gm_dry=np.nan, pattern=np.nan)

# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
st.sidebar.header(t("filters"))
selected = st.sidebar.multiselect(t("counties"), list(COUNTIES), default=list(COUNTIES))

metrics = {t("m_systems"): "systems"}
if found["health"]:
    metrics[t("m_pct_health")] = "pct_health"
    metrics[t("m_pop_health")] = "pop_health"
if found["serious"]:
    metrics[t("m_serious")] = "serious"
if found["qtrs_vio"]:
    metrics[t("m_qtrs")] = "qtrs"
if found["population"]:
    metrics[t("m_pop")] = "population"

map_mode = st.sidebar.radio(t("map_coloring"), ["distinct", "heat"],
                            format_func=lambda k: t("map_distinct") if k == "distinct" else t("map_heat"))
if map_mode == "heat":
    metric_label = st.sidebar.radio(t("color_by"), list(metrics), index=min(1, len(metrics) - 1))
else:
    metric_label = t("m_systems")
metric = metrics[metric_label]

st.sidebar.markdown("---")
st.sidebar.subheader(t("sw_header"))
if wq is None:
    st.sidebar.info(t("sw_missing"))
    show_wq, wq_label, only_enough = False, None, False
else:
    show_wq = st.sidebar.checkbox(t("sw_show"), value=True)
    labels = [l for l in ["E. coli", "Nitrate", "Total dissolved solids"] if l in set(wq["label"])]
    wq_label = st.sidebar.selectbox(t("sw_measure"), labels)
    only_enough = st.sidebar.checkbox(t("sw_hide_low", n=MIN_SAMPLES), value=False)

with st.sidebar.expander(t("weights_title")):
    by_people = st.radio(t("w_by"), [False, True],
                         format_func=lambda v: t("w_by_people") if v else t("w_by_systems"))
    weights = {
        "health": st.slider(t("w_health"), 0.0, 2.0, DEFAULT_WEIGHTS["health"], 0.25),
        "serious": st.slider(t("w_serious"), 0.0, 2.0, DEFAULT_WEIGHTS["serious"], 0.25),
        "ecoli": st.slider(t("w_ecoli"), 0.0, 2.0, DEFAULT_WEIGHTS["ecoli"], 0.25),
        "nitrate": st.slider(t("w_nitrate"), 0.0, 2.0, DEFAULT_WEIGHTS["nitrate"], 0.25),
        "tds": st.slider(t("w_tds"), 0.0, 2.0, DEFAULT_WEIGHTS["tds"], 0.25),
    }
st.sidebar.markdown("---")

map_height = st.sidebar.slider(t("map_height"), 450, 1000, 650, step=50, help=t("map_height_help"))

with st.sidebar.expander(t("cols_detected")):
    for k, v in found.items():
        st.write(f"**{k}** → {v if v else '❌ not found'}")

if wq_notes:
    with st.sidebar.expander(t("data_notes")):
        if wq_notes.get("ecoli_blank_unit"):
            st.write("• " + t("note_ecoli", n=f"{wq_notes['ecoli_blank_unit']:,}"))
        if wq_notes.get("nitrate_converted"):
            st.write("• " + t("note_nitrate", n=wq_notes["nitrate_converted"]))
        if wq_notes.get("tds_load_dropped"):
            st.write("• " + t("note_tds", n=wq_notes["tds_load_dropped"]))
        if wq_notes.get("negative_dropped"):
            st.write("• " + t("note_neg", n=wq_notes["negative_dropped"]))

st.sidebar.caption(t("source_caption"))

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.title(t("title"))
st.caption(t("subtitle"))
if wq_res is not None:
    latest = f"{wq_res['date'].max():%Y-%m-%d}"
    stamp = data_stamp()
    st.caption(t("fresh", latest=latest, stamp=stamp) if stamp else t("fresh_nostamp", latest=latest))

view = stats.loc[selected] if selected else stats.iloc[0:0]

k1, k2, k3, k4 = st.columns(4)
k1.metric(t("kpi_systems"), f"{int(view['systems'].sum()):,}")
k2.metric(t("kpi_pop"), f"{int(view['population'].sum()):,}")
k3.metric(t("kpi_health"), f"{int(view['health_systems'].sum()):,}" if found["health"] else t("na"))
k4.metric(t("kpi_serious"), f"{int(view['serious'].sum()):,}" if found["serious"] else t("na"))

# ----------------------------------------------------------------------------
# Map + findings
# ----------------------------------------------------------------------------
left, right = st.columns([2, 1])

with left:
    values = view[metric] if not view.empty else pd.Series([0])
    vmin, vmax = float(values.min()), float(values.max())
    if vmin == vmax:
        vmax = vmin + 1
    colormap = cm.LinearColormap(SCALE, vmin=vmin, vmax=vmax, caption=metric_label)

    fips_to_county = {v: k for k, v in COUNTIES.items()}
    for ft in geo["features"]:
        name = fips_to_county[str(ft["id"])]
        s = stats.loc[name]
        ft["properties"].update({
            "county": name,
            "value": float(s[metric]),
            "selected": name in selected,
            "t_systems": f"{int(s['systems']):,}",
            "t_pop": f"{int(s['population']):,}",
            "t_serious": f"{int(s['serious'])}" if found["serious"] else t("na"),
        })

    def style(ft):
        p = ft["properties"]
        if not p["selected"]:
            return {"fillColor": "#d9d9d9", "color": "#999999", "weight": 1, "fillOpacity": 0.4}
        if map_mode == "distinct":
            fill = COUNTY_COLORS[p["county"]]
        else:
            fill = colormap(p["value"])
        return {"fillColor": fill, "color": "#ffffff", "weight": 2, "fillOpacity": 0.8}

    m = folium.Map(
        location=[28.6, -102.0], zoom_start=6, tiles="OpenStreetMap",
        zoom_snap=0.25,    # allow in-between zoom levels (6.25, 6.5, ...)
        zoom_delta=0.25,   # each +/- click moves a quarter step instead of a full level
        wheel_px_per_zoom_level=120,
    )
    folium.GeoJson(
        geo,
        name="Counties",
        style_function=style,
        highlight_function=lambda ft: {"weight": 4, "color": YELLOW},
        tooltip=folium.GeoJsonTooltip(
            fields=["county", "t_systems", "t_pop", "t_serious"],
            aliases=[t("tip_county"), t("tip_systems"), t("tip_pop"), t("tip_serious")],
            sticky=True,
        ),
    ).add_to(m)
    if map_mode == "heat":
        colormap.add_to(m)

    # River / surface-water sampling sites
    if show_wq and wq_label:
        sub = wq[(wq["label"] == wq_label) & (wq["county"].isin(selected))].copy()
        if only_enough:
            sub = sub[sub["enough"]]
        # Custom pane above the county-name labels (Leaflet marker pane is z-index 600)
        folium.map.CustomPane("sites", z_index=650).add_to(m)
        layer = folium.FeatureGroup(name=f"{wq_label}")
        enough_sub = sub[sub["enough"]]
        if wq_label == "E. coli":
            def site_color(r):
                if not r["enough"]:
                    return GREY, t("band_low_n")
                if r["geomean"] > ECOLI_SINGLE_REF:
                    return ORANGE, t("band_above", x=ECOLI_SINGLE_REF)
                if r["geomean"] > ECOLI_GEOMEAN_REF:
                    return YELLOW, f"{ECOLI_GEOMEAN_REF}-{ECOLI_SINGLE_REF}"
                return GREEN, t("band_at_or_below", x=ECOLI_GEOMEAN_REF)
        else:
            q1, q2 = enough_sub["median"].quantile([1 / 3, 2 / 3]) if len(enough_sub) else (0, 0)

            def site_color(r):
                if not r["enough"]:
                    return GREY, t("band_low_n")
                if r["median"] > q2:
                    return ORANGE, t("band_hi3")
                if r["median"] > q1:
                    return YELLOW, t("band_mid3")
                return GREEN, t("band_lo3")

        for _, r in sub.iterrows():
            color, band = site_color(r)
            unit = r["unit"] if isinstance(r["unit"], str) else ""
            lines = [
                f"<b>{r['site_name']}</b>",
                f"{t('pop_county', c=r['county'])} &middot; {r['org']}",
                "<hr style='margin:4px 0'>" + t("pop_samples", n=int(r["n"]), d=f"{r['latest']:%Y-%m-%d}"),
            ]
            if wq_label == "E. coli":
                lines.append(t("pop_geo", v=f"{r['geomean']:,.0f}", u=unit, band=band))
                lines.append(t("pop_over", ref=ECOLI_SINGLE_REF, p=r["pct_over_single"]))
            else:
                lines.append(t("pop_median", v=f"{r['median']:,.2f}", u=unit, band=band))
                lines.append(t("pop_max", v=f"{r['max']:,.2f}", u=unit))
            lines.append(t("pop_trend", t=t(f"tr_{r['trend']}")))
            if wq_label == "E. coli" and isinstance(r.get("pattern"), str):
                lines.append(t("pop_pattern", p=t(f"pat_{r['pattern']}")))
            folium.CircleMarker(
                location=[r["lat"], r["lon"]], radius=7, weight=1.5, color="#333333", pane="sites",
                fill=True, fill_color=color, fill_opacity=0.9 if r["enough"] else 0.55,
                tooltip=f"{r['site_name']} ({band})",
                popup=folium.Popup("<br>".join(lines), max_width=320),
            ).add_to(layer)
        layer.add_to(m)

        if wq_label == "E. coli":
            legend_rows = [(ORANGE, t("legend_ecoli_hi", x=ECOLI_SINGLE_REF)),
                           (YELLOW, t("legend_mid", a=ECOLI_GEOMEAN_REF, b=ECOLI_SINGLE_REF)),
                           (GREEN, t("legend_lo", x=ECOLI_GEOMEAN_REF))]
        else:
            legend_rows = [(ORANGE, t("legend_third_hi")), (YELLOW, t("legend_third_mid")),
                           (GREEN, t("legend_third_lo"))]
        legend_rows.append((GREY, t("legend_low_n", n=MIN_SAMPLES)))
        legend_html = "".join(
            f"<div><span style='display:inline-block;width:11px;height:11px;border-radius:50%;"
            f"background:{c};border:1px solid #333;margin-right:6px;vertical-align:middle'></span>"
            f"<span style='color:#222222'>{txt}</span></div>" for c, txt in legend_rows)
        unit_note = t("legend_unit_ecoli") if wq_label == "E. coli" else t("legend_unit_other")
        m.get_root().html.add_child(folium.Element(
            "<div style='position:absolute;bottom:28px;left:12px;z-index:9999;background:white;"
            "padding:8px 10px;border-radius:6px;font:12px sans-serif;color:#222222;line-height:1.6;"
            "box-shadow:0 1px 4px rgba(0,0,0,.3)'>"
            f"<b style='color:#222222'>{wq_label}</b> <span style='color:#555555'>({unit_note})</span>{legend_html}</div>"))

    # Auto-zoom so every selected county fits on screen
    pts = []
    for ft in geo["features"]:
        if ft["properties"]["county"] not in selected:
            continue
        g = ft["geometry"]
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        pts += [pt for poly in polys for pt in poly[0]]
    if pts:
        lons = [p[0] for p in pts]; lats = [p[1] for p in pts]
        m.fit_bounds([[min(lats), min(lons)], [max(lats), max(lons)]], padding=(20, 20))

    # County name labels at the true center (area centroid) of each county shape
    def ring_centroid(ring):
        """Area-weighted centroid of one polygon ring (shoelace formula)."""
        a = cx = cy = 0.0
        for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]):
            cross = x1 * y2 - x2 * y1
            a += cross
            cx += (x1 + x2) * cross
            cy += (y1 + y2) * cross
        if a == 0:  # degenerate shape: fall back to simple average
            return sum(p[0] for p in ring) / len(ring), sum(p[1] for p in ring) / len(ring), 0.0
        a /= 2
        return cx / (6 * a), cy / (6 * a), abs(a)

    def center(ft):
        geom = ft["geometry"]
        polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
        # Use the largest piece (ignores small islands), outer ring only
        best = max((ring_centroid([tuple(pt[:2]) for pt in poly[0]]) for poly in polys), key=lambda c: c[2])
        lon, lat, _ = best
        return lat, lon

    for ft in geo["features"]:
        name = ft["properties"]["county"]
        if name not in selected:
            continue
        folium.Marker(
            location=center(ft),
            icon=folium.DivIcon(
                icon_size=(0, 0),       # zero-size anchor box sits exactly on the center point
                icon_anchor=(0, 0),
                html=(
                    "<div style='font: 600 12px sans-serif; color:#1a1a1a; white-space:nowrap;"
                    "text-align:center; transform:translate(-50%,-50%); display:inline-block;"
                    "text-shadow:0 0 3px #fff,0 0 3px #fff,0 0 3px #fff;'>"
                    f"{name}</div>"
                ),
            ),
        ).add_to(m)

    out = st_folium(m, height=map_height, use_container_width=True, returned_objects=["last_active_drawing"])
    clicked = None
    if out and out.get("last_active_drawing"):
        clicked = out["last_active_drawing"].get("properties", {}).get("county")

with right:
    st.subheader(t("findings"))
    if view.empty:
        st.info(t("select_one"))
    else:
        top_sys = view["systems"].idxmax()
        st.markdown(
            f"<div class='finding'>{t('f_most_systems', c=top_sys, n=int(view.loc[top_sys, 'systems']))}</div>",
            unsafe_allow_html=True,
        )
        if found["health"] and view["health_systems"].sum() > 0:
            worst = view["pct_health"].idxmax()
            worst_txt = t("f_worst_pct", c=worst, p=view.loc[worst, "pct_health"],
                          h=int(view.loc[worst, "health_systems"]), n=int(view.loc[worst, "systems"]))
            st.markdown(f"<div class='finding alert'>{worst_txt}</div>", unsafe_allow_html=True)
            people_flagged = f"{int(view['pop_health'].sum()):,}"
            st.markdown(f"<div class='finding alert'>{t('f_people', n=people_flagged)}</div>", unsafe_allow_html=True)
        if found["serious"] and view["serious"].sum() > 0:
            st.markdown(
                f"<div class='finding alert'>{t('f_serious', n=int(view['serious'].sum()))}</div>",
                unsafe_allow_html=True,
            )
        if wq is not None:
            ec = wq[(wq["label"] == "E. coli") & wq["county"].isin(selected)]
            ec_ok = ec[ec["enough"]]
            if len(ec_ok):
                over = int(ec_ok["over_ref"].sum())
                st.markdown(
                    f"<div class='finding alert'>{t('f_ecoli', over=over, tot=len(ec_ok), minn=MIN_SAMPLES, ref=ECOLI_GEOMEAN_REF)}</div>",
                    unsafe_allow_html=True,
                )
                worst_c = ec_ok.groupby("county")["geomean"].median().idxmax()
                st.markdown(f"<div class='finding'>{t('f_ecoli_worst', c=worst_c)}</div>", unsafe_allow_html=True)
            up = int((ec["trend"] == "rising").sum())
            down = int((ec["trend"] == "falling").sum())
            if up or down:
                st.markdown(f"<div class='finding'>{t('f_trend', up=up, down=down)}</div>", unsafe_allow_html=True)
            if rain is not None:
                pat = ec["pattern"].value_counts()
                if pat.get("storm-driven", 0) or pat.get("chronic", 0):
                    st.markdown(f"<div class='finding'>{t('f_rain', storm=int(pat.get('storm-driven', 0)), chronic=int(pat.get('chronic', 0)))}</div>",
                                unsafe_allow_html=True)
            no3 = wq[(wq["label"] == "Nitrate") & wq["county"].isin(selected) & wq["enough"]]
            if len(no3):
                st.markdown(
                    f"<div class='finding alert'>{t('f_nitrate', over=int(no3['over_ref'].sum()), tot=len(no3), minn=MIN_SAMPLES, ref=int(NITRATE_REF))}</div>",
                    unsafe_allow_html=True,
                )
        st.caption(t("findings_caption"))

# ----------------------------------------------------------------------------
# Where to act first: county priority ranking
# ----------------------------------------------------------------------------
st.markdown("---")
st.subheader(t("act"))
st.caption(t("act_caption", ec=ECOLI_GEOMEAN_REF, no=f"{NITRATE_REF:g} mg/L", td=f"{TDS_REF:g} mg/L", minn=MIN_SAMPLES))

if selected:
    pr = county_priority(stats, wq, selected, weights=weights, by_people=by_people)

    def driver_label(key):
        return t(f"drv_{key}")

    # Top 3 cards
    cards = st.columns(3)
    for col, (county, r) in zip(cards, pr.head(3).iterrows()):
        actions = []
        if found["health"] and r["health_systems"] > 0:
            actions.append(t("a_health", n=int(r["health_systems"]), p=f"{int(r['pop_health']):,}"))
        if found["serious"] and r["serious"] > 0:
            actions.append(t("a_serious", n=int(r["serious"])))
        if r["ecoli_sites"] > 0 and r["ecoli_over"] > 0:
            actions.append(t("a_ecoli", o=int(r["ecoli_over"]), s=int(r["ecoli_sites"]), ref=ECOLI_GEOMEAN_REF,
                             w=f"{r['ecoli_worst']:,.0f}"))
        if r["nitrate_sites"] > 0 and r["nitrate_over"] > 0:
            actions.append(t("a_nitrate", o=int(r["nitrate_over"]), s=int(r["nitrate_sites"])))
        if r["ecoli_all_sites"] == 0:
            actions.append(t("a_gap"))
        elif r["ecoli_sites"] == 0:
            actions.append(t("a_thin", minn=MIN_SAMPLES))
        if not actions:
            actions.append(t("a_none"))
        if context is not None and county in context.index and pd.notna(context.loc[county, "poverty_pct"]):
            inc = context.loc[county, "median_income"]
            actions.append(t("ctx_poverty", p=f"{context.loc[county, 'poverty_pct']:.0f}",
                             i=f"{int(inc):,}" if pd.notna(inc) else t("na")))
        few = int(r["ecoli_sites"])
        if 0 < few < 3:
            actions.append(f"<i>{t('a_few_sites', n=few)}</i>")
        col.markdown(
            f"<div class='finding alert'><div style='font-size:1.15rem'><b>{county}</b> &middot; "
            f"{t('score_word')} <b>{int(r['score'])}</b></div>"
            f"<div style='color:#888;font-size:0.85rem;margin-bottom:6px'>{t('driver')}: {driver_label(r['main_driver_key'])}</div>"
            + "".join(f"<div style='margin-top:4px'>&bull; {a}</div>" for a in actions) + "</div>",
            unsafe_allow_html=True,
        )

    # Full ranking table
    def ecoli_cell(r):
        if r["ecoli_all_sites"] == 0:
            return t("no_monitoring")
        if r["ecoli_sites"] == 0:
            return f"<{MIN_SAMPLES} samples"
        return f"{int(r['ecoli_over'])} / {int(r['ecoli_sites'])}"

    table_pr = pd.DataFrame({
        t("col_county"): pr.index,
        t("col_score"): pr["score"].astype(int).values,
        t("col_driver"): [driver_label(k) for k in pr["main_driver_key"]],
        t("col_flag"): [f"{int(h)} / {int(n)}" for h, n in zip(pr["health_systems"], pr["systems"])],
        t("col_serious"): pr["serious"].astype(int).values,
        t("col_people"): pr["pop_health"].astype(int).values,
        t("col_ecoli"): [ecoli_cell(r) for _, r in pr.iterrows()],
        t("col_signals"): [f"{int(k)} / 5" for k in pr["signals_used"]],
    })
    if context is not None:
        table_pr[t("col_poverty")] = [context["poverty_pct"].get(c) for c in pr.index]
        table_pr[t("col_income")] = [context["median_income"].get(c) for c in pr.index]
    st.dataframe(
        table_pr, hide_index=True, width="stretch",
        column_config={
            t("col_score"): st.column_config.ProgressColumn(t("col_score"), min_value=0, max_value=100, format="%d"),
            t("col_people"): st.column_config.NumberColumn(format="%d"),
            t("col_poverty"): st.column_config.NumberColumn(format="%.1f%%"),
            t("col_income"): st.column_config.NumberColumn(format="$%d"),
        },
    )
    if context is not None:
        st.caption(t("ctx_source", y=int(context["acs_year"].iloc[0])))
    export_pr = pr[["score", "signals_used", "main_driver_key", "systems", "population", "health_systems",
                    "pop_health", "serious", "ecoli_sites", "ecoli_over", "nitrate_sites", "nitrate_over",
                    "tds_sites", "tds_over"]].reset_index()
    st.download_button(t("dl_ranking"), export_pr.to_csv(index=False).encode("utf-8"),
                       file_name="rioclear_county_priority.csv", mime="text/csv")

# ----------------------------------------------------------------------------
# What the drinking-water violations are for
# ----------------------------------------------------------------------------
if selected and "SDWA_CONTAMINANTS_IN_VIOL_3YR" in df.columns:
    st.markdown("---")
    st.subheader(t("viol_header"))
    st.caption(t("viol_caption"))
    period = st.radio(t("viol_period"), ["3yr", "current"], horizontal=True,
                      format_func=lambda k: t(f"viol_{k}"))
    vc = violation_categories(df[df["border_county"].isin(selected)], period)
    if vc.empty:
        st.info(t("viol_none"))
    else:
        counts = (vc.groupby("category")["system_id"].nunique().reindex(CATEGORIES).dropna().astype(int)
                  .rename_axis("category").reset_index(name="n"))
        counts["label"] = counts["category"].map(lambda c: t(f"cat_{c}"))
        counts["kind"] = np.where(counts["category"].isin(["paperwork", "other"]), "paper", "health")
        bars = alt.Chart(counts).mark_bar().encode(
            y=alt.Y("label:N", sort=alt.EncodingSortField("n", order="descending"), title=None),
            x=alt.X("n:Q", title=t("viol_systems")),
            color=alt.Color("kind:N", legend=None,
                            scale=alt.Scale(domain=["health", "paper"], range=[ORANGE, GREY])),
            tooltip=[alt.Tooltip("label:N", title=t("viol_group")), alt.Tooltip("n:Q", title=t("viol_systems"))],
        ).properties(height=40 * len(counts) + 20)
        st.altair_chart(bars, width="stretch")

        cat_pick = st.selectbox(t("viol_pick"), counts["category"].tolist(), format_func=lambda c: t(f"cat_{c}"))
        detail = vc[vc["category"] == cat_pick].rename(columns={
            "border_county": t("col_county"), "system_name": t("viol_name"), "contaminants": t("viol_what")})
        st.dataframe(detail[[t("col_county"), t("viol_name"), t("viol_what")]], hide_index=True, width="stretch")
        st.download_button(t("viol_dl"), vc.to_csv(index=False).encode("utf-8"),
                           file_name=f"rioclear_violations_{period}.csv", mime="text/csv")

# ----------------------------------------------------------------------------
# River site detail: history, trend, download
# ----------------------------------------------------------------------------
if wq is not None and wq_label:
    st.markdown("---")
    st.subheader(f"{t('site_header')}: {wq_label}")
    site_opts = wq[(wq["label"] == wq_label) & wq["county"].isin(selected)].sort_values(["county", "site_name"])
    if site_opts.empty:
        st.info(t("site_none"))
    else:
        ids = site_opts["site_id"].tolist()
        info = site_opts.set_index("site_id")
        best = int(site_opts["n"].values.argmax())          # open on the best-sampled site, not an arbitrary one
        pick = st.selectbox(
            t("site_pick"), ids, index=best,
            format_func=lambda i: f"{info.loc[i, 'site_name']} ({info.loc[i, 'county']}, {int(info.loc[i, 'n'])} {t('site_samples')})",
        )
        row = info.loc[pick]
        hist = wq_res[(wq_res["site_id"] == pick) & (wq_res["label"] == wq_label)].sort_values("date")

        c1, c2, c3 = st.columns(3)
        c1.metric(t("site_samples").capitalize(), int(row["n"]))
        if wq_label == "E. coli":
            c2.metric(t("site_geomean"), f"{row['geomean']:,.0f}")
        else:
            c2.metric(t("site_median"), f"{row['median']:,.2f}")
        c3.metric(t("site_trend", y=f"{row['first']:%Y}"), t(f"tr_{row['trend']}"), help=t("trend_help"))
        if not row["enough"]:
            st.warning(t("site_low", n=MIN_SAMPLES))

        plot = hist[["date", "value"]].copy()
        plot["weather"] = "n/a"
        if wq_label == "E. coli" and rain is not None:
            rr = rain[rain["site_id"] == pick].drop_duplicates("date")[["date", "rain_mm"]]
            plot = plot.assign(date=plot["date"].dt.normalize()).merge(rr, on="date", how="left")
            plot["weather"] = np.where(plot["rain_mm"].isna(), "n/a",
                                       np.where(plot["rain_mm"] >= WET_MM, "wet", "dry"))
            w1, w2, w3 = st.columns(3)
            w1.metric(t("site_pattern"), t(f"pat_{row['pattern']}") if isinstance(row["pattern"], str) else t("na"),
                      help=t("pat_help", mm=f"{WET_MM:g}"))
            w2.metric(t("site_wet"), f"{row['gm_wet']:,.0f}" if pd.notna(row["gm_wet"]) else t("na"),
                      help=f"n = {int(row['n_wet']) if pd.notna(row['n_wet']) else 0}")
            w3.metric(t("site_dry"), f"{row['gm_dry']:,.0f}" if pd.notna(row["gm_dry"]) else t("na"),
                      help=f"n = {int(row['n_dry']) if pd.notna(row['n_dry']) else 0}")
        elif wq_label == "E. coli":
            st.caption(t("rain_missing"))
        if wq_label == "E. coli":
            plot["value"] = plot["value"].clip(lower=1)   # log axis cannot show 0
        y_scale = alt.Scale(type="log") if wq_label == "E. coli" else alt.Scale(zero=True)
        base = alt.Chart(plot).encode(
            x=alt.X("date:T", title=t("date")),
            y=alt.Y("value:Q", scale=y_scale, title=f"{wq_label} ({row['unit']})"),
            tooltip=[alt.Tooltip("date:T", title=t("date")), alt.Tooltip("value:Q", title=t("value"), format=",.2f")],
        )
        weather_colors = alt.Scale(domain=["wet", "dry", "n/a"], range=[BLUE, YELLOW, GREY])
        legend = alt.Legend(title=None, labelExpr="datum.value == 'wet' ? '" + t("wet_word") + "' : datum.value == 'dry' ? '"
                            + t("dry_word") + "' : ''") if (plot["weather"] != "n/a").any() else None
        chart = base.mark_line(color=BLUE, opacity=0.4) + base.mark_point(filled=True, size=70, opacity=0.95).encode(
            color=alt.Color("weather:N", scale=weather_colors, legend=legend))
        if wq_label == "E. coli":
            refs = pd.DataFrame({"y": [ECOLI_GEOMEAN_REF, ECOLI_SINGLE_REF]})
        else:
            refs = pd.DataFrame({"y": [REF_BY_LABEL[wq_label]]})
        rules = alt.Chart(refs).mark_rule(color=ORANGE, strokeDash=[6, 4]).encode(y="y:Q")
        st.altair_chart((chart + rules).properties(height=300), width="stretch")
        st.caption(t("site_ref", ref=", ".join(f"{v:g}" for v in refs["y"]), unit=row["unit"]))

        d1, d2 = st.columns(2)
        d1.download_button(t("dl_results"), hist.to_csv(index=False).encode("utf-8"),
                           file_name=f"{pick}_{wq_label.replace(' ', '_')}.csv", mime="text/csv")
        d2.download_button(t("dl_sites"), wq.drop(columns=["first"]).to_csv(index=False).encode("utf-8"),
                           file_name="rioclear_site_summary.csv", mime="text/csv")

# ----------------------------------------------------------------------------
# System table
# ----------------------------------------------------------------------------
st.markdown("---")
st.subheader(t("tbl_systems"))
all_label = t("tbl_all")
options = [all_label] + selected
default_idx = options.index(clicked) if clicked in options else 0
choice = st.selectbox(t("tbl_show"), options, index=default_idx, help=t("tbl_help"))

table = df[df["border_county"].isin(selected)] if choice == all_label else df[df["border_county"] == choice]
show_cols = [c for c in [found["name"], found["id"], "border_county", found["cities"], found["population"],
                         found["type"], found["source"], found["health"], found["serious"], found["qtrs_vio"]] if c]
table = table.sort_values(["_health", "_qtrs", "_pop"], ascending=False)
st.dataframe(table[show_cols], width="stretch", hide_index=True)
st.caption(t("tbl_caption", n=f"{len(table):,}"))
