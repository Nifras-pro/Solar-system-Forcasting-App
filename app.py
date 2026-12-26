import json
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import streamlit as st
import xgboost as xgb

st.set_page_config(page_title="Sri Lanka Solar Forecast", page_icon="☀️", layout="wide")

NASA_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
PARAMS = ["ALLSKY_SFC_SW_DWN", "T2M", "RH2M", "PRECTOTCORR"]
SUN = "ALLSKY_SFC_SW_DWN"
RELIABLE_DAYS = 3      # beyond this the model is about the same as the monthly average
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]


@st.cache_resource
def load_files():
    model = xgb.Booster()
    model.load_model("solar_model.json")
    model.set_param({"device": "cpu"})
    meta = json.load(open("model_meta.json"))
    look = pd.read_csv("district_lookup.csv", index_col=0).rename_axis("location")
    # the model was trained with one average position per NASA weather cell
    cell = look.groupby("cell_id").agg(lat=("latitude", "mean"), lon=("longitude", "mean"),
                                       elev=("elevation", "first"))
    clim = pd.read_csv("climatology.csv").set_index(["cell_id", "tmonth"])["clim"]
    err = pd.read_csv("error_by_horizon.csv").set_index("h")
    return model, meta, look, cell, clim, err


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_nasa(lat, lon, start, end):
    r = requests.get(NASA_URL, timeout=60, params={
        "parameters": ",".join(PARAMS), "community": "RE", "latitude": lat, "longitude": lon,
        "start": start.strftime("%Y%m%d"), "end": end.strftime("%Y%m%d"), "format": "JSON"})
    r.raise_for_status()
    df = pd.DataFrame(r.json()["properties"]["parameter"])
    df.index = pd.to_datetime(df.index, format="%Y%m%d")
    return df.replace(-999, np.nan).sort_index()


def ra_kwh(lat_deg, doy):
    """Sunlight at the top of the atmosphere, kWh/m2/day (FAO-56), same as in training."""
    phi = np.radians(lat_deg)
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365)
    delta = 0.409 * np.sin(2 * np.pi * doy / 365 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(delta), -1, 1))
    ra = (24 * 60 / np.pi) * 0.0820 * dr * (ws * np.sin(phi) * np.sin(delta)
                                            + np.cos(phi) * np.cos(delta) * np.sin(ws))
    return ra / 3.6


def usable(df, x):
    """True if every input needed to forecast from day x is present."""
    days = [x - timedelta(days=k) for k in (0, 1, 2, 6)]
    return (all(d in df.index and pd.notna(df.loc[d, SUN]) for d in days)
            and df.loc[x, ["T2M", "RH2M", "PRECTOTCORR"]].notna().all())


def build_features(df, x, horizons, pos, features):
    g = lambda k: float(df.loc[x - timedelta(days=k), SUN])
    rows = []
    for h in horizons:
        doy = (x + timedelta(days=h)).dayofyear
        rows.append({
            "h": h, "ghi_t": g(0), "ghi_t1": g(1), "ghi_t2": g(2), "ghi_t6": g(6),
            "kt_t": g(0) / ra_kwh(pos.lat, x.dayofyear),
            "temp_t": df.loc[x, "T2M"], "rh_t": df.loc[x, "RH2M"],
            "rain_t": np.log1p(df.loc[x, "PRECTOTCORR"]),
            "doy_sin": np.sin(2 * np.pi * doy / 365.25), "doy_cos": np.cos(2 * np.pi * doy / 365.25),
            "ra_target": ra_kwh(pos.lat, doy), "lat": pos.lat, "lon": pos.lon, "elev": pos.elev})
    return pd.DataFrame(rows)[features].astype("float32")


def predict(X):
    return np.clip(model.predict(xgb.DMatrix(X)), 0, None)


model, meta, look, cell, clim, err = load_files()
today = datetime.now(ZoneInfo("Asia/Colombo")).date()

with st.sidebar:
    st.header("Your system")
    district = st.selectbox("District", sorted(look.index),
                            index=sorted(look.index).index("Colombo"))
    kwp = st.number_input("System size (kWp)", 0.5, 100.0, 3.0, 0.5)
    pr = st.slider("Performance ratio", 0.50, 0.95, 0.75, 0.01,
                   help="Share of ideal output you get after heat, wiring and dust losses. "
                        "0.75 is an assumption, not a measurement.")

info = look.loc[district]
cid = int(info.cell_id)
pos = cell.loc[cid]
kwh = lambda sun: sun * kwp * pr
shared = [d for d in look.index[look.cell_id == cid] if d != district]

st.title("☀️ Sri Lanka Rooftop Solar Forecast")
st.write("Daily solar forecasts for all 25 districts, using a machine learning model trained on "
         "NASA POWER data.")
if shared:
    st.caption(f"{district} uses the same NASA data square as {', '.join(shared)}, "
               "so their results are identical.")

tab_new, tab_past, tab_future, tab_all, tab_perf = st.tabs(
    ["Latest forecast", "Test on a past date", "Typical for a future date",
     "Compare districts", "Model accuracy"])

# -------- Latest forecast --------
with tab_new:
    st.write("Press the button. The app downloads the newest NASA data and forecasts from it.")
    if st.button("Get latest forecast", type="primary"):
        try:
            with st.spinner("Downloading from NASA POWER..."):
                df = fetch_nasa(info.latitude, info.longitude, today - timedelta(days=40), today)
            x = next((d for d in reversed(df.index) if usable(df, d)), None)
        except Exception:                                      # noqa: BLE001
            x, df = None, None
        if x is None:
            st.error("Could not get enough recent data from NASA POWER. Please try again later.")
        else:
            st.success(f"Newest NASA data: **{x:%d %b %Y}** ({(today - x.date()).days} days ago).")
            hs = list(range(1, meta["max_days"] + 1))
            X = build_features(df, x, hs, pos, meta["features"])
            pred = predict(X)
            dates = [x + timedelta(days=h) for h in hs]
            table = pd.DataFrame({
                "Date": [f"{d:%a %d %b}" + (" (today)" if d.date() == today else "") for d in dates],
                "Sunlight (kWh/m²)": pred.round(2),
                "Rooftop output (kWh)": kwh(pred).round(1),
                "Average error (± kWh)": [round(kwh(err.loc[h, "XGB_MAE"]), 1) for h in hs],
                "How to read it": ["Forecast" if h <= RELIABLE_DAYS else "Close to the seasonal average"
                                   for h in hs]})
            c1, c2 = st.columns(2)
            c1.metric(f"Sunlight on {dates[0]:%d %b}", f"{pred[0]:.2f} kWh/m²")
            c2.metric("Estimated rooftop output", f"{kwh(pred[0]):.1f} kWh")
            st.dataframe(table, hide_index=True)
            st.caption("NASA data arrives several days late, so some of these dates may already "
                       "have passed.")

            st.subheader(f"Why this number for {dates[0]:%d %b}?")
            contrib = model.predict(xgb.DMatrix(X.iloc[[0]]), pred_contribs=True)[0][:-1]
            c = dict(zip(meta["features"], contrib))
            groups = {"Recent sunlight": ["ghi_t", "ghi_t1", "ghi_t2", "ghi_t6", "kt_t"],
                      "Recent rain": ["rain_t"], "Recent temperature and humidity": ["temp_t", "rh_t"],
                      "Time of year": ["doy_sin", "doy_cos", "ra_target"],
                      "Location": ["lat", "lon", "elev"]}
            why = pd.DataFrame({"Effect (kWh/m²)": [sum(c[f] for f in v) for v in groups.values()]},
                               index=list(groups))
            st.bar_chart(why, horizontal=True)
            st.caption("Bars to the right pushed the forecast up, bars to the left pushed it down "
                       "(SHAP values).")

# -------- Past date test --------
with tab_past:
    st.write("Choose a past day. The model sees only the data up to that day, forecasts the next "
             "3 days, and we compare with what really happened.")
    day = st.date_input("Forecast made on", value=date(2024, 6, 15),
                        min_value=date(2023, 1, 1), max_value=today - timedelta(days=12))
    if st.button("Run the test"):
        x = pd.Timestamp(day)
        try:
            df = fetch_nasa(info.latitude, info.longitude, day - timedelta(days=8),
                            day + timedelta(days=RELIABLE_DAYS))
            if not usable(df, x):
                raise ValueError("missing data")
            hs = list(range(1, RELIABLE_DAYS + 1))
            pred = predict(build_features(df, x, hs, pos, meta["features"]))
            dates = [x + timedelta(days=h) for h in hs]
            res = pd.DataFrame({"Forecast": pred,
                                "Actual": [df.loc[d, SUN] for d in dates],
                                "Monthly average": [clim.loc[(cid, d.month)] for d in dates]},
                               index=[f"{d:%d %b %Y}" for d in dates]).round(2)
            st.dataframe(res)
            st.line_chart(res)
            st.caption("Sunlight in kWh/m² per day. Single days can be far off, especially storms.")
        except Exception:                                      # noqa: BLE001
            st.error("Could not get data for that date. Please try again or pick another day.")

# -------- Typical future date --------
with tab_future:
    st.write("For a date further ahead, nobody can tell the weather from today's data. "
             "This shows what is usual for that month (2001 to 2022).")
    fday = st.date_input("Future date", value=today + timedelta(days=30), min_value=today)
    normal = float(clim.loc[(cid, fday.month)])
    c1, c2 = st.columns(2)
    c1.metric(f"Usual sunlight in {MONTHS[fday.month - 1]}", f"{normal:.2f} kWh/m²")
    c2.metric("Usual rooftop output per day", f"{kwh(normal):.1f} kWh")
    st.warning("This is a monthly average, not a forecast for that particular day.")
    year = pd.DataFrame({"Usual rooftop output per day (kWh)":
                         [kwh(clim.loc[(cid, m)]) for m in range(1, 13)]},
                        index=[f"{i + 1:02d} {m[:3]}" for i, m in enumerate(MONTHS)])
    st.bar_chart(year)

# -------- Compare districts --------
with tab_all:
    month = st.selectbox("Month", MONTHS, index=today.month - 1)
    m = MONTHS.index(month) + 1
    comp = look.reset_index()[["location", "latitude", "longitude", "cell_id"]].copy()
    comp["Sunlight"] = [clim.loc[(c, m)] for c in comp.cell_id]
    comp["Rooftop kWh per day"] = comp.Sunlight * kwp * pr
    comp = comp.rename(columns={"location": "District"}).sort_values("Sunlight", ascending=False)
    st.bar_chart(comp.set_index("District")["Rooftop kWh per day"], horizontal=True, height=650)
    st.dataframe(comp[["District", "Sunlight", "Rooftop kWh per day"]].round(2), hide_index=True)
    st.caption("Usual values for the month. Districts in the same NASA data square are identical.")

# -------- Accuracy --------
with tab_perf:
    st.write("Average error on 2023 to 2025 data that the model did not learn from. Lower is better.")
    show = err[["XGB_MAE", "Persist_MAE", "Clim_MAE"]].rename(columns={
        "XGB_MAE": "Our model", "Persist_MAE": "Same as today", "Clim_MAE": "Monthly average"})
    show.index.name = "Days ahead"
    st.line_chart(show)
    st.dataframe(show)
    st.markdown("The model is clearly useful **1 day ahead**, slightly useful at **2 to 3 days**, "
                "and about the same as the monthly average after that.")

with st.expander("Limits of this tool"):
    st.markdown(
        "- NASA POWER values are satellite-based estimates on a coarse grid, not ground measurements.\n"
        "- The 25 districts fall into fewer distinct data squares, so some districts are identical.\n"
        "- The data arrives several days late.\n"
        "- Rooftop output uses an assumed performance ratio and is not checked against real panels.\n"
        "- Estimates only, not for financial or engineering decisions."
    )
