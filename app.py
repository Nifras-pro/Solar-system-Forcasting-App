import json
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk
import requests
import streamlit as st
import torch
import torch.nn as nn
import xgboost as xgb

st.set_page_config(page_title="Sri Lanka Solar Forecast", page_icon="☀️", layout="wide",
                   initial_sidebar_state="expanded")

NASA_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
PARAMS = ["ALLSKY_SFC_SW_DWN", "T2M", "RH2M", "PRECTOTCORR"]
SUN = "ALLSKY_SFC_SW_DWN"
RELIABLE_DAYS = 3        # beyond this the model is about the same as the monthly average
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
NAVY, AMBER = "#14213D", "#F2A516"

# ---------------- look and feel ----------------
st.markdown("""
<style>
.block-container {padding-top: 3.5rem; max-width: 1150px;}
.hero {background: linear-gradient(120deg, #14213D 0%, #24406E 70%, #8F5600 130%); border-radius: 18px;
       padding: 28px 32px; margin-bottom: 18px;}
.hero h1 {color: #FFFFFF; font-size: 2rem; margin: 0; padding: 0;}
.hero p {color: #DCE4F5; margin: 6px 0 0 0;}
.cards {display: flex; gap: 16px; flex-wrap: wrap; margin: 6px 0 14px 0;}
.card {flex: 1; min-width: 210px; background: #FFFFFF; border: 1px solid #E6E2D6; border-top: 6px solid #F2A516;
       border-radius: 14px; padding: 16px 20px; box-shadow: 0 2px 10px rgba(20,33,61,.07);}
.card .d {color: #6B7385; font-size: .85rem; font-weight: 600; text-transform: uppercase; letter-spacing: .06em;}
.card .big {color: #14213D; font-size: 2.1rem; font-weight: 700; line-height: 1.25;}
.card .s {color: #3B4560; font-size: .95rem;}
.pill {display: inline-block; border-radius: 99px; padding: 2px 12px; font-size: .8rem; font-weight: 700; margin: 6px 0;}
</style>
""", unsafe_allow_html=True)


def level(sun):
    if sun >= 5.5:
        return "☀️ Bright", "#FFF0C7", "#7A4A00"
    if sun >= 4:
        return "⛅ Moderate", "#E4ECFA", "#24406E"
    return "☁️ Dull", "#E6E8EC", "#3B4560"


def card(title, big, lines, sun=None):
    pill = ""
    if sun is not None:
        text, bg, fg = level(sun)
        pill = f'<div class="pill" style="background:{bg};color:{fg}">{text}</div>'
    body = "".join(f'<div class="s">{l}</div>' for l in lines if l)
    return f'<div class="card"><div class="d">{title}</div><div class="big">{big}</div>{pill}{body}</div>'


def cards(items):
    st.markdown(f'<div class="cards">{"".join(items)}</div>', unsafe_allow_html=True)


# ---------------- the LSTM network (must match the one trained in Colab) ----------------
class LSTMNet(nn.Module):
    def __init__(self, n_seq, h, n_quantiles=3):
        super().__init__()
        self.h, self.q = h, n_quantiles
        self.lstm = nn.LSTM(n_seq, 96, num_layers=2, batch_first=True, dropout=0.2)
        self.head = nn.Sequential(nn.Linear(96 + 5, 128), nn.ReLU(), nn.Dropout(0.2),
                                  nn.Linear(128, h * n_quantiles))

    def forward(self, x, s):
        out, _ = self.lstm(x)
        return self.head(torch.cat([out[:, -1], s], 1)).view(-1, self.h, self.q)


@st.cache_resource
def load_files():
    xgb_model = xgb.Booster()
    xgb_model.load_model("solar_model.json")
    xgb_model.set_param({"device": "cpu"})
    meta = json.load(open("model_meta.json"))

    lstm_meta = json.load(open("lstm_meta.json"))
    lstm_model = LSTMNet(len(lstm_meta["seq_cols"]), lstm_meta["H"], len(lstm_meta["quantiles"]))
    lstm_model.load_state_dict(torch.load("lstm_model.pt", map_location="cpu"))
    lstm_model.eval()

    look = pd.read_csv("district_lookup.csv", index_col=0).rename_axis("location")
    cell = look.groupby("cell_id").agg(lat=("latitude", "mean"), lon=("longitude", "mean"),
                                       elev=("elevation", "first"))
    clim = pd.read_csv("climatology.csv").set_index(["cell_id", "tmonth"])["clim"]
    err = pd.read_csv("model_comparison.csv").set_index("h")
    return xgb_model, meta, lstm_model, lstm_meta, look, cell, clim, err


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


def usable(df, x, back=1):
    """True if every day from x-back to x has the four weather values."""
    days = [x - timedelta(days=k) for k in range(back + 1)]
    return all(d in df.index and df.loc[d, PARAMS].notna().all() for d in days)


def xgb_features(df, x, horizons, pos, meta):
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
    return pd.DataFrame(rows)[meta["features"]].astype("float32")


def lstm_predict(df, x, cid, pos, clim, lstm_model, lstm_meta):
    """Returns (low, mid, high) arrays, one value per day ahead, already back in kWh/m2."""
    L = lstm_meta["L"]
    window = df.loc[x - timedelta(days=L - 1): x]
    usual = pd.Series({d: clim.get((cid, d.month), df[SUN].mean()) for d in window.index})
    seq = pd.DataFrame({
        SUN: window[SUN], "anom": window[SUN] - usual, "T2M": window["T2M"], "RH2M": window["RH2M"],
        "rain_log": np.log1p(window["PRECTOTCORR"]),
        "sin": np.sin(2 * np.pi * window.index.dayofyear / 365.25),
        "cos": np.cos(2 * np.pi * window.index.dayofyear / 365.25)})[lstm_meta["seq_cols"]]
    seq_z = (seq.values - np.array(lstm_meta["seq_mu"])) / np.array(lstm_meta["seq_sd"])
    stat = np.array([pos.lat, pos.lon, pos.elev])
    stat_z = (stat - np.array(lstm_meta["stat_mu"])) / np.array(lstm_meta["stat_sd"])
    season = seq[["sin", "cos"]].iloc[-1].values
    with torch.no_grad():
        xt = torch.tensor(seq_z, dtype=torch.float32).unsqueeze(0)
        st_ = torch.tensor(np.concatenate([stat_z, season]), dtype=torch.float32).unsqueeze(0)
        out = lstm_model(xt, st_).squeeze(0).numpy()     # (H, 3) quantiles of the ANOMALY
    hs = np.arange(1, lstm_meta["H"] + 1)
    future_usual = np.array([clim.get((cid, (x + timedelta(days=int(h))).month), df[SUN].mean()) for h in hs])
    out = np.sort(out, axis=1) + future_usual[:, None]
    return out[:, 0], out[:, 1], out[:, 2]            # low, mid, high


def combined_forecast(df, x, cid, pos, clim, meta, lstm_model, lstm_meta, horizons):
    """Average of XGBoost and the LSTM, with a forecast range from the LSTM's spread."""
    xg = np.clip(xgb_model.predict(xgb.DMatrix(xgb_features(df, x, horizons, pos, meta))), 0, None)
    low, mid, high = lstm_predict(df, x, cid, pos, clim, lstm_model, lstm_meta)
    low, mid, high = (np.clip(a[np.array(horizons) - 1], 0, None) for a in (low, mid, high))
    avg = (xg + mid) / 2
    band_low = np.clip(avg - (mid - low), 0, None)
    band_high = avg + (high - mid)
    return avg, band_low, band_high, xg, mid


xgb_model, meta, lstm_model, lstm_meta, look, cell, clim, err = load_files()
today = datetime.now(ZoneInfo("Asia/Colombo")).date()
names = sorted(look.index)

with st.sidebar:
    st.header("⚙️ Your system")
    district = st.selectbox("District", names, index=names.index("Colombo") if "Colombo" in names else 0)
    kwp = st.number_input("Solar system size (kWp)", 0.5, 100.0, 3.0, 0.5,
                          help="The size printed on your solar quotation. Homes often use a few kWp.")
    with st.expander("Advanced"):
        pr = st.slider("Performance ratio", 0.50, 0.95, 0.75, 0.01,
                       help="Share of ideal output you get after heat, wiring and dust losses. "
                            "0.75 is an assumption, not a measurement.")

info = look.loc[district]
cid = int(info.cell_id)
pos = cell.loc[cid]
kwh = lambda sun: sun * kwp * pr
shared = [d for d in names if d != district and look.loc[d, "cell_id"] == cid]

st.markdown(f'<div class="hero"><h1>☀️ Sri Lanka Solar Forecast</h1>'
            f'<p>Estimated rooftop solar output for <b>{district}</b> · {kwp:g} kWp system</p></div>',
            unsafe_allow_html=True)
if shared:
    st.caption(f"ℹ️ {district} uses the same NASA data square as {', '.join(shared)}, so their results are identical.")

tab_new, tab_past, tab_future, tab_all, tab_perf = st.tabs(
    ["🔆 Forecast", "🧪 Test the model", "📅 Plan ahead", "🗺️ Compare districts", "📈 Accuracy"])

# -------- Forecast --------
with tab_new:
    L = lstm_meta["L"]
    try:
        with st.spinner("Getting the newest NASA data..."):
            df = fetch_nasa(info.latitude, info.longitude, today - timedelta(days=L + 40), today)
        x = next((d for d in reversed(df.index) if usable(df, d, back=L - 1)), None)
    except Exception:                                      # noqa: BLE001
        x, df = None, None
    if x is None:
        st.error("Could not get enough recent data from NASA POWER. Please try again later.")
        st.button("Try again")
    else:
        hs = list(range(1, lstm_meta["H"] + 1))
        avg, low, high, xg, lstm_mid = combined_forecast(df, x, cid, pos, clim, meta, lstm_model, lstm_meta, hs)
        dates = [x + timedelta(days=h) for h in hs]
        ago = (today - x.date()).days
        st.info(f"Newest NASA data is from **{x:%d %b %Y}** ({ago} days ago). "
                "The forecast starts from the next day, so some dates may already have passed.", icon="🛰️")

        # Show the 3 cards for the next UPCOMING calendar dates (not necessarily the freshest-data ones),
        # so the headline never displays dates that have already gone by.
        start_i = next((i for i, d in enumerate(dates) if d.date() >= today), None)
        if start_i is None:
            st.warning("NASA's data is too delayed right now to cover any upcoming date within our 10-day "
                       "forecast window. Please check back once newer satellite data is published.")
        else:
            show_i = list(range(start_i, min(start_i + RELIABLE_DAYS, len(dates))))
            cards([card(f"{dates[i]:%A %d %b}", f"{kwh(avg[i]):.1f} kWh",
                        [f"Sunlight {avg[i]:.2f} kWh/m²",
                         f"Likely range {kwh(low[i]):.1f} to {kwh(high[i]):.1f} kWh",
                         "" if hs[i] <= RELIABLE_DAYS else
                         "⚠️ Data this delayed — based on the seasonal guide, not a fresh forecast"],
                        avg[i])
                   for i in show_i])

        st.subheader("Next 10 days")
        chart = pd.DataFrame({
            "Date": dates, "Output": kwh(avg).round(1), "Low": kwh(low).round(1), "High": kwh(high).round(1),
            "Type": ["Forecast" if h <= RELIABLE_DAYS else "Seasonal guide" for h in hs],
            "Day": [f"{d:%d %b}" for d in dates]})
        base = alt.Chart(chart).encode(x=alt.X("Day:O", sort=None, title=None, axis=alt.Axis(labelAngle=0)))
        bars = base.mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
            y=alt.Y("Output:Q", title="kWh per day"),
            color=alt.Color("Type:N", scale=alt.Scale(domain=["Forecast", "Seasonal guide"],
                                                      range=[AMBER, "#C9CFDB"]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["Day", "Output", "Low", "High", "Type"])
        whisker = base.mark_rule(color=NAVY, strokeWidth=2, opacity=.55).encode(y="Low:Q", y2="High:Q")
        st.altair_chart((bars + whisker).properties(height=320), width='stretch')
        st.caption("This forecast is the average of two models (a tree-based model and a neural network). "
                   "Thin lines show the likely range around each value.")

        left, right = st.columns([3, 2])
        with left:
            st.subheader(f"Where this forecast comes from, {dates[0]:%d %b}")
            compare = pd.DataFrame({"Model": ["Tree-based model", "Neural network", "Combined forecast"],
                                    "kWh": [round(float(kwh(xg[0])), 1), round(float(kwh(lstm_mid[0])), 1),
                                            round(float(kwh(avg[0])), 1)]})
            st.altair_chart(alt.Chart(compare).mark_bar(cornerRadius=4).encode(
                y=alt.Y("Model:N", sort=None, title=None),
                x=alt.X("kWh:Q", title="Estimated rooftop output (kWh)"),
                color=alt.condition("datum.Model == 'Combined forecast'", alt.value(AMBER), alt.value("#4C6A9C")),
                tooltip=["Model", "kWh"]).properties(height=160), width='stretch')
            st.caption("The two models often disagree slightly. Combining them was tested to be more accurate "
                       "than either alone (see the Accuracy tab).")
        with right:
            st.subheader("Download")
            st.write("Save the 10-day table to use in your own records.")
            out = chart[["Date", "Output", "Low", "High", "Type"]].rename(
                columns={"Output": "Output_kWh", "Low": "Low_kWh", "High": "High_kWh"})
            out["Date"] = [f"{d:%Y-%m-%d}" for d in out.Date]
            st.download_button("⬇️ Download forecast (CSV)", out.to_csv(index=False),
                               f"solar_forecast_{district}.csv", "text/csv", type="primary")

# -------- Past date test --------
with tab_past:
    st.write("Pick a past day. Both models see only data up to that day, then we compare the combined "
             "3-day forecast with what really happened.")
    day = st.date_input("Forecast made on", value=date(2024, 6, 15),
                        min_value=date(2023, 1, 1) + timedelta(days=lstm_meta["L"]),
                        max_value=today - timedelta(days=12))
    if st.button("Run the test", type="primary"):
        x = pd.Timestamp(day)
        try:
            df = fetch_nasa(info.latitude, info.longitude, day - timedelta(days=lstm_meta["L"] + 5),
                            day + timedelta(days=RELIABLE_DAYS))
            if not usable(df, x, back=lstm_meta["L"] - 1):
                raise ValueError("missing data")
            hs = list(range(1, RELIABLE_DAYS + 1))
            avg, low, high, xg, lstm_mid = combined_forecast(df, x, cid, pos, clim, meta, lstm_model,
                                                              lstm_meta, hs)
            dates = [x + timedelta(days=h) for h in hs]
            actual = [float(df.loc[d, SUN]) for d in dates]
            cards([card(f"{d:%d %b %Y}", f"{kwh(p):.1f} kWh",
                        [f"Actual: <b>{kwh(a):.1f} kWh</b>", f"Difference: {kwh(abs(p - a)):.1f} kWh"])
                   for d, p, a in zip(dates, avg, actual)])
            comp = pd.DataFrame({"Day": [f"{d:%d %b}" for d in dates] * 2,
                                 "kWh": [round(float(kwh(v)), 1) for v in list(avg) + actual],
                                 "Series": ["Forecast"] * len(dates) + ["Actual"] * len(dates)})
            st.altair_chart(alt.Chart(comp).mark_bar(cornerRadius=4).encode(
                x=alt.X("Day:O", sort=None, title=None, axis=alt.Axis(labelAngle=0)), xOffset="Series:N",
                y=alt.Y("kWh:Q", title="kWh per day"),
                color=alt.Color("Series:N", scale=alt.Scale(domain=["Forecast", "Actual"], range=[AMBER, NAVY]),
                                legend=alt.Legend(orient="top", title=None)),
                tooltip=["Day", "Series", "kWh"]).properties(height=300), width='stretch')
        except Exception:                                      # noqa: BLE001
            st.error("Could not get data for that date. Please try again or pick another day.")

# -------- Plan ahead --------
with tab_future:
    st.write("For dates far ahead, today's weather tells us nothing. This shows what is **usual** for the month.")
    fday = st.date_input("Choose a future date", value=today + timedelta(days=30), min_value=today)
    normal = float(clim.loc[(cid, fday.month)])
    year = pd.DataFrame({"Month": [m[:3] for m in MONTHS],
                         "kWh": [round(float(kwh(clim.loc[(cid, m)])), 1) for m in range(1, 13)]})
    year["Chosen"] = year.index == fday.month - 1
    days_in_month = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    cards([card(f"Usual day in {MONTHS[fday.month - 1]}", f"{kwh(normal):.1f} kWh",
                [f"Sunlight {normal:.2f} kWh/m²", "A monthly average, not a forecast"], normal),
           card("Usual whole month", f"{kwh(normal) * days_in_month[fday.month - 1]:.0f} kWh",
                [f"{MONTHS[fday.month - 1]} total"]),
           card("Usual whole year", f"{sum(year.kWh * days_in_month):,.0f} kWh", ["All 12 months"])])
    st.altair_chart(alt.Chart(year).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
        x=alt.X("Month:O", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("kWh:Q", title="Usual kWh per day"),
        color=alt.condition("datum.Chosen", alt.value(AMBER), alt.value("#C9CFDB")),
        tooltip=["Month", "kWh"]).properties(height=300), width='stretch')

# -------- Compare districts --------
with tab_all:
    month = st.selectbox("Month", MONTHS, index=today.month - 1)
    m = MONTHS.index(month) + 1
    comp = look.rename_axis("District").reset_index()[["District", "latitude", "longitude", "cell_id"]]
    comp["kWh"] = [round(float(kwh(clim.loc[(c, m)])), 1) for c in comp.cell_id]
    lo, hi = comp.kWh.min(), comp.kWh.max()
    share = (comp.kWh - lo) / (hi - lo if hi > lo else 1)
    comp["color"] = [[int(201 + s * (230 - 201)), int(207 + s * (130 - 207)), int(219 + s * (0 - 219)), 230]
                     for s in share]
    comp["radius"] = [13000 if d == district else 8000 for d in comp.District]
    left, right = st.columns([1, 1])
    with left:
        st.pydeck_chart(pdk.Deck(
            map_style="light",
            initial_view_state=pdk.ViewState(latitude=7.85, longitude=80.7, zoom=6.4),
            layers=[pdk.Layer("ScatterplotLayer", comp, get_position="[longitude, latitude]",
                              get_fill_color="color", get_radius="radius", pickable=True,
                              stroked=True, get_line_color=[20, 33, 61], line_width_min_pixels=1)],
            tooltip={"text": "{District}: {kWh} kWh per day"}), height=620)
        st.caption("Stronger orange means more output. The bigger dot is your district.")
    with right:
        comp["Yours"] = comp.District == district
        st.altair_chart(alt.Chart(comp[["District", "kWh", "Yours"]]).mark_bar(cornerRadius=3).encode(
            y=alt.Y("District:N", sort="-x", title=None, axis=alt.Axis(labelLimit=140, labelOverlap=False)),
            x=alt.X("kWh:Q", title="Usual kWh per day"),
            color=alt.condition("datum.Yours", alt.value(AMBER), alt.value("#4C6A9C")),
            tooltip=["District", "kWh"]).properties(height=620), width='stretch')

# -------- Accuracy --------
with tab_perf:
    one = err.loc[1]
    cards([card("1 day ahead: our forecast", f"{one.Avg_MAE:.2f}", ["Average error, kWh/m² (lower is better)"]),
           card("Tree-based model alone", f"{one.XGB_MAE:.2f}", [f"{(one.Avg_MAE / one.XGB_MAE - 1):+.0%} vs combined"]),
           card("Neural network alone", f"{one.LSTM_MAE:.2f}", [f"{(one.Avg_MAE / one.LSTM_MAE - 1):+.0%} vs combined"]),
           card("Monthly average", f"{one.Clim_MAE:.2f}", [f"Combined is {1 - one.Avg_MAE / one.Clim_MAE:.0%} lower"])])
    show = err[["Avg_MAE", "XGB_MAE", "LSTM_MAE", "Clim_MAE"]].rename(columns={
        "Avg_MAE": "Combined forecast", "XGB_MAE": "Tree-based model", "LSTM_MAE": "Neural network",
        "Clim_MAE": "Monthly average"})
    long = show.rename_axis("Days ahead").reset_index().melt("Days ahead", var_name="Method", value_name="Error")
    st.altair_chart(alt.Chart(long).mark_line(point=True, strokeWidth=3).encode(
        x=alt.X("Days ahead:O", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Error:Q", title="Average error (kWh/m²)", scale=alt.Scale(zero=False)),
        color=alt.Color("Method:N", scale=alt.Scale(domain=list(show.columns),
                                                     range=[AMBER, "#4C6A9C", "#7A9A6D", "#9AA3B5"]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["Days ahead", "Method", alt.Tooltip("Error:Q", format=".3f")]).properties(height=340),
        use_container_width=True)
    st.write("Two different models (a tree-based model and a neural network) were trained and tested "
             "separately on 2023 to 2025 data neither had learned from. Averaging their forecasts gave a "
             "lower error than either model alone, a gain confirmed with a statistical resampling test.")

with st.expander("Limits of this tool"):
    st.markdown(
        "- NASA POWER values are satellite-based estimates on a coarse grid, not ground measurements.\n"
        "- Some districts share a data square and give identical results.\n"
        "- The data arrives several days late.\n"
        "- Rooftop output uses an assumed performance ratio and is not checked against real panels.\n"
        "- Estimates only, not for financial or engineering decisions."
    )
