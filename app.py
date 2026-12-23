import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# --- Page Setup ---
st.set_page_config(page_title="Zippto Night Owl Dashboard", layout="wide")
st.title("Zippto Night Owl — Performance & Experiment Dashboard")

DATA_DIR = Path.home() / "Desktop" / "Zippto_Round2"

# --- Load & Clean Data (cached so filters feel instant) ---
@st.cache_data
def load_data():
    orders = pd.read_csv(DATA_DIR / "orders.csv")
    stores = pd.read_csv(DATA_DIR / "stores.csv")
    exp = pd.read_csv(DATA_DIR / "experiment_assignment.csv")
    rider_costs = pd.read_csv(DATA_DIR / "cost_rider_by_hour.csv")
    with open(DATA_DIR / "cost_sheet.json", "r") as f:
        cost_sheet = json.load(f)

    # M1 Cleaning rules
    df = orders[orders["is_test"] == False].copy()
    df = df.drop_duplicates(subset=["order_id", "status"], keep="first").copy()

    city_map = {
        "bengaluru": "Bengaluru", "bangalore": "Bengaluru", "blr": "Bengaluru",
        "mumbai": "Mumbai", "bombay": "Mumbai",
        "gurugram": "Gurugram", "gurgaon": "Gurugram",
        "hyderabad": "Hyderabad", "hyd": "Hyderabad",
    }
    df["city"] = df["city"].astype(str).str.strip().str.lower().map(city_map)

    # UTC -> IST conversion
    is_utc = df["created_at"].astype(str).str.endswith("Z")
    df["created_at_ist"] = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns, Asia/Kolkata]")
    df.loc[is_utc, "created_at_ist"] = pd.to_datetime(
        df.loc[is_utc, "created_at"], utc=True
    ).dt.tz_convert("Asia/Kolkata")
    df.loc[~is_utc, "created_at_ist"] = pd.to_datetime(
        df.loc[~is_utc, "created_at"]
    ).dt.tz_localize("Asia/Kolkata")

    df["date_ist"] = df["created_at_ist"].dt.date
    df["hour_ist"] = df["created_at_ist"].dt.hour
    df["hour_band"] = np.where((df["hour_ist"] >= 0) & (df["hour_ist"] < 4), "Night", "Day")

    launch_ts = pd.Timestamp("2026-09-28 00:00:00", tz="Asia/Kolkata")
    start_ts = pd.Timestamp("2026-08-03 00:00:00", tz="Asia/Kolkata")
    df["since_launch"] = df["created_at_ist"] >= launch_ts
    df["week"] = ((df["created_at_ist"] - start_ts).dt.days // 7) + 1

    # Delivered orders + linked refunds
    delivered = df[df["status"] == "DELIVERED"].copy()
    refunds = df[df["status"] == "REFUNDED"].groupby("order_id", as_index=False)["gmv"].sum()
    refunds = refunds.rename(columns={"gmv": "refund_gmv"})
    delivered = delivered.merge(refunds, on="order_id", how="left")
    delivered["refund_gmv"] = delivered["refund_gmv"].fillna(0.0)
    delivered["net_gmv"] = delivered["gmv"] + delivered["refund_gmv"]

    # Unit economics
    delivered = delivered.merge(
        rider_costs.rename(columns={"hour": "hour_ist"}), on="hour_ist", how="left"
    )
    gm_pct = cost_sheet["gross_margin_on_goods"]
    pkg_cost = cost_sheet["packaging_cost_per_order"]
    delivered["net_revenue"] = gm_pct * (delivered["gmv"] - delivered["discount"]) + delivered["delivery_fee"]
    delivered["cm_before_store"] = delivered["net_revenue"] - delivered["rider_cost_per_order"] - pkg_cost
    delivered["on_time"] = delivered["delivered_minutes"] <= delivered["promised_minutes"]

    # Join experiment group
    delivered = delivered.merge(exp[["customer_id", "experiment_group"]], on="customer_id", how="left")

    # Filter to since launch (Week 9+) for dashboard KPIs
    launch_df = delivered[delivered["since_launch"] == True].copy()
    return launch_df, stores, cost_sheet["night_store_cost_per_store_per_night_inr"]


launch_df, stores, store_night_cost = load_data()

# --- Sidebar Filters ---
st.sidebar.header("Filters")
cities = st.sidebar.multiselect("City", sorted(launch_df["city"].unique()), default=sorted(launch_df["city"].unique()))
hour_bands = st.sidebar.multiselect("Hour Band", ["Night", "Day"], default=["Night", "Day"])
weeks = st.sidebar.multiselect("Week", sorted(launch_df["week"].unique()), default=sorted(launch_df["week"].unique()))
groups = st.sidebar.multiselect(
    "Experiment Group", sorted(launch_df["experiment_group"].dropna().unique()),
    default=sorted(launch_df["experiment_group"].dropna().unique())
)

filtered = launch_df[
    (launch_df["city"].isin(cities))
    & (launch_df["hour_band"].isin(hour_bands))
    & (launch_df["week"].isin(weeks))
    & (launch_df["experiment_group"].isin(groups))
].copy()

# --- KPI Calculations ---
total_orders = len(filtered)
total_gmv = filtered["gmv"].sum()
aov = total_gmv / total_orders if total_orders > 0 else 0
ontime_pct = filtered["on_time"].mean() * 100 if total_orders > 0 else 0

cust_counts = filtered.groupby("customer_id").size()
repeat_rate = (cust_counts >= 2).mean() * 100 if len(cust_counts) > 0 else 0

# Margin/order includes fixed night store cost (for selected cities & dates if Night is selected)
cm_total = filtered["cm_before_store"].sum()
if "Night" in hour_bands and total_orders > 0:
    n_stores = stores[(stores["night_enabled"] == True) & (stores["city"].isin(cities))].shape[0]
    n_dates = filtered["date_ist"].nunique()
    cm_total -= n_stores * n_dates * store_night_cost
cm_per_order = cm_total / total_orders if total_orders > 0 else 0

# --- KPI Cards ---
col1, col2, col3, col4, col5, col6 = st.columns(6)
col1.metric("Orders", f"{total_orders:,}")
col2.metric("GMV", f"₹{total_gmv:,.0f}")
col3.metric("AOV", f"₹{aov:,.0f}")
col4.metric("Margin / Order", f"₹{cm_per_order:,.2f}")
col5.metric("Repeat Rate", f"{repeat_rate:.1f}%")
col6.metric("On-Time %", f"{ontime_pct:.1f}%")

st.divider()

# --- Drill-Down Charts ---
left, right = st.columns(2)

with left:
    st.subheader("Orders by City & Hour Band")
    city_band = filtered.groupby(["city", "hour_band"], as_index=False).size()
    fig1 = px.bar(city_band, x="city", y="size", color="hour_band", barmode="group",
                  labels={"size": "Orders", "city": "City", "hour_band": "Hour Band"})
    st.plotly_chart(fig1, use_container_width=True)

with right:
    st.subheader("Weekly Orders Trend by Experiment Group")
    wk_exp = filtered.groupby(["week", "experiment_group"], as_index=False).size()
    fig2 = px.line(wk_exp, x="week", y="size", color="experiment_group", markers=True,
                   labels={"size": "Orders", "week": "Week", "experiment_group": "Group"})
    st.plotly_chart(fig2, use_container_width=True)

st.subheader("Contribution Margin (before Store Cost) per Order by Hour (IST)")
by_hour = filtered.groupby("hour_ist", as_index=False)["cm_before_store"].mean()
fig3 = px.bar(by_hour, x="hour_ist", y="cm_before_store",
              labels={"hour_ist": "Hour (IST)", "cm_before_store": "Avg CM before Store Cost (₹)"})
st.plotly_chart(fig3, use_container_width=True)