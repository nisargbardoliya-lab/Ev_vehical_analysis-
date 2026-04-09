import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.linear_model import LinearRegression

# -----------------------------
# CONFIG
# -----------------------------
st.set_page_config(page_title="EV AI Dashboard", layout="wide")
st.title("🚀 EV Market Intelligence + Prediction Dashboard")

# -----------------------------
# FILE UPLOAD
# -----------------------------
uploaded_file = st.sidebar.file_uploader("Upload CSV", type=["csv"])

@st.cache_data
def load_data(file):
    df = pd.read_csv(file)
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.dropna(subset=["year", "value"])

if uploaded_file is not None:
    df = load_data(uploaded_file)
else:
    st.warning("⚠️ Upload dataset to continue")
    st.stop()

# -----------------------------
# SIDEBAR FILTERS
# -----------------------------
st.sidebar.header("🔎 Filters")

parameter = st.sidebar.selectbox("Parameter", df["parameter"].unique())
regions = st.sidebar.multiselect("Regions", df["region"].unique(), default=[df["region"].unique()[0]])

min_year, max_year = int(df.year.min()), int(df.year.max())
year_range = st.sidebar.slider("Year Range", min_year, max_year, (min_year, max_year))

filtered_df = df[
    (df.parameter == parameter) &
    (df.region.isin(regions)) &
    (df.year.between(year_range[0], year_range[1]))
]

# -----------------------------
# KPI SECTION
# -----------------------------
st.subheader("📊 Key Metrics")

if not filtered_df.empty:
    col1, col2, col3 = st.columns(3)

    total = filtered_df.value.sum()
    latest = int(filtered_df.year.max())
    growth = filtered_df.groupby("year")["value"].sum().pct_change().mean() * 100

    col1.metric("Total Value", f"{total:,.0f}")
    col2.metric("Latest Year", latest)
    col3.metric("Avg Growth %", f"{growth:.2f}%")
else:
    st.warning("No data available")

# -----------------------------
# TREND + PREDICTION
# -----------------------------
st.subheader("📈 Trend & Prediction")

if not filtered_df.empty:
    yearly = filtered_df.groupby("year")["value"].sum().reset_index().sort_values("year")

    X = yearly[["year"]]
    y = yearly["value"]

    model = LinearRegression()
    model.fit(X, y)

    # Auto future prediction
    future_years = np.arange(yearly.year.max()+1, yearly.year.max()+6)
    future_df = pd.DataFrame({"year": future_years})
    future_df["value"] = model.predict(future_df)
    future_df["type"] = "Predicted"

    yearly["type"] = "Actual"
    combined = pd.concat([yearly, future_df])

    fig = px.line(combined, x="year", y="value", color="type", markers=True)
    st.plotly_chart(fig, use_container_width=True)

# -----------------------------
# USER CUSTOM PREDICTION 🔥
# -----------------------------
st.subheader("🎯 Custom Prediction")

if not filtered_df.empty:
    user_year = st.number_input("Enter Year to Predict", min_value=int(yearly.year.min()), max_value=2100, value=int(yearly.year.max()+1))

    pred_value = model.predict([[user_year]])[0]
    st.success(f"📌 Predicted Value for {user_year}: {pred_value:,.0f}")

# -----------------------------
# COMPARISON FEATURE
# -----------------------------
st.subheader("⚖️ Region Comparison")

region1 = st.selectbox("Select Region 1", df["region"].unique())
region2 = st.selectbox("Select Region 2", df["region"].unique())

comp_df = df[(df.parameter == parameter) & (df.region.isin([region1, region2]))]

if not comp_df.empty:
    fig_comp = px.line(comp_df, x="year", y="value", color="region")
    st.plotly_chart(fig_comp, use_container_width=True)

# -----------------------------
# TOP REGIONS
# -----------------------------
st.subheader("🌍 Top Regions")

if not filtered_df.empty:
    top_regions = filtered_df.groupby("region")["value"].sum().reset_index().sort_values("value", ascending=False).head(10)
    fig2 = px.bar(top_regions, x="region", y="value")
    st.plotly_chart(fig2, use_container_width=True)

# -----------------------------
# POWERTRAIN
# -----------------------------
if "powertrain" in df.columns and not filtered_df.empty:
    st.subheader("⚡ Powertrain Distribution")

    power = filtered_df.groupby("powertrain")["value"].sum().reset_index()
    fig3 = px.pie(power, names="powertrain", values="value")
    st.plotly_chart(fig3, use_container_width=True)

# -----------------------------
# ANOMALY DETECTION 🔥
# -----------------------------
st.subheader("🚨 Anomaly Detection")

if not filtered_df.empty:
    yearly["z_score"] = (yearly["value"] - yearly["value"].mean()) / yearly["value"].std()
    anomalies = yearly[yearly["z_score"].abs() > 2]

    if not anomalies.empty:
        st.write("Unusual spikes/drops detected:")
        st.dataframe(anomalies)
    else:
        st.write("No major anomalies detected")

# -----------------------------
# AI INSIGHTS
# -----------------------------
st.subheader("🧠 AI Insights")

if not filtered_df.empty:
    top_region = filtered_df.groupby("region")["value"].sum().idxmax()
    st.write(f"• {top_region} is leading EV adoption.")
    st.write("• EV market shows strong growth trend.")
    st.write("• Future predictions indicate continued expansion.")

# -----------------------------
# DOWNLOAD
# -----------------------------
st.subheader("⬇️ Download Data")

csv = filtered_df.to_csv(index=False).encode()
st.download_button("Download CSV", csv, "ev_data.csv", "text/csv")
