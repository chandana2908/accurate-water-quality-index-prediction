import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(page_title="Water Quality Prediction Dashboard", layout="wide")

st.title("Water Quality Index Prediction System")
st.write("Final Year Project Dashboard")

# -----------------------------
# LOAD MODEL + SCALER
# -----------------------------
model = joblib.load("water_quality_model.pkl")
scaler = joblib.load("scaler.pkl")

# Optional debug info
with st.expander("Model / Scaler Info"):
    if hasattr(scaler, "feature_names_in_"):
        st.write("Scaler feature names:", list(scaler.feature_names_in_))
    if hasattr(scaler, "n_features_in_"):
        st.write("Scaler expects:", scaler.n_features_in_, "features")

# -----------------------------
# SIDEBAR INPUTS
# -----------------------------
st.sidebar.header("Enter Water Parameters")

do = st.sidebar.number_input("Dissolved Oxygen (DO)", value=5.0)
ph = st.sidebar.number_input("pH", value=7.0)
conductivity = st.sidebar.number_input("Conductivity", value=200.0)
bod = st.sidebar.number_input("BOD", value=3.0)
nitrate = st.sidebar.number_input("Nitrate", value=10.0)
fecal = st.sidebar.number_input("Fecal Coliform", value=50.0)
total = st.sidebar.number_input("Total Coliform", value=100.0)

predicted_wqi = 50
prediction_label = None

# -----------------------------
# PREDICTION
# -----------------------------
if st.sidebar.button("Predict Water Quality"):

    value_map = {
        "D.O. (mg/l)": do,
        "DO": do,
        "PH": ph,
        "pH": ph,
        "CONDUCTIVITY (µmhos/cm)": conductivity,
        "Conductivity": conductivity,
        "B.O.D. (mg/l)": bod,
        "BOD": bod,
        "NITRATENAN N+ NITRITENANN (mg/l)": nitrate,
        "Nitrate": nitrate,
        "FECAL COLIFORM (MPN/100ml)": fecal,
        "Fecal_Coliform": fecal,
        "TOTAL COLIFORM (MPN/100ml)Mean": total,
        "Total_Coliform": total,
    }

    try:
        feature_names = list(scaler.feature_names_in_)
        input_data = {col: value_map.get(col, 0.0) for col in feature_names}
        input_df = pd.DataFrame([input_data])

        data_scaled = scaler.transform(input_df)
        prediction = model.predict(data_scaled)[0]

        # More realistic dashboard WQI estimate for gauge only
        # log transform on coliform values to avoid huge values
        fecal_log = np.log1p(fecal)
        total_log = np.log1p(total)

        standards = {
            "DO": {"vid": 14.6, "si": 5.0},
            "pH": {"vid": 7.0, "si": 8.5},
            "Conductivity": {"vid": 0.0, "si": 2000.0},
            "BOD": {"vid": 0.0, "si": 6.0},
            "Nitrate": {"vid": 0.0, "si": 50.0},
            "Fecal_Coliform": {"vid": 0.0, "si": 500.0},
            "Total_Coliform": {"vid": 0.0, "si": 1000.0}
        }

        k = 1.0 / sum(standards[p]["si"] for p in standards)

        sample_vals = {
            "DO": do,
            "pH": ph,
            "Conductivity": conductivity,
            "BOD": bod,
            "Nitrate": nitrate,
            "Fecal_Coliform": fecal_log,
            "Total_Coliform": total_log
        }

        qis, wis = [], []
        for p in standards:
            obs = sample_vals[p]
            si = standards[p]["si"]
            vid = standards[p]["vid"]
            denom = (si - vid) if (si - vid) != 0 else 1e-6
            qi = 100 * (obs - vid) / denom
            wi = k / si
            qis.append(qi)
            wis.append(wi)

        predicted_wqi = np.sum(np.multiply(qis, wis)) / np.sum(wis)
        predicted_wqi = float(np.clip(predicted_wqi, 0, 150))

        st.subheader("Prediction Result")

        if prediction == 0:
            prediction_label = "GOOD"
            st.success("Water Quality : GOOD ✅")
        elif prediction == 1:
            prediction_label = "POOR"
            st.warning("Water Quality : POOR ⚠️")
        else:
            prediction_label = "UNSUITABLE"
            st.error("Water Quality : UNSUITABLE ❌")

        c1, c2 = st.columns(2)
        with c1:
            st.metric("Predicted Class", prediction_label)
        with c2:
            st.metric("Estimated WQI", f"{predicted_wqi:.2f}")

    except Exception as e:
        st.error(f"Prediction failed: {e}")
        st.stop()

# -----------------------------
# LOAD DATASET
# -----------------------------
try:
    df = pd.read_csv("water_dataX.csv", encoding="latin1")
except Exception as e:
    st.error(f"Dataset file not found or unreadable: {e}")
    st.stop()

# -----------------------------
# CLEAN COLUMN NAMES
# -----------------------------
df = df.rename(columns={
    "D.O. (mg/l)": "DO",
    "PH": "pH",
    "CONDUCTIVITY (µmhos/cm)": "Conductivity",
    "B.O.D. (mg/l)": "BOD",
    "NITRATENAN N+ NITRITENANN (mg/l)": "Nitrate",
    "FECAL COLIFORM (MPN/100ml)": "Fecal_Coliform",
    "TOTAL COLIFORM (MPN/100ml)Mean": "Total_Coliform"
})

# -----------------------------
# CLEAN DATA
# -----------------------------
cols = ["DO", "pH", "Conductivity", "BOD", "Nitrate", "Fecal_Coliform", "Total_Coliform"]

for col in cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].mean())

# -----------------------------
# COMPUTE WQI FOR VISUALS
# -----------------------------
required_cols = ["DO", "pH", "Conductivity", "BOD", "Nitrate", "Fecal_Coliform", "Total_Coliform"]

if all(col in df.columns for col in required_cols):

    # Important fix: compress huge microbial counts
    df["Fecal_Coliform"] = np.log1p(df["Fecal_Coliform"])
    df["Total_Coliform"] = np.log1p(df["Total_Coliform"])

    standards = {
        "DO": {"vid": 14.6, "si": 5.0},
        "pH": {"vid": 7.0, "si": 8.5},
        "Conductivity": {"vid": 0.0, "si": 2000.0},
        "BOD": {"vid": 0.0, "si": 6.0},
        "Nitrate": {"vid": 0.0, "si": 50.0},
        "Fecal_Coliform": {"vid": 0.0, "si": 500.0},
        "Total_Coliform": {"vid": 0.0, "si": 1000.0}
    }

    k = 1.0 / sum(standards[p]["si"] for p in standards)

    def compute_wqi(row):
        qis, wis = [], []
        for p in standards:
            obs = row[p]
            si = standards[p]["si"]
            vid = standards[p]["vid"]
            denom = (si - vid) if (si - vid) != 0 else 1e-6
            qi = 100 * (obs - vid) / denom
            wi = k / si
            qis.append(qi)
            wis.append(wi)
        return np.sum(np.multiply(qis, wis)) / np.sum(wis)

    df["WQI"] = df.apply(compute_wqi, axis=1)

    # Keep plots readable
    df["WQI_Plot"] = df["WQI"].clip(upper=300)

    def wqi_class(w):
        if w <= 50:
            return "Good"
        elif w <= 100:
            return "Poor"
        else:
            return "Unsuitable"

    df["WQI_Class"] = df["WQI"].apply(wqi_class)

# -----------------------------
# VISUALS
# -----------------------------
st.subheader("Dataset Overview")

col1, col2 = st.columns(2)

with col1:
    if "WQI_Plot" in df.columns:
        fig = px.histogram(
            df,
            x="WQI_Plot",
            nbins=30,
            title="WQI Distribution (Capped at 300 for readability)"
        )
        fig.update_xaxes(title="WQI")
        fig.update_yaxes(title="Count")
        st.plotly_chart(fig, width="stretch")
    else:
        st.info("WQI column not available for histogram.")

with col2:
    if "WQI_Plot" in df.columns and "pH" in df.columns and "WQI_Class" in df.columns:
        fig2 = px.scatter(
            df,
            x="pH",
            y="WQI_Plot",
            color="WQI_Class",
            title="pH vs WQI"
        )
        fig2.update_yaxes(title="WQI")
        st.plotly_chart(fig2, width="stretch")
    else:
        st.info("Required columns not available for scatter plot.")

# -----------------------------
# FEATURE CORRELATION
# -----------------------------
st.subheader("Feature Correlation")

numeric_df = df.select_dtypes(include=np.number)

if not numeric_df.empty:
    corr = numeric_df.corr()
    fig3 = px.imshow(corr, text_auto=True, title="Correlation Matrix")
    st.plotly_chart(fig3, width="stretch")

# -----------------------------
# WATER QUALITY GAUGE
# -----------------------------
st.subheader("Water Quality Gauge")

gauge = go.Figure(go.Indicator(
    mode="gauge+number",
    value=predicted_wqi,
    title={"text": "Water Quality Index"},
    gauge={
        "axis": {"range": [0, 150]},
        "steps": [
            {"range": [0, 50], "color": "green"},
            {"range": [50, 100], "color": "yellow"},
            {"range": [100, 150], "color": "red"}
        ]
    }
))

st.plotly_chart(gauge, width="stretch")

# -----------------------------
# OPTIONAL DATA PREVIEW
# -----------------------------
with st.expander("Show Dataset Sample"):
    st.dataframe(df.head(20), width="stretch")