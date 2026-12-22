"""Streamlit app: rank engines for inspection from six sensor readings.

Run from the repository root:  streamlit run engine_project/deployment/app.py
The model and its metadata are the files committed by the GitHub Actions pipeline.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parents[1]          # engine_project/
MODEL_PATH = PROJECT_DIR / "model" / "best_model.joblib"
METADATA_PATH = PROJECT_DIR / "model" / "model_metadata.json"
DATA_PATH = PROJECT_DIR / "data" / "engine_data.csv"

# Model feature -> (label shown to the user, number of decimals, step)
FIELDS = {
    "engine_rpm": ("Engine speed (rpm)", 0, 10.0),
    "lub_oil_pressure": ("Lubricating oil pressure (bar)", 2, 0.1),
    "fuel_pressure": ("Fuel pressure (bar)", 2, 0.1),
    "coolant_pressure": ("Coolant pressure (bar)", 2, 0.1),
    "lub_oil_temp": ("Lubricating oil temperature (°C)", 1, 0.5),
    "coolant_temp": ("Coolant temperature (°C)", 1, 0.5),
}
ACTIONS = {
    "High": "Inspect first.",
    "Medium": "Schedule an inspection after the high-priority engines.",
    "Lower": "Keep in the routine maintenance plan. This is not a clearance.",
}

st.set_page_config(page_title="Engine Maintenance Predictor", layout="wide")


@st.cache_resource
def load_model():
    """Load the model and metadata committed to the repository by the pipeline."""
    return joblib.load(MODEL_PATH), json.loads(METADATA_PATH.read_text())


def snake(name):
    """Same column naming rule as prep.py, so raw exports can be uploaded unchanged."""
    return str(name).strip().lower().replace(" ", "_")


if not (MODEL_PATH.exists() and METADATA_PATH.exists()):
    st.error("Model file not found. Run the GitHub Actions pipeline to train and commit the model.")
    st.stop()
model, meta = load_model()
FEATURES = meta["features"]
RANGES = meta["feature_ranges"]
BANDS = meta["risk_bands"]


def band_of(probability):
    """Map a predicted probability to its priority band."""
    return next(name for name, b in BANDS.items() if probability >= b["min_probability"])


def score(frame):
    """Return the readings with probability, prediction and priority added."""
    out = frame.copy()
    out["fault_probability"] = model.predict_proba(frame[FEATURES])[:, 1]
    out["prediction"] = (out["fault_probability"] >= 0.5).map({True: "Faulty", False: "Normal"})
    out["priority"] = out["fault_probability"].map(band_of)
    return out


st.title("Engine Predictive Maintenance")
st.write("Estimate whether an engine **requires maintenance** from six sensor readings, "
         "and decide which engines to inspect first.")

single_tab, fleet_tab = st.tabs(["Single engine", "Fleet ranking"])

# ------------------------------------------------------------------ Single engine
with single_tab:
    values = {}
    columns = st.columns(3)
    for i, name in enumerate(FEATURES):
        label, decimals, step = FIELDS[name]
        values[name] = columns[i % 3].number_input(
            label, min_value=0.0, value=round(float(RANGES[name]["median"]), decimals),
            step=step, format=f"%.{decimals}f", key=name)

    # Save the inputs into a dataframe with the same columns (and order) used in training
    input_df = pd.DataFrame([values], columns=FEATURES)
    with st.expander("Model input (dataframe)"):
        st.dataframe(input_df, hide_index=True)

    if st.button("Predict engine condition", type="primary", key="predict"):
        outside = [FIELDS[f][0] for f in FEATURES
                   if not RANGES[f]["min"] <= values[f] <= RANGES[f]["max"]]
        if outside:
            st.warning("Outside the range seen in training, so treat the result with care: "
                       + ", ".join(outside))
        result = score(input_df).iloc[0]
        band = BANDS[result["priority"]]
        left, middle, right = st.columns(3)
        left.metric("Prediction", result["prediction"])
        middle.metric("Fault probability", f"{result['fault_probability']:.1%}")
        right.metric("Inspection priority", result["priority"])
        box = {"High": st.error, "Medium": st.warning, "Lower": st.info}[result["priority"]]
        box(f"{ACTIONS[result['priority']]} In testing, {band['faulty_pct']:.0f}% of readings "
            f"in this band needed maintenance.")

# ------------------------------------------------------------------ Fleet ranking
with fleet_tab:
    st.write("Upload a CSV with one row per engine and the six sensor columns. "
             "The list comes back sorted, highest risk first.")
    upload = st.file_uploader("Sensor readings (CSV)", type="csv", key="upload")
    use_sample = st.toggle("Use 20 sample readings from the project dataset", key="sample")
    fleet = None
    if upload is not None:
        fleet = pd.read_csv(upload)
    elif use_sample:
        fleet = pd.read_csv(DATA_PATH).sample(20, random_state=42).drop(columns="Engine Condition")
    if fleet is not None:
        fleet = fleet.rename(columns=snake)
        missing = [f for f in FEATURES if f not in fleet.columns]
        if missing:
            st.error("Missing columns: " + ", ".join(missing))
        else:
            sensors = fleet[FEATURES].apply(pd.to_numeric, errors="coerce")
            complete = sensors.notna().all(axis=1)
            if not complete.all():
                st.warning(f"{int((~complete).sum())} rows skipped: missing or non-numeric readings.")
            if complete.any():
                ranked = score(fleet[complete].assign(**sensors[complete]))
                ranked = ranked.sort_values("fault_probability", ascending=False)
                results = ["priority", "fault_probability", "prediction"]
                ranked = ranked[results + [c for c in ranked.columns if c not in results]]
                counts = ranked["priority"].value_counts()
                for column, name in zip(st.columns(3), BANDS):
                    column.metric(f"{name} priority", int(counts.get(name, 0)))
                st.dataframe(ranked, hide_index=True, column_config={
                    "fault_probability": st.column_config.ProgressColumn(
                        "fault_probability", min_value=0.0, max_value=1.0, format="%.2f")})
                st.download_button("Download ranked list", ranked.to_csv(index=False),
                                   "ranked_engines.csv", "text/csv")

st.divider()
tm = meta["test_metrics"]
st.caption(f"Model: {meta['best_model']}, trained {meta['trained_at_utc']} | test ROC-AUC {tm['roc_auc']:.3f} | "
           f"recall {tm['recall']:.3f} | precision {tm['precision']:.3f} | F1 {tm['f1']:.3f}")
st.caption("Decision support only. It ranks engines by risk and does not replace an inspection.")
