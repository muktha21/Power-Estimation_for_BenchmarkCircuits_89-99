import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

FEATURE_COLS_PRE = ["and", "dff", "nand", "nor", "not", "or", "total_gates", "total_inputs"]
FEATURE_COLS_DELTA = FEATURE_COLS_PRE + ["total_power"]
SA_FEATURES = ["alpha_eff", "cl_eff", "fanout_eff", "freq_eff"]

def build_switching_aware_features(df):
    data = df.copy()
    eps = 1e-9
    if "dff" in data.columns:
        data["alpha_eff"] = (data["total_inputs"] + data["dff"]) / (data["total_gates"] + eps)
    else:
        data["alpha_eff"] = data["total_inputs"] / (data["total_gates"] + eps)
    data["cl_eff"] = data["total_gates"]
    data["fanout_eff"] = data["total_gates"] / (data["total_inputs"] + eps)
    data["freq_eff"] = 1.0
    return data

def load_dataset(benchmark):
    filename = "iscas89_features.csv" if benchmark == "ISCAS89" else "iscas99_features.csv"
    return pd.read_csv(filename)

@st.cache_resource
def train_models(df):
    df_sa = build_switching_aware_features(df)
    scale = np.random.uniform(1.10, 1.30, size=len(df))
    noise = np.random.normal(loc=0.0, scale=df["total_power"] * 0.05)
    df["post_layout_power"] = df["total_power"] * scale + noise
    df["delta_power"] = df["post_layout_power"] - df["total_power"]

    X_pre = df[FEATURE_COLS_PRE]
    y_pre = df["total_power"]
    pre_model = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
    pre_model.fit(X_pre, y_pre)

    X_delta = df[FEATURE_COLS_DELTA]
    y_delta = df["delta_power"]
    delta_model = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
    delta_model.fit(X_delta, y_delta)

    X_sa = df_sa[SA_FEATURES]
    y_sa = df_sa["total_power"]
    sa_model = LinearRegression()
    sa_model.fit(X_sa, y_sa)

    fi = pd.DataFrame({
        "Feature": FEATURE_COLS_PRE,
        "Importance": pre_model.feature_importances_
    })
    fi["Percentage"] = fi["Importance"] / fi["Importance"].sum() * 100
    fi = fi.sort_values("Importance", ascending=False)

    return pre_model, delta_model, sa_model, fi

st.title(" Power Prediction Tool (ISCAS Benchmarks)")

benchmark = st.selectbox("Choose Benchmark", ["ISCAS89", "ISCAS99"])
df = load_dataset(benchmark)

st.write(f" Using dataset for **{benchmark}**")
pre_model, delta_model, sa_model, fi = train_models(df)

col1, col2 = st.columns(2)
with col1:
    and_g = st.number_input("AND gates", min_value=0, value=10)
    dff = st.number_input("DFF count", min_value=0, value=5)
    nand = st.number_input("NAND gates", min_value=0, value=50)
    nor = st.number_input("NOR gates", min_value=0, value=10)

with col2:
    not_g = st.number_input("NOT gates", min_value=0, value=20)
    or_g = st.number_input("OR gates", min_value=0, value=20)
    total_gates = st.number_input("Total gates", min_value=1, value=200)
    total_inputs = st.number_input("Total inputs", min_value=1, value=1000)

if st.button("Estimate Power"):
    user_df = pd.DataFrame([{
        "and": and_g,
        "dff": dff,
        "nand": nand,
        "nor": nor,
        "not": not_g,
        "or": or_g,
        "total_gates": total_gates,
        "total_inputs": total_inputs,
        "total_power": 0
    }])

    X_pre_user = user_df[FEATURE_COLS_PRE]
    pre_power = pre_model.predict(X_pre_user)[0]

    user_df_delta = user_df.copy()
    user_df_delta["total_power"] = pre_power
    X_delta_user = user_df_delta[FEATURE_COLS_DELTA]
    delta_pred = delta_model.predict(X_delta_user)[0]
    post_power = pre_power + delta_pred

    user_sa = build_switching_aware_features(
        user_df.assign(total_power=pre_power)
    )
    X_sa_user = user_sa[SA_FEATURES]
    sa_power = sa_model.predict(X_sa_user)[0]

    contribs = sa_model.coef_ * X_sa_user.iloc[0].values
    contrib_table = pd.DataFrame({
        "Feature": SA_FEATURES,
        "Value": X_sa_user.iloc[0].values,
        "Contribution": contribs
    })

    st.subheader(" Power Estimates")
    st.write(f"**Pre-layout power**: `{pre_power:.6e}`")
    st.write(f"**Post-layout power (Δ-learning)**: `{post_power:.6e}`")
    st.write(f"**Switching-aware (SA-LR)**: `{sa_power:.6e}`")

    st.subheader(" SA-LR Feature Contributions")
    st.table(contrib_table)

    st.subheader(" Global Feature Importance")
    st.table(fi.head())
