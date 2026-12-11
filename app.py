import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
import xgboost as xgb_lib

st.set_page_config(page_title="Telco Churn Predictor", layout="centered")

st.markdown(
    """
    <style>
        .stApp {
            background-color: #0F172A;
            color: #F8FAFC;
        }
        div.stButton > button {
            background-color: #2563EB;
            color: #FFFFFF;
            border: none;
            border-radius: 8px;
            padding: 0.5rem 1.2rem;
            font-weight: 600;
        }
        div.stButton > button:hover {
            background-color: #1D4ED8;
            color: #FFFFFF;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Telco Customer Churn Prediction")
st.write("Predict churn for a single customer or upload a CSV file for batch predictions and SHAP charts.")


@st.cache_resource
def load_model_and_features():
    model = xgb_lib.XGBClassifier()
    model.load_model("xgb_churn_model.ubj")
    with open("feature_columns.json", "r", encoding="utf-8") as f:
        cols = json.load(f)
    return model, cols


xgb_model, feature_columns = load_model_and_features()


def set_feature_value(df, col_name, value):
    if col_name in df.columns:
        df.loc[0, col_name] = float(value)


def set_one_hot(df, prefix, selected_value):
    if prefix in df.columns:
        try:
            df.loc[0, prefix] = float(selected_value)
        except (ValueError, TypeError):
            pass

    clean_val = str(selected_value).strip()
    candidates = [
        f"{prefix}_{clean_val}",
        f"{prefix}_{clean_val.replace(' ', '_')}",
        f"{prefix}_{clean_val.lower()}",
        f"{prefix}_{clean_val.lower().replace(' ', '_')}",
    ]
    for col in df.columns:
        if col.startswith(f"{prefix}_"):
            df.loc[0, col] = 0.0
        for cand in candidates:
            if col.lower() == cand.lower():
                df.loc[0, col] = 1.0


def map_columns_to_ui_features(columns):
    mapping = {col: col for col in columns}
    for col in columns:
        low = col.lower()
        if low == "tenure":
            mapping[col] = "Tenure (months)"
        elif low == "monthlycharges":
            mapping[col] = "Monthly Charges"
        elif low == "totalcharges":
            mapping[col] = "Total Charges"
        elif low == "seniorcitizen" or low.startswith("seniorcitizen_"):
            mapping[col] = "Senior Citizen"
        elif low == "paperlessbilling" or low.startswith("paperlessbilling_"):
            mapping[col] = "Paperless Billing"
        elif low.startswith("contract"):
            mapping[col] = "Contract Type"
        elif low.startswith("internetservice"):
            mapping[col] = "Internet Service"
    return mapping


def extract_shap_matrix(shap_values, n_samples, n_features):
    if isinstance(shap_values, list):
        arr = np.array(shap_values[1] if len(shap_values) > 1 else shap_values[0])
    else:
        arr = np.array(shap_values)

    if arr.ndim == 3:
        class_idx = 1 if arr.shape[2] > 1 else 0
        mat = arr[:, :, class_idx]
    elif arr.ndim == 2:
        mat = arr
    else:
        mat = arr.reshape(n_samples, n_features)

    return mat[:n_samples, :n_features].astype(float)


def plot_local_shap_chart(df_grouped):
    ordered = df_grouped.sort_values(by="SHAP Value", ascending=True)
    vals = ordered["SHAP Value"].values
    feats = ordered["Feature"].values
    colors = ["#EF4444" if v > 0 else "#22C55E" for v in vals]

    fig, ax = plt.subplots(figsize=(7, 4))
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#1E293B")

    ax.barh(feats, vals, color=colors)
    ax.axvline(0, color="#CBD5E1", linewidth=1)
    ax.set_xlabel("SHAP Value (+ Toward Churn / - Toward Retention)", color="#F8FAFC")
    ax.set_title("Local SHAP Explanation (Current Customer)", color="#F8FAFC", pad=10)
    ax.tick_params(colors="#F8FAFC")
    for spine in ax.spines.values():
        spine.set_color("#334155")

    plt.tight_layout()
    return fig


def plot_global_shap_chart(df_grouped):
    ordered = df_grouped.sort_values(by="Mean |SHAP|", ascending=True)
    vals = ordered["Mean |SHAP|"].values
    feats = ordered["Feature"].values

    fig, ax = plt.subplots(figsize=(7, 4))
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#1E293B")

    ax.barh(feats, vals, color="#38BDF8")
    ax.set_xlabel("Mean |SHAP| (Average Impact Magnitude)", color="#F8FAFC")
    ax.set_title("Global SHAP Feature Importance", color="#F8FAFC", pad=10)
    ax.tick_params(colors="#F8FAFC")
    for spine in ax.spines.values():
        spine.set_color("#334155")

    plt.tight_layout()
    return fig


def prepare_batch_dataframe(raw_df, target_cols):
    prepared = pd.DataFrame(0.0, index=range(len(raw_df)), columns=target_cols)

    for col in target_cols:
        if col in raw_df.columns:
            prepared[col] = pd.to_numeric(raw_df[col], errors="coerce").fillna(0.0).astype(float)

    raw_lower_map = {c.lower(): c for c in raw_df.columns}

    if "tenure" in raw_lower_map and "tenure" in prepared.columns:
        prepared["tenure"] = pd.to_numeric(raw_df[raw_lower_map["tenure"]], errors="coerce").fillna(0.0)

    if "monthlycharges" in raw_lower_map and "monthlycharges" in {c.lower() for c in prepared.columns}:
        for c in prepared.columns:
            if c.lower() == "monthlycharges":
                prepared[c] = pd.to_numeric(raw_df[raw_lower_map["monthlycharges"]], errors="coerce").fillna(0.0)

    if "totalcharges" in raw_lower_map and "totalcharges" in {c.lower() for c in prepared.columns}:
        for c in prepared.columns:
            if c.lower() == "totalcharges":
                prepared[c] = pd.to_numeric(raw_df[raw_lower_map["totalcharges"]], errors="coerce").fillna(0.0)

    if "seniorcitizen" in raw_lower_map and "SeniorCitizen" in prepared.columns:
        s_col = raw_df[raw_lower_map["seniorcitizen"]]
        if s_col.dtype == object or str(s_col.dtype).startswith("string"):
            prepared["SeniorCitizen"] = s_col.astype(str).str.strip().str.lower().isin(["yes", "1", "true"]).astype(float)
        else:
            prepared["SeniorCitizen"] = pd.to_numeric(s_col, errors="coerce").fillna(0.0).astype(float)

    cat_prefixes = {
        "contract": "Contract",
        "internetservice": "InternetService",
        "paperlessbilling": "PaperlessBilling",
    }
    for raw_key, prefix in cat_prefixes.items():
        if raw_key in raw_lower_map:
            series_vals = raw_df[raw_lower_map[raw_key]].astype(str).str.strip()
            for idx, val in series_vals.items():
                candidates = {
                    f"{prefix}_{val}".lower(),
                    f"{prefix}_{val.replace(' ', '_')}".lower(),
                }
                for col in prepared.columns:
                    if col.startswith(f"{prefix}_"):
                        prepared.loc[idx, col] = 0.0
                        if col.lower() in candidates:
                            prepared.loc[idx, col] = 1.0

    return prepared


tab1, tab2 = st.tabs(["Single Customer", "Upload CSV (Batch & Global SHAP)"])

with tab1:
    tenure = st.number_input("1. Tenure (months)", min_value=0, max_value=120, value=12)
    monthly_charges = st.number_input("2. Monthly Charges", min_value=0.0, max_value=500.0, value=70.0)
    total_charges = st.number_input("3. Total Charges", min_value=0.0, max_value=20000.0, value=840.0)
    contract = st.selectbox("4. Contract Type", ["Month-to-month", "One year", "Two year"])
    internet_service = st.selectbox("5. Internet Service", ["DSL", "Fiber optic", "No"])
    paperless_billing = st.selectbox("6. Paperless Billing", ["Yes", "No"])
    senior_citizen = st.selectbox("7. Senior Citizen", ["No", "Yes"])

    if st.button("Calculate Churn Probability"):
        input_df = pd.DataFrame(0.0, index=[0], columns=feature_columns)

        set_feature_value(input_df, "tenure", tenure)
        set_feature_value(input_df, "MonthlyCharges", monthly_charges)
        set_feature_value(input_df, "TotalCharges", total_charges)
        set_feature_value(input_df, "SeniorCitizen", 1.0 if senior_citizen == "Yes" else 0.0)
        set_feature_value(input_df, "PaperlessBilling", 1.0 if paperless_billing == "Yes" else 0.0)

        set_one_hot(input_df, "Contract", contract)
        set_one_hot(input_df, "InternetService", internet_service)
        set_one_hot(input_df, "PaperlessBilling", paperless_billing)

        prob = float(xgb_model.predict_proba(input_df)[0][1])

        st.subheader(f"Churn Probability: {prob * 100:.2f}%")
        if prob >= 0.5:
            st.error("High risk of customer churn")
        else:
            st.success("Low risk of customer churn")

        explainer = shap.TreeExplainer(xgb_model)
        shap_values = explainer.shap_values(input_df)
        customer_shap = extract_shap_matrix(shap_values, 1, len(feature_columns))[0]

        col_map = map_columns_to_ui_features(feature_columns)
        local_df = pd.DataFrame(
            {
                "Feature": [col_map[c] for c in feature_columns],
                "SHAP Value": customer_shap,
            }
        )
        local_grouped = (
            local_df.groupby("Feature", as_index=False)["SHAP Value"]
            .sum()
            .sort_values(by="SHAP Value", ascending=False)
        )
        local_grouped["Effect"] = np.where(
            local_grouped["SHAP Value"] > 0.001,
            "Pushes toward Churn",
            np.where(local_grouped["SHAP Value"] < -0.001, "Pushes toward Retention", "Minimal / Neutral"),
        )

        st.markdown("---")
        st.subheader("Individual Customer Explanation (Local SHAP Chart)")
        fig_local = plot_local_shap_chart(local_grouped)
        st.pyplot(fig_local)
        plt.close(fig_local)

        st.dataframe(
            local_grouped[["Feature", "Effect", "SHAP Value"]].reset_index(drop=True),
            use_container_width=True,
        )

with tab2:
    uploaded_file = st.file_uploader("Upload customer dataset (.csv)", type=["csv"])

    if uploaded_file is not None:
        raw_df = pd.read_csv(uploaded_file)
        st.write(f"Loaded **{len(raw_df)}** rows.")

        max_rows = st.slider(
            "Max rows for SHAP calculation",
            min_value=10,
            max_value=min(500, max(10, len(raw_df))),
            value=min(100, len(raw_df)),
        )

        if st.button("Run Batch Prediction & Global SHAP"):
            batch_df = prepare_batch_dataframe(raw_df, feature_columns)
            probs = xgb_model.predict_proba(batch_df)[:, 1]

            results_df = raw_df.copy()
            results_df["Churn_Probability_%"] = np.round(probs * 100, 2)
            results_df["Risk_Level"] = np.where(probs >= 0.5, "High Risk", "Low Risk")

            st.subheader("Batch Predictions Preview")
            st.dataframe(results_df.head(50), use_container_width=True)

            csv_bytes = results_df.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label="Download Predictions CSV",
                data=csv_bytes,
                file_name="churn_predictions.csv",
                mime="text/csv",
            )

            sample_df = batch_df.iloc[:max_rows]
            explainer = shap.TreeExplainer(xgb_model)
            shap_vals = explainer.shap_values(sample_df)
            shap_mat = extract_shap_matrix(shap_vals, len(sample_df), len(feature_columns))

            mean_abs_shap = np.mean(np.abs(shap_mat), axis=0)
            col_map = map_columns_to_ui_features(feature_columns)

            global_df = pd.DataFrame(
                {
                    "Feature": [col_map[c] for c in feature_columns],
                    "Mean |SHAP|": mean_abs_shap,
                }
            )
            global_grouped = (
                global_df.groupby("Feature", as_index=False)["Mean |SHAP|"]
                .sum()
                .sort_values(by="Mean |SHAP|", ascending=False)
            )

            st.markdown("---")
            st.subheader("Global Churn Drivers (Mean |SHAP| Chart)")
            fig_global = plot_global_shap_chart(global_grouped)
            st.pyplot(fig_global)
            plt.close(fig_global)

            st.dataframe(global_grouped.reset_index(drop=True), use_container_width=True)