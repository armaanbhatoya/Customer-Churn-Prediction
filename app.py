import streamlit as st
import pandas as pd
import numpy as np
import pickle

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Telecom Churn Predictor",
    page_icon="📉",
    layout="wide"
)

# ── Load Artifacts ────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('feature_cols.pkl', 'rb') as f:
        feature_cols = pickle.load(f)
    return model, scaler, feature_cols

try:
    model, scaler, feature_cols = load_artifacts()
    model_loaded = True
except FileNotFoundError:
    model_loaded = False

# ── Header ────────────────────────────────────────────────────────────────────
st.title("📉 Telecom Customer Churn Predictor")
st.markdown("Enter customer details below and click **Predict** to check churn risk.")

if not model_loaded:
    st.error(
        "⚠️ Model files not found! "
        "Please run `notebook.ipynb` first to generate `model.pkl`, `scaler.pkl`, `feature_cols.pkl`."
    )
    st.stop()

st.markdown("---")

# ── Input Form ────────────────────────────────────────────────────────────────
st.subheader("📋 Customer Details")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("**Demographics**")
    gender          = st.selectbox("Gender",               ["Male", "Female"])
    age             = st.slider("Age",                     min_value=18, max_value=90, value=35)

with col2:
    st.markdown("**Account Info**")
    tenure          = st.slider("Tenure (months)",         min_value=0,  max_value=72, value=12)
    monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0,
                                       value=65.0, step=0.5)
    total_charges   = st.number_input("Total Charges ($)",   min_value=0.0, max_value=10000.0,
                                       value=float(round(65.0 * 12, 2)), step=10.0)

with col3:
    st.markdown("**Services & Contract**")
    contract_type   = st.selectbox("Contract Type",
                                   ["Month-to-Month", "One-Year", "Two-Year"])
    internet_svc    = st.selectbox("Internet Service",
                                   ["DSL", "Fiber Optic", "None"])
    tech_support    = st.selectbox("Tech Support",
                                   ["Yes", "No"])

st.markdown("---")

# ── Build Input DataFrame ─────────────────────────────────────────────────────
def build_input():
    data = {
        'Gender':          1 if gender == "Male" else 0,
        'Age':             age,
        'Tenure':          tenure,
        'MonthlyCharges':  monthly_charges,
        'TotalCharges':    total_charges,
    }

    # ContractType one-hot (drop_first=True drops the first alphabetically)
    # Typical order after drop_first: One-Year, Two-Year  (Month-to-Month is base)
    data['ContractType_One-Year'] = 1 if contract_type == "One-Year"  else 0
    data['ContractType_Two-Year'] = 1 if contract_type == "Two-Year"  else 0

    # InternetService one-hot (base = DSL)
    data['InternetService_Fiber Optic'] = 1 if internet_svc == "Fiber Optic" else 0
    data['InternetService_None']        = 1 if internet_svc == "None"        else 0

    # TechSupport one-hot (base = No)
    data['TechSupport_Yes'] = 1 if tech_support == "Yes" else 0

    # Build DataFrame and align to training columns
    input_df = pd.DataFrame([data])
    for col in feature_cols:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df[feature_cols]

    # Scale numerical features
    num_features = ['Age', 'Tenure', 'MonthlyCharges', 'TotalCharges']
    input_df[num_features] = scaler.transform(input_df[num_features])

    return input_df

# ── Predict ───────────────────────────────────────────────────────────────────
predict_btn = st.button("🔮 Predict Churn", type="primary", use_container_width=True)

if predict_btn:
    input_df    = build_input()
    prediction  = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    st.markdown("---")
    st.subheader("🔍 Prediction Result")

    res_col1, res_col2 = st.columns(2)

    with res_col1:
        if prediction == 1:
            st.error("⚠️ **HIGH RISK — Customer is likely to CHURN**")
        else:
            st.success("✅ **LOW RISK — Customer is likely to STAY**")

    with res_col2:
        st.metric("Churn Probability", f"{probability * 100:.1f}%")

    # Visual probability bar
    bar_color = "#e74c3c" if probability > 0.5 else "#27ae60"
    st.markdown(f"""
    <div style='background:#ddd; border-radius:8px; overflow:hidden; height:26px; margin-top:6px'>
      <div style='background:{bar_color}; width:{probability*100:.1f}%; height:100%;
                  display:flex; align-items:center; justify-content:center;
                  color:white; font-weight:bold; font-size:13px;'>
        {probability*100:.1f}%
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Retention Recommendations
    st.markdown("---")
    st.subheader("💡 Retention Recommendations")

    if prediction == 1:
        recs = []
        if contract_type == "Month-to-Month":
            recs.append("📄 Offer a discount to switch to a One-Year or Two-Year contract.")
        if internet_svc == "Fiber Optic" and tech_support == "No":
            recs.append("🔧 Bundle Tech Support with Fiber Optic for better retention.")
        if tenure < 6:
            recs.append("🎁 Provide an early-loyalty reward — first 6 months are critical.")
        if monthly_charges > 70:
            recs.append("💰 Offer a personalised discount or a cheaper plan alternative.")
        if internet_svc == "None":
            recs.append("📶 Offer an introductory internet service package to increase engagement.")
        if not recs:
            recs.append("📞 Proactively reach out with a personalised retention offer.")
        for r in recs:
            st.markdown(f"- {r}")
    else:
        st.markdown("✅ Customer appears satisfied. Continue monitoring engagement metrics.")

    # Input summary
    with st.expander("📊 Input Summary"):
        summary = {
            "Gender": gender, "Age": age, "Tenure (months)": tenure,
            "Monthly Charges ($)": monthly_charges,
            "Total Charges ($)": total_charges,
            "Contract Type": contract_type,
            "Internet Service": internet_svc,
            "Tech Support": tech_support
        }
        st.table(pd.DataFrame(summary.items(), columns=["Feature", "Value"]))

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption("Built with Python · scikit-learn · Streamlit | Dataset: Telecom Customer Churn Insights (Kaggle)")
