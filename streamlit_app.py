"""
Streamlit Web Application for Life Satisfaction Prediction & Explainable AI.
Can be run locally with `streamlit run streamlit_app.py` or deployed to Streamlit Community Cloud.
"""

import sys
import os
import streamlit as st
import pandas as pd
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from predict import LifeSatisfactionPredictor

st.set_page_config(
    page_title="Life Satisfaction Predictor (ML & XAI)",
    page_icon="🌟",
    layout="wide"
)

st.title("🌟 Global Life Satisfaction Predictor & Explainable AI")
st.markdown("""
Predict subjective well-being (**Cantril Life Ladder Score 0–10**) and examine instant feature attributions via **SHAP (SHapley Additive exPlanations)**.
Trained on real-world data from the **Kaggle World Happiness Report & UN SDSN / Gallup World Poll**.
""")

@st.cache_resource
def load_predictor():
    return LifeSatisfactionPredictor()

predictor = load_predictor()

# Sidebar Presets & Inputs
st.sidebar.header("⚙️ Predictive Profile Settings")

preset = st.sidebar.selectbox(
    "Choose a Pre-configured Profile Archetype:",
    ["Custom", "Nordic / High Well-Being", "Emerging Economy (Latin America)", "Vulnerable Economy (Sub-Saharan Africa)", "Global Average"]
)

if preset == "Nordic / High Well-Being":
    default_reg, default_gdp, default_soc, default_hle, default_free, default_corr, default_pos, default_neg, default_gen = (
        "Western Europe", 10.95, 0.96, 74.0, 0.95, 0.18, 0.82, 0.16, 0.16
    )
elif preset == "Emerging Economy (Latin America)":
    default_reg, default_gdp, default_soc, default_hle, default_free, default_corr, default_pos, default_neg, default_gen = (
        "Latin America and Caribbean", 9.45, 0.88, 67.5, 0.81, 0.78, 0.84, 0.28, -0.05
    )
elif preset == "Vulnerable Economy (Sub-Saharan Africa)":
    default_reg, default_gdp, default_soc, default_hle, default_free, default_corr, default_pos, default_neg, default_gen = (
        "Sub-Saharan Africa", 7.65, 0.58, 52.0, 0.65, 0.84, 0.64, 0.38, 0.02
    )
else:
    default_reg, default_gdp, default_soc, default_hle, default_free, default_corr, default_pos, default_neg, default_gen = (
        "Western Europe", 9.36, 0.81, 63.4, 0.74, 0.75, 0.71, 0.27, 0.00
    )

region = st.sidebar.selectbox(
    "1. Geographic Region",
    [
        "Western Europe", "North America and ANZ", "Latin America and Caribbean",
        "Central and Eastern Europe", "East Asia", "Southeast Asia",
        "Middle East and North Africa", "Commonwealth of Independent States",
        "South Asia", "Sub-Saharan Africa"
    ],
    index=0 if default_reg not in ["Western Europe"] else 0
)

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📊 Socio-Economic & Health Indicators")
    gdp = st.slider("Log GDP per Capita (PPP)", min_value=6.60, max_value=11.70, value=float(default_gdp), step=0.05)
    st.caption(f"Estimated Gross Annual Income: **~${int(np.exp(gdp)):,} USD / capita**")
    
    social = st.slider("Social Support Network (0.0 to 1.0)", min_value=0.25, max_value=1.00, value=float(default_soc), step=0.01)
    health = st.slider("Healthy Life Expectancy (Years)", min_value=35.0, max_value=78.0, value=float(default_hle), step=0.5)
    freedom = st.slider("Freedom to Make Life Choices (0.0 to 1.0)", min_value=0.25, max_value=1.00, value=float(default_free), step=0.01)

with col2:
    st.subheader("🏛 Governance & Psychological Indicators")
    corruption = st.slider("Perceptions of Corruption (0.0 to 1.0)", min_value=0.05, max_value=0.99, value=float(default_corr), step=0.01)
    positive = st.slider("Positive Emotional Affect (Daily Joy/Laughter)", min_value=0.30, max_value=0.95, value=float(default_pos), step=0.01)
    negative = st.slider("Negative Emotional Affect (Daily Stress/Worry)", min_value=0.08, max_value=0.70, value=float(default_neg), step=0.01)
    generosity = st.slider("Generosity Index (-0.30 to +0.70)", min_value=-0.30, max_value=0.70, value=float(default_gen), step=0.02)

input_profile = {
    'Regional_Indicator': region,
    'Year': 2024,
    'Log_GDP_per_Capita': gdp,
    'Social_Support': social,
    'Healthy_Life_Expectancy': health,
    'Freedom_Life_Choices': freedom,
    'Generosity': generosity,
    'Perceptions_of_Corruption': corruption,
    'Positive_Affect': positive,
    'Negative_Affect': negative
}

result = predictor.predict(input_profile)

st.markdown("---")
st.subheader("🎯 Prediction & Explainability Dashboard")

mcol1, mcol2, mcol3 = st.columns(3)
mcol1.metric("Predicted Life Satisfaction Score", f"{result['predicted_score']} / 10.0", delta=f"{result['predicted_score'] - result['base_value']:+.2f} vs Global Mean")
mcol2.metric("Well-Being Tier", result['satisfaction_level'])
mcol3.metric("Population Baseline (E[f(x)])", f"{result['base_value']} / 10.0")

bcol1, bcol2 = st.columns(2)
with bcol1:
    st.success("### 📈 Top Positive Boosters (+)")
    for b in result['top_boosters']:
        st.write(f"• **{b['Feature']}**: `+{b['SHAP_Impact']:.3f} pts`")

with bcol2:
    st.error("### 📉 Top Negative Detractors (-)")
    for d in result['top_detractors']:
        st.write(f"• **{d['Feature']}**: `{d['SHAP_Impact']:.3f} pts`")
