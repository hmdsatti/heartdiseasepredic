import streamlit as st

import numpy as np
import pickle
import os

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Heart Disease Risk Predictor",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main-header {
        background: linear-gradient(135deg, #c0392b 0%, #e74c3c 50%, #ff6b6b 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(231,76,60,0.3);
    }
    .main-header h1 { margin: 0; font-size: 2.2rem; font-weight: 700; }
    .main-header p  { margin: 0.3rem 0 0; opacity: 0.9; font-size: 1rem; }

    .result-card {
        padding: 1.8rem;
        border-radius: 16px;
        text-align: center;
        font-size: 1.2rem;
        font-weight: 600;
        margin-top: 1rem;
        box-shadow: 0 4px 20px rgba(0,0,0,0.1);
    }
    .result-high {
        background: linear-gradient(135deg, #ffe0e0, #ffb3b3);
        border: 2px solid #e74c3c;
        color: #c0392b;
    }
    .result-low {
        background: linear-gradient(135deg, #d5f5e3, #a9dfbf);
        border: 2px solid #27ae60;
        color: #1e8449;
    }

    .metric-card {
        background: white;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        box-shadow: 0 2px 12px rgba(0,0,0,0.08);
        border-left: 4px solid #e74c3c;
    }
    .metric-card h3 { margin: 0; color: #e74c3c; font-size: 1.8rem; }
    .metric-card p  { margin: 0.2rem 0 0; color: #666; font-size: 0.85rem; }

    .info-box {
        background: #f8f9fa;
        border-left: 4px solid #3498db;
        padding: 1rem 1.2rem;
        border-radius: 0 8px 8px 0;
        margin: 1rem 0;
        font-size: 0.9rem;
        color: #555;
    }

    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    }
    div[data-testid="stSidebar"] * { color: #eee !important; }
    div[data-testid="stSidebar"] .stSlider > label { color: #aaa !important; }

    .stButton > button {
        background: linear-gradient(135deg, #e74c3c, #c0392b) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.7rem 2.5rem !important;
        font-size: 1.1rem !important;
        font-weight: 600 !important;
        width: 100% !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(231,76,60,0.4) !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(231,76,60,0.5) !important;
    }
</style>
""", unsafe_allow_html=True)


# ─── Load Model & Scaler ────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    return model, scaler

try:
    model, scaler = load_artifacts()
    model_loaded = True
except FileNotFoundError:
    model_loaded = False


# ─── Header ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>❤️ Heart Disease Risk Predictor</h1>
    <p>A Machine Learning Classification App — Cleveland Heart Disease Dataset</p>
</div>
""", unsafe_allow_html=True)

if not model_loaded:
    st.error("⚠️ **model.pkl** or **scaler.pkl** not found! Run the notebook first to generate them.")
    st.stop()

# ─── Model Metrics (static from training) ───────────────────────────────────
col1, col2, col3, col4 = st.columns(4)
metrics = [
    ("~85%", "Test Accuracy"),
    ("~0.91", "ROC-AUC Score"),
    ("100", "Trees (RF)"),
    ("303", "Dataset Rows"),
]
for col, (val, label) in zip([col1, col2, col3, col4], metrics):
    col.markdown(f"""
    <div class="metric-card">
        <h3>{val}</h3>
        <p>{label}</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ─── Sidebar — Patient Input ─────────────────────────────────────────────────
st.sidebar.markdown("## 🩺 Patient Information")
st.sidebar.markdown("Adjust the sliders and options below:")

age      = st.sidebar.slider("Age (years)", 20, 80, 50)
sex      = st.sidebar.radio("Sex", ["Male", "Female"])
sex_val  = 1 if sex == "Male" else 0

cp_map   = {"Typical Angina": 1, "Atypical Angina": 2,
            "Non-anginal Pain": 3, "Asymptomatic": 4}
cp_label = st.sidebar.selectbox("Chest Pain Type", list(cp_map.keys()))
cp       = cp_map[cp_label]

trestbps = st.sidebar.slider("Resting Blood Pressure (mmHg)", 90, 200, 120)
chol     = st.sidebar.slider("Serum Cholesterol (mg/dl)", 100, 600, 240)

fbs_label = st.sidebar.radio("Fasting Blood Sugar > 120 mg/dl?", ["No", "Yes"])
fbs      = 1 if fbs_label == "Yes" else 0

restecg_map = {"Normal": 0, "ST-T Wave Abnormality": 1, "Left Ventricular Hypertrophy": 2}
restecg_lbl = st.sidebar.selectbox("Resting ECG Result", list(restecg_map.keys()))
restecg  = restecg_map[restecg_lbl]

thalach  = st.sidebar.slider("Max Heart Rate Achieved (bpm)", 60, 220, 150)

exang_lbl = st.sidebar.radio("Exercise Induced Angina?", ["No", "Yes"])
exang    = 1 if exang_lbl == "Yes" else 0

oldpeak  = st.sidebar.slider("ST Depression (oldpeak)", 0.0, 6.0, 1.0, step=0.1)

slope_map = {"Upsloping": 1, "Flat": 2, "Downsloping": 3}
slope_lbl = st.sidebar.selectbox("Slope of Peak Exercise ST", list(slope_map.keys()))
slope    = slope_map[slope_lbl]

ca       = st.sidebar.slider("Number of Major Vessels (0–3)", 0, 3, 0)

thal_map = {"Normal": 3, "Fixed Defect": 6, "Reversible Defect": 7}
thal_lbl = st.sidebar.selectbox("Thalassemia", list(thal_map.keys()))
thal     = thal_map[thal_lbl]


# ─── Main Panel ─────────────────────────────────────────────────────────────
left, right = st.columns([1.3, 1])

with left:
    st.subheader("📋 Entered Patient Data")
    input_df_display = {
        "Feature": [
            "Age", "Sex", "Chest Pain Type", "Resting BP",
            "Cholesterol", "Fasting BS > 120", "Rest ECG",
            "Max Heart Rate", "Exercise Angina", "ST Depression",
            "ST Slope", "Major Vessels", "Thalassemia"
        ],
        "Value": [
            age, sex, cp_label, f"{trestbps} mmHg",
            f"{chol} mg/dl", fbs_label, restecg_lbl,
            f"{thalach} bpm", exang_lbl, oldpeak,
            slope_lbl, ca, thal_lbl
        ]
    }
    import pandas as pd
    st.dataframe(pd.DataFrame(input_df_display), use_container_width=True, hide_index=True)

    st.markdown("""
    <div class="info-box">
    ℹ️ <strong>Dataset:</strong> Cleveland Heart Disease Dataset (UCI ML Repository) — 
    303 patients, 13 features, binary classification (0 = No Disease, 1 = Disease).<br>
    <strong>Model:</strong> Random Forest Classifier (100 trees, max_depth=6)
    </div>
    """, unsafe_allow_html=True)

with right:
    st.subheader("🔮 Prediction")
    st.markdown("Click the button to run the ML model:")

    if st.button("🫀 Predict Heart Disease Risk"):
        features = np.array([[
            age, sex_val, cp, trestbps, chol, fbs,
            restecg, thalach, exang, oldpeak, slope, ca, thal
        ]])

        features_scaled = scaler.transform(features)
        prediction      = model.predict(features_scaled)[0]
        probability     = model.predict_proba(features_scaled)[0]

        prob_disease    = probability[1] * 100
        prob_no_disease = probability[0] * 100

        if prediction == 1:
            st.markdown(f"""
            <div class="result-card result-high">
                🚨 HIGH RISK of Heart Disease<br>
                <span style="font-size:2rem;">{prob_disease:.1f}%</span><br>
                <span style="font-size:0.85rem;font-weight:400;">
                    Probability of Heart Disease
                </span>
            </div>
            """, unsafe_allow_html=True)
            st.warning("⚠️ Please consult a cardiologist immediately.")
        else:
            st.markdown(f"""
            <div class="result-card result-low">
                ✅ LOW RISK — No Heart Disease Detected<br>
                <span style="font-size:2rem;">{prob_no_disease:.1f}%</span><br>
                <span style="font-size:0.85rem;font-weight:400;">
                    Probability of No Disease
                </span>
            </div>
            """, unsafe_allow_html=True)
            st.success("✅ Keep up a healthy lifestyle!")

        st.markdown("#### Probability Breakdown")
        st.progress(int(prob_disease))
        col_a, col_b = st.columns(2)
        col_a.metric("🔴 Heart Disease", f"{prob_disease:.1f}%")
        col_b.metric("🟢 No Disease",    f"{prob_no_disease:.1f}%")

        with st.expander("📊 Model Feature Importances"):
            import matplotlib.pyplot as plt
            feature_names = [
                'age','sex','cp','trestbps','chol','fbs',
                'restecg','thalach','exang','oldpeak','slope','ca','thal'
            ]
            importances = model.feature_importances_
            idx = np.argsort(importances)
            fig, ax = plt.subplots(figsize=(7, 4))
            colors = ['#e74c3c' if i > np.median(importances) else '#95a5a6'
                      for i in importances[idx]]
            ax.barh(np.array(feature_names)[idx], importances[idx],
                    color=colors, edgecolor='white')
            ax.set_xlabel("Importance Score")
            ax.set_title("Feature Importance (Random Forest)")
            ax.grid(True, axis='x', alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig)


# ─── Footer ─────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<p style='text-align:center; color:#999; font-size:0.85rem;'>
    ⚕️ <b>Disclaimer:</b> This tool is for educational purposes only.
    It is <b>not</b> a substitute for professional medical advice.<br>
    Built with ❤️ using Python · Scikit-learn · Streamlit
</p>
""", unsafe_allow_html=True)
