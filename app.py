import streamlit as st
import joblib
import numpy as np
import base64
import os


st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢", layout="centered")


# ── Background image injection ──────────────────────────────────────────────
def get_base64_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode()

bg_path = os.path.join(os.path.dirname(__file__), "titanic_bg.png")
bg_b64  = get_base64_image(bg_path)

st.markdown(
    f"""
    <style>
    /* ── Full-page background ── */
    .stApp {{
        background-image: url("data:image/png;base64,{bg_b64}");
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }}

    /* ── Dark overlay for readability ── */
    .stApp::before {{
        content: "";
        position: fixed;
        inset: 0;
        background: rgba(5, 10, 30, 0.68);
        z-index: 0;
    }}

    /* ── Ensure content sits above the overlay ── */
    .block-container {{
        position: relative;
        z-index: 1;
        background: rgba(10, 20, 50, 0.55);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 16px;
        padding: 2rem 2.5rem !important;
        backdrop-filter: blur(8px);
        -webkit-backdrop-filter: blur(8px);
        box-shadow: 0 8px 40px rgba(0, 0, 0, 0.6);
        margin-top: 1.5rem !important;
    }}

    /* ── Typography ── */
    h1, h2, h3, h4, h5, label, .stMarkdown p {{
        color: #e8eaf6 !important;
        text-shadow: 0 1px 6px rgba(0,0,0,0.8);
    }}

    /* ── Metric cards ── */
    [data-testid="metric-container"] {{
        background: rgba(255, 255, 255, 0.07);
        border: 1px solid rgba(255, 255, 255, 0.15);
        border-radius: 10px;
        padding: 0.5rem 1rem;
    }}

    /* ── Caption ── */
    .stCaptionContainer, .stCaption {{
        color: rgba(200, 210, 240, 0.75) !important;
    }}

    /* ── Button ── */
    .stButton > button {{
        background: linear-gradient(135deg, #1a237e 0%, #283593 100%);
        color: #ffffff;
        border: 1px solid rgba(100, 120, 255, 0.4);
        border-radius: 8px;
        font-weight: 600;
        letter-spacing: 0.04em;
        transition: all 0.25s ease;
    }}
    .stButton > button:hover {{
        background: linear-gradient(135deg, #283593 0%, #3949ab 100%);
        border-color: rgba(130, 150, 255, 0.7);
        box-shadow: 0 0 18px rgba(80, 100, 255, 0.45);
        transform: translateY(-1px);
    }}

    /* ── Horizontal rule ── */
    hr {{
        border-color: rgba(255, 255, 255, 0.15) !important;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)
# ────────────────────────────────────────────────────────────────────────────


st.title("🚢 Titanic Survival Prediction System")
st.markdown("Enter passenger details below to predict survival probability.")
st.markdown("---")

model = joblib.load("model.pkl")

col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox("Passenger Class", [1, 2, 3])
    sex = st.selectbox("Gender", ["Male", "Female"])
    age = st.slider("Age", 1, 100, 25)
    sibsp = st.number_input("Siblings / Spouse Aboard", 0, 8, 0)

with col2:
    parch = st.number_input("Parents / Children Aboard", 0, 6, 0)
    fare = st.number_input("Ticket Fare (£)", 0.0, value=50.0, step=1.0)
    embarked = st.selectbox(
        "Port of Embarkation",
        ["Southampton", "Cherbourg", "Queenstown"]
    )

# Encode inputs
sex_enc    = 0 if sex == "Male" else 1
embarked_q = 1 if embarked == "Queenstown" else 0
embarked_s = 1 if embarked == "Southampton" else 0

data = [[pclass, sex_enc, age, sibsp, parch, fare, embarked_q, embarked_s]]

st.markdown("---")
if st.button("🔍 Predict Survival", use_container_width=True):

    result = model.predict(data)
    prob = model.predict_proba(data)

    survival_pct = round(prob[0][1] * 100, 2)
    death_pct = round(prob[0][0] * 100, 2)

    # Passenger Summary
    st.subheader("👤 Passenger Summary")

    st.write(f"""
    Class: {pclass}
    Gender: {sex}
    Age: {age}
    Fare: £{fare}
    Port: {embarked}
    """)

    # Prediction Result
    st.markdown("### 📊 Prediction Result")

    if result[0] == 1:
        st.success("✅ Passenger Survived!")
    else:
        st.error("❌ Passenger Did Not Survive")

    # Probabilities
    col_a, col_b = st.columns(2)

    col_a.metric("Survival Chance", f"{survival_pct}%")
    col_b.metric("Death Chance", f"{death_pct}%")

    

    st.progress(int(survival_pct))

    # Feature Importance
    st.markdown("---")
    st.subheader("🧠 Most Important Factors")

    st.write("""
    Gender, Fare, Passenger Class, Age
    """)

st.subheader("📊 Model Performance Dashboard")

col1, col2, col3 = st.columns(3)

def small_metric(col, label, value):
    col.markdown(
        f"""
        <div style="
            background: rgba(255,255,255,0.06);
            border: 1px solid rgba(255,255,255,0.12);
            border-radius: 10px;
            padding: 0.5rem 0.8rem;
            text-align: center;
        ">
            <div style="font-size: 1rem; color: rgba(200,210,240,0.7); margin-bottom: 2px;">{label}</div>
            <div style="font-size: 1.2rem; font-weight: 700; color: #e8eaf6;">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

small_metric(col1, "🎯 Accuracy",     "81.01%")
small_metric(col2, "🌲 Algorithm",    "Random Forest")
small_metric(col3, "📂 Dataset Size", "891 rows")

st.caption(
    "Developed by Alance Tanwar | Internship Project"
)
