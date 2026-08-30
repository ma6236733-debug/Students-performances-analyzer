import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from src.data_processing import prepare_data
from src.model import train_models, evaluate_models, predict_student

load_dotenv()

APP_NAME = os.getenv("APP_NAME", "AI Student Performance Analyzer")
DATA_PATH = Path("data/students.csv")
SCORE_MODEL_PATH = Path("models/score_model.pkl")
RISK_MODEL_PATH = Path("models/risk_model.pkl")

st.set_page_config(page_title=APP_NAME, page_icon="🎓", layout="wide")

@st.cache_data
def load_data(path):
    return pd.read_csv(path)

@st.cache_resource
def load_models():
    if SCORE_MODEL_PATH.exists() and RISK_MODEL_PATH.exists():
        return joblib.load(SCORE_MODEL_PATH), joblib.load(RISK_MODEL_PATH)
    return None, None

def make_demo_data(n=600, seed=42):
    rng = np.random.default_rng(seed)
    study = np.clip(rng.normal(4.2, 1.7, n), 0.5, 9)
    attendance = np.clip(rng.normal(82, 12, n), 40, 100)
    previous = np.clip(rng.normal(68, 15, n), 25, 100)
    assignment = np.clip(rng.normal(78, 14, n), 30, 100)
    sleep = np.clip(rng.normal(7, 1.2, n), 4, 10)
    participation = np.clip(rng.normal(6.5, 2.0, n), 1, 10)
    failures = np.clip(rng.poisson(0.7, n), 0, 4)
    internet = rng.choice(["Yes", "No"], n, p=[0.85, 0.15])
    final = (
        18 + study * 4.5 + attendance * 0.18 + previous * 0.30
        + assignment * 0.14 + sleep * 1.2 + participation * 0.8
        - failures * 3 + rng.normal(0, 5, n)
    )
    final = np.clip(final, 0, 100)
    return pd.DataFrame({
        "student_id": [f"S{i:04d}" for i in range(1, n + 1)],
        "study_hours": np.round(study, 1),
        "attendance": np.round(attendance, 1),
        "previous_score": np.round(previous, 1),
        "assignment_score": np.round(assignment, 1),
        "sleep_hours": np.round(sleep, 1),
        "participation": np.round(participation, 1),
        "failures": failures,
        "internet_access": internet,
        "final_score": np.round(final, 1),
    })

if not DATA_PATH.exists():
    demo = make_demo_data()
    demo.to_csv(DATA_PATH, index=False)

df = load_data(DATA_PATH)

st.sidebar.title("🎓 Student AI")
page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Student Prediction", "Data Analysis", "Risk Analysis", "Dataset", "About"]
)

st.sidebar.caption("Educational project — predictions are estimates, not guarantees.")

if page == "Dashboard":
    st.title("🎓 AI Student Performance Analyzer")
    st.write("Machine-learning system for academic performance analysis and student risk identification.")

    prepared = prepare_data(df)
    metrics = {
        "Students": len(prepared),
        "Average Score": prepared["final_score"].mean(),
        "Average Attendance": prepared["attendance"].mean(),
        "At-Risk Students": int((prepared["final_score"] < 50).sum()),
    }

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Students", f"{metrics['Students']:,}")
    c2.metric("Average Score", f"{metrics['Average Score']:.1f}%")
    c3.metric("Avg Attendance", f"{metrics['Average Attendance']:.1f}%")
    c4.metric("At Risk", f"{metrics['At-Risk Students']:,}")

    st.subheader("📈 Score Distribution")
    fig = px.histogram(prepared, x="final_score", nbins=25, title="Final Score Distribution")
    fig.update_layout(xaxis_title="Final Score", yaxis_title="Number of Students")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("🔎 Key Insights")
    insights = [
        f"Average study time is {prepared['study_hours'].mean():.1f} hours/day.",
        f"Average attendance is {prepared['attendance'].mean():.1f}%.",
        f"{(prepared['final_score'] >= 70).mean()*100:.1f}% of students scored 70% or above.",
    ]
    for x in insights:
        st.write("• " + x)

elif page == "Student Prediction":
    st.title("🔮 Individual Student Prediction")
    st.write("Enter student information and estimate final performance.")

    c1, c2 = st.columns(2)
    with c1:
        study_hours = st.slider("Study hours per day", 0.5, 10.0, 4.0, 0.5)
        attendance = st.slider("Attendance (%)", 40.0, 100.0, 80.0, 1.0)
        previous_score = st.slider("Previous exam score (%)", 20.0, 100.0, 65.0, 1.0)
        assignment_score = st.slider("Assignment completion (%)", 30.0, 100.0, 75.0, 1.0)
    with c2:
        sleep_hours = st.slider("Sleep hours per day", 4.0, 10.0, 7.0, 0.5)
        participation = st.slider("Class participation (1–10)", 1.0, 10.0, 6.0, 0.5)
        failures = st.number_input("Previous failures", 0, 5, 0)
        internet_access = st.selectbox("Internet access", ["Yes", "No"])

    if st.button("🚀 Predict Performance", type="primary", use_container_width=True):
        score_model, risk_model = load_models()
        if score_model is None:
            with st.spinner("Training models..."):
                score_model, risk_model = train_models(df)
        result = predict_student(
            score_model, risk_model, study_hours, attendance, previous_score,
            assignment_score, sleep_hours, participation, failures, internet_access
        )

        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted Score", f"{result['score']:.1f}%")
        c2.metric("Success Probability", f"{result['success_probability']:.1f}%")
        c3.metric("Risk Level", result["risk"])

        if result["risk"] == "LOW":
            st.success("🟢 LOW RISK — current academic profile looks strong.")
        elif result["risk"] == "MEDIUM":
            st.warning("🟡 MEDIUM RISK — improvement in one or more areas is recommended.")
        else:
            st.error("🔴 HIGH RISK — the student may need additional academic support.")

        st.subheader("💡 Personalized Recommendations")
        recs = []
        if study_hours < 3:
            recs.append("Increase focused study time toward at least 3–4 hours/day.")
        if attendance < 75:
            recs.append("Improve attendance; regular class participation can support learning.")
        if previous_score < 60:
            recs.append("Review weak topics from previous assessments.")
        if assignment_score < 70:
            recs.append("Complete assignments consistently and review feedback.")
        if sleep_hours < 6:
            recs.append("Maintain a healthier and more consistent sleep routine.")
        if participation < 5:
            recs.append("Participate more actively in class discussions and practice sessions.")
        if not recs:
            recs.append("Maintain the current routine and focus on revision and advanced practice.")
        for r in recs:
            st.write("• " + r)

elif page == "Data Analysis":
    st.title("📊 Exploratory Data Analysis")
    prepared = prepare_data(df)

    x = st.selectbox("Choose a feature", ["study_hours", "attendance", "previous_score", "assignment_score", "sleep_hours", "participation", "failures"])
    fig = px.scatter(prepared, x=x, y="final_score", trendline="ols",
                     title=f"{x.replace('_', ' ').title()} vs Final Score")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Correlation Matrix")
    corr_cols = ["study_hours", "attendance", "previous_score", "assignment_score", "sleep_hours", "participation", "failures", "final_score"]
    corr = prepared[corr_cols].corr()
    fig2 = px.imshow(corr, text_auto=".2f", aspect="auto", title="Feature Correlations")
    st.plotly_chart(fig2, use_container_width=True)

elif page == "Risk Analysis":
    st.title("⚠️ Academic Risk Analysis")
    prepared = prepare_data(df)
    prepared["risk"] = pd.cut(
        prepared["final_score"],
        bins=[-np.inf, 50, 70, np.inf],
        labels=["HIGH", "MEDIUM", "LOW"]
    )
    counts = prepared["risk"].value_counts().reindex(["HIGH", "MEDIUM", "LOW"]).fillna(0)

    c1, c2, c3 = st.columns(3)
    c1.metric("🔴 High Risk", int(counts["HIGH"]))
    c2.metric("🟡 Medium Risk", int(counts["MEDIUM"]))
    c3.metric("🟢 Low Risk", int(counts["LOW"]))

    fig = px.bar(counts.reset_index(), x="risk", y="count", title="Students by Risk Level")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Students Requiring Attention")
    risk_df = prepared[prepared["risk"].isin(["HIGH", "MEDIUM"])].sort_values("final_score")
    st.dataframe(risk_df[["student_id", "study_hours", "attendance", "previous_score", "final_score", "risk"]].head(50),
                 use_container_width=True)

elif page == "Dataset":
    st.title("📋 Dataset")
    st.write("Upload a CSV with the same feature names to analyze a different student dataset.")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded:
        try:
            new_df = pd.read_csv(uploaded)
            st.success(f"Loaded {len(new_df):,} rows.")
            st.dataframe(new_df.head(100), use_container_width=True)
            st.download_button("⬇️ Download Current Dataset", new_df.to_csv(index=False), "students.csv", "text/csv")
        except Exception as e:
            st.error(f"Could not read the file: {e}")
    else:
        st.dataframe(df.head(100), use_container_width=True)
        st.download_button("⬇️ Download Demo Dataset", df.to_csv(index=False), "students.csv", "text/csv")

elif page == "About":
    st.title("ℹ️ About the Project")
    st.markdown("""
### AI-Based Student Performance Analysis and Academic Success Prediction System

**Goal:** Use historical academic data and machine learning to estimate student performance and identify potential academic risk.

**Workflow:**
1. Data collection / CSV upload
2. Data cleaning
3. Feature engineering
4. Random Forest regression for score estimation
5. Random Forest classification for success/risk
6. Model evaluation
7. Interactive Streamlit visualization
8. Cloud deployment

**Important:** This is an educational Data Science project. Predictions are statistical estimates and should not be used as the sole basis for academic decisions.
""")

    st.subheader("Technology Stack")
    st.write("Python • Pandas • NumPy • Scikit-learn • Plotly • Streamlit • Joblib • python-dotenv • VS Code • GitHub")
