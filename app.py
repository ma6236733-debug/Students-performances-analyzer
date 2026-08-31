import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

load_dotenv()

APP_NAME = os.getenv("APP_NAME", "AI Student Performance Analyzer")
DATA_PATH = Path("data/students.csv")

st.set_page_config(page_title=APP_NAME, page_icon="🎓", layout="wide")


# -----------------------------
# DATA
# -----------------------------
FEATURES = [
    "study_hours",
    "attendance",
    "previous_score",
    "assignment_score",
    "sleep_hours",
    "participation",
    "failures",
    "internet_access",
]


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
        18
        + study * 4.5
        + attendance * 0.18
        + previous * 0.30
        + assignment * 0.14
        + sleep * 1.2
        + participation * 0.8
        - failures * 3
        + rng.normal(0, 5, n)
    )

    final = np.clip(final, 0, 100)

    return pd.DataFrame({
        "student_id": [f"S{i:04d}" for i in range(1, n + 1)],
        "student_name": [f"Student {i:04d}" for i in range(1, n + 1)],
        "student_number": ["" for _ in range(n)],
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
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    make_demo_data().to_csv(DATA_PATH, index=False)


@st.cache_data
def load_data(path, modified_time):
    return pd.read_csv(path)


def get_data():
    return load_data(DATA_PATH, DATA_PATH.stat().st_mtime)


def prepare_data(data):
    data = data.copy()

    # Make older CSV files compatible with the new student information fields.
    if "student_name" not in data.columns:
        data["student_name"] = data["student_id"].astype(str).map(
            lambda x: f"Student {x}"
        )

    if "student_number" not in data.columns:
        data["student_number"] = ""

    for col in FEATURES:
        if col not in data.columns:
            if col == "internet_access":
                data[col] = "Yes"
            else:
                data[col] = 0

    if "final_score" not in data.columns:
        data["final_score"] = 0

    return data


df = prepare_data(get_data())


# -----------------------------
# MACHINE LEARNING
# -----------------------------
def grade_from_score(score):
    if score >= 85:
        return "A+"
    if score >= 80:
        return "A"
    if score >= 70:
        return "B"
    if score >= 60:
        return "C"
    if score >= 50:
        return "D"
    return "F"


def risk_from_score(score):
    if score < 50:
        return "HIGH"
    if score < 70:
        return "MEDIUM"
    return "LOW"


def train_models(data):
    data = prepare_data(data).copy()

    X = data[FEATURES].copy()
    y = pd.to_numeric(data["final_score"], errors="coerce").fillna(0)

    numeric_features = [x for x in FEATURES if x != "internet_access"]
    categorical_features = ["internet_access"]

    preprocessor = ColumnTransformer([
        ("num", "passthrough", numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ])

    regressor = Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=150,
            random_state=42,
            min_samples_leaf=2
        )),
    ])

    classifier = Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestClassifier(
            n_estimators=150,
            random_state=42,
            class_weight="balanced"
        )),
    ])

    regressor.fit(X, y)

    success = (y >= 50).astype(int)

    # A classifier needs both classes.
    if success.nunique() >= 2:
        classifier.fit(X, success)
    else:
        classifier = None

    return regressor, classifier


@st.cache_resource
def cached_models(data_for_training):
    # The dataframe is converted to a stable tuple so the cache changes
    # whenever the CSV data changes.
    data = pd.DataFrame(
        data_for_training,
        columns=FEATURES + ["final_score"]
    )
    return train_models(data)


def predict_student(data, study_hours, attendance, previous_score,
                    assignment_score, sleep_hours, participation,
                    failures, internet_access):

    train_data = data[FEATURES + ["final_score"]].copy()
    score_model, risk_model = cached_models(
        tuple(map(tuple, train_data.astype(str).values))
    )

    student = pd.DataFrame([{
        "study_hours": study_hours,
        "attendance": attendance,
        "previous_score": previous_score,
        "assignment_score": assignment_score,
        "sleep_hours": sleep_hours,
        "participation": participation,
        "failures": failures,
        "internet_access": internet_access,
    }])

    predicted_score = float(np.clip(score_model.predict(student)[0], 0, 100))

    if risk_model is not None:
        probability = float(risk_model.predict_proba(student)[0][1] * 100)
    else:
        probability = 100.0 if predicted_score >= 50 else 0.0

    return {
        "score": predicted_score,
        "grade": grade_from_score(predicted_score),
        "success_probability": probability,
        "risk": risk_from_score(predicted_score),
    }


# -----------------------------
# SIDEBAR
# -----------------------------
st.sidebar.title("🎓 Student AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "➕ Add Student",
        "Student Prediction",
        "Data Analysis",
        "Risk Analysis",
        "Dataset",
        "About",
    ],
)

st.sidebar.caption(
    "Educational project — predictions are estimates, not guarantees."
)


# -----------------------------
# DASHBOARD
# -----------------------------
if page == "Dashboard":
    st.title("🎓 AI Student Performance Analyzer")
    st.write(
        "Machine-learning system for academic performance analysis "
        "and student risk identification."
    )

    metrics = {
        "Students": len(df),
        "Average Score": df["final_score"].mean(),
        "Average Attendance": df["attendance"].mean(),
        "At-Risk Students": int((df["final_score"] < 50).sum()),
    }

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Students", f"{metrics['Students']:,}")
    c2.metric("Average Score", f"{metrics['Average Score']:.1f}%")
    c3.metric("Avg Attendance", f"{metrics['Average Attendance']:.1f}%")
    c4.metric("At Risk", f"{metrics['At-Risk Students']:,}")

    st.subheader("📈 Score Distribution")
    fig = px.histogram(
        df,
        x="final_score",
        nbins=25,
        title="Final Score Distribution",
    )
    fig.update_layout(
        xaxis_title="Final Score",
        yaxis_title="Number of Students",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("🔎 Key Insights")
    insights = [
        f"Average study time is {df['study_hours'].mean():.1f} hours/day.",
        f"Average attendance is {df['attendance'].mean():.1f}%.",
        f"{(df['final_score'] >= 70).mean() * 100:.1f}% "
        "of students scored 70% or above.",
    ]

    for item in insights:
        st.write("• " + item)

    st.subheader("👨‍🎓 Recent Students")
    display_cols = [
        "student_id",
        "student_name",
        "student_number",
        "final_score",
    ]
    recent = df[display_cols].tail(20).copy()
    recent["Grade"] = recent["final_score"].apply(grade_from_score)
    st.dataframe(recent, use_container_width=True)


# -----------------------------
# ADD STUDENT
# -----------------------------
elif page == "➕ Add Student":
    st.title("➕ Add New Student")
    st.write(
        "Enter the student's information and academic records. "
        "After saving, the Dashboard refreshes automatically."
    )

    with st.form("add_student_form"):
        c1, c2 = st.columns(2)

        with c1:
            student_id = st.text_input(
                "Student ID",
                placeholder="S0601"
            )
            student_name = st.text_input(
                "Student Name",
                placeholder="Muhammad Ali"
            )
            student_number = st.text_input(
                "Student Number",
                placeholder="03001234567"
            )
            study_hours = st.slider(
                "Study hours per day", 0.5, 10.0, 4.0, 0.5
            )
            attendance = st.slider(
                "Attendance (%)", 40.0, 100.0, 80.0, 1.0
            )
            previous_score = st.slider(
                "Previous exam score (%)", 20.0, 100.0, 65.0, 1.0
            )

        with c2:
            assignment_score = st.slider(
                "Assignment score (%)", 30.0, 100.0, 75.0, 1.0
            )
            sleep_hours = st.slider(
                "Sleep hours per day", 4.0, 10.0, 7.0, 0.5
            )
            participation = st.slider(
                "Class participation (1–10)", 1.0, 10.0, 6.0, 0.5
            )
            failures = st.number_input(
                "Previous failures", 0, 5, 0
            )
            internet_access = st.selectbox(
                "Internet access", ["Yes", "No"]
            )

        save_student = st.form_submit_button(
            "💾 Save Student & Refresh Dashboard",
            type="primary",
            use_container_width=True,
        )

    if save_student:
        student_id = student_id.strip()
        student_name = student_name.strip()
        student_number = student_number.strip()

        if not student_id or not student_name or not student_number:
            st.error(
                "Please enter Student ID, Student Name, and Student Number."
            )

        elif student_id in df["student_id"].astype(str).values:
            st.error(
                f"Student ID {student_id} already exists. "
                "Please use a unique ID."
            )

        else:
            # Estimate a target score for the newly entered record.
            # This target is used so the new record can immediately appear
            # in dashboard/risk analysis. The ML prediction page separately
            # performs model-based prediction.
            estimated_score = (
                18
                + study_hours * 4.5
                + attendance * 0.18
                + previous_score * 0.30
                + assignment_score * 0.14
                + sleep_hours * 1.2
                + participation * 0.8
                - failures * 3
            )
            estimated_score = float(np.clip(estimated_score, 0, 100))

            new_student = pd.DataFrame([{
                "student_id": student_id,
                "student_name": student_name,
                "student_number": student_number,
                "study_hours": round(study_hours, 1),
                "attendance": round(attendance, 1),
                "previous_score": round(previous_score, 1),
                "assignment_score": round(assignment_score, 1),
                "sleep_hours": round(sleep_hours, 1),
                "participation": round(participation, 1),
                "failures": int(failures),
                "internet_access": internet_access,
                "final_score": round(estimated_score, 1),
            }])

            updated_df = pd.concat(
                [df, new_student],
                ignore_index=True
            )

            DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
            updated_df.to_csv(DATA_PATH, index=False)

            # Invalidate cached data and ML models.
            load_data.clear()
            cached_models.clear()

            st.success(
                f"✅ {student_name} was added successfully."
            )

            # Full Streamlit rerun. Dashboard will read the updated CSV.
            st.rerun()


# -----------------------------
# STUDENT PREDICTION
# -----------------------------
elif page == "Student Prediction":
    st.title("🔮 Individual Student Prediction")
    st.write(
        "Enter student academic information and estimate "
        "final performance and grade."
    )

    c1, c2 = st.columns(2)

    with c1:
        study_hours = st.slider(
            "Study hours per day", 0.5, 10.0, 4.0, 0.5
        )
        attendance = st.slider(
            "Attendance (%)", 40.0, 100.0, 80.0, 1.0
        )
        previous_score = st.slider(
            "Previous exam score (%)", 20.0, 100.0, 65.0, 1.0
        )
        assignment_score = st.slider(
            "Assignment completion (%)", 30.0, 100.0, 75.0, 1.0
        )

    with c2:
        sleep_hours = st.slider(
            "Sleep hours per day", 4.0, 10.0, 7.0, 0.5
        )
        participation = st.slider(
            "Class participation (1–10)", 1.0, 10.0, 6.0, 0.5
        )
        failures = st.number_input(
            "Previous failures", 0, 5, 0
        )
        internet_access = st.selectbox(
            "Internet access", ["Yes", "No"]
        )

    if st.button(
        "🚀 Predict Performance",
        type="primary",
        use_container_width=True,
    ):
        result = predict_student(
            df,
            study_hours,
            attendance,
            previous_score,
            assignment_score,
            sleep_hours,
            participation,
            failures,
            internet_access,
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "Predicted Score",
            f"{result['score']:.1f}%"
        )
        c2.metric(
            "Predicted Grade",
            result["grade"]
        )
        c3.metric(
            "Success Probability",
            f"{result['success_probability']:.1f}%"
        )
        c4.metric(
            "Risk Level",
            result["risk"]
        )

        if result["risk"] == "LOW":
            st.success(
                "🟢 LOW RISK — current academic profile looks strong."
            )
        elif result["risk"] == "MEDIUM":
            st.warning(
                "🟡 MEDIUM RISK — improvement in one or more areas "
                "is recommended."
            )
        else:
            st.error(
                "🔴 HIGH RISK — the student may need additional "
                "academic support."
            )

        st.subheader("📄 Recommended / Required Documents")

        documents = [
            "Student ID / registration document",
            "Previous examination result or transcript",
        ]

        if attendance < 75:
            documents.append("Attendance record")

        if previous_score < 60:
            documents.append("Previous academic record for review")

        if assignment_score < 70:
            documents.append("Assignment / coursework record")

        if result["risk"] == "HIGH":
            documents.append(
                "Academic support or advisor recommendation document"
            )

        for document in documents:
            st.write("• " + document)

        st.subheader("💡 Personalized Recommendations")

        recs = []

        if study_hours < 3:
            recs.append(
                "Increase focused study time toward at least 3–4 hours/day."
            )
        if attendance < 75:
            recs.append(
                "Improve attendance; regular class participation "
                "can support learning."
            )
        if previous_score < 60:
            recs.append(
                "Review weak topics from previous assessments."
            )
        if assignment_score < 70:
            recs.append(
                "Complete assignments consistently and review feedback."
            )
        if sleep_hours < 6:
            recs.append(
                "Maintain a healthier and more consistent sleep routine."
            )
        if participation < 5:
            recs.append(
                "Participate more actively in class discussions "
                "and practice sessions."
            )

        if not recs:
            recs.append(
                "Maintain the current routine and focus on revision "
                "and advanced practice."
            )

        for recommendation in recs:
            st.write("• " + recommendation)


# -----------------------------
# DATA ANALYSIS
# -----------------------------
elif page == "Data Analysis":
    st.title("📊 Exploratory Data Analysis")

    x = st.selectbox(
        "Choose a feature",
        [
            "study_hours",
            "attendance",
            "previous_score",
            "assignment_score",
            "sleep_hours",
            "participation",
            "failures",
        ],
    )

    fig = px.scatter(
        df,
        x=x,
        y="final_score",
        hover_data=["student_name", "student_id"],
        title=f"{x.replace('_', ' ').title()} vs Final Score",
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Correlation Matrix")

    corr_cols = [
        "study_hours",
        "attendance",
        "previous_score",
        "assignment_score",
        "sleep_hours",
        "participation",
        "failures",
        "final_score",
    ]

    corr = df[corr_cols].corr()

    fig2 = px.imshow(
        corr,
        text_auto=".2f",
        aspect="auto",
        title="Feature Correlations",
    )

    st.plotly_chart(fig2, use_container_width=True)


# -----------------------------
# RISK ANALYSIS
# -----------------------------
elif page == "Risk Analysis":
    st.title("⚠️ Academic Risk Analysis")

    risk_df = df.copy()
    risk_df["risk"] = risk_df["final_score"].apply(risk_from_score)

    counts = (
        risk_df["risk"]
        .value_counts()
        .reindex(["HIGH", "MEDIUM", "LOW"])
        .fillna(0)
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("🔴 High Risk", int(counts["HIGH"]))
    c2.metric("🟡 Medium Risk", int(counts["MEDIUM"]))
    c3.metric("🟢 Low Risk", int(counts["LOW"]))

    fig = px.bar(
        counts.reset_index(),
        x="risk",
        y="count",
        title="Students by Risk Level",
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Students Requiring Attention")

    attention = risk_df[
        risk_df["risk"].isin(["HIGH", "MEDIUM"])
    ].sort_values("final_score")

    columns = [
        "student_id",
        "student_name",
        "student_number",
        "study_hours",
        "attendance",
        "previous_score",
        "final_score",
        "risk",
    ]

    st.dataframe(
        attention[columns].head(50),
        use_container_width=True,
    )


# -----------------------------
# DATASET
# -----------------------------
elif page == "Dataset":
    st.title("📋 Dataset")

    st.write(
        "Upload a CSV containing the academic feature columns "
        "to analyze another student dataset."
    )

    uploaded = st.file_uploader(
        "Upload CSV",
        type=["csv"]
    )

    if uploaded:
        try:
            new_df = pd.read_csv(uploaded)
            new_df = prepare_data(new_df)

            st.success(
                f"Loaded {len(new_df):,} rows."
            )

            st.dataframe(
                new_df.head(100),
                use_container_width=True
            )

            st.download_button(
                "⬇️ Download Current Dataset",
                new_df.to_csv(index=False),
                "students.csv",
                "text/csv",
            )

        except Exception as e:
            st.error(
                f"Could not read the file: {e}"
            )
    else:
        st.dataframe(
            df.head(100),
            use_container_width=True
        )

        st.download_button(
            "⬇️ Download Current Dataset",
            df.to_csv(index=False),
            "students.csv",
            "text/csv",
        )


# -----------------------------
# ABOUT
# -----------------------------
elif page == "About":
    st.title("ℹ️ About the Project")

    st.markdown("""
### Designed and Developed By: Muhammad Abubakar

### AI-Based Student Performance Analysis and Academic Success Prediction System

**Goal:** Use historical academic data and machine learning to estimate
student performance, predict grades, identify academic risk, and recommend
supporting academic documents.

**Workflow:**

1. Data collection / CSV upload
2. Student information and academic records
3. Data cleaning
4. Feature engineering
5. Random Forest regression for score estimation
6. Random Forest classification for success/risk
7. Grade prediction
8. Required-document recommendation
9. Interactive Streamlit visualization
10. Cloud deployment

**Important:** This is an educational Data Science project.
Predictions are statistical estimates and should not be used as the sole
basis for academic decisions.
""")

    st.subheader("Technology Stack")

    st.write(
        "Python • Pandas • NumPy • Scikit-learn • Plotly • "
        "Streamlit • python-dotenv • VS Code • GitHub"
    )
