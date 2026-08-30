# 🎓 AI Student Performance Analyzer

A complete Data Science project built with Python, Scikit-learn and Streamlit.

## Features
- Student performance dashboard
- Final-score prediction using Random Forest Regression
- Academic success/risk classification using Random Forest
- Interactive Plotly charts
- CSV upload and download
- Personalized study recommendations
- Model evaluation metrics
- Local `.venv` and `.env` configuration
- GitHub + Streamlit deployment ready

## Run locally

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
streamlit run app.py
```

Open the local URL shown by Streamlit.

## Dataset columns

The CSV should contain:

- `student_id`
- `study_hours`
- `attendance`
- `previous_score`
- `assignment_score`
- `sleep_hours`
- `participation`
- `failures`
- `internet_access`
- `final_score`

## ML methodology

### Regression
Random Forest Regressor predicts the final score.

Metrics:
- MAE
- RMSE
- R²

### Classification
Random Forest Classifier predicts whether a student is likely to achieve at least 50%.

Metrics:
- Accuracy
- F1 score

## Deployment

Push the project to GitHub and deploy `app.py` with Streamlit Community Cloud.

Do not upload `.env` or `.venv`.

## Important limitation

This project is for educational and analytical purposes. Model predictions are estimates and should not be used as the sole basis for academic decisions.
