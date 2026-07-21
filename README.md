# Attrition IQ — Employee Attrition Predictor

A Streamlit app built on top of the trained models in this project (`lrc.pkl`, `dtree.pkl`,
`rfc.pkl`, `gbrt.pkl`, `Xg_model.pkl`) and the IBM HR Employee Attrition dataset.

## What it does

- **Predict Attrition** — fill in an employee's profile, pick a model, and get a live
  attrition-risk gauge plus the top factors driving that model's decision.
- **Workforce Insights** — interactive charts on the underlying dataset (attrition by
  department, overtime, job role, income, age).
- **Model Performance** — side-by-side accuracy/precision/recall/F1 and confusion matrices
  for all five trained models, pulled from the original training run.

## Run it locally

```bash
cd hr_attrition_predictor
pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL Streamlit prints (usually `http://localhost:8501`).

## Project structure

```
hr_attrition_predictor/
├── app.py                 # Streamlit app
├── requirements.txt
├── model/
│   ├── lrc.pkl             # Logistic Regression
│   ├── dtree.pkl           # Decision Tree
│   ├── rfc.pkl             # Random Forest
│   ├── gbrt.pkl            # Gradient Boosting
│   └── Xg_model.pkl        # XGBoost (requires the `xgboost` package)
└── data/
    └── WA_Fn-UseC_-HR-Employee-Attrition.csv
```

If `xgboost` isn't installed, the app still runs fine — it simply hides the XGBoost option
and shows a note about the missing dependency.
