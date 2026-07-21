# 🧭 Attrition IQ — Employee Attrition Predictor

An HR analytics console that predicts whether an employee is likely to leave, explains *why*, and
benchmarks five different machine learning models side by side — all built on IBM's classic HR
Employee Attrition dataset.

**🔗 Live app:** https://7qesx33wxjedceroqdtpzs.streamlit.app/

## What It Does

- **🔮 Predict Attrition** — fill in an employee's demographic, job, compensation, and
  satisfaction details, pick a model, and get a live attrition-risk gauge plus the top factors
  driving that specific prediction (feature importance for tree models, log-odds contribution for
  Logistic Regression).
- **📊 Workforce Insights** — interactive charts over the underlying dataset: attrition by
  department, overtime status, job role, age distribution, and income.
- **🏆 Model Performance** — accuracy / precision / recall / F1 and confusion matrices for all five
  trained models on a shared 20% held-out test split.
- **ℹ️ About** — context on the dataset and how to interpret a prediction.

## Models Compared

| Model | Notes |
|---|---|
| Logistic Regression | Interpretable, linear log-odds contributions |
| Decision Tree | Simple, high variance |
| Random Forest | Best balance of precision/recall |
| Gradient Boosting | Strong precision, lower recall |
| XGBoost | Best recall among tree models |

Because attrition is a rare event (~16% of employees leave), the app deliberately surfaces
**recall and F1**, not just accuracy — a model that predicts "stays" for everyone would otherwise
look deceptively strong.

## Tech Stack

- **Frontend:** Streamlit (custom dark/teal theme)
- **Modeling:** scikit-learn, XGBoost
- **Visualization:** Plotly (gauges, bar charts, histograms, confusion matrices)
- **Data:** Pandas

## Project Structure

```
employees-churn-/
├── app.py                  # Streamlit app — 4 tabs
├── model/
│   ├── lrc.pkl               # Logistic Regression
│   ├── dtree.pkl             # Decision Tree
│   ├── rfc.pkl                # Random Forest
│   ├── gbrt.pkl                # Gradient Boosting
│   └── Xg_model.pkl            # XGBoost
├── data/
│   └── WA_Fn-UseC_-HR-Employee-Attrition.csv
└── requirements.txt
```

## Getting Started

```bash
git clone https://github.com/turningpoint0125-rgb/employees-churn-.git
cd employees-churn-
pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL Streamlit prints (usually `http://localhost:8501`).

> If `xgboost` isn't installed, the app still runs — it simply hides the XGBoost option and shows
> a note about the missing dependency.

## Disclaimer

This is an educational project trained on a public sample dataset. Predictions are illustrative
and shouldn't be used as the sole basis for real HR decisions.
