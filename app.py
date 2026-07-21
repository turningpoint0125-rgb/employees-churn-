import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "model"
DATA_DIR = BASE_DIR / "data"

# --------------------------------------------------------------------------------------
# PAGE CONFIG + STYLE
# --------------------------------------------------------------------------------------
st.set_page_config(
    page_title="Attrition IQ | Employee Attrition Predictor",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    .stApp {
        background: radial-gradient(circle at 10% 0%, #101820 0%, #0b0f14 45%, #05070a 100%);
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f1720 0%, #0a0f16 100%);
        border-right: 1px solid rgba(255,255,255,0.06);
    }

    .hero {
        padding: 2rem 2.4rem;
        border-radius: 20px;
        background: linear-gradient(120deg, #17c3b2 0%, #1a936f 40%, #114b5f 100%);
        box-shadow: 0 20px 45px -18px rgba(23, 195, 178, 0.55);
        margin-bottom: 1.6rem;
    }
    .hero h1 {
        color: #f4fff9;
        font-size: 2.1rem;
        margin-bottom: 0.35rem;
        letter-spacing: -0.02em;
    }
    .hero p {
        color: #e4fbf3;
        font-size: 1.02rem;
        opacity: 0.92;
        margin: 0;
    }

    .glass-card {
        background: rgba(255,255,255,0.035);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 16px;
        padding: 1.3rem 1.5rem;
        backdrop-filter: blur(6px);
        margin-bottom: 1rem;
    }

    .metric-card {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 14px;
        padding: 1rem 1.1rem;
        text-align: center;
    }
    .metric-card .label {
        color: #9fb2c3;
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .metric-card .value {
        color: #f4fff9;
        font-size: 1.6rem;
        font-weight: 700;
        margin-top: 0.15rem;
    }

    .risk-pill {
        display: inline-block;
        padding: 0.35rem 0.9rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.95rem;
        letter-spacing: 0.02em;
    }

    h1, h2, h3, h4 { color: #f0f6f3; }
    p, li, span, label { color: #cfe0d8; }

    .stTabs [data-baseweb="tab-list"] { gap: 6px; }
    .stTabs [data-baseweb="tab"] {
        background-color: rgba(255,255,255,0.04);
        border-radius: 10px 10px 0 0;
        padding: 10px 18px;
        color: #cfe0d8;
    }
    .stTabs [aria-selected="true"] {
        background-color: rgba(23,195,178,0.18) !important;
        color: #ffffff !important;
        border-bottom: 2px solid #17c3b2;
    }

    div.stButton > button {
        background: linear-gradient(120deg, #17c3b2, #1a936f);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 1.4rem;
        font-weight: 600;
        letter-spacing: 0.02em;
        box-shadow: 0 10px 25px -10px rgba(23,195,178,0.6);
    }
    div.stButton > button:hover {
        filter: brightness(1.08);
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# --------------------------------------------------------------------------------------
# FEATURE SCHEMA (must match training column order exactly)
# --------------------------------------------------------------------------------------
FEATURE_ORDER = [
    "Age", "DailyRate", "DistanceFromHome", "Education", "EnvironmentSatisfaction",
    "HourlyRate", "JobInvolvement", "JobLevel", "JobSatisfaction", "MonthlyIncome",
    "MonthlyRate", "NumCompaniesWorked", "PercentSalaryHike", "PerformanceRating",
    "RelationshipSatisfaction", "StockOptionLevel", "TotalWorkingYears",
    "TrainingTimesLastYear", "WorkLifeBalance", "YearsAtCompany", "YearsInCurrentRole",
    "YearsSinceLastPromotion", "YearsWithCurrManager",
    "BusinessTravel_Non-Travel", "BusinessTravel_Travel_Frequently", "BusinessTravel_Travel_Rarely",
    "Department_Human Resources", "Department_Research & Development", "Department_Sales",
    "EducationField_Human Resources", "EducationField_Life Sciences", "EducationField_Marketing",
    "EducationField_Medical", "EducationField_Other", "EducationField_Technical Degree",
    "Gender_Female", "Gender_Male",
    "JobRole_Healthcare Representative", "JobRole_Human Resources", "JobRole_Laboratory Technician",
    "JobRole_Manager", "JobRole_Manufacturing Director", "JobRole_Research Director",
    "JobRole_Research Scientist", "JobRole_Sales Executive", "JobRole_Sales Representative",
    "MaritalStatus_Divorced", "MaritalStatus_Married", "MaritalStatus_Single",
    "OverTime_No", "OverTime_Yes",
]

MODEL_FILES = {
    "Random Forest": "rfc.pkl",
    "Gradient Boosting": "gbrt.pkl",
    "XGBoost": "Xg_model.pkl",
    "Decision Tree": "dtree.pkl",
    "Logistic Regression": "lrc.pkl",
}

# Metrics captured from the original training notebook (20% held-out test split, n=294)
MODEL_METRICS = {
    "Logistic Regression": dict(accuracy=0.8571, precision=1.0000, recall=0.0667, f1=0.1250, cm=[[249, 0], [42, 3]]),
    "Decision Tree":        dict(accuracy=0.7755, precision=0.2000, recall=0.1556, f1=0.1750, cm=[[221, 28], [38, 7]]),
    "Random Forest":        dict(accuracy=0.8503, precision=0.5161, recall=0.3556, f1=0.4211, cm=[[234, 15], [29, 16]]),
    "Gradient Boosting":    dict(accuracy=0.8605, precision=0.6250, recall=0.2222, f1=0.3279, cm=[[243, 6], [35, 10]]),
    "XGBoost":              dict(accuracy=0.8265, precision=0.4286, recall=0.4000, f1=0.4138, cm=[[225, 24], [27, 18]]),
}


@st.cache_resource(show_spinner=False)
def load_models():
    models = {}
    errors = {}
    for name, fname in MODEL_FILES.items():
        path = MODEL_DIR / fname
        try:
            with open(path, "rb") as f:
                models[name] = pickle.load(f)
        except ModuleNotFoundError as e:
            errors[name] = f"missing dependency ({e.name})"
        except Exception as e:
            errors[name] = str(e)
    return models, errors


@st.cache_data(show_spinner=False)
def load_dataset():
    df = pd.read_csv(DATA_DIR / "WA_Fn-UseC_-HR-Employee-Attrition.csv")
    return df


def build_feature_row(inputs: dict) -> pd.DataFrame:
    row = {col: 0 for col in FEATURE_ORDER}

    numeric_fields = [
        "Age", "DailyRate", "DistanceFromHome", "Education", "EnvironmentSatisfaction",
        "HourlyRate", "JobInvolvement", "JobLevel", "JobSatisfaction", "MonthlyIncome",
        "MonthlyRate", "NumCompaniesWorked", "PercentSalaryHike", "PerformanceRating",
        "RelationshipSatisfaction", "StockOptionLevel", "TotalWorkingYears",
        "TrainingTimesLastYear", "WorkLifeBalance", "YearsAtCompany", "YearsInCurrentRole",
        "YearsSinceLastPromotion", "YearsWithCurrManager",
    ]
    for f in numeric_fields:
        row[f] = inputs[f]

    row[f"BusinessTravel_{inputs['BusinessTravel']}"] = 1
    row[f"Department_{inputs['Department']}"] = 1
    row[f"EducationField_{inputs['EducationField']}"] = 1
    row[f"Gender_{inputs['Gender']}"] = 1
    row[f"JobRole_{inputs['JobRole']}"] = 1
    row[f"MaritalStatus_{inputs['MaritalStatus']}"] = 1
    row[f"OverTime_{inputs['OverTime']}"] = 1

    return pd.DataFrame([row], columns=FEATURE_ORDER)


def risk_band(prob: float):
    if prob < 0.30:
        return "Low Risk", "#1a936f", "rgba(26,147,111,0.18)"
    elif prob < 0.55:
        return "Moderate Risk", "#e0a72b", "rgba(224,167,43,0.18)"
    else:
        return "High Risk", "#e0432b", "rgba(224,67,43,0.18)"


def gauge_chart(prob: float, label: str, color: str):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob * 100,
        number={"suffix": "%", "font": {"size": 40, "color": "#f4fff9"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#cfe0d8", "tickwidth": 1},
            "bar": {"color": color, "thickness": 0.3},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 30], "color": "rgba(26,147,111,0.25)"},
                {"range": [30, 55], "color": "rgba(224,167,43,0.25)"},
                {"range": [55, 100], "color": "rgba(224,67,43,0.25)"},
            ],
        },
        title={"text": label, "font": {"size": 15, "color": "#cfe0d8"}},
    ))
    fig.update_layout(
        height=260,
        margin=dict(l=20, r=20, t=50, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#f4fff9"),
    )
    return fig


# --------------------------------------------------------------------------------------
# HERO
# --------------------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>🧭 Attrition IQ</h1>
        <p>An HR analytics console that predicts employee attrition risk, explains what drives it,
        and benchmarks five machine learning models trained on IBM's HR Employee Attrition dataset.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

models, model_errors = load_models()
df = load_dataset()

tab_predict, tab_insights, tab_models, tab_about = st.tabs(
    ["🔮 Predict Attrition", "📊 Workforce Insights", "🏆 Model Performance", "ℹ️ About"]
)

# --------------------------------------------------------------------------------------
# TAB 1 — PREDICT
# --------------------------------------------------------------------------------------
with tab_predict:
    left, right = st.columns([1.15, 1])

    with left:
        st.markdown("#### Employee Profile")
        with st.form("predict_form"):
            with st.expander("👤 Demographics", expanded=True):
                c1, c2, c3 = st.columns(3)
                age = c1.slider("Age", 18, 60, 34)
                gender = c2.selectbox("Gender", ["Male", "Female"])
                marital = c3.selectbox("Marital Status", ["Single", "Married", "Divorced"])
                distance = st.slider("Distance From Home (km)", 1, 29, 7)

            with st.expander("💼 Job Profile", expanded=True):
                c1, c2 = st.columns(2)
                department = c1.selectbox("Department", ["Research & Development", "Sales", "Human Resources"])
                job_role = c2.selectbox("Job Role", [
                    "Sales Executive", "Research Scientist", "Laboratory Technician",
                    "Manufacturing Director", "Healthcare Representative", "Manager",
                    "Sales Representative", "Research Director", "Human Resources",
                ])
                c1, c2, c3 = st.columns(3)
                job_level = c1.select_slider("Job Level", options=[1, 2, 3, 4, 5], value=2)
                business_travel = c2.selectbox("Business Travel", ["Travel_Rarely", "Travel_Frequently", "Non-Travel"])
                overtime = c3.selectbox("OverTime", ["No", "Yes"])
                edu_field = st.selectbox("Education Field", [
                    "Life Sciences", "Medical", "Marketing", "Technical Degree", "Human Resources", "Other",
                ])
                education = st.select_slider(
                    "Education Level", options=[1, 2, 3, 4, 5], value=3,
                    format_func=lambda x: {1: "Below College", 2: "College", 3: "Bachelor", 4: "Master", 5: "Doctor"}[x],
                )

            with st.expander("💰 Compensation & Tenure"):
                c1, c2 = st.columns(2)
                monthly_income = c1.number_input("Monthly Income ($)", 1000, 20000, 5000, step=100)
                daily_rate = c2.number_input("Daily Rate", 100, 1500, 800, step=10)
                c1, c2 = st.columns(2)
                hourly_rate = c1.slider("Hourly Rate", 30, 100, 65)
                monthly_rate = c2.number_input("Monthly Rate", 2000, 27000, 14000, step=100)
                c1, c2, c3 = st.columns(3)
                salary_hike = c1.slider("% Salary Hike (last review)", 11, 25, 14)
                stock_option = c2.select_slider("Stock Option Level", options=[0, 1, 2, 3], value=1)
                num_companies = c3.slider("Num. Companies Worked", 0, 9, 2)
                c1, c2, c3, c4 = st.columns(4)
                total_years = c1.slider("Total Working Years", 0, 40, 10)
                years_company = c2.slider("Years At Company", 0, 40, 5)
                years_role = c3.slider("Years In Current Role", 0, 18, 3)
                years_manager = c4.slider("Years With Curr. Manager", 0, 17, 3)
                years_promo = st.slider("Years Since Last Promotion", 0, 15, 1)
                training_times = st.slider("Training Times Last Year", 0, 6, 3)

            with st.expander("😊 Satisfaction & Engagement"):
                sat_labels = {1: "Low", 2: "Medium", 3: "High", 4: "Very High"}
                c1, c2 = st.columns(2)
                env_sat = c1.select_slider("Environment Satisfaction", options=[1, 2, 3, 4], value=3, format_func=lambda x: sat_labels[x])
                job_sat = c2.select_slider("Job Satisfaction", options=[1, 2, 3, 4], value=3, format_func=lambda x: sat_labels[x])
                c1, c2 = st.columns(2)
                rel_sat = c1.select_slider("Relationship Satisfaction", options=[1, 2, 3, 4], value=3, format_func=lambda x: sat_labels[x])
                job_inv = c2.select_slider("Job Involvement", options=[1, 2, 3, 4], value=3, format_func=lambda x: sat_labels[x])
                c1, c2 = st.columns(2)
                wlb = c1.select_slider("Work Life Balance", options=[1, 2, 3, 4], value=3, format_func=lambda x: {1: "Bad", 2: "Good", 3: "Better", 4: "Best"}[x])
                perf_rating = c2.select_slider("Performance Rating", options=[3, 4], value=3, format_func=lambda x: {3: "Excellent", 4: "Outstanding"}[x])

            available_models = [m for m in MODEL_FILES if m in models]
            model_choice = st.selectbox("Prediction Model", available_models, index=0 if available_models else None)

            submitted = st.form_submit_button("🔮 Predict Attrition Risk", use_container_width=True)

    with right:
        st.markdown("#### Prediction Result")
        if not available_models:
            st.error("No models could be loaded. Check the model files in /model.")
        elif not submitted:
            st.markdown(
                """
                <div class="glass-card">
                    <p>Fill in the employee profile on the left and click <b>Predict Attrition Risk</b>
                    to see the model's estimate, risk band, and the strongest drivers behind the score.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            inputs = dict(
                Age=age, DailyRate=daily_rate, DistanceFromHome=distance, Education=education,
                EnvironmentSatisfaction=env_sat, HourlyRate=hourly_rate, JobInvolvement=job_inv,
                JobLevel=job_level, JobSatisfaction=job_sat, MonthlyIncome=monthly_income,
                MonthlyRate=monthly_rate, NumCompaniesWorked=num_companies, PercentSalaryHike=salary_hike,
                PerformanceRating=perf_rating, RelationshipSatisfaction=rel_sat, StockOptionLevel=stock_option,
                TotalWorkingYears=total_years, TrainingTimesLastYear=training_times, WorkLifeBalance=wlb,
                YearsAtCompany=years_company, YearsInCurrentRole=years_role,
                YearsSinceLastPromotion=years_promo, YearsWithCurrManager=years_manager,
                BusinessTravel=business_travel, Department=department, EducationField=edu_field,
                Gender=gender, JobRole=job_role, MaritalStatus=marital, OverTime=overtime,
            )
            X = build_feature_row(inputs)
            model = models[model_choice]
            proba = model.predict_proba(X)[0]
            classes = list(model.classes_)
            prob_leave = float(proba[classes.index(1)]) if 1 in classes else float(proba[-1])

            label, color, bg = risk_band(prob_leave)

            st.plotly_chart(gauge_chart(prob_leave, f"{model_choice} · Attrition Probability", color), use_container_width=True)

            st.markdown(
                f"""
                <div class="glass-card" style="background:{bg}; text-align:center;">
                    <span class="risk-pill" style="background:{color}; color:#05070a;">{label}</span>
                    <p style="margin-top:0.6rem;">This employee has an estimated
                    <b>{prob_leave*100:.1f}%</b> probability of leaving, based on the
                    <b>{model_choice}</b> model.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Driving factors
            st.markdown("##### What's driving this model")
            if hasattr(model, "feature_importances_"):
                imp = pd.Series(model.feature_importances_, index=FEATURE_ORDER).sort_values(ascending=False).head(8)
                fig = px.bar(
                    imp[::-1], orientation="h",
                    labels={"value": "Importance", "index": ""},
                    color=imp[::-1].values, color_continuous_scale=["#114b5f", "#17c3b2"],
                )
                fig.update_layout(
                    showlegend=False, coloraxis_showscale=False, height=320,
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#cfe0d8"), margin=dict(l=10, r=10, t=10, b=10),
                )
                st.plotly_chart(fig, use_container_width=True)
                st.caption("Global feature importance for this model — the features it relies on most across all predictions.")
            elif hasattr(model, "coef_"):
                contrib = pd.Series(model.coef_[0] * X.iloc[0].values, index=FEATURE_ORDER)
                top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(8)[::-1]
                colors = ["#e0432b" if v > 0 else "#1a936f" for v in top.values]
                fig = go.Figure(go.Bar(x=top.values, y=top.index, orientation="h", marker_color=colors))
                fig.update_layout(
                    height=320, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#cfe0d8"), margin=dict(l=10, r=10, t=10, b=10),
                    xaxis_title="Contribution to log-odds of leaving",
                )
                st.plotly_chart(fig, use_container_width=True)
                st.caption("Red bars push this specific prediction toward attrition; green bars push against it.")

        if model_errors:
            with st.expander("⚠️ Some models did not load"):
                for name, err in model_errors.items():
                    st.write(f"**{name}**: {err}")
                st.caption("Install missing packages (see requirements.txt) and restart the app to enable them.")

# --------------------------------------------------------------------------------------
# TAB 2 — WORKFORCE INSIGHTS
# --------------------------------------------------------------------------------------
with tab_insights:
    total = len(df)
    left_count = (df["Attrition"] == "Yes").sum()
    rate = left_count / total * 100
    avg_income = df["MonthlyIncome"].mean()
    avg_tenure = df["YearsAtCompany"].mean()

    m1, m2, m3, m4 = st.columns(4)
    for col, label, value in zip(
        [m1, m2, m3, m4],
        ["Employees", "Attrition Rate", "Avg. Monthly Income", "Avg. Tenure (yrs)"],
        [f"{total:,}", f"{rate:.1f}%", f"${avg_income:,.0f}", f"{avg_tenure:.1f}"],
    ):
        col.markdown(f'<div class="metric-card"><div class="label">{label}</div><div class="value">{value}</div></div>', unsafe_allow_html=True)

    st.write("")
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("##### Attrition by Department")
        dep = df.groupby("Department")["Attrition"].apply(lambda s: (s == "Yes").mean() * 100).sort_values()
        fig = px.bar(dep, orientation="h", color=dep.values, color_continuous_scale=["#1a936f", "#e0432b"],
                     labels={"value": "Attrition Rate (%)", "Department": ""})
        fig.update_layout(showlegend=False, coloraxis_showscale=False, paper_bgcolor="rgba(0,0,0,0)",
                           plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#cfe0d8"), height=300,
                           margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown("##### Attrition by OverTime Status")
        ot = df.groupby("OverTime")["Attrition"].apply(lambda s: (s == "Yes").mean() * 100)
        fig = px.bar(ot, color=ot.index, color_discrete_sequence=["#1a936f", "#e0432b"],
                     labels={"value": "Attrition Rate (%)", "OverTime": ""})
        fig.update_layout(showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                           font=dict(color="#cfe0d8"), height=300, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st.markdown("##### Age Distribution by Attrition")
        fig = px.histogram(df, x="Age", color="Attrition", barmode="overlay", nbins=25,
                            color_discrete_map={"Yes": "#e0432b", "No": "#17c3b2"}, opacity=0.75)
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                           font=dict(color="#cfe0d8"), height=320, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with c4:
        st.markdown("##### Monthly Income by Attrition")
        fig = px.box(df, x="Attrition", y="MonthlyIncome", color="Attrition",
                     color_discrete_map={"Yes": "#e0432b", "No": "#17c3b2"})
        fig.update_layout(showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                           font=dict(color="#cfe0d8"), height=320, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("##### Attrition Rate by Job Role")
    role = df.groupby("JobRole")["Attrition"].apply(lambda s: (s == "Yes").mean() * 100).sort_values()
    fig = px.bar(role, orientation="h", color=role.values, color_continuous_scale=["#1a936f", "#e0432b"],
                 labels={"value": "Attrition Rate (%)", "JobRole": ""})
    fig.update_layout(showlegend=False, coloraxis_showscale=False, paper_bgcolor="rgba(0,0,0,0)",
                       plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#cfe0d8"), height=380,
                       margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------------------------------------------
# TAB 3 — MODEL PERFORMANCE
# --------------------------------------------------------------------------------------
with tab_models:
    st.markdown("##### Model Comparison (20% held-out test set, n = 294)")
    metrics_df = pd.DataFrame(MODEL_METRICS).T[["accuracy", "precision", "recall", "f1"]]
    metrics_df.columns = ["Accuracy", "Precision", "Recall", "F1 Score"]
    metrics_long = metrics_df.reset_index().melt(id_vars="index", var_name="Metric", value_name="Score")
    metrics_long.columns = ["Model", "Metric", "Score"]

    fig = px.bar(metrics_long, x="Model", y="Score", color="Metric", barmode="group",
                 color_discrete_sequence=["#17c3b2", "#1a936f", "#e0a72b", "#e0432b"])
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                       font=dict(color="#cfe0d8"), height=420, yaxis_tickformat=".0%",
                       margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        metrics_df.style.format("{:.1%}").background_gradient(cmap="Greens", axis=0),
        use_container_width=True,
    )

    st.caption(
        "Attrition is a rare-event problem (~16% of employees leave), so **recall** and **F1** matter "
        "more than raw accuracy here — a model that just predicts \"No\" for everyone still looks "
        "accurate. Random Forest and XGBoost trade a little precision for meaningfully better recall."
    )

    st.markdown("##### Confusion Matrices")
    model_names = list(MODEL_METRICS.keys())
    cols = st.columns(len(model_names))
    for col, name in zip(cols, model_names):
        cm = np.array(MODEL_METRICS[name]["cm"])
        fig = px.imshow(
            cm, text_auto=True, color_continuous_scale=["#0b0f14", "#17c3b2"],
            labels=dict(x="Predicted", y="Actual", color="Count"),
            x=["Stay", "Leave"], y=["Stay", "Leave"],
        )
        fig.update_layout(height=230, coloraxis_showscale=False, paper_bgcolor="rgba(0,0,0,0)",
                           font=dict(color="#cfe0d8", size=10), margin=dict(l=5, r=5, t=30, b=5),
                           title=dict(text=name, font=dict(size=12)))
        col.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------------------------------------------
# TAB 4 — ABOUT
# --------------------------------------------------------------------------------------
with tab_about:
    st.markdown(
        """
        <div class="glass-card">
        <h4>About Attrition IQ</h4>
        <p>This app is built on top of IBM's classic <b>HR Employee Attrition</b> dataset (1,470 employees, 35 raw features).
        Five classifiers were trained on the same one-hot encoded feature set — Logistic Regression, Decision Tree,
        Random Forest, Gradient Boosting, and XGBoost — so you can compare how each one reasons about the same employee.</p>
        <p><b>How to read a prediction:</b> the gauge shows the model's estimated probability that this employee leaves
        the company. Tree-based models show their global top drivers; Logistic Regression shows the actual
        per-employee contribution of each feature to the predicted log-odds.</p>
        <p><b>Tech stack:</b> Streamlit · scikit-learn · XGBoost · Plotly · Pandas</p>
        <p style="opacity:0.7; font-size:0.85rem;">Educational project — predictions are illustrative and should not
        be used as the sole basis for real HR decisions.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )