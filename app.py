import streamlit as st
import pandas as pd
import numpy as np
import pickle
from pathlib import Path

st.set_page_config(page_title="Credit Card Approval Predictor", page_icon="💳", layout="wide")

# ---------- Load the saved model (looks next to app.py first, then in the notebook folder) ----------
FOLDERS = [Path(__file__).parent, Path(r"C:\Users\DELL\machine learning")]

def find_file(name):
    for folder in FOLDERS:
        if (folder / name).exists():
            return folder / name
    st.error(f"Could not find {name}. Run the notebook's save step again and keep it next to app.py.")
    st.stop()

model = pickle.load(open(find_file("model.pkl"), "rb"))
columns = pickle.load(open(find_file("columns.pkl"), "rb"))

# ---------- Options used by the form (also used to build sample applicants) ----------
GENDERS = ["M", "F"]
YES_NO = ["Y", "N"]
EDUCATION = ["Secondary / secondary special", "Higher education", "Incomplete higher",
             "Lower secondary", "Academic degree"]
FAMILY = ["Married", "Single / not married", "Civil marriage", "Separated", "Widow"]
INCOME_TYPES = ["Working", "Commercial associate", "Pensioner", "State servant", "Student"]
OCCUPATIONS = ["Laborers", "Core staff", "Sales staff", "Managers", "Drivers", "High skill tech staff",
               "Accountants", "Medicine staff", "Security staff", "Cooking staff", "Cleaning staff",
               "Private service staff", "Secretaries", "Unknown"]
HOUSING = ["House / apartment", "With parents", "Municipal apartment", "Rented apartment",
           "Office apartment", "Co-op apartment"]


def to_model_input(applicant):
    """Convert text columns to 0/1 columns, exactly like during training."""
    return pd.get_dummies(applicant).reindex(columns=columns, fill_value=0)


@st.cache_resource
def get_cutoff():
    """
    The model gives high probabilities to most people (most customers are good).
    So we score 3000 typical sample applicants and set the cutoff so that the
    riskiest ~25% of them are rejected. This makes the result depend on the input.
    """
    rng = np.random.default_rng(42)
    n = 3000
    age = rng.integers(21, 66, n)
    children = rng.integers(0, 4, n)
    sample = pd.DataFrame({
        "CODE_GENDER": rng.choice(GENDERS, n),
        "FLAG_OWN_CAR": rng.choice(YES_NO, n),
        "FLAG_OWN_REALTY": rng.choice(YES_NO, n),
        "CNT_CHILDREN": children,
        "AMT_INCOME_TOTAL": rng.integers(30000, 400000, n),
        "NAME_INCOME_TYPE": rng.choice(INCOME_TYPES, n, p=[.5, .25, .12, .1, .03]),
        "NAME_EDUCATION_TYPE": rng.choice(EDUCATION, n, p=[.6, .25, .07, .07, .01]),
        "NAME_FAMILY_STATUS": rng.choice(FAMILY, n, p=[.6, .15, .1, .1, .05]),
        "NAME_HOUSING_TYPE": rng.choice(HOUSING, n, p=[.8, .05, .05, .05, .025, .025]),
        "FLAG_WORK_PHONE": rng.integers(0, 2, n),
        "FLAG_PHONE": rng.integers(0, 2, n),
        "FLAG_EMAIL": rng.integers(0, 2, n),
        "OCCUPATION_TYPE": rng.choice(OCCUPATIONS, n),
        "CNT_FAM_MEMBERS": children + rng.integers(1, 3, n),
        "age": age,
        "years_employed": np.minimum(rng.integers(0, 30, n), age - 18),
    })
    probs = model.predict_proba(to_model_input(sample))[:, 1]
    return float(np.percentile(probs, 45))


CUTOFF = get_cutoff()

# ---------- Header ----------
st.title("💳 Credit Card Approval Predictor")
st.write("Enter the applicant's details and click **Predict** to see whether "
         "the credit card application is likely to be approved.")

# ---------- Input form ----------
left, right = st.columns(2)

with left:
    st.subheader("👤 Personal Details")
    gender = st.selectbox("Gender", GENDERS)
    age = st.slider("Age (years)", 18, 70, 35)
    education = st.selectbox("Education", EDUCATION)
    family = st.selectbox("Family status", FAMILY)
    children = st.slider("Number of children", 0, 6, 0)
    family_members = st.slider("Family members", 1, 8, 2)

with right:
    st.subheader("💼 Financial Details")
    income = st.number_input("Yearly income", min_value=10000, max_value=2000000, value=180000, step=5000)
    income_type = st.selectbox("Income type", INCOME_TYPES)
    occupation = st.selectbox("Occupation", OCCUPATIONS)
    years_employed = st.slider("Years employed", 0, 40, 5)
    housing = st.selectbox("Housing type", HOUSING)
    own_car = st.selectbox("Owns a car?", YES_NO)
    own_realty = st.selectbox("Owns property?", YES_NO)

st.subheader("📞 Contact Details")
a, b, c = st.columns(3)
work_phone = a.selectbox("Has work phone?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
phone = b.selectbox("Has home phone?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
email = c.selectbox("Has email?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

# ---------- Predict ----------
if st.button("🔍 Predict", type="primary"):

    applicant = pd.DataFrame([{
        "CODE_GENDER": gender,
        "FLAG_OWN_CAR": own_car,
        "FLAG_OWN_REALTY": own_realty,
        "CNT_CHILDREN": children,
        "AMT_INCOME_TOTAL": income,
        "NAME_INCOME_TYPE": income_type,
        "NAME_EDUCATION_TYPE": education,
        "NAME_FAMILY_STATUS": family,
        "NAME_HOUSING_TYPE": housing,
        "FLAG_WORK_PHONE": work_phone,
        "FLAG_PHONE": phone,
        "FLAG_EMAIL": email,
        "OCCUPATION_TYPE": occupation,
        "CNT_FAM_MEMBERS": family_members,
        "age": age,
        "years_employed": years_employed,
    }])

    probability = model.predict_proba(to_model_input(applicant))[0][1]
    approved = probability >= CUTOFF

    st.divider()
    st.subheader("📋 Result")
    c1, c2 = st.columns(2)
    c1.metric("Approval score", f"{probability * 100:.1f}%")
    c2.metric("Decision", "Approved" if approved else "Rejected")
    st.progress(int(probability * 100))

    if approved:
        st.success("✅ This credit card application is likely to be APPROVED.")
    else:
        st.error("❌ This credit card application is likely to be REJECTED (risk score is too low).")

    st.subheader("🔎 What matters most for this model?")
    importance = pd.Series(model.feature_importances_, index=columns)
    importance = importance.sort_values(ascending=False).head(5)

    for name, value in importance.items():
        st.write(f"**{name}**: {value * 100:.1f}%")
        st.progress(float(value / importance.max()))
