import joblib
import pandas as pd
import streamlit as st
from pathlib import Path

FEATURES = ["pclass", "sex", "age", "fare"]   # same order as in training
MODEL_PATH = Path(__file__).parent / "model.joblib"
CLASS_NAMES = {1: "1st class", 2: "2nd class", 3: "3rd class"}


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.set_page_config(page_title="Titanic Survival Predictor")
st.title("Titanic Survival Predictor")
st.write("Choose the passenger details and press **Predict**.")

try:
    model = load_model()
except FileNotFoundError:
    st.error("The model file (model.joblib) is missing. Train the model and add the file.")
    st.stop()
except Exception:
    st.error("The model could not be loaded. Check that the package versions match the ones used in training.")
    st.stop()

pclass = st.selectbox("Ticket class", [1, 2, 3], index=2, format_func=CLASS_NAMES.get)
sex = st.radio("Sex", ["female", "male"], horizontal=True)
age = st.slider("Age (years)", min_value=1, max_value=80, value=28)
fare = st.slider("Fare paid (pounds)", min_value=0, max_value=512, value=15)

if st.button("Predict", type="primary"):
    try:
        row = pd.DataFrame([[pclass, int(sex == "female"), age, fare]], columns=FEATURES)
        chance = model.predict_proba(row)[0][1]
    except Exception:
        st.error("Could not make a prediction. Please check the inputs and try again.")
    else:
        st.metric("Estimated chance of survival", f"{chance:.0%}")
        st.progress(float(chance))
        st.write("Model prediction:", "**Survived**" if chance >= 0.5 else "**Did not survive**")

st.caption("Decision tree (max depth 4) trained on the historical Titanic passenger data. "
           "An educational example, not advice.")
