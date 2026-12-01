import joblib
import streamlit as st
from pathlib import Path

from src.validators import validate_patient_input, to_dataframe
from src.recommendation_engine import get_recommendations
from src.llm_service import explain_prediction
from src import cache_service

MODELS_DIR = Path(__file__).parent / "models"


@st.cache_resource
def load_artifacts():
    preprocessor_path = MODELS_DIR / "preprocessor.pkl"
    model_path        = MODELS_DIR / "random_forest.joblib"
    if not preprocessor_path.exists() or not model_path.exists():
        st.error(
            "Model artifacts not found. Run `python -m src.train` to train the model first."
        )
        st.stop()
    preprocessor = joblib.load(preprocessor_path)
    model        = joblib.load(model_path)
    return preprocessor, model


st.set_page_config(page_title="HealthTrack AI", page_icon="🩺", layout="wide")

st.title("🩺 HealthTrack AI")
st.caption("Diabetes risk prediction with personalized health insights")

preprocessor, model = load_artifacts()

with st.sidebar:
    st.header("About")
    st.caption(
        "Built on BRFSS 2015 — 253,680 survey responses.\n\n"
        "Model: Random Forest (200 trees, class_weight='balanced').\n\n"
        "Chosen for highest recall on the diabetic class (~0.76), "
        "minimising missed positive cases."
    )

st.divider()

with st.form("patient_form"):
    col_l, col_r = st.columns(2)

    with col_l:
        st.subheader("Basic Metrics")
        bmi       = st.number_input("BMI", 10.0, 100.0, 25.0, step=0.1)
        ment_hlth = st.slider("Poor Mental Health Days (last 30 days)", 0, 30, 0)
        phys_hlth = st.slider("Poor Physical Health Days (last 30 days)", 0, 30, 0)
        gen_hlth  = st.select_slider(
            "General Health",
            options=[1, 2, 3, 4, 5],
            value=3,
            format_func=lambda x: {1: "Excellent", 2: "Very Good", 3: "Good", 4: "Fair", 5: "Poor"}[x],
        )

        st.subheader("Demographics")
        age       = st.selectbox("Age Group", list(range(1, 14)),
                                  format_func=lambda x: {
                                      1:"18–24",2:"25–29",3:"30–34",4:"35–39",5:"40–44",
                                      6:"45–49",7:"50–54",8:"55–59",9:"60–64",10:"65–69",
                                      11:"70–74",12:"75–79",13:"80+"}[x])
        sex       = st.radio("Sex", [0, 1], format_func=lambda x: "Female" if x == 0 else "Male", horizontal=True)
        education = st.selectbox("Education Level", list(range(1, 7)),
                                  format_func=lambda x: {
                                      1:"Never attended school",2:"Elementary",3:"Some high school",
                                      4:"High school graduate",5:"Some college",6:"College graduate"}[x])
        income    = st.selectbox("Household Income", list(range(1, 9)),
                                  format_func=lambda x: {
                                      1:"< $10k",2:"$10k–$15k",3:"$15k–$20k",4:"$20k–$25k",
                                      5:"$25k–$35k",6:"$35k–$50k",7:"$50k–$75k",8:"> $75k"}[x])

    with col_r:
        st.subheader("Medical History")
        high_bp   = st.toggle("High Blood Pressure")
        high_chol = st.toggle("High Cholesterol")
        chol_chk  = st.toggle("Cholesterol Checked in Last 5 Years")
        stroke    = st.toggle("Ever Had a Stroke")
        heart_dis = st.toggle("Heart Disease or Heart Attack")
        diff_walk = st.toggle("Difficulty Walking or Climbing Stairs")

        st.subheader("Lifestyle")
        smoker    = st.toggle("Smoker (100+ cigarettes in lifetime)")
        phys_act  = st.toggle("Physically Active in Last 30 Days")
        fruits    = st.toggle("Consume Fruit Daily")
        veggies   = st.toggle("Consume Vegetables Daily")
        hvy_alc   = st.toggle("Heavy Alcohol Consumption")

        st.subheader("Healthcare Access")
        any_hc    = st.toggle("Have Health Insurance / Coverage")
        no_doc    = st.toggle("Couldn't See Doctor Due to Cost")

    submitted = st.form_submit_button("Predict Diabetes Risk", use_container_width=True, type="primary")


if submitted:
    patient = {
        "BMI": bmi, "MentHlth": ment_hlth, "PhysHlth": phys_hlth,
        "HighBP": int(high_bp), "HighChol": int(high_chol), "CholCheck": int(chol_chk),
        "Smoker": int(smoker), "Stroke": int(stroke), "HeartDiseaseorAttack": int(heart_dis),
        "PhysActivity": int(phys_act), "Fruits": int(fruits), "Veggies": int(veggies),
        "HvyAlcoholConsump": int(hvy_alc), "AnyHealthcare": int(any_hc),
        "NoDocbcCost": int(no_doc), "DiffWalk": int(diff_walk), "Sex": sex,
        "GenHlth": gen_hlth, "Age": age, "Education": education, "Income": income,
    }

    errors = validate_patient_input(patient)
    if errors:
        for e in errors:
            st.error(e)
        st.stop()

    cached = cache_service.get(patient)
    if cached:
        st.toast("Loaded from cache", icon="⚡")
        result = cached
    else:
        X    = preprocessor.transform(to_dataframe(patient))
        prob = float(model.predict_proba(X)[0][1])
        pred = int(model.predict(X)[0])
        recommendations = get_recommendations(patient, prob)
        result = {"prob": prob, "pred": pred, "recommendations": recommendations}
        cache_service.set(patient, result)

    prob            = result["prob"]
    pred            = result["pred"]
    recommendations = result["recommendations"]

    st.divider()
    st.subheader("Prediction Result")

    r1, r2, r3 = st.columns(3)
    r1.metric("Risk Probability", f"{prob:.1%}")
    r2.metric("Prediction", "⚠️ High Risk" if pred == 1 else "✅ Low Risk")
    r3.metric("Cache Entries", cache_service.size())

    st.progress(prob, text=f"Diabetes Risk Score: {prob:.1%}")

    if pred == 1:
        st.error("This patient shows a **high risk** of diabetes. Please review the recommendations below and consider further clinical evaluation.")
    else:
        st.success("This patient shows a **low risk** of diabetes based on the provided indicators.")

    st.divider()
    st.subheader("💡 Personalized Recommendations")
    for tip in recommendations:
        st.markdown(f"- {tip}")

    st.divider()
    st.subheader("🤖 AI Health Explanation")
    with st.spinner("Generating explanation..."):
        explanation = explain_prediction(patient, prob, recommendations)
    st.info(explanation)
