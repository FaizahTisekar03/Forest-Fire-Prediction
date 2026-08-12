import streamlit as st
import pandas as pd
import joblib

# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Forest Fire Prediction",
    page_icon="🔥",
    layout="wide"
)

# ==========================================================
# CUSTOM CSS
# ==========================================================

st.markdown("""
<style>

.main {
    background-color: #f5f7fa;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.hero {
    background: linear-gradient(135deg, #12372A, #436850);
    padding: 35px;
    border-radius: 20px;
    color: white;
    text-align: center;
    margin-bottom: 30px;
}

.hero h1 {
    font-size: 42px;
    margin-bottom: 10px;
}

.hero p {
    font-size: 18px;
    margin-top: 5px;
}

.card {
    background-color: white;
    padding: 25px;
    border-radius: 16px;
    box-shadow: 0px 4px 15px rgba(0,0,0,0.08);
    margin-bottom: 20px;
}

.result-fire {
    background-color: #ffe5e5;
    border-left: 7px solid #d32f2f;
    padding: 25px;
    border-radius: 12px;
    text-align: center;
}

.result-safe {
    background-color: #e8f5e9;
    border-left: 7px solid #2e7d32;
    padding: 25px;
    border-radius: 12px;
    text-align: center;
}

.result-title {
    font-size: 30px;
    font-weight: bold;
}

.info-box {
    background-color: #eef5f0;
    padding: 18px;
    border-radius: 12px;
    margin-top: 15px;
}

.footer {
    text-align: center;
    color: #777;
    padding: 25px;
    margin-top: 30px;
}

</style>
""", unsafe_allow_html=True)

# ==========================================================
# LOAD MODEL
# ==========================================================

try:
    model = joblib.load("forest_fire_model.pkl")
except Exception as e:
    st.error("Model file could not be loaded.")
    st.stop()

# ==========================================================
# HEADER
# ==========================================================

st.markdown("""
<div class="hero">

<h1>🔥 Forest Fire Prediction</h1>

<p>
Random Forest Machine Learning System
</p>

<p>
Predict the possibility of a forest fire using environmental conditions
</p>

</div>
""", unsafe_allow_html=True)

# ==========================================================
# INTRODUCTION
# ==========================================================

st.markdown("""
<div class="card">

<h2>🌲 Forest Fire Risk Assessment</h2>

<p>
Enter the current environmental conditions below. 
The trained Random Forest model will analyze the values and predict 
whether a forest fire is likely to occur.
</p>

</div>
""", unsafe_allow_html=True)

# ==========================================================
# INPUT SECTION
# ==========================================================

st.markdown("## 🌡️ Environmental Conditions")

col1, col2 = st.columns(2)

with col1:

    temperature = st.number_input(
        "🌡️ Temperature",
        min_value=0,
        max_value=60,
        value=38,
        step=1
    )

    humidity = st.number_input(
        "💧 Humidity",
        min_value=0,
        max_value=100,
        value=25,
        step=1
    )

with col2:

    wind = st.number_input(
        "💨 Wind Speed",
        min_value=0,
        max_value=100,
        value=18,
        step=1
    )

    rain = st.number_input(
        "🌧️ Rainfall",
        min_value=0,
        max_value=500,
        value=0,
        step=1
    )

# ==========================================================
# INPUT SUMMARY
# ==========================================================

st.markdown("### 📋 Input Summary")

input_data = pd.DataFrame({
    "Temperature": [temperature],
    "Humidity": [humidity],
    "Wind": [wind],
    "Rain": [rain]
})

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.metric("🌡️ Temperature", f"{temperature}")

with c2:
    st.metric("💧 Humidity", f"{humidity}%")

with c3:
    st.metric("💨 Wind", f"{wind}")

with c4:
    st.metric("🌧️ Rain", f"{rain}")

# ==========================================================
# PREDICTION BUTTON
# ==========================================================

st.markdown("")

predict_button = st.button(
    "🔥 Predict Forest Fire",
    use_container_width=True
)

# ==========================================================
# PREDICTION
# ==========================================================

if predict_button:

    try:

        prediction = model.predict(input_data)

        result = prediction[0]

        # Handle numeric prediction
        if result == 1:
            result_text = "Yes"
        elif result == 0:
            result_text = "No"
        else:
            result_text = str(result)

        st.markdown("---")

        st.markdown("## 🎯 Prediction Result")

        if result_text.lower() == "yes":

            st.markdown("""
            <div class="result-fire">

            <div class="result-title">
            🔥 FOREST FIRE DETECTED
            </div>

            <p>
            The model predicts that a forest fire is likely
            under the given environmental conditions.
            </p>

            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown("""
            <div class="result-safe">

            <div class="result-title">
            🌳 NO FOREST FIRE
            </div>

            <p>
            The model predicts that a forest fire is unlikely
            under the given environmental conditions.
            </p>

            </div>
            """, unsafe_allow_html=True)

        # ==================================================
        # CONFIDENCE
        # ==================================================

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(input_data)[0]

            confidence = max(probabilities) * 100

            st.markdown("### 📊 Prediction Confidence")

            st.progress(int(confidence))

            st.write(
                f"Model Confidence: **{confidence:.2f}%**"
            )

        # ==================================================
        # INPUT DETAILS
        # ==================================================

        st.markdown("### 📌 Conditions Used for Prediction")

        st.dataframe(
            input_data,
            use_container_width=True,
            hide_index=True
        )

    except Exception as e:

        st.error(
            f"Prediction could not be completed: {str(e)}"
        )

# ==========================================================
# INFORMATION SECTION
# ==========================================================

st.markdown("---")

st.markdown("## 🤖 About the Model")

info1, info2, info3 = st.columns(3)

with info1:

    st.markdown("""
    <div class="info-box">

    <h4>🌲 Algorithm</h4>

    <p>
    Random Forest Classifier
    </p>

    </div>
    """, unsafe_allow_html=True)

with info2:

    st.markdown("""
    <div class="info-box">

    <h4>📊 Features</h4>

    <p>
    Temperature, Humidity, Wind and Rain
    </p>

    </div>
    """, unsafe_allow_html=True)

with info3:

    st.markdown("""
    <div class="info-box">

    <h4>🎯 Target</h4>

    <p>
    Forest Fire: Yes / No
    </p>

    </div>
    """, unsafe_allow_html=True)

# ==========================================================
# FOOTER
# ==========================================================

st.markdown("""
<div class="footer">

<p>
🔥 Forest Fire Prediction System
</p>

<p>
Built using Python • Pandas • Scikit-learn • Random Forest • Streamlit
</p>

</div>
""", unsafe_allow_html=True)