import streamlit as st
import numpy as np
import pandas as pd
import joblib
import time
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, accuracy_score

# ==========================
# PAGE CONFIGURATION
# ==========================
st.set_page_config(
    page_title="Heart Disease Prediction Dashboard ❤️",
    page_icon="❤️",
    layout="wide"
)

# ==========================
# CUSTOM PAGE STYLE
# ==========================
st.markdown("""
    <style>
        body {
            background: linear-gradient(to right, #ffdde1, #ee9ca7);
        }
        .title {
            text-align: center;
            color: #b30000;
            font-size: 36px;
            font-weight: 700;
        }
        .subheader {
            text-align: center;
            font-size: 18px;
            color: #333;
            margin-bottom: 30px;
        }
        .stButton button {
            background-color: #ff4b4b;
            color: white;
            border-radius: 10px;
            height: 50px;
            width: 100%;
            font-size: 18px;
            font-weight: 600;
        }
        .stButton button:hover {
            background-color: #d63333;
        }
        .result-success {
            background-color: #d4edda;
            color: #155724;
            border-radius: 10px;
            padding: 15px;
            font-size: 18px;
        }
        .result-danger {
            background-color: #f8d7da;
            color: #721c24;
            border-radius: 10px;
            padding: 15px;
            font-size: 18px;
        }
    </style>
""", unsafe_allow_html=True)

# ==========================
# LOAD MODEL, SCALER & DATASET
# ==========================
model = joblib.load("model/heart_model.joblib")
scaler = joblib.load("model/scaler.joblib")
df = pd.read_csv("data/heart_cleveland_upload.csv")

# ==========================
# SIDEBAR MENU
# ==========================
menu = st.sidebar.radio("📁 Navigation", ["🏠 Home", "📊 Prediction", "📈 Dashboard", "ℹ️ About"])

# ==========================
# HOME PAGE
# ==========================
if menu == "🏠 Home":
    st.markdown("<h1 class='title'>❤️ Heart Disease Prediction System</h1>", unsafe_allow_html=True)
    st.markdown("<p class='subheader'>An AI-powered tool to predict heart disease risk</p>", unsafe_allow_html=True)
    st.image(
        "https://cdn.pixabay.com/photo/2016/12/04/17/52/heart-1885319_1280.png",
        use_container_width=True
    )
    st.write("""
    ---
    ### 🩺 Overview
    This web app uses **Logistic Regression** to predict the likelihood of a person having heart disease  
    based on medical parameters such as cholesterol, blood pressure, and more.

    📊 You can:
    - Explore prediction results
    - Visualize model accuracy & confusion matrix
    - Analyze dataset patterns

    ---
    **Navigate to “📊 Prediction”** to use the model or “📈 Dashboard” to view analytics.
    """)

# ==========================
# PREDICTION PAGE
# ==========================
elif menu == "📊 Prediction":
    st.markdown("<h1 class='title'>🔍 Heart Disease Prediction</h1>", unsafe_allow_html=True)
    st.markdown("<p class='subheader'>Enter the patient's medical details below</p>", unsafe_allow_html=True)

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input("Age", min_value=1, max_value=120, value=45)
            sex = st.selectbox("Sex (0 = Female, 1 = Male)", [0, 1])
            cp = st.selectbox("Chest Pain Type (0–3)", [0, 1, 2, 3])
            trestbps = st.number_input("Resting Blood Pressure", min_value=80, max_value=200, value=120)
            chol = st.number_input("Serum Cholesterol (mg/dl)", min_value=100, max_value=600, value=200)
            fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl (1=True, 0=False)", [0, 1])
            restecg = st.selectbox("Resting ECG (0–2)", [0, 1, 2])
        with col2:
            thalach = st.number_input("Max Heart Rate Achieved", min_value=60, max_value=220, value=150)
            exang = st.selectbox("Exercise Induced Angina (1=True, 0=False)", [0, 1])
            oldpeak = st.number_input("ST Depression", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
            slope = st.selectbox("Slope of Peak Exercise ST Segment (0–2)", [0, 1, 2])
            ca = st.selectbox("Major Vessels Colored by Fluoroscopy (0–4)", [0, 1, 2, 3, 4])
            thal = st.selectbox("Thalassemia (0=Normal, 1=Fixed, 2=Reversible)", [0, 1, 2])
        submit = st.form_submit_button("💡 Predict Heart Condition")

    if submit:
        with st.spinner("Analyzing data... 🔎"):
            time.sleep(2)
            input_data = np.array([[age, sex, cp, trestbps, chol, fbs, restecg,
                                    thalach, exang, oldpeak, slope, ca, thal]])
            input_scaled = scaler.transform(input_data)
            prediction = model.predict(input_scaled)
            probability = model.predict_proba(input_scaled)[0][1]
        st.progress(int(probability * 100))

        if prediction[0] == 1:
            st.markdown(
                f"<div class='result-danger'>💔 The person is <b>likely to have heart disease.</b><br>"
                f"Confidence: {probability * 100:.2f}%</div>",
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f"<div class='result-success'>💚 The person is <b>unlikely to have heart disease.</b><br>"
                f"Confidence: {(1 - probability) * 100:.2f}%</div>",
                unsafe_allow_html=True
            )

# ==========================
# DASHBOARD PAGE
# ==========================
elif menu == "📈 Dashboard":
    st.markdown("<h1 class='title'>📈 Model Analytics Dashboard</h1>", unsafe_allow_html=True)
    st.markdown("<p class='subheader'>Visual insights from the Heart Disease dataset and model performance</p>", unsafe_allow_html=True)

    # Correlation Heatmap
    st.subheader("🔗 Feature Correlation Heatmap")
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    sns.heatmap(df.corr(), annot=False, cmap="Reds", ax=ax1)
    st.pyplot(fig1)

    # Confusion Matrix Simulation
    st.subheader("🧮 Model Confusion Matrix")
    X = df.drop("condition", axis=1)
    y = df["condition"]
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    y_pred = model.predict(scaler.transform(X_test))
    cm = confusion_matrix(y_test, y_pred)
    acc = accuracy_score(y_test, y_pred)

    fig2, ax2 = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax2)
    ax2.set_xlabel("Predicted")
    ax2.set_ylabel("Actual")
    st.pyplot(fig2)

    # Accuracy Bar
    st.subheader("🎯 Model Accuracy")
    st.bar_chart({"Accuracy": [acc]})

    st.success(f"✅ Model Accuracy: {acc*100:.2f}%")

# ==========================
# ABOUT PAGE
# ==========================
elif menu == "ℹ️ About":
    st.markdown("<h1 class='title'>ℹ️ About This Project</h1>", unsafe_allow_html=True)
    st.write("""
    ---
    ### 📘 Project Summary
    - **Model Used:** Logistic Regression  
    - **Dataset:** Heart Disease Cleveland UCI (Kaggle)  
    - **Accuracy:** ~85–90%  
    - **Libraries Used:** pandas, numpy, scikit-learn, joblib, streamlit, seaborn, matplotlib  

    ### ⚙️ Workflow
    1. Load & preprocess dataset  
    2. Train logistic regression model  
    3. Save model using Joblib  
    4. Build interactive Streamlit web app  
    5. Add dashboard for visual insights  

    ---
    👨‍💻 Developed with ❤️ using Python & Streamlit
    """)
