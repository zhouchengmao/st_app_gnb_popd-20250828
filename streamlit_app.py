import streamlit as st
import pandas as pd
from sklearn.naive_bayes import GaussianNB
import numpy as np
import joblib
import os

# Global flag for model loading control
flag = True


def check_invalid_input_val(val):
    """Check if input value is empty or invalid"""
    return val is None or str(val).strip() == "" or str(val).strip().lower().startswith("please")


def setup_ml_model():
    """Setup and return machine learning model, load from file first, otherwise retrain"""
    global flag
    if flag:
        try:
            model = joblib.load('gnb_model.pkl')
            # st.success("成功从文件中加载模型。")
            return model
        except FileNotFoundError:
            # st.warning("未找到模型文件，开始重新训练模型。")
            flag = False

    # Check if dataset files exist
    if not os.path.exists('pocd.csv'):
        st.error("Training dataset 'pocd.csv' does not exist, please ensure the file is in the correct path.")
        return None
    if not os.path.exists('pocd_t.csv'):
        st.error("Test dataset 'pocd_t.csv' does not exist, please ensure the file is in the correct path.")
        return None

    # Load training and test datasets
    train_data = pd.read_csv('pocd.csv')
    test_data = pd.read_csv('pocd_t.csv')

    # Extract features and target variable
    X_train = train_data.iloc[:, :-1]  # All columns except the last are features
    y_train = train_data.iloc[:, -1]  # Last column is target variable "Delirium"

    X_test = test_data.iloc[:, :-1]
    y_test = test_data.iloc[:, -1]

    # Create and train model
    model = GaussianNB()

    with st.spinner('Training model in progress...'):
        model.fit(X_train, y_train)

    # Evaluate model on test set
    y_pred = model.predict(X_test)
    accuracy = np.mean(y_pred == y_test)
    # st.success(f"模型在测试集上的准确率: {accuracy:.2%}")

    # Save model to file
    joblib.dump(model, 'gnb_model.pkl')
    # st.info("模型已保存到文件 gnb_model.pkl")

    return model


def render_ui(model):
    """Render user interface"""
    # Create four columns layout for better organization
    col1, col2, col3, col4 = st.columns(4)

    # Column 1: Basic patient information
    with col1:
        age = st.number_input("Age", min_value=0, format="%d", value=None, placeholder="Enter age")
        sex = st.number_input("Sex", min_value=0, format="%d", value=None, placeholder="Enter sex (0/1)")
        bmi = st.number_input("BMI", min_value=0.0, format="%f", value=None, placeholder="Enter BMI")
        asa = st.number_input("ASA", min_value=0, format="%d", value=None, placeholder="Enter ASA score")
        stage = st.number_input("Stage", min_value=0, format="%d", value=None, placeholder="Enter disease stage")

    # Column 2: Medical history and anesthesia
    with col2:
        epidural = st.number_input("Epidural anesthesia", min_value=0, format="%d", value=None, placeholder="Enter epidural anesthesia (0/1)")
        cerebrovascular = st.number_input("Cerebrovascular disease", min_value=0, format="%d", value=None, placeholder="Enter cerebrovascular disease (0/1)")
        psychiatric = st.number_input("Psychiatric disorder", min_value=0, format="%d", value=None, placeholder="Enter psychiatric disorder (0/1)")
        vc = st.number_input("VC", min_value=0.0, format="%f", value=None, placeholder="Enter vital capacity")
        fev1 = st.number_input("FEV1.0", min_value=0.0, format="%f", value=None, placeholder="Enter FEV1.0")

    # Column 3: Surgical parameters
    with col3:
        procedure_length = st.number_input("Length of procedure", min_value=0, format="%d", value=None, placeholder="Enter procedure length (min)")
        bleeding = st.number_input("Bleeding", min_value=0, format="%d", value=None, placeholder="Enter bleeding amount (ml)")
        infusion_volume = st.number_input("Intraoperative infusion volume", min_value=0, format="%d", value=None, placeholder="Enter infusion volume (ml)")
        total_protein = st.number_input("Preoperative Total protein", min_value=0.0, format="%f", value=None, placeholder="Enter total protein (g/L)")
        albumin = st.number_input("Preoperative Albumin", min_value=0.0, format="%f", value=None, placeholder="Enter albumin (g/L)")

    # Column 4: Laboratory values
    with col4:
        lymphocytes = st.number_input("Preoperative Lymphocytes", min_value=0.0, format="%f", value=None, placeholder="Enter lymphocytes (10^9/L)")
        pni = st.number_input("Preoperative PNI", min_value=0.0, format="%f", value=None, placeholder="Enter PNI score")
        sodium = st.number_input("Preoperative Sodium", min_value=0.0, format="%f", value=None, placeholder="Enter sodium (mmol/L)")
        potassium = st.number_input("Preoperative Potassium", min_value=0.0, format="%f", value=None, placeholder="Enter potassium (mmol/L)")
        glucose = st.number_input("Preoperative Glucose", min_value=0.0, format="%f", value=None, placeholder="Enter glucose (mmol/L)")

    # Additional row for remaining parameters
    col5, col6 = st.columns(2)
    
    with col5:
        hemoglobin = st.number_input("Preoperative Hemoglobin", min_value=0.0, format="%f", value=None, placeholder="Enter hemoglobin (g/L)")
    
    with col6:
        mcv = st.number_input("Preoperative MCV", min_value=0.0, format="%f", value=None, placeholder="Enter MCV (fL)")
        crp = st.number_input("Preoperative CRP", min_value=0.0, format="%f", value=None, placeholder="Enter CRP (mg/L)")

    # Result area and button
    result_col, button_col = st.columns([3, 1])

    with result_col:
        result_placeholder = st.empty()

    # Prediction button
    if button_col.button("Calculate"):
        # Check if all inputs are valid
        inputs = [age, sex, bmi, asa, stage, epidural, cerebrovascular, psychiatric,
                 vc, fev1, procedure_length, bleeding, infusion_volume, total_protein,
                 albumin, lymphocytes, pni, sodium, potassium, glucose, hemoglobin, mcv, crp]

        for val in inputs:
            if check_invalid_input_val(val):
                st.warning("Please complete all input fields!")
                return

        # Prepare input data
        input_data = pd.DataFrame([{
            'Age': age,
            'Sex': sex,
            'BMI': bmi,
            'ASA': asa,
            'Stage': stage,
            'Epidural anesthesia': epidural,
            'Cerebrovascular disease': cerebrovascular,
            'Psychiatric disorder': psychiatric,
            'VC': vc,
            'FEV1.0': fev1,
            'Length of procedure': procedure_length,
            'Bleeding': bleeding,
            'Intraoperative infusion volume': infusion_volume,
            'Preoperative Total protein': total_protein,
            'Preoperative Albumin': albumin,
            'Preoperative Lymphocytes': lymphocytes,
            'Preoperative PNI': pni,
            'Preoperative Sodium': sodium,
            'Preoperative Potassium': potassium,
            'Preoperative Glucose': glucose,
            'Preoperative Hemoglobin': hemoglobin,
            'Preoperative MCV': mcv,
            'Preoperative CRP': crp
        }])

        # Make prediction
        if model is not None:
            prediction = model.predict(input_data)
            result_text = "Yes" if prediction[0] == 1 else "No"
            result_col.markdown(
                f"<div class='result-box'><h3>Prediction Result</h3><p>Postoperative delirium: <span class='result-value'>{result_text}</span></p></div>",
                unsafe_allow_html=True)
            st.markdown("""
            <style>
                .result-box {
                    background-color: #f0f2f6;
                    border-radius: 10px;
                    padding: 15px;
                    text-align: center;
                    margin-top: 10px;
                }
                .result-value {
                    color: #ff4b4b;
                    font-weight: bold;
                    font-size: 1.2em;
                }
            </style>
            """, unsafe_allow_html=True)
        else:
            st.error("Model not loaded correctly, please check dataset files.")


if __name__ == "__main__":
    # Setup page configuration
    # st.set_page_config(
    #     page_title="Postoperative Delirium Prediction",
    #     page_icon="🧠",
    #     layout="wide"
    # )

    # Application title
    st.title("Prediction of postoperative delirium after partial lung resection by artificial intelligence")
    st.markdown("Please enter the following information and click 'Calculate' to get the prediction.")

    # Setup model
    model = setup_ml_model()

    # Render user interface
    if model is not None:
        render_ui(model)