import numpy as np
import pandas as pd
import pickle
import streamlit as st
import matplotlib.pyplot as plt

loaded_model = pickle.load(open('diabetes_model.sav', 'rb'))


# ---------------------------
# 🔍 Prediction Function
# ---------------------------
def diabete_data_prediction(weight, height, blood_glucose,
                            physical_activity, diet, medication_adherence,
                            sleep_hours, hydration_level, stress_level, bmi):
    """
    Predicts diabetes risk and returns prediction with risk score.
    """

    # ✅ Feature order must match training
    feature_order = [
        'weight', 'height', 'blood_glucose', 'physical_activity',
        'diet', 'medication_adherence', 'sleep_hours', 'hydration_level',
        'stress_level', 'bmi'
    ]

    # ✅ Create DataFrame for prediction
    new_data = pd.DataFrame([{
        'weight': weight,
        'height': height,
        'blood_glucose': blood_glucose,
        'physical_activity': physical_activity,
        'diet': diet,
        'medication_adherence': medication_adherence,
        'sleep_hours': sleep_hours,
        'hydration_level': hydration_level,
        'stress_level': stress_level,
        'bmi': bmi
    }])

    new_data = new_data[feature_order]

    # ✅ Predict
    predicted_diabete = loaded_model.predict(new_data)
    new_data['risk_score'] = predicted_diabete
    new_data['diabetes_prediction'] = new_data['risk_score'].apply(
        lambda x: 'Diabetes' if x > 61 else 'No Diabetes'
    )

    return new_data


# ---------------------------
# 🩺 Streamlit User Interface
# ---------------------------
def main():
    st.title("🩺 Diabetes Prediction App")
    st.write("Enter patient details below to predict the likelihood of diabetes.")

    # --- Input fields ---
    weight = st.number_input("Weight (kg)", 0.0, 300.0, 77.0)
    height = st.number_input("Height (cm)", 0.0, 250.0, 170.0)
    blood_glucose = st.number_input("Blood Glucose (mg/dL)", 0.0, 500.0, 120.0)
    physical_activity = st.number_input("Physical Activity (0=No, 1=Yes)", 0, 1, 0)
    diet = st.number_input("Diet (0=Unhealthy, 1=Healthy)", 0, 1, 1)
    medication_adherence = st.number_input("Medication Adherence (0=No, 1=Yes)", 0, 1, 1)
    sleep_hours = st.number_input("Sleep Hours", 0.0, 24.0, 6.0)
    hydration_level = st.number_input("Hydration Level (0=Low, 1=Good)", 0, 1, 1)
    stress_level = st.number_input("Stress Level (1–10)", 1, 10, 3)
    bmi = st.number_input("BMI", 0.0, 60.0, 25.0)

    # --- Prediction button ---
    if st.button("🔮 Predict Diabetes"):
        prediction_df = diabete_data_prediction(
            weight, height, blood_glucose,
            physical_activity, diet, medication_adherence,
            sleep_hours, hydration_level, stress_level, bmi
        )

        result = prediction_df['diabetes_prediction'][0]
        score = prediction_df['risk_score'][0]

        if result == 'Diabetes':
            st.error(f"🚨 Predicted: **Diabetes** (Risk Score: {score:.2f})")
        else:
            st.success(f"✅ Predicted: **No Diabetes** (Risk Score: {score:.2f})")

        st.write("### Patient Data Summary")
        st.dataframe(prediction_df)

        # --- Bar plot ---
        numeric_features = [
            'weight', 'height', 'blood_glucose', 'physical_activity',
            'diet', 'medication_adherence', 'sleep_hours', 'hydration_level',
            'stress_level', 'bmi'
        ]

        values = prediction_df.loc[0, numeric_features]
        plt.figure(figsize=(12, 6))
        plt.bar(numeric_features, values, color='skyblue')
        plt.xticks(rotation=45, ha='right')
        plt.title(f"Patient Features – {result}")
        plt.ylabel("Value")

        for i, v in enumerate(values):
            plt.text(i, v + 0.5, str(v), ha='center', fontsize=9)

        st.pyplot(plt)


# ---------------------------
# 🚀 Run the App
# ---------------------------
if __name__ == "__main__":
    main()