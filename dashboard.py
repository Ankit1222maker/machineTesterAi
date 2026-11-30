
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load saved model
artifact = joblib.load("machineguard_model.pkl")

model = artifact["model"]
threshold = artifact["threshold"]

st.set_page_config(
    page_title="MachineGuard AI",
    page_icon="🏭",
    layout="wide"
)

st.title("🏭 MachineGuard AI")
st.subheader("Industrial Predictive Maintenance Dashboard")

st.write(
    "Enter machine sensor readings to estimate "
    "the probability of machine failure."
)

st.divider()

# Sensor input section
st.header("Machine Sensor Readings")

col1, col2 = st.columns(2)

with col1:
    machine_type = st.selectbox(
        "Machine Type",
        ["L", "M", "H"]
    )

    air_temp = st.number_input(
        "Air Temperature [K]",
        min_value=250.0,
        max_value=350.0,
        value=300.0
    )

    process_temp = st.number_input(
        "Process Temperature [K]",
        min_value=250.0,
        max_value=400.0,
        value=310.0
    )

    rpm = st.number_input(
        "Rotational Speed [rpm]",
        min_value=0,
        max_value=5000,
        value=1500
    )

with col2:
    torque = st.number_input(
        "Torque [Nm]",
        min_value=0.0,
        max_value=200.0,
        value=40.0
    )

    tool_wear = st.number_input(
        "Tool Wear [min]",
        min_value=0,
        max_value=500,
        value=100
    )

st.divider()

# Prediction
if st.button("Analyze Machine", type="primary"):

    # Feature engineering: same formulas as training
    temperature_difference = process_temp - air_temp

    mechanical_power = (
        2 * np.pi * rpm * torque / 60
    )

    temperature_ratio = process_temp / air_temp

    # Create model input with exact training column names
    input_data = pd.DataFrame([{
        "Type": machine_type,
        "Air temperature [K]": air_temp,
        "Process temperature [K]": process_temp,
        "Rotational speed [rpm]": rpm,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear,
        "Temperature Difference": temperature_difference,
        "Mechanical Power [W]": mechanical_power,
        "Temperature Ratio": temperature_ratio
    }])

    # Predict failure probability
    probability = model.predict_proba(input_data)[0][1]

    # Apply optimized threshold
    prediction = probability >= threshold

    st.header("Prediction Results")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Estimated Failure Probability",
            f"{probability * 100:.2f}%"
        )

    with col2:
        st.metric(
            "Decision Threshold",
            f"{threshold * 100:.2f}%"
        )

    st.progress(float(np.clip(probability, 0, 1)))

    if prediction:
        st.error("⚠️ FAILURE RISK DETECTED")

        st.warning(
            "Recommended action: Arrange a machine inspection "
            "and review operating conditions."
        )

    else:
        st.success("✅ NO FAILURE PREDICTED")

        st.info(
            "Continue routine monitoring and scheduled maintenance."
        )

    st.subheader("Machine Sensor Details")
    st.dataframe(input_data, use_container_width=True)

st.divider()

st.caption(
    "MachineGuard AI | Predictive Maintenance Prototype | "
    "AI4I 2020 Dataset"
)
