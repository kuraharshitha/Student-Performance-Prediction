import streamlit as st
import pickle
import numpy as np

st.title("Student Performance Prediction")

st.write("Enter Student Details")

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

study = st.number_input("Study Hours", 0, 24)
attendance = st.number_input("Attendance (%)", 0, 100)
previous = st.number_input("Previous Marks", 0, 100)
assignment = st.number_input("Assignment Score", 0, 100)

if st.button("Predict Performance"):

    data = np.array([[study, attendance, previous, assignment]])

    result = model.predict(data)

    st.success(f"Predicted Final Marks: {result[0]:.2f}")

    if result[0] >= 75:
        st.write("Performance: Good")
    elif result[0] >= 50:
        st.write("Performance: Average")
    else:
        st.write("Performance: Needs Improvement")