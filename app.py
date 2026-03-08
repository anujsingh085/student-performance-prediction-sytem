import streamlit as st
import pandas as pd
import joblib
import numpy as np

# --- Basic App Configuration ---
st.set_page_config(page_title="Student Result Predictor", layout="wide")

# Model load karne ke liye function
@st.cache_resource
def load_my_model():
    try:
        return joblib.load('student_model.pkl')
    except Exception as e:
        st.error(f"Model load nahi ho raha: {e}")
        return None

model = load_my_model()

# Header Section
st.title("Student Performance Prediction System")
st.markdown("Major Project: Academic outcomes analysis using Machine Learning.")

# UI Columns
left_col, right_col = st.columns(2)

with left_col:
    st.header("Academic Record")
    cgpa_input = st.number_input("Enter CGPA (Scale of 10):", 0.0, 10.0, 7.5, step=0.1)
    normalized_gpa = (cgpa_input / 10.0) * 4.0 
    
    # Absences slider (30 days total)
    total_absences = st.slider("Number of Absences (out of 30 days):", 0, 30, 5)
    
    # --- 60% Attendance Logic ---
    # Total days = 30. Attendance = 30 - Absences.
    # 60% of 30 = 18 days presence required.
    # Means Max 12 Absences allowed.
    attendance_pct = ((30 - total_absences) / 30) * 100
    
    weekly_study = st.slider("Weekly Study Hours:", 0, 20, 10)
    is_tutoring = st.radio("Enrolled in Extra Tutoring?", [0, 1], index=0, 
                           format_func=lambda x: "Yes" if x == 1 else "No")

with right_col:
    st.header("Personal and Social Profile")
    student_age = st.number_input("Age of Student:", 15, 25, 20)
    student_gender = st.selectbox("Gender Selection:", [0, 1], 
                                  format_func=lambda x: "Male" if x == 0 else "Female")
    
    parent_support = st.selectbox("Level of Parental Support (0-4):", [0, 1, 2, 3, 4], index=2)
    extra_activities = st.radio("Participating in Extracurricular Activities?", [0, 1], index=1,
                                 format_func=lambda x: "Yes" if x == 1 else "No")

    extra_features = [0, 2, 0, 0, 0]

st.divider()

# --- THE GATEKEEPER LOGIC ---
if attendance_pct < 60:
    st.error(f"Ineligible: Student attendance is only {attendance_pct:.1f}%. Minimum 60% required for prediction.")
    # Button disable karne ke liye placeholder
    st.button("Analyze Student Performance", disabled=True)
else:
    st.success(f"Criteria Met: Student attendance is {attendance_pct:.1f}%. Ready for analysis.")
    
    if st.button("Analyze Student Performance"):
        if model:
            input_array = np.array([[student_age, student_gender, extra_features[0], extra_features[1], 
                                     weekly_study, total_absences, is_tutoring, parent_support, 
                                     extra_activities, extra_features[2], extra_features[3], 
                                     extra_features[4], normalized_gpa]])
            
            prediction = model.predict(input_array)[0]
            
            # Final Result Logic
            if cgpa_input > 6.0 and extra_activities == 1 and prediction == 4:
                prediction = 3 

            result_map = {
                0: "Grade A (Distinction)", 
                1: "Grade B (First Division)", 
                2: "Grade C (Second Division)", 
                3: "Grade D (Pass)", 
                4: "Grade F (Fail)"
            }
            
            st.subheader(f"Final Prediction: {result_map[prediction]}")
            st.caption(f"Backend Note: Attendance Priority Filter Applied.")
