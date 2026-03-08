import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import joblib

# 1. Generate Synthetic Data for all 13 features
n_samples = 1000
data = {
    'Age': np.random.randint(18, 25, n_samples),
    'Gender': np.random.randint(0, 2, n_samples),
    'Ethnicity': np.zeros(n_samples), # Extra feature placeholder
    'ParentalEducation': np.random.randint(0, 5, n_samples),
    'StudyTimeWeekly': np.random.randint(1, 20, n_samples),
    'Absences': np.random.randint(0, 30, n_samples),
    'Tutoring': np.random.randint(0, 2, n_samples),
    'ParentalSupport': np.random.randint(0, 5, n_samples),
    'Extracurricular': np.random.randint(0, 2, n_samples),
    'Sports': np.zeros(n_samples),
    'Music': np.zeros(n_samples),
    'Volunteering': np.zeros(n_samples),
    'GPA': np.random.uniform(1.0, 4.0, n_samples) # This will be our (Avg MST / 20 * 4)
}

df = pd.DataFrame(data)

# 2. Logic for the Target (Grade 0-4)
# High study time + low absences + high GPA = Grade 0 (A)
condition = (df['StudyTimeWeekly'] > 15) & (df['Absences'] < 5) & (df['GPA'] > 3.5)
df['Grade'] = np.random.randint(1, 5, n_samples) # Default to B, C, D, or F
df.loc[condition, 'Grade'] = 0 # Set top students to A

# 3. Train a Classifier (matches your result_map)
X = df.drop('Grade', axis=1)
y = df['Grade']

model = RandomForestClassifier(n_estimators=100)
model.fit(X, y)

# 4. Save the "Updated" Model
joblib.dump(model, 'student_model.pkl')
print("✅ Success: 'student_model.pkl' is now synced with your app.py 13-feature logic!")