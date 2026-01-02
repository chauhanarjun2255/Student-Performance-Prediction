# ---------------------------------------------------
# Student Performance Prediction (Pass / Fail)
# ---------------------------------------------------

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ---------------------------------------------------
# Step 1: Load Dataset from CSV

df = pd.read_csv("S_dataset.csv", sep=",")

print("Dataset Loaded Successfully:\n")
print(df.head())

# ---------------------------------------------------
# Step 2: Data Preprocessing

# Convert Pass/Fail to numeric
df['Result'] = df['Result'].map({'Pass': 1, 'Fail': 0})

# Features (X) and Target (y)
X = df[['Attendance', 'Study_Hours', 'Previous_Score']]
y = df['Result']

# ---------------------------------------------------
# Step 3: Train-Test Split (Stratified)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ---------------------------------------------------
# Step 4: Model Training

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# ---------------------------------------------------
# Step 5: Prediction on Test Data

y_pred = model.predict(X_test)

# ---------------------------------------------------
# Step 6: Model Evaluation

print("\nTest Accuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ---------------------------------------------------
# Step 7: Cross-Validation

cv_scores = cross_val_score(
    model,
    X,
    y,
    cv=5,
    scoring='accuracy'
)

print("\nCross-Validation Accuracy Scores:", cv_scores)
print("Average Cross-Validation Accuracy:", cv_scores.mean())

# ---------------------------------------------------
# Step 8: Predict New Student Performance

new_student = pd.DataFrame(
    [[82, 4, 68]],
    columns=['Attendance', 'Study_Hours', 'Previous_Score']
)

prediction = model.predict(new_student)

print("\nNew Student Prediction:")
print("PASS" if prediction[0] == 1 else "FAIL")
# ---------------------------------------------------