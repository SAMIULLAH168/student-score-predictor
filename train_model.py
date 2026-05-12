"""
Machine Learning Model Training for Student Score Predictor
This script trains a Linear Regression model to predict exam scores
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("=" * 50)
print("STUDENT SCORE PREDICTOR - MODEL TRAINING")
print("=" * 50)

# Load cleaned data
print("\n1. Loading cleaned data...")
df = pd.read_csv('data_cleaned.csv')
print(f"   Loaded {df.shape[0]} rows, {df.shape[1]} columns")

# Split features and target
X = df[['Hours_Studied', 'Previous_Score', 'Attendance', 'Practice_Tests']]
y = df['Exam_Score']

print(f"\n2. Features: {list(X.columns)}")
print(f"   Target: Exam Score")

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\n3. Training set: {len(X_train)} samples")
print(f"   Testing set: {len(X_test)} samples")

# Train the model
print("\n4. Training Linear Regression model...")
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
print("\n5. Model Evaluation:")
print(f"   R² Score: {r2_score(y_test, y_pred):.4f}")
print(f"   Mean Absolute Error: {mean_absolute_error(y_test, y_pred):.2f}")
print(f"   Mean Squared Error: {mean_squared_error(y_test, y_pred):.2f}")

# Feature importance
print("\n6. Feature Importance:")
for feature, coef in zip(X.columns, model.coef_):
    print(f"   {feature}: {coef:.2f}")

# Prediction example
print("\n7. Example Prediction:")
sample = [[7, 85, 90, 3]]  # 7 hours, 85% previous, 90% attendance, 3 tests
prediction = model.predict(sample)
print(f"   Student: 7 hours, 85% previous, 90% attendance, 3 tests")
print(f"   Predicted Exam Score: {prediction[0]:.1f}")

print("\n" + "=" * 50)
print("MODEL TRAINING COMPLETE ✅")
print("=" * 50)
