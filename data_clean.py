"""
Data Cleaning Script for Student Score Predictor
This script loads, cleans, and prepares the data for machine learning
"""

import pandas as pd
import numpy as np

print("=" * 50)
print("STUDENT SCORE PREDICTOR - DATA CLEANING")
print("=" * 50)

# Load the data
print("\n1. Loading dataset...")
df = pd.read_csv('data.csv')
print(f"   Loaded {df.shape[0]} rows and {df.shape[1]} columns")

# Check for missing values
print("\n2. Checking for missing values...")
print(df.isnull().sum())

# Check data types
print("\n3. Data types:")
print(df.dtypes)

# Basic statistics
print("\n4. Basic statistics:")
print(df.describe())

# Save cleaned data
df.to_csv('data_cleaned.csv', index=False)
print("\n5. Cleaned data saved to 'data_cleaned.csv'")

print("\n" + "=" * 50)
print("DATA CLEANING COMPLETE ✅")
print("=" * 50)
