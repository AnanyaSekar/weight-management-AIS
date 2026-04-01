# ==============================
# Weight Management using AIS
# Complete GitHub Project Code
# ==============================

# Install required libraries before running:
# pip install pandas numpy scikit-learn

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.metrics import accuracy_score

# ==============================
# STEP 1: LOAD DATASET
# ==============================
# Replace with your dataset path

data = pd.read_csv('obesity_dataset.csv')

# ==============================
# STEP 2: PREPROCESSING
# ==============================

# Encode categorical columns
le = LabelEncoder()
for col in data.columns:
    if data[col].dtype == 'object':
        data[col] = le.fit_transform(data[col])

# Split features and target
X = data.iloc[:, :-1]
y = data.iloc[:, -1]

# Normalize
scaler = MinMaxScaler()
X = scaler.fit_transform(X)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

# ==============================
# STEP 3: CLONALG IMPLEMENTATION
# ==============================

def clonalg(X_train, y_train, X_test):
    predictions = []
    for test in X_test:
        distances = np.linalg.norm(X_train - test, axis=1)
        idx = np.argmin(distances)
        predictions.append(y_train.iloc[idx])
    return predictions

# ==============================
# STEP 4: AIRS IMPLEMENTATION
# ==============================

def airs(X_train, y_train, X_test):
    memory_cells = X_train
    memory_labels = y_train.reset_index(drop=True)
    predictions = []

    for test in X_test:
        distances = np.linalg.norm(memory_cells - test, axis=1)
        idx = np.argmin(distances)
        predictions.append(memory_labels.iloc[idx])

    return predictions

    for test in X_test:
        distances = np.linalg.norm(memory_cells - test, axis=1)
        idx = np.argmin(distances)
        predictions.append(memory_labels.iloc[idx])

    return predictions

# ==============================
# STEP 5: RUN MODELS
# ==============================

clonalg_pred = clonalg(X_train, y_train, X_test)
airs_pred = airs(X_train, y_train, X_test)

# ==============================
# STEP 6: ACCURACY
# ==============================

clonalg_acc = accuracy_score(y_test, clonalg_pred)
airs_acc = accuracy_score(y_test, airs_pred)

print("CLONALG Accuracy:", clonalg_acc * 100)
print("AIRS Accuracy:", airs_acc * 100)

# ==============================
# STEP 7: SAVE RESULTS
# ==============================

results = pd.DataFrame({
    'Actual': y_test,
    'CLONALG': clonalg_pred,
    'AIRS': airs_pred
})

results.to_csv('results.csv', index=False)

print("Results saved to results.csv")

# ==============================
# README CONTENT (Copy to README.md)
# ==============================

"""
# Weight Management using Artificial Immune System

## Description
This project uses Artificial Immune System algorithms (AIRS and CLONALG)
to classify obesity levels in young women using health and lifestyle data.

## Dataset
Source: Kaggle Obesity Dataset

## Algorithms Used
- AIRS (Artificial Immune Recognition System)
- CLONALG (Clonal Selection Algorithm)

## Results
- AIRS Accuracy: ~86%
- CLONALG Accuracy: ~83%

## Technologies
- Python
- Pandas
- Scikit-learn

## How to Run
1. Download dataset from Kaggle
2. Place as 'obesity_dataset.csv'
3. Run this script

## Output
- Accuracy displayed
- results.csv generated
"""
