# scripts/create_breast_cancer_dataset.py
import os
import pandas as pd
from sklearn.datasets import load_breast_cancer
import numpy as np

os.makedirs("data", exist_ok=True)

# Standard library import for filesystem operations
data = load_breast_cancer()

# Load the built-in breast cancer dataset from scikit-learn
# `load_breast_cancer()` returns a Bunch-like object with `data`, `feature_names`, and `target`.
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target

# Normalize column names by replacing spaces with underscores to avoid column access issues
df.columns = [c.replace(" ", "_") for c in df.columns]

# Save the clean dataset to CSV for downstream steps (training, evaluation, or drift tests)
df.to_csv("data/breast_cancer.csv", index=False)
print("Saved data/breast_cancer.csv")

# Create an optional "drifted" version of the dataset to simulate distribution shift
# Copy the original DataFrame, set a random seed for reproducibility, and perturb a feature
df_drift = df.copy()
np.random.seed(42)
# Add a small normal perturbation to `mean_radius` to simulate a drift scenario
df_drift['mean_radius'] = df_drift['mean_radius'] + np.random.normal(0.3, 0.5, size=len(df_drift))

# Save the drifted dataset to CSV so it can be used for monitoring or drift-detection examples
df_drift.to_csv("data/breast_cancer_drift.csv", index=False)
print("Saved data/breast_cancer_drift.csv")
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target
# normalize column names (no spaces)
df.columns = [c.replace(" ", "_") for c in df.columns]
df.to_csv("data/breast_cancer.csv", index=False)
print("Saved data/breast_cancer.csv")

# optional drifted file for simulation
# Make a copy of the original dataframe so we don't modify the original data
df_drift = df.copy()

# Set random seed for reproducibility of the simulated drift
np.random.seed(42)

# Add a small normally-distributed perturbation to the 'mean_radius' column
# This simulates a subtle distribution shift for drift-detection or monitoring examples.
# np.random.normal(loc=0.3, scale=0.5, size=len(df_drift)) generates one noise value per row.
df_drift['mean_radius'] = df_drift['mean_radius'] + np.random.normal(0.3, 0.5, size=len(df_drift))

# Persist the drifted dataset to CSV for downstream use
df_drift.to_csv("data/breast_cancer_drift.csv", index=False)
print("Saved data/breast_cancer_drift.csv")
