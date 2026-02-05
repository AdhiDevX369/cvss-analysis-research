"""
CVSS v3.1 Model Export Script
=============================
Exports all trained models to output/models directory for later comparison.
"""

import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor

# Create output directory
os.makedirs('output/models', exist_ok=True)

print("=" * 60)
print("CVSS Model Export Tool")
print("=" * 60)

# Load and prepare data
print("\n[1/4] Loading data...")
df = pd.read_csv('data/data.csv')
print(f"     Dataset: {len(df):,} records")

# Define features
categorical_features = ['attackVector', 'attackComplexity', 'privilegesRequired', 
                        'userInteraction', 'scope', 'confidentialityImpact', 
                        'integrityImpact', 'availabilityImpact']

X = df[categorical_features].copy()
y = df['baseScore'].copy()

# One-Hot Encoding
X_encoded = pd.get_dummies(X, columns=categorical_features, drop_first=True)
print(f"     Features after encoding: {X_encoded.shape[1]}")

# Store feature columns for prediction
feature_columns = X_encoded.columns.tolist()

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42
)
print(f"     Training: {len(X_train):,} | Testing: {len(X_test):,}")

# Define models
print("\n[2/4] Initializing models...")
models = {
    'linear_regression': LinearRegression(),
    'ridge_alpha1': Ridge(alpha=1.0),
    'ridge_alpha10': Ridge(alpha=10.0),
    'lasso_alpha001': Lasso(alpha=0.01),
    'lasso_alpha01': Lasso(alpha=0.1),
    'random_forest_100': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    'random_forest_200': RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
}

print(f"     Models to train and export: {len(models)}")
for name in models:
    print(f"       - {name}")

# Train and export models
print("\n[3/4] Training and exporting models...")
for name, model in models.items():
    print(f"     Training: {name}...", end=" ")
    model.fit(X_train, y_train)
    
    # Save model
    model_path = f'output/models/{name}.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"Saved to {model_path}")

# Save feature columns for encoding new data
print("\n[4/4] Saving metadata...")
metadata = {
    'feature_columns': feature_columns,
    'categorical_features': categorical_features,
    'model_names': list(models.keys())
}
with open('output/models/metadata.pkl', 'wb') as f:
    pickle.dump(metadata, f)
print("     Saved feature metadata to output/models/metadata.pkl")

# Save test data for comparison notebook (use CSV for pandas version compatibility)
X_test.to_csv('output/models/X_test.csv', index=True)
y_test.to_csv('output/models/y_test.csv', index=True, header=['baseScore'])
X_train.to_csv('output/models/X_train.csv', index=True)
y_train.to_csv('output/models/y_train.csv', index=True, header=['baseScore'])
print("     Saved test/train data to CSV files in output/models/")

print("\n" + "=" * 60)
print("All models exported successfully!")
print("=" * 60)
print("\nExported files:")
for name in models:
    print(f"  - output/models/{name}.pkl")
print("  - output/models/metadata.pkl")
print("  - output/models/test_data.pkl")
