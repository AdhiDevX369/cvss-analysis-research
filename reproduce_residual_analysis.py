
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan

# Load data
try:
    df = pd.read_csv('h:/tools-test/cvss-analysis/data/data.csv')
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("Error: Dataset not found at 'h:/tools-test/cvss-analysis/data/data.csv'")
    exit()

# Define features and target
categorical_features = [
    'attackVector', 'attackComplexity', 'privilegesRequired', 'userInteraction', 
    'scope', 'confidentialityImpact', 'integrityImpact', 'availabilityImpact'
]
target = 'baseScore'

# Preprocessing
X = df[categorical_features].copy()
y = df[target].copy()

# One-Hot Encoding
X_encoded = pd.get_dummies(X, columns=categorical_features, drop_first=True)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42
)

# Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Calculate Residuals
residuals = y_test - y_pred

print("\n--- MLR Assumption Check Results ---")

# 1. Normality Check
print("\n[Normality Check]")
# Shapiro-Wilk test (N should be < 5000 for accurate p-value, but we can compute statistic)
# Since N ~ 7400, strictly Shapiro might be overpowered, but statistic is useful.
shapiro_test = stats.shapiro(residuals[:5000]) # Subsample to 5000 for standard implementation limits if any
print(f"Shapiro-Wilk Test: Statistic={shapiro_test.statistic:.4f}, p-value={shapiro_test.pvalue:.4g}")
if shapiro_test.pvalue < 0.05:
    print("-> Normality assumption VIOLATED (p < 0.05)")
else:
    print("-> Normality assumption holds.")

print(f"Skewness: {stats.skew(residuals):.4f}")
print(f"Kurtosis: {stats.kurtosis(residuals):.4f}")

# 2. Homoscedasticity (Constant Variance) Check
print("\n[Homoscedasticity Check]")
# Breusch-Pagan Test
# Need to add constant for statsmodels
X_test_sm = sm.add_constant(X_test.astype(float))
bp_test = het_breuschpagan(residuals, X_test_sm)
print(f"Breusch-Pagan Test: LM Statistic={bp_test[0]:.4f}, p-value={bp_test[1]:.4g}")
if bp_test[1] < 0.05:
    print("-> Homoscedasticity assumption VIOLATED (p < 0.05)")
else:
    print("-> Homoscedasticity assumption holds.")

# 3. Residual analysis for bounds
print("\n[Analysis of Residuals]")
print(f"Min Residual: {np.min(residuals):.4f}")
print(f"Max Residual: {np.max(residuals):.4f}")
print(f"Mean Residual: {np.mean(residuals):.4f} (Should be close to 0)")

# Check if residuals correspond to discrete/bounded structure
print("\nUnique Target Values (Base Scores):", len(y.unique()))
print("Target Range: [{}, {}]".format(y.min(), y.max()))

