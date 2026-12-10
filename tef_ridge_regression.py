import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score


# 1. Load Data
TEF_csv = 'TEF_dataset.csv'
# Using names= to match your manual column definitions
column_names = ['User Weight (kg)', '%protein', '%fat', '%carbs', 'Total kcal', 'Resting HR', '0 mins', '15 mins', '30 mins', '60 mins', '90 mins', '120 mins', 'TEF']
df2 = pd.read_csv(TEF_csv, header=0, names=column_names)


# --- CLEANING STRINGS TO FLOATS ---
# Remove % signs and convert to float
for col in ['%protein', '%fat', '%carbs']:
    if df2[col].dtype == 'object': # Only if they are currently strings
        df2[col] = df2[col].str.replace("%", "").astype(float)


# Ensure HR columns are numeric (converts any stray text to NaN, then fills with 0 or drops)
hr_cols = ['Resting HR', '0 mins', '15 mins', '30 mins', '60 mins', '90 mins', '120 mins']
for col in hr_cols:
    df2[col] = pd.to_numeric(df2[col], errors='coerce')


df2 = df2.dropna() # Remove rows with missing values after conversion


# 2. Setup Time Intervals (Must be numeric!)
# We treat 'Resting HR' as time -15 or similar, but usually,
# 'Resting' and '0 mins' are the baseline. Let's use 0, 15, 30...
# Since you have 7 HR columns, we need 7 time points.
times = np.array([-15,0, 15, 30, 60, 90, 120]) # Example spacing matching 7 readings


# --- iAUC FUNCTION ---
def calculate_iauc(hr_values, time_points):
    # hr_values is a row of HR readings
    # We subtract the first value (baseline) from everything
    baseline = hr_values[0]
    deltas = hr_values - baseline
    # Only keep positive elevation (ignore dips below resting)
    deltas = np.maximum(deltas, 0)

    return np.trapezoid(deltas, x=time_points)


# 3. Feature Engineering
# apply the function row by row
df2['hr_iauc'] = df2[hr_cols].apply(lambda row: calculate_iauc(row.values, times), axis=1)


# Define Features (Fixed the '%carbs' typo)
features = ['User Weight (kg)', 'hr_iauc', '%protein', '%fat', '%carbs', 'Total kcal']
X = df2[features]
y = df2['TEF']

# 4. Modeling Pipeline
# 'PolynomialFeatures' creates interaction terms like (Weight * HR_iauc)
# 'RidgeCV' finds the best alpha using internal cross-validation
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('poly', PolynomialFeatures(degree=2, include_bias=False)),
    ('ridge', RidgeCV(alphas=np.logspace(-2, 4, 20)))
])


# 5. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


pipeline.fit(X_train, y_train)


# 6. Evaluation
predictions = pipeline.predict(X_test)
print(f"Model R2 Score: {r2_score(y_test, predictions):.2f}")
print(f"Mean Absolute Error: {mean_absolute_error(y_test, predictions):.2f} kcal")
print(f"Best Alpha: {pipeline.named_steps['ridge'].alpha_}")

