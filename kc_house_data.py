import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ==========================================
# PART A: DATA PREPARATION
# ==========================================

# 1. Load data and explore
# Dataset: King County House Sales
df = pd.read_csv('kc_house_data.csv') 
print("--- Summary Statistics ---")
print(df.describe())

# 2. Handle Missing Values and Duplicates
print(f"\nDuplicates before: {df.duplicated().sum()}")
df.drop_duplicates(inplace=True)
print(f"Missing values before: \n{df.isnull().sum().sum()}")
# Usually this dataset is clean, but we fill or drop if necessary
df.dropna(inplace=True)

# 3. Feature Scaling
# In Regression, scaling ensures that features with large units (like sqft_living) 
# don't drown out smaller units (like number of floors).
scaler = StandardScaler()
# We select numerical columns to scale, excluding 'id', 'date', and 'price'
features_to_scale = ['bedrooms', 'bathrooms', 'sqft_living', 'sqft_lot', 'floors', 'sqft_above', 'sqft_basement']
df[features_to_scale] = scaler.fit_transform(df[features_to_scale])

# 4. Split Dataset (80/20)
X = df[features_to_scale]
y = df['price']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\nTraining set: {X_train.shape[0]} | Test set: {X_test.shape[0]}")

# 5. Target Distribution
plt.figure(figsize=(8, 5))
sns.histplot(y, kde=True, color='blue')
plt.title("Price Distribution (Target Variable)")
plt.show() # Note: You'll see a 'Right Skew' because of expensive luxury homes.

# ==========================================
# PART B: EXPLORATORY ANALYSIS (Fixed)
# ==========================================

# 6. Scatter Plots
plt.figure(figsize=(10, 5))
sns.scatterplot(x=df['sqft_living'], y=df['price'])
plt.title("Price vs Sqft Living (Appears Linear)")
plt.show()

# 7. Correlation Matrix - Fixed to exclude non-numeric columns
plt.figure(figsize=(12, 8))
numeric_df = df.select_dtypes(include=[np.number]) # Filter for numbers only
sns.heatmap(numeric_df.corr(), annot=False, cmap='coolwarm')
plt.title("Feature Correlation Matrix")
plt.show()

# 8. Outlier Detection
plt.figure(figsize=(8, 5))
sns.boxplot(x=df['price'])
plt.title("Detecting Price Outliers")
plt.show()

# ==========================================
# PART C: MODEL TRAINING
# ==========================================

def train_and_time(model, name):
    start = time.time()
    model.fit(X_train, y_train)
    duration = time.time() - start
    return model, duration

# 11-12. Train Linear Regression & Decision Tree
lr_model, t1 = train_and_time(LinearRegression(), "Linear Regression")
dt_model, t2 = train_and_time(DecisionTreeRegressor(max_depth=5), "Decision Tree")

# 13. Predicted vs Actual Plot
lr_preds = lr_model.predict(X_test)
dt_preds = dt_model.predict(X_test)

plt.scatter(y_test, lr_preds, alpha=0.3, label='Linear Reg')
plt.scatter(y_test, dt_preds, alpha=0.3, label='Decision Tree', color='red')
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.legend()
plt.show()

# ==========================================
# PART D: EVALUATION
# ==========================================

# 17. Metrics (The Grade Card)
def get_metrics(y_true, y_pred, name):
    return {
        "Model": name,
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mean_squared_error(y_true, y_pred),
        "R2 Score": r2_score(y_true, y_pred)
    }

results = pd.DataFrame([
    get_metrics(y_test, lr_preds, "Linear Regression"),
    get_metrics(y_test, dt_preds, "Decision Tree")
])
print("\n--- Final Evaluation ---")
print(results)

# 18. Residuals Plot
residuals = y_test - lr_preds
sns.histplot(residuals, kde=True)
plt.title("Residuals (Errors) Distribution")
plt.show()

# 21. Cross-Validation
cv_scores = cross_val_score(lr_model, X, y, cv=5)
print(f"\nCV Mean R2: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")