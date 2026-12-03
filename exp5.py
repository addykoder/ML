import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler, MinMaxScaler
# Load Iris features into a DataFrame
iris = load_iris()
numeric_cols = iris.feature_names
df = pd.DataFrame(iris.data, columns=numeric_cols)
print("=" * 60)
print("EXPERIMENT 5: DATA CLEANING AND PREPROCESSING")
print("=" * 60)
print("Original shape:", df.shape)
# 1. Remove duplicate rows
df_cleaned = df.drop_duplicates()
print("After removing duplicates:", df_cleaned.shape)
# 2. Z-score outlier detection
z_scores = (df_cleaned - df_cleaned.mean()) / df_cleaned.std(ddof=0)
z_outlier_mask = (z_scores.abs() > 3).any(axis=1)
print("\nZ-score outliers by feature:")
print((z_scores.abs() > 3).sum())
df_z_clean = df_cleaned.loc[~z_outlier_mask].copy()
print("After removing Z-score outliers:", df_z_clean.shape)
# 3. IQR outlier removal
iqr_mask = pd.Series(True, index=df_cleaned.index)
for col in numeric_cols:
    q1 = df_cleaned[col].quantile(0.25)
    q3 = df_cleaned[col].quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    iqr_mask &= df_cleaned[col].between(lower, upper)
df_iqr_clean = df_cleaned.loc[iqr_mask].copy()
print("After removing IQR outliers:", df_iqr_clean.shape)
print("\nCleaned data preview:")
print(df_iqr_clean.head().round(3))
# 4. Standard scaling
standard_df = pd.DataFrame(
    StandardScaler().fit_transform(df_iqr_clean),
    columns=numeric_cols, index=df_iqr_clean.index
)
print("\nStandard-scaled preview:")
print(standard_df.head().round(3))
# 5. Min-max scaling
minmax_df = pd.DataFrame(
    MinMaxScaler().fit_transform(df_iqr_clean),
    columns=numeric_cols, index=df_iqr_clean.index
)
print("\nMin-max-scaled preview:")
print(minmax_df.head().round(3))
# Visual comparison of original and standardized feature scales
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].boxplot([df_iqr_clean[c] for c in numeric_cols], tick_labels=[
    "Sepal L", "Sepal W", "Petal L", "Petal W"
])
axes[0].set_title("Before Scaling")
axes[0].set_ylabel("Feature value")
axes[1].boxplot([standard_df[c] for c in numeric_cols], tick_labels=[
    "Sepal L", "Sepal W", "Petal L", "Petal W"
])
axes[1].set_title("After StandardScaler")
axes[1].set_ylabel("Standardized value")
fig.suptitle("Effect of Feature Standardization")
fig.tight_layout()
plt.show()
