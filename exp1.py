import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
# Load the built-in Iris dataset
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df["target"] = iris.target
print("=" * 60)
print("EXPERIMENT 1: DATASET EXPLORATION")
print("=" * 60)
print("Shape of dataset:", df.shape)
print("\nData types:\n", df.dtypes)
print("\nFirst 5 rows:\n", df.head())
print("\nLast 5 rows:\n", df.tail())
print("\nDataset information:")
df.info()
print("\nMissing values per column:\n", df.isnull().sum())
print("\nAny missing values?", df.isnull().values.any())
print("\nDescriptive statistics:\n", df.describe())
# Visualize the distribution of the first numerical feature
plt.figure(figsize=(7, 4))
plt.hist(df[iris.feature_names[0]], bins=10, edgecolor="black")
plt.xlabel(iris.feature_names[0])
plt.ylabel("Frequency")
plt.title("Distribution of Sepal Length")
plt.tight_layout()
plt.show()
