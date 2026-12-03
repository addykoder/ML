import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
# Load Iris and add readable species labels
iris_data = load_iris()
iris = pd.DataFrame(iris_data.data, columns=iris_data.feature_names)
iris["species"] = pd.Categorical.from_codes(
    iris_data.target, iris_data.target_names
)
features = iris_data.feature_names
print("Species distribution:")
print(iris["species"].value_counts().sort_index())
print("\nCorrelation matrix:")
print(iris[features].corr().round(2))
# 1. Histograms with density curves
fig, axes = plt.subplots(2, 2, figsize=(11, 7))
for ax, feature in zip(axes.flat, features):
    sns.histplot(data=iris, x=feature, bins=18, kde=True, ax=ax, color="skyblue")
    ax.set_title(f"Histogram: {feature}")
fig.suptitle("Distributions of Iris Features", y=1.02)
fig.tight_layout()
plt.show()
# 2. Boxplots grouped by species
fig, axes = plt.subplots(2, 2, figsize=(11, 7))
for ax, feature in zip(axes.flat, features):
    sns.boxplot(data=iris, x="species", y=feature, ax=ax)
    ax.set_title(f"{feature} by Species")
fig.suptitle("Feature Boxplots by Species", y=1.02)
fig.tight_layout()
plt.show()
# 3. Pairplot for multivariate relationships
pair = sns.pairplot(iris, hue="species", corner=True, diag_kind="kde")
pair.fig.suptitle("Pairwise Relationships in Iris", y=1.02)
plt.show()
# 4. Species count bar chart
plt.figure(figsize=(6, 4))
iris["species"].value_counts().sort_index().plot(kind="bar", edgecolor="black")
plt.xlabel("Species")
plt.ylabel("Number of samples")
plt.title("Iris Species Distribution")
plt.tight_layout()
plt.show()
# 5. Correlation heatmap
plt.figure(figsize=(7, 5))
sns.heatmap(iris[features].corr(), annot=True, fmt=".2f",
            cmap="YlGnBu", square=True)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.show()
# 6. Violin plots grouped by species
fig, axes = plt.subplots(2, 2, figsize=(11, 7))
for ax, feature in zip(axes.flat, features):
    sns.violinplot(data=iris, x="species", y=feature, ax=ax, inner="quartile")
    ax.set_title(f"{feature} by Species")
fig.suptitle("Feature Violin Plots by Species", y=1.02)
fig.tight_layout()
plt.show()
