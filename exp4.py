import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
# Load numerical Iris features
iris = load_iris()
columns = iris.feature_names
data = pd.DataFrame(iris.data, columns=columns)
# Population covariance matrix (division by n), matching the lab formulation
X = data - data.mean()
cov_matrix = np.dot(X.to_numpy().T, X.to_numpy()) / len(data)
cov_df = pd.DataFrame(cov_matrix, index=columns, columns=columns)
corr_df = data.corr()
print("=" * 60)
print("EXPERIMENT 4: CORRELATION AND COVARIANCE")
print("=" * 60)
print("Covariance matrix:")
print(cov_df.round(3))
print("\nPearson correlation matrix:")
print(corr_df.round(3))
# Correlation heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(corr_df, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, square=True)
plt.title("Correlation Matrix Heatmap")
plt.tight_layout()
plt.show()
# Covariance heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(cov_df, annot=True, fmt=".2f", cmap="viridis",
            center=0, square=True)
plt.title("Covariance Matrix Heatmap")
plt.tight_layout()
plt.show()
# Pairplot
pair = sns.pairplot(data, corner=True, diag_kind="kde")
pair.fig.suptitle("Pairplot of Iris Numerical Features", y=1.02)
plt.show()
