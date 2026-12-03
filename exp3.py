import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.datasets import load_iris
# Load the Iris dataset and select sepal length
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
x = df["sepal length (cm)"]
print("=" * 60)
print("EXPERIMENT 3: DESCRIPTIVE STATISTICS")
print("=" * 60)
print(f"Mean: {x.mean():.4f}")
print(f"Median: {x.median():.4f}")
print(f"Mode: {x.mode().tolist()}")
print(f"Sample variance: {x.var():.4f}")
print(f"Sample standard deviation: {x.std():.4f}")
print(f"Skewness: {x.skew():.4f}")
print(f"Fisher excess kurtosis: {x.kurt():.4f}")
# Generate reproducible comparison samples
rng = np.random.default_rng(42)
normal_data = rng.normal(x.mean(), x.std(), 1000)
uniform_data = rng.uniform(x.min(), x.max(), 1000)
exponential_data = rng.exponential(scale=x.mean(), size=1000)
fig, axes = plt.subplots(3, 1, figsize=(8, 10))
sns.histplot(normal_data, bins=30, kde=True, ax=axes[0], color="skyblue")
axes[0].set_title("Simulated Normal Distribution")
sns.histplot(uniform_data, bins=30, kde=True, ax=axes[1], color="orange")
axes[1].set_title("Simulated Uniform Distribution")
sns.histplot(exponential_data, bins=30, kde=True, ax=axes[2], color="salmon")
axes[2].set_title("Simulated Exponential Distribution")
fig.tight_layout()
plt.show()
