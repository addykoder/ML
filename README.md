# Machine Learning & Data Analytics Lab — CSIC-221

## Setup

Install Python 3 and run:

```bash
python -m pip install "numpy>=1.26" "pandas>=2.2" "matplotlib>=3.9" "seaborn>=0.13.2" "scikit-learn>=1.5" "scipy>=1.12"
```

Run any script independently, e.g. `python exp1.py`, or paste it into a notebook. Close plot windows to continue.

## Experiments

| File | Title | Objective |
|---|---|---|
| [exp1.py](exp1.py) | Introduction to Data Science Using Python | Load, explore, summarize and visualize the Iris dataset. |
| [exp2.py](exp2.py) | Data Visualization Techniques | Visualize distributions and relationships using histograms, boxplots, pairplots, bar charts, heatmaps and violin plots. |
| [exp3.py](exp3.py) | Descriptive Statistics and Distributions | Compute descriptive statistics and visualize normal, uniform and exponential distributions. |
| [exp4.py](exp4.py) | Correlation and Covariance Analysis | Calculate covariance and Pearson correlation matrices and visualize feature relationships. |
| [exp5.py](exp5.py) | Data Cleaning and Preprocessing | Remove duplicates, detect outliers using Z-score and IQR, and apply feature scaling. |
| [exp6.py](exp6.py) | K-Nearest Neighbors (KNN) Classification | Classify Iris flowers, visualize decision boundaries and tune k using cross-validation. |
| [exp7.py](exp7.py) | Decision Tree Classification | Train an entropy-based decision tree, visualize it and evaluate classification performance. |
| [exp8.py](exp8.py) | Linear Regression | Predict temperature and evaluate MAE, MSE, RMSE and R². |
| [exp9.py](exp9.py) | Logistic Regression | Classify Iris species, evaluate predictions and classify a new flower. |
| [exp10.py](exp10.py) | Principal Component Analysis (PCA) | Compute eigenvalues and eigenvectors, reduce Iris features to two components and visualize the data before and after PCA. |

## Required external datasets

- `iris.csv` — Experiments 7, 9 and 10. Four numeric columns in order: `sepal_length`, `sepal_width`, `petal_length`, `petal_width`, followed by `species`.
- `weatherHistory.csv` — Experiment 8. Required columns: `Humidity`, `Wind Speed (km/h)`, `Visibility (km)`, `Pressure (millibars)`, `Temperature (C)`.

Place both CSV files beside the scripts and run from that directory. Experiments 1–6 use the built-in Iris dataset. No fallback data is generated. Experiment 8 source code ends at printing coefficients; its PDF shows plots but does not include plotting code. Local absolute paths in the scanned source were replaced with relative paths.
