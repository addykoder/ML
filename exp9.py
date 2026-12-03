import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix,
    classification_report, ConfusionMatrixDisplay)
data = pd.read_csv("iris.csv")
data.columns = data.columns.str.strip().str.lower()
print("Columns:", data.columns.tolist())
print("\nFirst few rows:")
print(data.head())
numeric_cols = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
for col in numeric_cols:
    data[col] = pd.to_numeric(data[col], errors='coerce')
data = data.dropna(subset=numeric_cols)
print("\nData after cleaning:")
print(data.info())
X = data[numeric_cols]
y = data['species']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42)
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=model.classes_)
disp.plot(cmap='Blues')
plt.title("Confusion Matrix - Iris Logistic Regression")
plt.show()
new_flower = [[5.1, 3.5, 1.4, 0.2]]
prediction = model.predict(new_flower)
print("\nPredicted Species:", prediction[0])
sns.pairplot(data, hue='species', diag_kind='kde')
plt.show()
