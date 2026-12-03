# Experiment 6: K-Nearest Neighbors (KNN) Classification on Iris Dataset
# Apply KNN, visualize decision boundaries, and tune k using cross-validation.
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
# Load Iris dataset
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target
target_names = iris.target_names
# Split the complete dataset for final model evaluation
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
# Select two features for decision-boundary visualization
feature_x = "sepal length (cm)"
feature_y = "sepal width (cm)"
X2 = X[[feature_x, feature_y]].values
X_train2, X_test2, y_train2, y_test2 = train_test_split(
    X2, y, test_size=0.25, random_state=42, stratify=y
)
# Standardize the two selected features
scaler2 = StandardScaler()
X_train2_s = scaler2.fit_transform(X_train2)
X_test2_s = scaler2.transform(X_test2)
X_all2_s = scaler2.transform(X2)
# Function to plot the KNN decision boundary
def plot_decision_boundary(clf, X_scaled, y_true, k, test_accuracy):
    x_min, x_max = X_scaled[:, 0].min() - 1, X_scaled[:, 0].max() + 1
    y_min, y_max = X_scaled[:, 1].min() - 1, X_scaled[:, 1].max() + 1
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 300),
        np.linspace(y_min, y_max, 300)
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    Z = clf.predict(grid)
    Z = Z.reshape(xx.shape)
    plt.figure(figsize=(8, 6))
    plt.contourf(xx, yy, Z, alpha=0.3, cmap="viridis")
    scatter = plt.scatter(
        X_scaled[:, 0], X_scaled[:, 1],
        c=y_true, edgecolors="black", s=50, cmap="viridis"
    )
    handles, _ = scatter.legend_elements()
    plt.legend(handles, target_names, title="Classes")
    plt.xlabel(feature_x + " (standardized)")
    plt.ylabel(feature_y + " (standardized)")
    plt.title(
        f"KNN Decision Boundary (k={k}) - Test Accuracy = {test_accuracy:.3f}"
    )
    plt.tight_layout()
    plt.show()
# Train KNN models and visualize decision boundaries for selected k values
for k in [1, 3, 9]:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train2_s, y_train2)
    y_pred2 = knn.predict(X_test2_s)
    acc = accuracy_score(y_test2, y_pred2)
    print(f"k = {k} | Test Accuracy = {acc:.3f}")
    plot_decision_boundary(knn, X_all2_s, y, k, acc)
# Tune k from 1 to 30 using 5-fold cross-validation on training data.
# Pipeline ensures StandardScaler is fitted separately inside each fold.
k_values = list(range(1, 31))
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = []
for k in k_values:
    knn_cv = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=k))
    ])
    scores = cross_val_score(
        knn_cv, X_train, y_train, cv=cv, scoring="accuracy"
    )
    cv_scores.append(scores.mean())
# Plot cross-validation accuracy against k
plt.figure(figsize=(8, 5))
plt.plot(k_values, cv_scores, marker="o")
plt.xlabel("k (number of neighbors)")
plt.ylabel("Cross-validated Accuracy")
plt.title("KNN: Accuracy vs k (5-fold CV)")
plt.xticks(k_values)
plt.grid(True)
plt.tight_layout()
plt.show()
best_k = k_values[int(np.argmax(cv_scores))]
print(f"Best k (by 5-fold CV) = {best_k}")
print(f"Best CV Accuracy = {max(cv_scores):.3f}")
# Train and evaluate the final model using all four Iris features
final_model = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=best_k))
])
final_model.fit(X_train, y_train)
y_pred = final_model.predict(X_test)
final_acc = accuracy_score(y_test, y_pred)
print(f"Final Test Accuracy on all features = {final_acc:.3f}")
print("Final Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=target_names))
