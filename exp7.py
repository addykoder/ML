import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (accuracy_score, confusion_matrix,
    classification_report, ConfusionMatrixDisplay)
import matplotlib.pyplot as plt
# 1. Load and clean the dataset
file_path = "iris.csv"
data_frame = pd.read_csv(file_path)
data_frame.iloc[:, 0:4] = data_frame.iloc[:, 0:4].apply(
    pd.to_numeric, errors='coerce')
data_frame.dropna(inplace=True)
# 2. Prepare data and encode class labels
data_matrix = data_frame.iloc[:, 0:4].values
labels = data_frame['species'].values
label_encoder = LabelEncoder()
new_labels = label_encoder.fit_transform(labels)
# 3. Split the dataset
x_train, x_test, y_train, y_test = train_test_split(
    data_matrix, new_labels, test_size=0.3, random_state=42)
# 4. Train Decision Tree Classifier
Decision_Tree = DecisionTreeClassifier(criterion='entropy', random_state=42)
Decision_Tree.fit(x_train, y_train)
# 5. Predict and evaluate
y_predicted = Decision_Tree.predict(x_test)
accuracy = accuracy_score(y_test, y_predicted)
# 6. Print metrics
print("\n========== MODEL PERFORMANCE ==========")
print(f"Accuracy: {accuracy:.3f}\n")
conf_matrix = confusion_matrix(y_test, y_predicted)
print("Confusion Matrix:\n", conf_matrix)
print("\nClassification Report:\n")
print(classification_report(y_test, y_predicted,
    target_names=label_encoder.classes_))
# 7. Plot Decision Tree
plt.figure(figsize=(20, 12))
plot_tree(Decision_Tree, filled=True, rounded=True, fontsize=10,
    feature_names=data_frame.columns[0:4],
    class_names=label_encoder.classes_, proportion=True, precision=2)
plt.title("Decision Tree for Iris Dataset", fontsize=16)
plt.show()
# 8. Visual Confusion Matrix
disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix,
    display_labels=label_encoder.classes_)
disp.plot(cmap='Blues')
plt.title("Confusion Matrix (Visual)")
plt.show()
