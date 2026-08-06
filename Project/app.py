import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

print("===== Logistic Regression =====\n")

# Load Dataset
df = pd.read_csv("student_data.csv")

# Features
X = df[["StudyHours", "Attendance"]]

# Target
y = df["Pass"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Model
model = LogisticRegression()

# Train
model.fit(X_train, y_train)

# Prediction
predictions = model.predict(X_test)

print("Actual:")
print(list(y_test))

print("\nPredicted:")
print(list(predictions))

# Accuracy
accuracy = accuracy_score(y_test, predictions)

print("\nAccuracy:")
print(round(accuracy * 100, 2), "%")

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, predictions))

# Confusion Matrix
cm = confusion_matrix(y_test, predictions)

plt.figure(figsize=(5,4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig("confusion_matrix.png")
plt.show()

# New Student Prediction
new_student = [[6, 82]]

result = model.predict(new_student)

print("\nNew Student Prediction:")

if result[0] == 1:
    print("PASS")
else:
    print("FAIL")