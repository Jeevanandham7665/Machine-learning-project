# Random Forest Classifier - Breast Cancer Prediction

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

# 1. Load Breast Cancer Dataset
data = load_breast_cancer()

X = data.data
y = data.target

# 2. Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# 3. Create Random Forest Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# 4. Train the model
model.fit(X_train, y_train)

# 5. Make predictions
y_pred = model.predict(X_test)

# 6. Calculate ROC-AUC Score
y_probability = model.predict_proba(X_test)[:, 1]

# 7. Evaluation
accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_probability)

print("===== RANDOM FOREST CLASSIFIER =====")
print("Dataset: Breast Cancer Dataset")

print("\nAccuracy:", accuracy)

print("\nConfusion Matrix:")
print(conf_matrix)

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=data.target_names
))

print("ROC-AUC Score:", roc_auc)