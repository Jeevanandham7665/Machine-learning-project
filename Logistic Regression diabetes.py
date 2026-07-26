# Logistic Regression - Diabetes Prediction

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

# 1. Load Pima Indians Diabetes Dataset
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"

columns = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    "Outcome"
]

df = pd.read_csv(url, names=columns)

# 2. Display dataset information
print("===== LOGISTIC REGRESSION =====")
print("Dataset: Pima Indians Diabetes Dataset")

print("\nFirst 5 Rows:")
print(df.head())

# 3. Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 4. Check zero values
print("\nZero Values:")
print((df == 0).sum())

# 5. Replace unrealistic zero values with NaN
zero_columns = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

df[zero_columns] = df[zero_columns].replace(0, pd.NA)

# 6. Fill missing values with median
for column in zero_columns:
    df[column] = df[column].fillna(df[column].median())

# 7. Define features and target
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# 8. Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# 9. Feature Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 10. Train Logistic Regression Model
model = LogisticRegression()

model.fit(X_train, y_train)

# 11. Make Predictions
y_pred = model.predict(X_test)
y_probability = model.predict_proba(X_test)[:, 1]

# 12. Evaluation
accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_probability)

print("\nAccuracy:", accuracy)

print("\nConfusion Matrix:")
print(conf_matrix)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("ROC-AUC Score:", roc_auc)

# 13. Interpret Model Coefficients
print("\nModel Coefficients:")

for feature, coefficient in zip(
    columns[:-1],
    model.coef_[0]
):
    print(feature, ":", coefficient)