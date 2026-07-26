# XGBoost Classifier - Titanic Survival Prediction

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

from xgboost import XGBClassifier


# 1. Load Titanic Dataset
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"

df = pd.read_csv(url)

print("===== XGBOOST CLASSIFIER =====")
print("Dataset: Titanic Dataset")

print("\nFirst 5 Rows:")
print(df.head())


# 2. Select useful columns
df = df[
    [
        "Survived",
        "Pclass",
        "Sex",
        "Age",
        "SibSp",
        "Parch",
        "Fare",
        "Embarked"
    ]
]


# 3. Check missing values
print("\nMissing Values:")
print(df.isnull().sum())


# 4. Handle missing values
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])


# 5. Convert categorical columns into numbers
df["Sex"] = df["Sex"].map({
    "male": 0,
    "female": 1
})

df = pd.get_dummies(
    df,
    columns=["Embarked"],
    drop_first=True
)


# 6. Define Features and Target
X = df.drop("Survived", axis=1)
y = df["Survived"]


# 7. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# 8. Feature Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# 9. Build XGBoost Model
model = XGBClassifier(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    eval_metric="logloss"
)


# 10. Train Model
model.fit(X_train, y_train)


# 11. Make Predictions
y_pred = model.predict(X_test)

y_probability = model.predict_proba(X_test)[:, 1]


# 12. Evaluate Model
accuracy = accuracy_score(y_test, y_pred)

conf_matrix = confusion_matrix(y_test, y_pred)

roc_auc = roc_auc_score(
    y_test,
    y_probability
)


print("\nAccuracy:", accuracy)

print("\nConfusion Matrix:")
print(conf_matrix)

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred
))

print("ROC-AUC Score:", roc_auc)


# 13. Feature Importance
print("\nFeature Importance:")

feature_names = [
    "Pclass",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "Embarked_Q",
    "Embarked_S"
]

for feature, importance in zip(
    feature_names,
    model.feature_importances_
):
    print(feature, ":", importance)