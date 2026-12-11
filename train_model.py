
import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

# STEP 1: Load cleaned dataset
df = pd.read_csv("outputs/cleaned_data.csv")

# STEP 2: Select input features
features = [
    "CreditScore",
    "Geography",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary"
]

X = df[features]
y = df["Exited"]

# STEP 3: Identify column types
categorical_features = ["Geography", "Gender"]

numerical_features = [
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary"
]

# STEP 4: Convert categorical data into numbers
preprocessor = ColumnTransformer(
    transformers=[
        ("categorical",
         OneHotEncoder(handle_unknown="ignore"),
         categorical_features),

        ("numerical", "passthrough", numerical_features)
    ]
)

# STEP 5: Create Random Forest model
model = RandomForestClassifier(
    n_estimators=300,
    class_weight="balanced",
    random_state=42,
    min_samples_leaf=2,
    n_jobs=-1
)

# STEP 6: Create complete ML pipeline
pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", model)
    ]
)

# STEP 7: Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# STEP 8: Train the model
print("\nTraining Random Forest Model...")

pipeline.fit(X_train, y_train)

print("Model training completed!")

# STEP 9: Make predictions
y_pred = pipeline.predict(X_test)
y_probability = pipeline.predict_proba(X_test)[:, 1]

# STEP 10: Evaluate model
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_probability)

print("\n===== MODEL PERFORMANCE =====")

print("Accuracy:", round(accuracy * 100, 2), "%")
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))
print("ROC-AUC:", round(roc_auc, 4))

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(y_test, y_pred, zero_division=0))

print("\n===== CONFUSION MATRIX =====")
print(confusion_matrix(y_test, y_pred))

# STEP 11: Save model and metrics
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

joblib.dump(pipeline, "models/churn_model.pkl")

metrics = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"],
    "Score": [accuracy, precision, recall, f1, roc_auc]
})

metrics.to_csv("outputs/model_metrics.csv", index=False)

# STEP 12: Feature importance
trained_model = pipeline.named_steps["classifier"]
feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()

importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": trained_model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

importance.to_csv("outputs/feature_importance.csv", index=False)

print("\n===== TOP 10 IMPORTANT FEATURES =====")
print(importance.head(10).to_string(index=False))

print("\nModel saved successfully!")
print("Location: models/churn_model.pkl")
print("Metrics saved: outputs/model_metrics.csv")
print("Feature importance saved: outputs/feature_importance.csv")
