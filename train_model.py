
import pandas as pd
import joblib
import os

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

print("======================================")
print(" NETWORK INTRUSION DETECTION - ML MODEL")
print("======================================")

# Project directories
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Datasets"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

# Dataset paths
train_file = DATA_DIR / "KDDTrain+.txt"
test_file = DATA_DIR / "KDDTest+.txt"

# NSL-KDD column names
columns = [
    "duration", "protocol_type", "service", "flag",
    "src_bytes", "dst_bytes", "land", "wrong_fragment",
    "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted",
    "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
    "label", "difficulty"
]

# Check files
if not train_file.exists() or not test_file.exists():
    raise FileNotFoundError("Dataset files are missing from Datasets folder.")

# Load datasets
print("\nLoading datasets...")

train_data = pd.read_csv(train_file, names=columns, header=None)
test_data = pd.read_csv(test_file, names=columns, header=None)

print("Training records:", len(train_data))
print("Testing records:", len(test_data))

# Convert labels into binary classes
# 0 = Normal, 1 = Attack

y_train = (train_data["label"] != "normal").astype(int)
y_test = (test_data["label"] != "normal").astype(int)

# Remove label and difficulty columns
X_train = train_data.drop(columns=["label", "difficulty"])
X_test = test_data.drop(columns=["label", "difficulty"])

# Categorical and numerical features
categorical_features = [
    "protocol_type",
    "service",
    "flag"
]

numerical_features = [
    col for col in X_train.columns
    if col not in categorical_features
]

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            "passthrough",
            numerical_features
        )
    ]
)

# Random Forest model
random_forest = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

# Complete ML pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", random_forest)
])

# Train model
print("\nTraining Random Forest model...")
model.fit(X_train, y_train)

print("Model training completed!")

# Predictions
print("\nTesting model...")

predictions = model.predict(X_test)

# Performance evaluation
accuracy = accuracy_score(y_test, predictions) * 100

cm = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()

detection_rate = (
    tp / (tp + fn) * 100
    if (tp + fn) > 0 else 0
)

false_alarm_rate = (
    fp / (fp + tn) * 100
    if (fp + tn) > 0 else 0
)

# Display results
print("\n========== MODEL PERFORMANCE ==========")

print(f"\nAccuracy: {accuracy:.2f}%")
print(f"Detection Rate: {detection_rate:.2f}%")
print(f"False Alarm Rate: {false_alarm_rate:.2f}%")

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Normal", "Attack"],
        zero_division=0
    )
)

# Save trained model
model_path = MODEL_DIR / "intrusion_model.pkl"

joblib.dump(model, model_path)

print("\n======================================")
print("MODEL SAVED SUCCESSFULLY!")
print("Location:", model_path)
print("======================================")
