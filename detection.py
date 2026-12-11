
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

print("======================================")
print(" RULE-BASED INTRUSION DETECTION")
print("======================================")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Datasets"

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

# Load test dataset
test_file = DATA_DIR / "KDDTest+.txt"
data = pd.read_csv(test_file, names=columns, header=None)

# Actual labels
actual = (data["label"] != "normal").astype(int)

# Rule-based detection
# These are illustrative screening rules, not proof of an attack.
predicted = (
    (data["serror_rate"] >= 0.8) |
    (data["srv_serror_rate"] >= 0.8) |
    (data["num_failed_logins"] >= 2) |
    (data["wrong_fragment"] > 0) |
    (data["root_shell"] == 1)
).astype(int)

# Evaluate results
accuracy = accuracy_score(actual, predicted) * 100

cm = confusion_matrix(actual, predicted, labels=[0, 1])
tn, fp, fn, tp = cm.ravel()

detection_rate = tp / (tp + fn) * 100 if tp + fn else 0
false_alarm_rate = fp / (fp + tn) * 100 if fp + tn else 0

print("\n========== RULE-BASED RESULTS ==========")

print(f"Accuracy: {accuracy:.2f}%")
print(f"Detection Rate: {detection_rate:.2f}%")
print(f"False Alarm Rate: {false_alarm_rate:.2f}%")

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(
    actual,
    predicted,
    labels=[0, 1],
    target_names=["Normal", "Attack"],
    zero_division=0
))

# Show sample predictions
results = data[["protocol_type", "service", "flag", "label"]].copy()
results["Prediction"] = predicted.map({
    0: "Normal",
    1: "Suspicious"
})

print("\nFirst 10 Detection Results:")
print(results.head(10).to_string(index=False))

print("\nRule-Based Detection Completed!")
