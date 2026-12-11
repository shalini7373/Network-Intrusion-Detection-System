
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "Datasets"
MODEL_DIR = BASE_DIR / "models"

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

print("NETWORK DETECTION COMPARISON")

# Load test data and trained model
data = pd.read_csv(
    DATA_DIR / "KDDTest+.txt",
    names=columns,
    header=None
)

model = joblib.load(
    MODEL_DIR / "intrusion_model.pkl"
)

X_test = data.drop(columns=["label", "difficulty"])
actual = (data["label"] != "normal").astype(int)

# Random Forest predictions
ml_predictions = model.predict(X_test)

# Rule-based predictions
rule_predictions = (
    (data["serror_rate"] >= 0.8) |
    (data["srv_serror_rate"] >= 0.8) |
    (data["num_failed_logins"] >= 2) |
    (data["wrong_fragment"] > 0) |
    (data["root_shell"] == 1)
).astype(int)

def calculate_metrics(actual, predicted):

    tn, fp, fn, tp = confusion_matrix(
        actual, predicted, labels=[0, 1]
    ).ravel()

    accuracy = accuracy_score(
        actual, predicted
    ) * 100

    detection = (
        tp / (tp + fn) * 100
        if tp + fn else 0
    )

    false_alarm = (
        fp / (fp + tn) * 100
        if fp + tn else 0
    )

    return accuracy, detection, false_alarm


ml_metrics = calculate_metrics(
    actual, ml_predictions
)

rule_metrics = calculate_metrics(
    actual, rule_predictions
)

# Create comparison table
comparison = pd.DataFrame({
    "Method": ["Random Forest", "Rule-Based"],
    "Accuracy": [ml_metrics[0], rule_metrics[0]],
    "Detection Rate": [ml_metrics[1], rule_metrics[1]],
    "False Alarm Rate": [ml_metrics[2], rule_metrics[2]]
})

print("\n========== PERFORMANCE COMPARISON ==========")
print(comparison.round(2).to_string(index=False))

# Save comparison report
comparison.to_csv(
    BASE_DIR / "comparison_report.csv",
    index=False
)

# Create performance graph
comparison.set_index("Method").plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title("Network Intrusion Detection Comparison")
plt.ylabel("Percentage (%)")
plt.xlabel("Detection Method")
plt.xticks(rotation=0)
plt.ylim(0, 100)
plt.legend(loc="best")
plt.tight_layout()

plt.savefig(
    BASE_DIR / "comparison_graph.png"
)

plt.show()

print("\nComparison report saved!")
print("Comparison graph saved!")
