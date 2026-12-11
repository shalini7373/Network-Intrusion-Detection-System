
import pandas as pd
import os

print("====================================")
print(" NETWORK INTRUSION DETECTION SYSTEM")
print("====================================")

# Dataset paths based on your VS Code folder structure
train_file = "Datasets/KDDTrain+.txt"
test_file = "Datasets/KDDTest+.txt"

# Check whether dataset files exist
if not os.path.exists(train_file):
    print("ERROR: Training dataset not found!")
    print("Expected location:", train_file)
    raise SystemExit

if not os.path.exists(test_file):
    print("ERROR: Testing dataset not found!")
    print("Expected location:", test_file)
    raise SystemExit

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

try:
    # Load training dataset
    print("\nLoading training dataset...")

    train_data = pd.read_csv(
        train_file,
        names=columns,
        header=None
    )

    # Load testing dataset
    print("Loading testing dataset...")

    test_data = pd.read_csv(
        test_file,
        names=columns,
        header=None
    )

    # Display dataset information
    print("\n========== DATASET INFORMATION ==========")

    print("\nTraining Dataset Shape:")
    print(train_data.shape)

    print("\nTesting Dataset Shape:")
    print(test_data.shape)

    print("\nFirst Five Training Records:")
    print(train_data.head())

    print("\nAttack Types in Training Dataset:")
    print(train_data["label"].value_counts())

    print("\nAttack Types in Testing Dataset:")
    print(test_data["label"].value_counts())

    print("\nMissing Values:")
    print("Training:", train_data.isnull().sum().sum())
    print("Testing:", test_data.isnull().sum().sum())

    print("\n====================================")
    print("DATASET LOADED SUCCESSFULLY!")
    print("====================================")

except Exception as error:
    print("\nERROR WHILE LOADING DATASET:")
    print(error)
