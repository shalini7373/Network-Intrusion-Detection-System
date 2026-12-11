
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

print("=" * 55)
print(" NETWORK INTRUSION DETECTION - PREPROCESSING VERIFICATION")
print("=" * 55)

# Dataset locations
BASE_DIR = Path(__file__).resolve().parent

TRAIN_FILE = BASE_DIR / "KDDTrain+.txt"
TEST_FILE = BASE_DIR / "KDDTest+.txt"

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
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty"
]

numeric = [
    c for c in columns
    if c not in ["protocol_type", "service", "flag",
                 "label", "difficulty"]
]

categorical = ["protocol_type", "service", "flag"]

# Check files
if not TRAIN_FILE.exists() or not TEST_FILE.exists():
    raise FileNotFoundError(
        "Dataset files not found. Check the Datasets folder."
    )

print("\n1. LOADING DATASETS")

train = pd.read_csv(
    TRAIN_FILE, names=columns, header=None
)

test = pd.read_csv(
    TEST_FILE, names=columns, header=None
)

print("Training shape:", train.shape)
print("Testing shape:", test.shape)

# Clean labels
for df in [train, test]:
    df["label"] = (
        df["label"].astype(str).str.strip().str.lower().str.rstrip(".")
    )

# Numeric conversion
print("\n2. NUMERIC DATA VALIDATION")

for df in [train, test]:
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")

print("Training numeric invalid values:",
      int(train[numeric].isna().sum().sum()))

print("Testing numeric invalid values:",
      int(test[numeric].isna().sum().sum()))

# Missing values
print("\n3. MISSING VALUE CHECK")

print("Training missing values:", train.isnull().sum().sum())
print("Testing missing values:", test.isnull().sum().sum())

# Handle invalid numeric values
for df in [train, test]:
    df[numeric] = df[numeric].fillna(0)

# Categorical cleaning
print("\n4. CATEGORICAL DATA CLEANING")

for df in [train, test]:
    for col in categorical:
        df[col] = (
            df[col].astype(str).str.strip().str.lower()
        )

for col in categorical:
    print(f"{col}: {train[col].nunique()} training categories")

# Duplicate check
print("\n5. DUPLICATE RECORD CHECK")

print("Training duplicates:", train.duplicated().sum())
print("Testing duplicates:", test.duplicated().sum())

# Label distribution
print("\n6. ATTACK LABEL DISTRIBUTION")

print(train["label"].value_counts().head(15))

# Binary classification
print("\n7. BINARY LABEL ENCODING")

y_train = (train["label"] != "normal").astype(int)
y_test = (test["label"] != "normal").astype(int)

print("Training normal:", (y_train == 0).sum())
print("Training attacks:", (y_train == 1).sum())

print("Testing normal:", (y_test == 0).sum())
print("Testing attacks:", (y_test == 1).sum())

# Feature preprocessing
print("\n8. FEATURE ENCODING")

features = numeric + categorical

X_train = train[features]
X_test = test[features]

preprocessor = ColumnTransformer([
    ("numeric", "passthrough", numeric),
    ("categorical",
     OneHotEncoder(handle_unknown="ignore"),
     categorical)
])

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print("Original feature count:", len(features))
print("Processed training shape:", X_train_processed.shape)
print("Processed testing shape:", X_test_processed.shape)

# Final checks
print("\n9. FINAL PREPROCESSING VERIFICATION")

train_finite = np.isfinite(X_train_processed).all()
test_finite = np.isfinite(X_test_processed).all()

print("Training features finite:", train_finite)
print("Testing features finite:", test_finite)

print("Same processed feature count:",
      X_train_processed.shape[1] == X_test_processed.shape[1])

print("\n" + "=" * 55)

if train_finite and test_finite:
    print("PREPROCESSING VERIFICATION SUCCESSFUL!")
else:
    print("PREPROCESSING VERIFICATION FAILED!")

print("=" * 55)
