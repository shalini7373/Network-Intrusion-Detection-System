import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

# ============================================================
# PROJECT PATHS
# app.py and both NSL-KDD files are inside the Datasets folder.
# ============================================================
APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
TRAIN_FILE = APP_DIR / "KDDTrain+.txt"
TEST_FILE = APP_DIR / "KDDTest+.txt"

MODEL_DIR = PROJECT_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_FILE = MODEL_DIR / "intrusion_model_streamlit.pkl"

st.set_page_config(
    page_title="Network Intrusion Detection System",
    page_icon="🛡️",
    layout="wide"
)

COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes",
    "dst_bytes", "land", "wrong_fragment", "urgent", "hot",
    "num_failed_logins", "logged_in", "num_compromised", "root_shell",
    "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty"
]

FEATURES = [c for c in COLUMNS if c not in ("label", "difficulty")]

NUMERIC = [
    "duration", "src_bytes", "dst_bytes", "land", "wrong_fragment",
    "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files",
    "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate",
    "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate"
]
CATEGORICAL = ["protocol_type", "service", "flag"]

ATTACK_CATEGORIES = {
    "DoS": [
        "back", "land", "neptune", "pod", "smurf", "teardrop",
        "apache2", "udpstorm", "processtable", "mailbomb"
    ],
    "Probe": ["ipsweep", "nmap", "portsweep", "satan", "mscan", "saint"],
    "R2L": [
        "ftp_write", "guess_passwd", "imap", "multihop", "phf", "spy",
        "warezclient", "warezmaster", "snmpgetattack", "snmpguess",
        "named", "sendmail", "httptunnel", "xlock", "xsnoop", "worm"
    ],
    "U2R": [
        "buffer_overflow", "loadmodule", "perl", "rootkit",
        "ps", "sqlattack", "xterm"
    ]
}

def clean_label(value):
    return str(value).strip().lower().rstrip(".")

def categorize_attack(label):
    label = clean_label(label)
    if label == "normal":
        return "Normal"
    for family, labels in ATTACK_CATEGORIES.items():
        if label in labels:
            return family
    return "Other"

@st.cache_data(show_spinner=False)
def load_data():
    if not TRAIN_FILE.exists():
        raise FileNotFoundError(f"Missing training dataset: {TRAIN_FILE}")
    if not TEST_FILE.exists():
        raise FileNotFoundError(f"Missing testing dataset: {TEST_FILE}")

    train = pd.read_csv(TRAIN_FILE, names=COLUMNS, header=None, low_memory=False)
    test = pd.read_csv(TEST_FILE, names=COLUMNS, header=None, low_memory=False)

    for frame in (train, test):
        frame["label"] = frame["label"].apply(clean_label)
        for col in NUMERIC:
            frame[col] = pd.to_numeric(frame[col], errors="coerce").fillna(0)
        for col in CATEGORICAL:
            frame[col] = frame[col].astype(str).str.strip().str.lower()
    return train, test

@st.cache_resource(show_spinner="Training Random Forest model (first run may take a few minutes)...")
def train_model(train):
    X = train[FEATURES]
    y = (train["label"] != "normal").astype(int)

    prep = ColumnTransformer([
        ("numbers", "passthrough", NUMERIC),
        ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)
    ])

    model = Pipeline([
        ("preprocessor", prep),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        ))
    ])
    model.fit(X, y)
    joblib.dump(model, MODEL_FILE)
    return model

def metrics(actual, predicted):
    return {
        "Accuracy": accuracy_score(actual, predicted),
        "Precision": precision_score(actual, predicted, zero_division=0),
        "Recall": recall_score(actual, predicted, zero_division=0),
        "F1 Score": f1_score(actual, predicted, zero_division=0)
    }

# ============================================================
# STYLE AND SIDEBAR
# ============================================================
st.markdown("""
<style>
[data-testid="stMetric"] {
    background: #202938;
    padding: 14px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

st.sidebar.title("🛡️ Security Control Panel")
st.sidebar.info("Network Intrusion Detection System")
page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard", "Network Traffic Analysis", "Intrusion Detection",
        "Attack Type Analysis", "Model Comparison", "Security Reports",
        "About Project"
    ]
)
st.sidebar.markdown("---")
st.sidebar.subheader("Dataset Information")
st.sidebar.write("Training: KDDTrain+.txt")
st.sidebar.write("Testing: KDDTest+.txt")
st.sidebar.caption("Dataset: NSL-KDD")

# ============================================================
# LOAD, PREDICT AND BUILD REPORT DATA
# ============================================================
try:
    train_data, data = load_data()
    model = train_model(train_data)

    X_test = data[FEATURES]
    actual = (data["label"] != "normal").astype(int).to_numpy()
    ml_pred = model.predict(X_test).astype(int)

    rule_pred = (
        (data["serror_rate"] >= 0.8) |
        (data["srv_serror_rate"] >= 0.8) |
        (data["num_failed_logins"] >= 2) |
        (data["wrong_fragment"] > 0) |
        (data["root_shell"] == 1)
    ).astype(int).to_numpy()

    ml_scores = metrics(actual, ml_pred)
    rule_scores = metrics(actual, rule_pred)

    method = st.sidebar.selectbox(
        "Detection Method", ["Machine Learning", "Rule-Based"]
    )
    if method == "Machine Learning":
        predictions, chosen_scores = ml_pred, ml_scores
    else:
        predictions, chosen_scores = rule_pred, rule_scores

    results = data.copy()
    results.insert(0, "Incident_ID", [f"INC-{i+1:05d}" for i in range(len(data))])
    results["Attack_Category"] = results["label"].apply(categorize_attack)
    results["ML_Prediction"] = ml_pred
    results["Rule_Prediction"] = rule_pred
    results["ML_Status"] = np.where(ml_pred == 1, "Attack Detected", "Normal Traffic")
    results["Severity"] = np.where(ml_pred == 1, "High", "Low")
    results["Selected_Status"] = np.where(
        predictions == 1, "Attack Detected", "Normal Traffic"
    )

    # ========================================================
    # COMMON PAGE HEADER
    # ========================================================
    st.title("🛡️ Network Intrusion Detection System")
    st.subheader("Network Security Monitoring and Analysis Dashboard")
    st.write(
        "Analyze network connection records, identify suspicious traffic, "
        "detect network attacks and compare rule-based detection with machine learning."
    )
    st.markdown("---")

    # ========================================================
    # DASHBOARD
    # ========================================================
    if page == "Dashboard":
        st.header("📊 Dashboard Overview")
        total = len(data)
        normal_n = int((predictions == 0).sum())
        attack_n = int((predictions == 1).sum())

        a, b, c, d = st.columns(4)
        a.metric("Training Records", f"{len(train_data):,}")
        b.metric("Testing Records", f"{total:,}")
        c.metric("Detected Attacks", f"{attack_n:,}")
        d.metric("Detection Accuracy", f"{chosen_scores['Accuracy']*100:.2f}%")

        st.markdown("---")
        st.subheader("Recent Detection Records")
        st.dataframe(
            results[[
                "Incident_ID", "label", "Attack_Category", "ML_Status", "Severity"
            ]].head(20),
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Normal vs Attack Traffic")
        st.bar_chart(pd.DataFrame(
            {"Records": [normal_n, attack_n]},
            index=["Normal", "Attack"]
        ))

        if attack_n:
            st.warning(f"{attack_n:,} records were marked as attacks by {method}.")
        else:
            st.success("No attacks were detected by the selected method.")

    # ========================================================
    # NETWORK TRAFFIC ANALYSIS
    # ========================================================
    elif page == "Network Traffic Analysis":
        st.header("🌐 Network Traffic Analysis")
        x, y = st.columns(2)
        x.metric("Training Records", f"{len(train_data):,}")
        y.metric("Testing Records", f"{len(data):,}")

        left, right = st.columns(2)
        with left:
            st.subheader("Protocol Distribution")
            st.bar_chart(data["protocol_type"].value_counts())
        with right:
            st.subheader("Most Common Dataset Labels")
            st.bar_chart(data["label"].value_counts().head(15))

        st.subheader("Network Traffic Statistics")
        st.dataframe(
            data[["duration", "src_bytes", "dst_bytes", "count"]].describe().round(2),
            use_container_width=True
        )

        st.subheader("Top Network Services")
        services = (
            data.groupby("service")
            .agg(
                Total_Connections=("service", "size"),
                Average_Source_Bytes=("src_bytes", "mean"),
                Average_Destination_Bytes=("dst_bytes", "mean")
            )
            .sort_values("Total_Connections", ascending=False)
            .head(15).round(2)
        )
        st.dataframe(services, use_container_width=True)

    # ========================================================
    # INTRUSION DETECTION
    # ========================================================
    elif page == "Intrusion Detection":
        st.header("🔎 Network Intrusion Detection")
        x, y, z = st.columns(3)
        x.metric("Detection Method", method)
        y.metric("Suspicious Records", f"{int((predictions == 1).sum()):,}")
        z.metric("Accuracy", f"{chosen_scores['Accuracy']*100:.2f}%")

        if (predictions == 1).any():
            st.warning("Suspicious network activity requires further investigation.")
        else:
            st.success("No suspicious records found.")

        choice = st.selectbox(
            "Filter Detection Results",
            ["All Records", "Attack Detected", "Normal Traffic"]
        )
        if choice == "Attack Detected":
            view = results[predictions == 1]
        elif choice == "Normal Traffic":
            view = results[predictions == 0]
        else:
            view = results

        st.write(f"Displaying {min(len(view), 500):,} of {len(view):,} records.")
        st.dataframe(
            view[[
                "Incident_ID", "protocol_type", "service", "flag",
                "src_bytes", "dst_bytes", "label", "Attack_Category",
                "ML_Status", "Severity", "Selected_Status"
            ]].head(500),
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Confusion Matrix")
        cm = confusion_matrix(actual, predictions, labels=[0, 1])
        st.dataframe(
            pd.DataFrame(
                cm,
                index=["Actual Normal", "Actual Attack"],
                columns=["Predicted Normal", "Predicted Attack"]
            ),
            use_container_width=True
        )

    # ========================================================
    # ATTACK TYPE ANALYSIS: DOS, PROBE, R2L, U2R
    # ========================================================
    elif page == "Attack Type Analysis":
        st.header("🚨 Attack Type Analysis")
        st.write(
            "The NSL-KDD attack labels are grouped into DoS, Probe, R2L and U2R. "
            "Normal traffic is shown separately."
        )

        counts = (
            results["Attack_Category"].value_counts()
            .reindex(["DoS", "Probe", "R2L", "U2R", "Normal", "Other"], fill_value=0)
        )

        a, b, c, d, e = st.columns(5)
        a.metric("DoS", f"{counts['DoS']:,}")
        b.metric("Probe", f"{counts['Probe']:,}")
        c.metric("R2L", f"{counts['R2L']:,}")
        d.metric("U2R", f"{counts['U2R']:,}")
        e.metric("Normal", f"{counts['Normal']:,}")

        left, right = st.columns(2)
        with left:
            st.subheader("Attack Category Distribution")
            st.bar_chart(counts[["DoS", "Probe", "R2L", "U2R"]])
        with right:
            st.subheader("Attack Category Statistics")
            summary = counts.rename("Records").to_frame()
            summary["Percentage"] = (
                summary["Records"] / max(len(results), 1) * 100
            ).round(2)
            st.dataframe(summary, use_container_width=True)

        st.markdown("---")
        st.subheader("Individual Attack Labels")
        label_summary = (
            results[results["Attack_Category"] != "Normal"]
            .groupby(["Attack_Category", "label"])
            .size().reset_index(name="Records")
            .sort_values(["Attack_Category", "Records"], ascending=[True, False])
        )
        st.dataframe(label_summary, use_container_width=True, hide_index=True)

        category = st.selectbox(
            "Filter by attack family",
            ["All", "DoS", "Probe", "R2L", "U2R", "Normal", "Other"]
        )
        if category == "All":
            category_view = results
        else:
            category_view = results[results["Attack_Category"] == category]

        st.write(f"{len(category_view):,} matching records")
        st.dataframe(
            category_view[[
                "Incident_ID", "label", "Attack_Category", "protocol_type",
                "service", "flag", "src_bytes", "dst_bytes", "ML_Status", "Severity"
            ]].head(500),
            use_container_width=True,
            hide_index=True
        )

        st.info(
            "The four attack families are assigned from the dataset's original "
            "label column. This Random Forest model predicts binary classes "
            "(Normal or Attack); it does not independently predict DoS, Probe, "
            "R2L and U2R."
        )

    # ========================================================
    # MODEL COMPARISON
    # ========================================================
    elif page == "Model Comparison":
        st.header("⚖️ Model Performance Comparison")
        comparison = pd.DataFrame([
            ["Accuracy", rule_scores["Accuracy"], ml_scores["Accuracy"]],
            ["Precision", rule_scores["Precision"], ml_scores["Precision"]],
            ["Recall", rule_scores["Recall"], ml_scores["Recall"]],
            ["F1 Score", rule_scores["F1 Score"], ml_scores["F1 Score"]]
        ], columns=["Metric", "Rule-Based", "Machine Learning"])

        st.dataframe(
            comparison.set_index("Metric").style.format("{:.4f}"),
            use_container_width=True
        )
        st.subheader("Performance Comparison Graph")
        st.bar_chart(comparison.set_index("Metric"))

        st.subheader("Random Forest Classification Report")
        report = classification_report(
            actual, ml_pred, labels=[0, 1],
            target_names=["Normal", "Attack"],
            output_dict=True, zero_division=0
        )
        st.dataframe(
            pd.DataFrame(report).transpose().round(3),
            use_container_width=True
        )

    # ========================================================
    # SECURITY REPORTS
    # ========================================================
    elif page == "Security Reports":
        st.header("📄 Security Reports")
        detected = results[results["Selected_Status"] == "Attack Detected"]
        a, b, c = st.columns(3)
        a.metric("Total Records", f"{len(results):,}")
        b.metric("Detected Attacks", f"{len(detected):,}")
        c.metric("Detection Accuracy", f"{chosen_scores['Accuracy']*100:.2f}%")

        st.subheader("Complete Detection Report")
        report_cols = [
            "Incident_ID", "protocol_type", "service", "flag",
            "src_bytes", "dst_bytes", "label", "Attack_Category",
            "ML_Status", "Severity", "Rule_Prediction", "Selected_Status"
        ]
        st.dataframe(results[report_cols].head(500),
                     use_container_width=True, hide_index=True)

        st.download_button(
            "⬇️ Download Complete CSV Report",
            results.to_csv(index=False).encode("utf-8"),
            "network_intrusion_complete_report.csv",
            "text/csv"
        )
        st.download_button(
            "⬇️ Download Detected Attack Records",
            detected.to_csv(index=False).encode("utf-8"),
            "network_intrusion_detected_attacks.csv",
            "text/csv"
        )

        category_summary = (
            results.groupby("Attack_Category").size()
            .reset_index(name="Records")
        )
        st.download_button(
            "⬇️ Download Attack Category Summary",
            category_summary.to_csv(index=False).encode("utf-8"),
            "attack_category_summary.csv",
            "text/csv"
        )

    # ========================================================
    # ABOUT PROJECT
    # ========================================================
    elif page == "About Project":
        st.header("ℹ️ About the Project")
        st.subheader("Network Intrusion Detection System")
        st.write(
            "This project analyzes network connection records from the NSL-KDD "
            "dataset and identifies potentially malicious network traffic."
        )

        st.subheader("Project Objectives")
        st.markdown("""
        - Analyze network traffic records.
        - Identify suspicious network activities.
        - Classify traffic as normal or attack.
        - Group attack labels into DoS, Probe, R2L and U2R.
        - Compare rule-based detection with machine learning.
        - Generate downloadable security reports.
        """)

        st.subheader("Technologies Used")
        st.markdown("""
        - Python
        - Streamlit
        - Pandas and NumPy
        - Scikit-learn
        - Matplotlib
        - Joblib
        - NSL-KDD Dataset
        """)

        st.subheader("System Information")
        st.write("Dataset: NSL-KDD")
        st.write("Algorithm: Random Forest")
        st.write("Application: Streamlit")
        st.write("Model Type: Binary Classification (Normal / Attack)")
        st.write("Attack Families: DoS, Probe, R2L and U2R")

    st.markdown("---")
    st.caption(
        "Network Intrusion Detection System | NSL-KDD | "
        "Python, Streamlit and Random Forest"
    )

except FileNotFoundError as error:
    st.error(str(error))
    st.info(
        "Make sure app.py, KDDTrain+.txt and KDDTest+.txt are all inside "
        "the Datasets folder."
    )
except Exception as error:
    st.error(f"Application error: {error}")
    st.exception(error)
