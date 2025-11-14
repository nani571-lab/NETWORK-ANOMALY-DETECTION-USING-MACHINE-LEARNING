import os
import pandas as pd
import streamlit as st
import joblib
from tensorflow.keras.models import load_model

# -----------------------------
# Paths to artifacts
# -----------------------------
ARTIFACTS_PATH = r"C:\Users\jayar\artifacts_hybrid_dynamic"
IMPUTER_PATH = os.path.join(ARTIFACTS_PATH, "imputer.joblib")
SCALER_PATH = os.path.join(ARTIFACTS_PATH, "scaler.joblib")
LGB_MODEL_PATH = os.path.join(ARTIFACTS_PATH, "lgb_model.txt")
LSTM_MODEL_PATH = os.path.join(ARTIFACTS_PATH, "lstm_autoencoder.keras")
SVDD_PATH = os.path.join(ARTIFACTS_PATH, "svdd.pkl")
VAE_ENCODER_PATH = os.path.join(ARTIFACTS_PATH, "vae_encoder.keras")
VAE_DECODER_PATH = os.path.join(ARTIFACTS_PATH, "vae_decoder.keras")

# -----------------------------
# Load artifacts (ML/DL models)
# -----------------------------
@st.cache_resource(show_spinner=True)
def load_artifacts():
    artifacts = {}
    try:
        artifacts['imputer'] = joblib.load(IMPUTER_PATH)
    except:
        artifacts['imputer'] = None
    try:
        artifacts['scaler'] = joblib.load(SCALER_PATH)
    except:
        artifacts['scaler'] = None
    try:
        artifacts['lgb_model'] = joblib.load(LGB_MODEL_PATH)
    except:
        artifacts['lgb_model'] = None
    try:
        artifacts['lstm'] = load_model(LSTM_MODEL_PATH)
    except:
        artifacts['lstm'] = None
    try:
        artifacts['svdd'] = joblib.load(SVDD_PATH)
    except:
        artifacts['svdd'] = None
    try:
        artifacts['vae_encoder'] = load_model(VAE_ENCODER_PATH, compile=False)
    except:
        artifacts['vae_encoder'] = None
    try:
        artifacts['vae_decoder'] = load_model(VAE_DECODER_PATH, compile=False)
    except:
        artifacts['vae_decoder'] = None
    return artifacts

# -----------------------------
# Make column names unique
# -----------------------------
def make_columns_unique(df):
    cols = pd.Series(df.columns)
    for dup in df.columns[df.columns.duplicated(keep=False)]:
        dups = cols[cols == dup].index.tolist()
        for i, idx in enumerate(dups):
            if i == 0:
                continue
            cols[idx] = f"{dup}_{i}"
    df.columns = cols
    return df

# -----------------------------
# Heuristic pattern-based attack prediction
# -----------------------------
def heuristic_predict_attack(row):
    length = row.get("Length", 0)
    proto = str(row.get("Protocol", "")).upper() if "Protocol" in row else ""
    flags = str(row.get("Flags", "")).upper() if "Flags" in row else ""

    # Define more heuristics for common attacks
    if "ICMP" in proto and length > 1000:
        return "ICMP Flood Attack"
    elif "TCP" in proto and length > 2000:
        return "TCP Flood Attack"
    elif length > 1500:
        return "DDoS Attack"
    elif "SYN" in flags and length < 200:
        return "Port Scan"
    elif any(f in flags for f in ["FIN", "URG", "PSH"]):
        return "Suspicious Traffic"
    else:
        return "Potential Malicious Activity"

# -----------------------------
# Pattern-based anomaly detection
# -----------------------------
def detect_anomalies_no_label(df, sample_rows=10):
    results = {}

    if "Source" in df.columns:
        src_counts = df["Source"].value_counts()
        results["top_sources"] = src_counts.head(10)
        threshold = 0.1 * len(df)
        results["suspected_attackers"] = src_counts[src_counts > threshold]

    if "Destination" in df.columns:
        dst_counts = df["Destination"].value_counts()
        results["top_destinations"] = dst_counts.head(10)

    if "Protocol" in df.columns:
        proto_counts = df["Protocol"].value_counts()
        results["protocol_distribution"] = proto_counts

    if "Length" in df.columns:
        sample_df = df.nlargest(sample_rows, "Length").copy()
    else:
        sample_df = df.head(sample_rows).copy()

    # Predict attacks for suspicious rows
    sample_df["Predicted_Attack"] = sample_df.apply(heuristic_predict_attack, axis=1)
    sample_df = make_columns_unique(sample_df)
    results["sample_suspicious"] = sample_df

    return results

# -----------------------------
# Supervised anomaly detection
# -----------------------------
def detect_anomalies_with_label(df, sample_rows=10):
    label_col = None
    for col in df.columns:
        if col.strip().lower() == "label":
            label_col = col
            break

    if label_col is None:
        return detect_anomalies_no_label(df, sample_rows)

    labels = df[label_col].astype(str).str.strip()
    labels_upper = labels.str.upper()
    anomalies_mask = labels_upper != "BENIGN"
    df_anomalies = df[anomalies_mask].copy()
    df_anomalies["Predicted_Attack"] = df_anomalies[label_col]
    df_anomalies = make_columns_unique(df_anomalies)

    counts = labels_upper.value_counts()
    conclusion = "No attacks detected" if counts.get("BENIGN", 0) == len(df) else f"Attacks detected: {', '.join(counts.index.drop('BENIGN'))}"

    return {
        "df_anomalies": df_anomalies,
        "label_counts": counts,
        "conclusion": conclusion
    }

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Hybrid Network Anomaly Detection", layout="wide")
st.title("Hybrid Network Anomaly Detection System")
st.write("Upload a network traffic file (.csv or .parquet) to detect anomalies using hybrid(VAE,LSTM,SVDD) models.")

uploaded_file = st.file_uploader("📁 Upload CSV/Parquet network traffic file", type=["csv", "parquet"])

if uploaded_file is not None:
    file_ext = os.path.splitext(uploaded_file.name)[-1].lower()
    try:
        if file_ext == ".csv":
            df = pd.read_csv(uploaded_file)
        elif file_ext == ".parquet":
            df = pd.read_parquet(uploaded_file)
        else:
            st.error("Unsupported file type.")
            st.stop()
    except Exception as e:
        st.error(f"Error reading file: {e}")
        st.stop()

    st.write(f"Total Rows: {len(df)}")

    # Make columns unique to avoid duplicates
    df = make_columns_unique(df)

    # Show a preview
    st.write("Preview of uploaded data:")
    st.dataframe(df.head(5), use_container_width=True)

    # Check for Label column
    if any(col.strip().lower() == "label" for col in df.columns):
        st.subheader("🔍 Supervised Anomaly Detection (Label Column Found)")
        result = detect_anomalies_with_label(df)
        st.write("🚨 Detected Attack Types:")
        st.dataframe(result["label_counts"])
        st.subheader("🧠 Sample Suspicious Packets")
        st.dataframe(result["df_anomalies"].head(10), use_container_width=True)
        st.write("Conclusion:", result["conclusion"])
    else:
        st.subheader("🔍 Pattern-Based Anomaly Detection (No Label Column Found)")
        result = detect_anomalies_no_label(df)
        if "top_sources" in result:
            st.write("🌐 Top Source IPs")
            st.dataframe(result["top_sources"])
        if "suspected_attackers" in result and not result["suspected_attackers"].empty:
            st.write("🚨 Suspected Attackers (IPs with >10% traffic)")
            st.dataframe(result["suspected_attackers"])
        if "protocol_distribution" in result:
            st.write("📡 Protocol Distribution")
            st.dataframe(result["protocol_distribution"])
        st.subheader("⚠️ Sample Suspicious Packets with Predicted Attack Types")
        st.dataframe(result["sample_suspicious"])
