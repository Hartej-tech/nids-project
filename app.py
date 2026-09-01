import streamlit as st
import pandas as pd
import joblib
import time

st.set_page_config(page_title="NIDS | Intrusion Detection", page_icon="🛡️", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;700&family=Orbitron:wght@700;900&display=swap');

.stApp {
    background: radial-gradient(circle at 20% 20%, #0a1612 0%, #050a08 60%, #020403 100%);
    color: #d3ffe8;
    font-family: 'JetBrains Mono', monospace;
}

h1 {
    font-family: 'Orbitron', sans-serif !important;
    color: #39ff88 !important;
    text-shadow: 0 0 10px rgba(57,255,136,0.6), 0 0 25px rgba(57,255,136,0.3);
    letter-spacing: 2px;
}

h2, h3 {
    font-family: 'JetBrains Mono', monospace !important;
    color: #39ff88 !important;
}

.stCaption, [data-testid="stCaptionContainer"] {
    color: #6bffb8 !important;
    font-family: 'JetBrains Mono', monospace !important;
}

button[data-baseweb="tab"] {
    background-color: #0d1a15 !important;
    color: #6bffb8 !important;
    border: 1px solid #1f3d2e !important;
    border-radius: 6px 6px 0 0 !important;
    font-family: 'JetBrains Mono', monospace !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    background-color: #102b1e !important;
    color: #39ff88 !important;
    border-bottom: 2px solid #39ff88 !important;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: rgba(13, 26, 21, 0.6);
    border: 1px solid #1f3d2e;
    border-radius: 10px;
}

.stSelectbox div[data-baseweb="select"], .stNumberInput input {
    background-color: #0d1a15 !important;
    color: #d3ffe8 !important;
    border: 1px solid #1f3d2e !important;
    font-family: 'JetBrains Mono', monospace !important;
}
label {
    color: #6bffb8 !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.85rem !important;
}

.stButton button {
    background: linear-gradient(90deg, #0b3d24, #145c36) !important;
    color: #39ff88 !important;
    border: 1px solid #39ff88 !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-weight: 700 !important;
    letter-spacing: 1px;
    text-transform: uppercase;
    transition: all 0.2s ease-in-out;
}
.stButton button:hover {
    box-shadow: 0 0 15px rgba(57,255,136,0.6);
    border-color: #6bffb8 !important;
}

div[data-testid="stMetric"] {
    background-color: rgba(13, 26, 21, 0.7);
    border: 1px solid #1f3d2e;
    border-radius: 8px;
    padding: 10px;
}
div[data-testid="stMetricValue"] {
    color: #39ff88 !important;
    font-family: 'JetBrains Mono', monospace !important;
}

div[data-testid="stAlertContentSuccess"] {
    background-color: rgba(20,92,54,0.25) !important;
    border: 1px solid #39ff88 !important;
    color: #39ff88 !important;
}
div[data-testid="stAlertContentError"] {
    background-color: rgba(120,20,20,0.25) !important;
    border: 1px solid #ff4d4d !important;
    color: #ff6b6b !important;
}

hr {
    border-color: #1f3d2e !important;
}

.topbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 6px 14px;
    background-color: #0d1a15;
    border: 1px solid #1f3d2e;
    border-radius: 8px;
    margin-bottom: 16px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    color: #6bffb8;
}
.blinker {
    animation: blink 1.4s infinite;
}
@keyframes blink { 50% { opacity: 0.2; } }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_artifacts():
    stage1_model = joblib.load("stage1_binary_model.pkl")
    stage2_model = joblib.load("stage2_attack_type_model.pkl")
    stage2_target_encoder = joblib.load("stage2_target_encoder.pkl")
    label_encoders = joblib.load("label_encoders.pkl")
    return stage1_model, stage2_model, stage2_target_encoder, label_encoders

stage1_model, stage2_model, stage2_target_encoder, label_encoders = load_artifacts()

FEATURE_COLS = [
    "duration","protocol_type","service","flag","src_bytes","dst_bytes","land",
    "wrong_fragment","urgent","hot","num_failed_logins","logged_in","num_compromised",
    "root_shell","su_attempted","num_root","num_file_creations","num_shells",
    "num_access_files","num_outbound_cmds","is_host_login","is_guest_login","count",
    "srv_count","serror_rate","srv_serror_rate","rerror_rate","srv_rerror_rate",
    "same_srv_rate","diff_srv_rate","srv_diff_host_rate","dst_host_count",
    "dst_host_srv_count","dst_host_same_srv_rate","dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate","dst_host_srv_diff_host_rate","dst_host_serror_rate",
    "dst_host_srv_serror_rate","dst_host_rerror_rate","dst_host_srv_rerror_rate"
]

DEFAULTS = {
    "duration": 0, "land": 0, "wrong_fragment": 0, "urgent": 0, "hot": 0,
    "num_failed_logins": 0, "num_compromised": 0, "root_shell": 0, "su_attempted": 0,
    "num_root": 0, "num_file_creations": 0, "num_shells": 0, "num_access_files": 0,
    "num_outbound_cmds": 0, "is_host_login": 0, "is_guest_login": 0,
    "srv_count": 5, "serror_rate": 0.0, "srv_serror_rate": 0.0, "rerror_rate": 0.0,
    "srv_rerror_rate": 0.0, "same_srv_rate": 1.0, "diff_srv_rate": 0.0,
    "srv_diff_host_rate": 0.0, "dst_host_count": 255, "dst_host_same_srv_rate": 1.0,
    "dst_host_diff_srv_rate": 0.0, "dst_host_same_src_port_rate": 0.0,
    "dst_host_srv_diff_host_rate": 0.0, "dst_host_serror_rate": 0.0,
    "dst_host_srv_serror_rate": 0.0, "dst_host_rerror_rate": 0.0,
    "dst_host_srv_rerror_rate": 0.0
}

THRESHOLD = 0.3

ATTACK_INFO = {
    "DoS": "Denial of Service — flooding the target to exhaust resources and deny access to legitimate users.",
    "Probe": "Surveillance/scanning — attacker gathering information before a real attack (port scans, sweeps).",
    "R2L": "Remote to Local — outsider attempting to gain unauthorized local access (password guessing, exploits).",
    "U2R": "User to Root — attacker with limited access attempting privilege escalation to admin/root."
}

def predict_connection(input_dict):
    row = pd.DataFrame([input_dict])[FEATURE_COLS]
    for col in ["protocol_type", "service", "flag"]:
        le = label_encoders[col]
        val = row[col].iloc[0]
        if val not in le.classes_:
            val = le.classes_[0]
        row[col] = le.transform([val])

    stage1_proba = stage1_model.predict_proba(row)[0]
    attack_prob = stage1_proba[1]

    if attack_prob < THRESHOLD:
        return "Normal", attack_prob, None, None

    stage2_pred = stage2_model.predict(row)[0]
    stage2_proba = stage2_model.predict_proba(row)[0]
    attack_type = stage2_target_encoder.inverse_transform([stage2_pred])[0]
    confidence = max(stage2_proba)

    importances = pd.Series(stage2_model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
    top_features = importances.head(3)

    return attack_type, attack_prob, confidence, top_features

st.markdown("""
<div class="topbar">
    <span>🟢 SYSTEM ONLINE <span class="blinker">●</span></span>
    <span>MODEL: RandomForest (2-Stage) | DATASET: NSL-KDD</span>
    <span>MODE: LIVE INFERENCE</span>
</div>
""", unsafe_allow_html=True)

st.title("🛡️ NIDS — NETWORK INTRUSION DETECTION SYSTEM")
st.caption(">_ Built by a cybersecurity student | Two-stage ML pipeline (Random Forest + SMOTE) | Simulated SOC console")

tab1, tab2, tab3 = st.tabs(["🔍 TEST A CONNECTION", "📡 THREAT REFERENCE", "⚙️ MODEL INFO"])

with tab1:
    st.subheader("📥 Traffic Input")

    with st.container(border=True):
        col1, col2, col3 = st.columns(3)
        with col1:
            protocol_type = st.selectbox("PROTOCOL TYPE", options=list(label_encoders["protocol_type"].classes_))
            service = st.selectbox("SERVICE", options=list(label_encoders["service"].classes_), index=list(label_encoders["service"].classes_).index("http") if "http" in label_encoders["service"].classes_ else 0)
            flag = st.selectbox("FLAG", options=list(label_encoders["flag"].classes_))
        with col2:
            src_bytes = st.number_input("SOURCE BYTES", min_value=0, value=491)
            dst_bytes = st.number_input("DESTINATION BYTES", min_value=0, value=0)
            logged_in = st.selectbox("LOGGED IN?", options=[1, 0], index=0)
        with col3:
            count = st.number_input("CONN. COUNT (last 2s)", min_value=0, value=2)
            dst_host_srv_count = st.number_input("DEST HOST SERVICE COUNT", min_value=0, value=25)
            num_failed_logins = st.number_input("FAILED LOGIN ATTEMPTS", min_value=0, value=0)

        run_btn = st.button("▶ RUN THREAT ANALYSIS", type="primary", use_container_width=True)

    if run_btn:
        with st.spinner("Analyzing packet signature..."):
            time.sleep(0.6)
            input_data = DEFAULTS.copy()
            input_data.update({
                "protocol_type": protocol_type, "service": service, "flag": flag,
                "src_bytes": src_bytes, "dst_bytes": dst_bytes, "logged_in": logged_in,
                "count": count, "dst_host_srv_count": dst_host_srv_count,
                "num_failed_logins": num_failed_logins
            })
            prediction, attack_prob, confidence, top_features = predict_connection(input_data)

        st.divider()
        st.subheader("📤 Analysis Result")

        result_col1, result_col2 = st.columns([1, 2])
        with result_col1:
            if prediction == "Normal":
                st.success("### ✅ NORMAL TRAFFIC")
                st.metric("Attack Probability", f"{attack_prob*100:.1f}%")
            else:
                st.error(f"### 🚨 {prediction} ATTACK DETECTED")
                st.metric("Attack Probability", f"{attack_prob*100:.1f}%")
                st.metric("Classification Confidence", f"{confidence*100:.1f}%")

        with result_col2:
            if prediction != "Normal":
                st.markdown(f"**Attack type:** `{prediction}`")
                st.markdown(f"**Description:** {ATTACK_INFO.get(prediction, '')}")
                st.markdown("**Top contributing features:**")
                for feat, val in top_features.items():
                    pct = min(int(val * 500), 100)
                    st.markdown(f"`{feat}`")
                    st.progress(pct / 100)
            else:
                st.markdown("No malicious indicators found in this connection. Traffic pattern matches normal baseline behavior.")

with tab2:
    st.subheader("📡 Attack Category Reference")
    for name, desc in ATTACK_INFO.items():
        with st.container(border=True):
            st.markdown(f"### {name}")
            st.markdown(desc)

with tab3:
    st.subheader("⚙️ Model Architecture")
    st.markdown("""
    **Two-stage hierarchical pipeline** trained on the NSL-KDD dataset:

    - **Stage 1** — Binary Random Forest classifier (Normal vs Attack), decision threshold tuned to `0.3` for higher sensitivity to subtle attacks.
    - **Stage 2** — Multi-class Random Forest, activated only when Stage 1 flags traffic as an attack. Classifies into `DoS`, `Probe`, `R2L`, or `U2R`.

    **Class imbalance handling:** SMOTE (Synthetic Minority Oversampling Technique) applied to training data — rare attack types (R2L, U2R) were synthetically oversampled to match majority class size.

    **Evaluation:** ~80% overall pipeline accuracy on the held-out NSL-KDD test set, which includes attack subtypes never seen during training — a deliberate, well-documented generalization challenge built into this dataset.
    """)
