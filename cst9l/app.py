import io
import os
import tempfile
import streamlit as st
import joblib
import numpy as np
import pandas as pd
from scapy.all import rdpcap, wrpcap, IP, TCP, UDP

st.set_page_config(page_title="PCAP Cyber Threat Detector", page_icon="🛡️", layout="wide")

# ---------------------------------------------------------
# 1. LOAD SAVED MODEL ARTIFACT
# ---------------------------------------------------------
@st.cache_resource
def load_artifact():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "cyber_threat_model.joblib")
    return joblib.load(model_path)

artifact = load_artifact()
model = artifact["model"]
base_cols = artifact["base_cols"]
features = artifact["features"]
medians = artifact["medians"]
add_combined_flag = artifact["add_combined"]

# ---------------------------------------------------------
# 2. PCAP-TO-FLOW FEATURE EXTRACTOR
# ---------------------------------------------------------
def extract_flows_from_pcap(pcap_bytes):
    # Write uploaded bytes to a temporary file for scapy to read cleanly
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pcap") as tmp:
        tmp.write(pcap_bytes)
        tmp_path = tmp.name

    packets = rdpcap(tmp_path)
    flows = {}

    for pkt in packets:
        if IP not in pkt:
            continue

        proto = pkt[IP].proto
        sport = pkt[TCP].sport if TCP in pkt else (pkt[UDP].sport if UDP in pkt else 0)
        dport = pkt[TCP].dport if TCP in pkt else (pkt[UDP].dport if UDP in pkt else 0)

        fwd_key = (pkt[IP].src, sport, pkt[IP].dst, dport, proto)
        bwd_key = (pkt[IP].dst, dport, pkt[IP].src, sport, proto)
        ts = float(pkt.time) * 1_000_000  # Convert seconds to microseconds
        pkt_len = len(pkt[IP])

        if fwd_key in flows:
            f = flows[fwd_key]
            f["timestamps"].append(ts)
            f["lengths"].append(pkt_len)
            f["fwd_pkts"] += 1
            f["fwd_bytes"] += pkt_len
        elif bwd_key in flows:
            f = flows[bwd_key]
            f["timestamps"].append(ts)
            f["lengths"].append(pkt_len)
            f["bwd_pkts"] += 1
            f["bwd_bytes"] += pkt_len
        else:
            flows[fwd_key] = {
                "Source IP:Port": f"{pkt[IP].src}:{sport}",
                "Dest IP:Port": f"{pkt[IP].dst}:{dport}",
                "Protocol": "TCP" if TCP in pkt else ("UDP" if UDP in pkt else str(proto)),
                "timestamps": [ts],
                "lengths": [pkt_len],
                "fwd_pkts": 1,
                "bwd_pkts": 0,
                "fwd_bytes": pkt_len,
                "bwd_bytes": 0,
            }

    rows = []
    for f in flows.values():
        ts_sorted = sorted(f["timestamps"])
        duration = max(ts_sorted[-1] - ts_sorted[0], 1.0)
        iats = np.diff(ts_sorted) if len(ts_sorted) > 1 else [0.0]
        total_pkts = f["fwd_pkts"] + f["bwd_pkts"]
        total_bytes = f["fwd_bytes"] + f["bwd_bytes"]

        # Active vs Idle threshold (1 second = 1,000,000 microseconds)
        active_times = [iat for iat in iats if iat <= 1_000_000]
        idle_times = [iat for iat in iats if iat > 1_000_000]

        rows.append({
            "Source IP:Port": f["Source IP:Port"],
            "Dest IP:Port": f["Dest IP:Port"],
            "Protocol": f["Protocol"],
            "Flow Duration": duration,
            "Total Fwd Packets": f["fwd_pkts"],
            "Total Backward Packets": f["bwd_pkts"],
            "Total Length of Fwd Packets": f["fwd_bytes"],
            "Total Length of Bwd Packets": f["bwd_bytes"],
            "Flow Bytes/s": (total_bytes / duration) * 1_000_000,
            "Flow Packets/s": (total_pkts / duration) * 1_000_000,
            "Flow IAT Mean": float(np.mean(iats)),
            "Packet Length Mean": float(np.mean(f["lengths"])),
            "Packet Length Std": float(np.std(f["lengths"])),
            "Active Mean": float(np.mean(active_times)) if active_times else 0.0,
            "Idle Mean": float(np.mean(idle_times)) if idle_times else 0.0,
        })

    return pd.DataFrame(rows)

# ---------------------------------------------------------
# 3. EXACT COLAB PREPROCESSING PIPELINE
# ---------------------------------------------------------
def prepare_features(df_flows):
    out = df_flows[base_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    out = out.mask(out < 0).astype("float32")

    if add_combined_flag:
        out["Total Packets"] = out["Total Fwd Packets"] + out["Total Backward Packets"]
        out["Total Bytes"] = out["Total Length of Fwd Packets"] + out["Total Length of Bwd Packets"]
        out["Bytes per Packet"] = (out["Total Bytes"] / out["Total Packets"]).clip(lower=1)

    return out[features].fillna(medians)

# ---------------------------------------------------------
# 4. HELPER: GENERATE A DEMO PCAP FILE FOR TESTING
# ---------------------------------------------------------
# ---------------------------------------------------------
# 4. HELPER: GENERATE A DEMO PCAP FILE FOR TESTING
# ---------------------------------------------------------
def build_demo_pcap():
    pkts = []
    # Flow 1: Normal HTTPS session (10 bidirectional packets with realistic payload sizes)
    t = 1700000000.0
    for i in range(5):
        p_fwd = IP(src="192.168.1.10", dst="142.250.190.46") / TCP(sport=51234, dport=443, flags="PA") / (b"X" * 320)
        p_fwd.time = t + (i * 0.05)
        p_bwd = IP(src="142.250.190.46", dst="192.168.1.10") / TCP(sport=443, dport=51234, flags="PA") / (b"Y" * 1150)
        p_bwd.time = t + (i * 0.05) + 0.02
        pkts.extend([p_fwd, p_bwd])

    # Flow 2: Simulated SYN Flood / DoS burst (rapid tiny packets, 0 replies)
    for i in range(40):
        p_dos = IP(src="10.0.0.99", dst="192.168.1.10") / TCP(sport=40000 + (i % 5), dport=80, flags="S")
        p_dos.time = t + 2.0 + (i * 0.0005)
        pkts.append(p_dos)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pcap") as tmp:
        tmp_path = tmp.name
    wrpcap(tmp_path, pkts)
    with open(tmp_path, "rb") as f:
        data = f.read()
    os.remove(tmp_path)
    return data

# ---------------------------------------------------------
# 5. STREAMLIT USER INTERFACE
# ---------------------------------------------------------
st.title("🛡️ PCAP Network Threat Detector")
st.markdown(
    f"Upload a raw Wireshark capture (`.pcap` or `.pcapng`). The app breaks the packets down into "
    f"**bidirectional network flows**, extracts the **15 statistical features**, and classifies each flow "
    f"using **{artifact['model_name']}**."
)

with st.sidebar:
    st.header("Need a test file?")
    st.write("Download a sample `.pcap` containing both normal HTTPS traffic and a simulated SYN flood:")
    st.download_button(
        label="⬇️ Download Sample .pcap",
        data=build_demo_pcap(),
        file_name="sample_network_capture.pcap",
        mime="application/vnd.tcpdump.pcap",
    )

uploaded_pcap = st.file_uploader("Upload a .pcap or .pcapng file", type=["pcap", "pcapng"])

if uploaded_pcap is not None:
    with st.spinner("Reading packets and translating flows into model features..."):
        raw_flows = extract_flows_from_pcap(uploaded_pcap.getvalue())

    if raw_flows.empty:
        st.warning("No IP/TCP/UDP packets were found in this PCAP file.")
    else:
        X_model = prepare_features(raw_flows)
        probs = model.predict_proba(X_model)[:, 1]
        preds = (probs >= 0.5).astype(int)

        results = raw_flows[["Source IP:Port", "Dest IP:Port", "Protocol"]].copy()
        results["Status"] = np.where(preds == 1, "🚨 ATTACK", "✅ BENIGN")
        results["Attack Probability (%)"] = (probs * 100).round(2)

        # Summary Metrics
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Network Flows", len(results))
        col2.metric("Threats Detected", int(preds.sum()))
        col3.metric("Benign Flows", int((preds == 0).sum()))

        st.subheader("Flow Classification Results")
        st.dataframe(results, use_container_width=True)

        st.subheader("Translated 15-Feature Matrix (Fed into the Model)")
        st.caption("This shows how raw packets were translated into the exact columns your Random Forest expects.")
        st.dataframe(X_model, use_container_width=True)
