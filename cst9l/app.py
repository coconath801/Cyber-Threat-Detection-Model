import os
import tempfile
import streamlit as st
import joblib
import numpy as np
import pandas as pd
from scapy.all import rdpcap, wrpcap, IP, TCP, UDP

st.set_page_config(page_title="PCAP & CSV Cyber Threat Detector", page_icon="🛡️", layout="wide")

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
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pcap") as tmp:
        tmp.write(pcap_bytes)
        tmp_path = tmp.name

    packets = rdpcap(tmp_path)
    os.remove(tmp_path)
    flows = {}

    for pkt in packets:
        if IP not in pkt:
            continue

        proto = pkt[IP].proto
        sport = pkt[TCP].sport if TCP in pkt else (pkt[UDP].sport if UDP in pkt else 0)
        dport = pkt[TCP].dport if TCP in pkt else (pkt[UDP].dport if UDP in pkt else 0)

        fwd_key = (pkt[IP].src, sport, pkt[IP].dst, dport, proto)
        bwd_key = (pkt[IP].dst, dport, pkt[IP].src, sport, proto)
        ts = float(pkt.time) * 1_000_000  # seconds -> microseconds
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
# 4. CSV-TO-PCAP SYNTHESIZER
# ---------------------------------------------------------
def csv_to_pcap_bytes(df_csv, max_rows=200):
    df = df_csv.copy()
    df.columns = df.columns.str.strip()
    df = df.head(max_rows)

    pkts = []
    base_time = 1700000000.0

    for idx, row in df.iterrows():
        src_ip = str(row.get("Source IP", f"10.0.{(idx // 250) % 250}.{(idx % 250) + 1}")).strip()
        dst_ip = str(row.get("Destination IP", "192.168.1.10")).strip()
        sport = int(pd.to_numeric(row.get("Source Port", 40000 + (idx % 10000)), errors="coerce") or (40000 + (idx % 10000)))
        dport = int(pd.to_numeric(row.get("Destination Port", 80), errors="coerce") or 80)

        fwd_pkts = int(min(max(pd.to_numeric(row.get("Total Fwd Packets", 1), errors="coerce") or 1, 1), 60))
        bwd_pkts = int(min(max(pd.to_numeric(row.get("Total Backward Packets", 0), errors="coerce") or 0, 0), 60))
        fwd_bytes = float(max(pd.to_numeric(row.get("Total Length of Fwd Packets", 60), errors="coerce") or 60, 0))
        bwd_bytes = float(max(pd.to_numeric(row.get("Total Length of Bwd Packets", 0), errors="coerce") or 0, 0))
        duration_sec = float(max(pd.to_numeric(row.get("Flow Duration", 1000), errors="coerce") or 1000, 1)) / 1_000_000.0

        total_pkts = fwd_pkts + bwd_pkts
        step = duration_sec / max(total_pkts - 1, 1)
        flow_start = base_time + (idx * 2.0)

        fwd_payload_len = max(int(fwd_bytes / fwd_pkts) - 40, 0)
        bwd_payload_len = max(int(bwd_bytes / max(bwd_pkts, 1)) - 40, 0)

        # Synthesize forward packets
        for i in range(fwd_pkts):
            flags = "S" if (i == 0 and bwd_pkts == 0) else "PA"
            payload = b"F" * min(fwd_payload_len, 1400)
            p = IP(src=src_ip, dst=dst_ip) / TCP(sport=sport, dport=dport, flags=flags) / payload
            p.time = flow_start + (i * step)
            pkts.append(p)

        # Synthesize backward packets
        for j in range(bwd_pkts):
            payload = b"B" * min(bwd_payload_len, 1400)
            p = IP(src=dst_ip, dst=src_ip) / TCP(sport=dport, dport=sport, flags="PA") / payload
            p.time = flow_start + ((fwd_pkts + j) * step)
            pkts.append(p)

    pkts.sort(key=lambda x: x.time)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pcap") as tmp:
        tmp_path = tmp.name
    wrpcap(tmp_path, pkts)
    with open(tmp_path, "rb") as f:
        data = f.read()
    os.remove(tmp_path)
    return data, len(pkts), len(df)

# ---------------------------------------------------------
# 5. HELPER: SAMPLE FILES FOR QUICK DEMO
# ---------------------------------------------------------
def build_demo_pcap():
    pkts = []
    t = 1700000000.0
    for i in range(5):
        p_fwd = IP(src="192.168.1.10", dst="142.250.190.46") / TCP(sport=51234, dport=443, flags="PA") / (b"X" * 320)
        p_fwd.time = t + (i * 0.05)
        p_bwd = IP(src="142.250.190.46", dst="192.168.1.10") / TCP(sport=443, dport=51234, flags="PA") / (b"Y" * 1150)
        p_bwd.time = t + (i * 0.05) + 0.02
        pkts.extend([p_fwd, p_bwd])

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

def build_demo_csv():
    sample_df = pd.DataFrame([
        {
            "Flow Duration": 250000,
            "Total Fwd Packets": 5,
            "Total Backward Packets": 5,
            "Total Length of Fwd Packets": 1800,
            "Total Length of Bwd Packets": 5950,
            "Flow Bytes/s": 31000.0,
            "Flow Packets/s": 40.0,
            "Flow IAT Mean": 27777.7,
            "Packet Length Mean": 775.0,
            "Packet Length Std": 415.0,
            "Active Mean": 27777.7,
            "Idle Mean": 0.0,
        },
        {
            "Flow Duration": 19500,
            "Total Fwd Packets": 40,
            "Total Backward Packets": 0,
            "Total Length of Fwd Packets": 1600,
            "Total Length of Bwd Packets": 0,
            "Flow Bytes/s": 82051.3,
            "Flow Packets/s": 2051.3,
            "Flow IAT Mean": 500.0,
            "Packet Length Mean": 40.0,
            "Packet Length Std": 0.0,
            "Active Mean": 500.0,
            "Idle Mean": 0.0,
        },
    ])
    return sample_df.to_csv(index=False).encode("utf-8")

# ---------------------------------------------------------
# 6. STREAMLIT USER INTERFACE
# ---------------------------------------------------------
st.title("🛡️ PCAP & CSV Network Threat Detector")
st.markdown(
    f"Analyze raw packet captures (`.pcap`/`.pcapng`) or flow logs (`.csv`) using **{artifact['model_name']}**, "
    f"or convert a `.csv` flow log into a downloadable `.pcap` file."
)

with st.sidebar:
    st.header("Sample Test Files")
    st.download_button(
        label="⬇️ Download Sample .pcap",
        data=build_demo_pcap(),
        file_name="sample_network_capture.pcap",
        mime="application/vnd.tcpdump.pcap",
    )
    st.download_button(
        label="⬇️ Download Sample .csv",
        data=build_demo_csv(),
        file_name="sample_network_flows.csv",
        mime="text/csv",
    )

tab_detect, tab_convert = st.tabs(["🔍 Threat Detection (.pcap or .csv)", "🔄 Convert .csv to .pcap"])

# --- TAB 1: UNIFIED PCAP OR CSV THREAT DETECTOR ---
with tab_detect:
    uploaded_file = st.file_uploader(
        "Upload a network capture (.pcap / .pcapng) or flow log (.csv)",
        type=["pcap", "pcapng", "csv"],
    )

    if uploaded_file is not None:
        file_ext = uploaded_file.name.lower().split(".")[-1]

        if file_ext in ["pcap", "pcapng"]:
            with st.spinner("Reading packets and translating flows into model features..."):
                raw_flows = extract_flows_from_pcap(uploaded_file.getvalue())
            if raw_flows.empty:
                st.warning("No IP/TCP/UDP packets were found in this PCAP file.")
                st.stop()
            meta_cols = ["Source IP:Port", "Dest IP:Port", "Protocol"]
        else:
            with st.spinner("Reading CSV flow log..."):
                raw_flows = pd.read_csv(uploaded_file)
                raw_flows.columns = raw_flows.columns.str.strip()

            missing = [c for c in base_cols if c not in raw_flows.columns]
            if missing:
                st.error(f"This CSV is missing required CICIDS2017 columns: {missing}")
                st.stop()

            meta_cols = [c for c in ["Source IP", "Destination IP", "Destination Port", "Label"] if c in raw_flows.columns]

        X_model = prepare_features(raw_flows)
        probs = model.predict_proba(X_model)[:, 1]
        preds = (probs >= 0.5).astype(int)

        results = raw_flows[meta_cols].copy() if meta_cols else pd.DataFrame(index=raw_flows.index)
        results["Prediction"] = np.where(preds == 1, "🚨 ATTACK", "✅ BENIGN")
        results["Attack Probability (%)"] = (probs * 100).round(2)

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Flows Analyzed", len(results))
        col2.metric("Threats Detected", int(preds.sum()))
        col3.metric("Benign Flows", int((preds == 0).sum()))

        st.subheader("Flow Classification Results")
        st.dataframe(results, use_container_width=True)

        st.subheader("15-Feature Matrix Fed into the Model")
        st.dataframe(X_model, use_container_width=True)

# --- TAB 2: CSV TO PCAP CONVERTER ---
with tab_convert:
    st.subheader("Convert a Flow Log (.csv) into a Wireshark Packet Capture (.pcap)")
    st.write(
        "Upload a CICIDS2017 `.csv` file (or use the **Sample .csv** in the sidebar). "
        "The app reconstructs synthetic TCP/IP packets matching each row's packet counts, byte lengths, and flow duration."
    )

    csv_to_convert = st.file_uploader("Upload a .csv file to convert", type=["csv"], key="csv_converter")
    max_rows = st.slider("Max CSV rows to convert into packets", min_value=5, max_value=500, value=100)

    if csv_to_convert is not None:
        df_in = pd.read_csv(csv_to_convert)
        with st.spinner("Synthesizing packets and building .pcap file..."):
            pcap_bytes, pkt_count, flow_count = csv_to_pcap_bytes(df_in, max_rows=max_rows)

        st.success(f"Converted **{flow_count} flows** into **{pkt_count} network packets**!")
        out_name = csv_to_convert.name.rsplit(".", 1)[0] + "_converted.pcap"
        st.download_button(
            label=f"⬇️ Download {out_name}",
            data=pcap_bytes,
            file_name=out_name,
            mime="application/vnd.tcpdump.pcap",
        )
