
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# --------------------------------
# PROJECT PATHS
# --------------------------------

PROJECT = Path(__file__).resolve().parents[1]

DATA = PROJECT / "data"
RESULTS = PROJECT / "results"
MODELS = PROJECT / "machine_learning" / "saved_models"

st.set_page_config(
    page_title="QUIC AI Handover",
    page_icon="🌐",
    layout="wide"
)

# --------------------------------
# LOAD DATA
# --------------------------------

@st.cache_data
def load_csv(path):
    return pd.read_csv(path)

def show_missing_file(path):
    st.error(f"Required file not found: {path.name}")
    st.info("Check that the file exists in the correct project folder.")

# --------------------------------
# HEADER
# --------------------------------

st.title("🌐 QUIC AI Handover Dashboard")

st.markdown(
    "### Intelligent Network Monitoring and Handover Prediction"
)

st.markdown(
    "Comparing TCP and QUIC performance and using "
    "machine learning to classify network conditions."
)

st.divider()

# --------------------------------
# SIDEBAR
# --------------------------------

page = st.sidebar.radio(
    "Navigation",
    [
        "Network Monitoring",
        "TCP vs QUIC",
        "Real QUIC Traffic",
        "ML Model Comparison",
        "AI Handover Prediction"
    ]
)

st.sidebar.info(
    "Project: QUIC Connection Migration "
    "under Wi-Fi to Cellular Handover"
)

# --------------------------------
# PAGE 1: NETWORK MONITORING
# --------------------------------

if page == "Network Monitoring":

    st.header("Network Monitoring")

    st.write(
        "View network measurements and the prepared "
        "network classification dataset."
    )

    dataset_file = DATA / "network_dataset.csv"

    if dataset_file.exists():

        df = load_csv(dataset_file)

        st.subheader("Network Dataset")

        st.write(f"Total observations: {len(df)}")

        st.dataframe(
            df.head(15),
            use_container_width=True,
            hide_index=True
        )

        if "network_status" in df.columns:

            st.subheader("Network Status Distribution")

            distribution = (
                df["network_status"]
                .value_counts()
            )

            st.bar_chart(distribution)

        else:
            st.warning(
                "The dataset does not contain a network_status column."
            )

    else:
        show_missing_file(dataset_file)

    st.divider()

    st.subheader("Saved Network Experiment Results")

    tcp_file = DATA / "tcp_results.csv"
    quic_file = DATA / "quic_results.csv"

    if tcp_file.exists() and quic_file.exists():

        tcp = load_csv(tcp_file)
        quic = load_csv(quic_file)

        st.write("Previously collected TCP and QUIC measurements:")

        st.dataframe(
            pd.concat([tcp, quic], ignore_index=True),
            use_container_width=True,
            hide_index=True
        )

    else:
        st.warning("TCP or QUIC result files are missing.")

    st.caption(
        "The hosted dashboard displays saved experiment results. "
        "Live localhost experiments must be run in the local environment."
    )

# --------------------------------
# PAGE 2: TCP VS QUIC
# --------------------------------

elif page == "TCP vs QUIC":

    st.header("TCP vs QUIC Performance Comparison")

    tcp_file = DATA / "tcp_results.csv"
    quic_file = DATA / "quic_results.csv"

    if tcp_file.exists() and quic_file.exists():

        tcp = load_csv(tcp_file)
        quic = load_csv(quic_file)

        comparison = pd.DataFrame([
            {
                "Protocol": "TCP",
                "Latency (ms)": tcp.iloc[0]["average_latency_ms"],
                "Throughput (Mbps)": tcp.iloc[0]["throughput_mbps"]
            },
            {
                "Protocol": "QUIC",
                "Latency (ms)": quic.iloc[0]["average_latency_ms"],
                "Throughput (Mbps)": quic.iloc[0]["throughput_mbps"]
            }
        ])

        st.subheader("Performance Results")

        st.dataframe(
            comparison.round(4),
            use_container_width=True,
            hide_index=True
        )

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Average Latency")

            st.bar_chart(
                comparison.set_index("Protocol")[["Latency (ms)"]]
            )

        with col2:
            st.subheader("Throughput")

            st.bar_chart(
                comparison.set_index("Protocol")[["Throughput (Mbps)"]]
            )

        st.info(
            "These are local baseline measurements. "
            "They are not measurements from an actual "
            "Wi-Fi-to-cellular handover."
        )

    else:
        st.warning("TCP or QUIC result files are missing.")

# --------------------------------
# PAGE 3: REAL QUIC TRAFFIC (KAGGLE)
# --------------------------------

elif page == "Real QUIC Traffic":

    st.header("Real QUIC Traffic (Kaggle)")

    st.write(
        "Per-flow summary of a sample from the UC Davis QUIC dataset "
        "(Kaggle: guillaumefraysse/ucdavisquic, pretraining split). "
        "The dataset contains QUIC traffic observations across "
        "five Google services."
    )

    kaggle_file = DATA / "quic_summary.csv"

    if kaggle_file.exists():

        real = load_csv(kaggle_file)

        metrics = {
            "throughput_mbps": "Throughput (Mbps)",
            "mean_packet_size": "Mean packet size (bytes)",
            "gap_std_ms": "Inter-packet gap std. dev. (ms)",
            "duration_s": "Flow duration (s)",
            "packets": "Packets per flow"
        }

        medians = (
            real.groupby("service")[list(metrics)]
            .median()
            .rename(columns=metrics)
        )

        st.metric("Flows analysed", len(real))

        st.subheader("Median Values by Service")

        st.dataframe(
            medians.round(3),
            use_container_width=True
        )

        choice = st.selectbox(
            "Select metric to visualize",
            list(metrics.values())
        )

        st.bar_chart(medians[[choice]])

        with st.expander("Show flow-level dataset"):

            st.dataframe(
                real,
                use_container_width=True,
                hide_index=True
            )

        st.info(
            "This Kaggle dataset does not contain latency, "
            "packet-loss or network-status labels. Therefore, "
            "it is displayed separately and is not used to train "
            "the current handover classification models."
        )

    else:
        show_missing_file(kaggle_file)

# --------------------------------
# PAGE 4: ML MODEL COMPARISON
# --------------------------------

elif page == "ML Model Comparison":

    st.header("Machine Learning Model Evaluation")

    st.write(
        "Comparing the performance of Decision Tree and Random Forest "
        "using the prepared network classification dataset."
    )

    results_file = RESULTS / "model_comparison.csv"

    if results_file.exists():

        model_results = load_csv(results_file)

        st.subheader("Model Evaluation Results")

        st.dataframe(
            model_results.style.format({
                "Accuracy": "{:.2%}",
                "Precision": "{:.2%}",
                "Recall": "{:.2%}",
                "F1 Score": "{:.2%}"
            }),
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Accuracy Comparison")

        st.bar_chart(
            model_results.set_index("Model")[["Accuracy"]]
        )

        st.subheader("Precision, Recall and F1-score")

        st.bar_chart(
            model_results.set_index("Model")[
                ["Precision", "Recall", "F1 Score"]
            ]
        )

        st.caption(
            "Evaluation uses a held-out split of the prepared "
            "network classification dataset. The scores do not "
            "establish real-world prediction accuracy."
        )

    else:
        show_missing_file(results_file)

# --------------------------------
# PAGE 5: AI HANDOVER PREDICTION
# --------------------------------

elif page == "AI Handover Prediction":

    st.header("AI-Assisted Handover Prediction")

    st.write(
        "Enter network measurements to classify "
        "the current network condition."
    )

    model_choice = st.selectbox(
        "Select Machine Learning Model",
        ["Decision Tree", "Random Forest"]
    )

    latency = st.number_input(
        "Latency (ms)",
        min_value=0.0,
        max_value=1000.0,
        value=20.0
    )

    packet_loss = st.number_input(
        "Packet Loss (%)",
        min_value=0.0,
        max_value=100.0,
        value=0.1
    )

    jitter = st.number_input(
        "Jitter (ms)",
        min_value=0.0,
        max_value=500.0,
        value=2.0
    )

    throughput = st.number_input(
        "Throughput (Mbps)",
        min_value=0.0,
        max_value=1000.0,
        value=50.0
    )

    if st.button("Predict Network Condition", type="primary"):

        filename = (
            "decision_tree.pkl"
            if model_choice == "Decision Tree"
            else "random_forest.pkl"
        )

        model_path = MODELS / filename

        if model_path.exists():

            model = joblib.load(model_path)

            input_data = pd.DataFrame([{
                "latency": latency,
                "packet_loss": packet_loss,
                "jitter": jitter,
                "throughput": throughput
            }])

            prediction = model.predict(input_data)[0]

            st.subheader("Prediction Result")

            if prediction == "Stable":

                st.success("Network Status: STABLE")

                st.write(
                    "No immediate handover recommendation."
                )

            elif prediction == "Degrading":

                st.warning("Network Status: DEGRADING")

                st.write(
                    "Recommendation: Prepare for a possible "
                    "QUIC connection migration if an alternative "
                    "network path is available."
                )

            else:

                st.error("Network Status: CRITICAL")

                st.write(
                    "Recommendation: Consider initiating "
                    "a handover to a better available network path."
                )

            st.caption(
                "This is an AI-assisted recommendation prototype. "
                "It does not automatically migrate a live connection."
            )

        else:
            st.error(f"Model file not found: {filename}")

# --------------------------------
# FOOTER
# --------------------------------

st.divider()

st.caption(
    "QUIC AI Handover Project | Academic Prototype"
)
