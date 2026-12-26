import io
import pandas as pd
import streamlit as st

from ids_model import train_model, predict_frame

st.set_page_config(page_title="ML Intrusion Detection", page_icon="🛡️", layout="wide")
st.title("🛡️ Machine Learning Intrusion Detection System")
st.caption("Offline network-flow classification demo — not a live packet monitor.")

if "trained_model" not in st.session_state:
    st.session_state.trained_model = None
    st.session_state.feature_columns = None
    st.session_state.training_result = None

st.info(
    "Use a labeled flow CSV for training. The file must contain a target column such as "
    "**Label** with values like BENIGN, DoS, PortScan, etc."
)

uploaded = st.file_uploader("Upload labeled training CSV", type=["csv"], key="train_file")
if uploaded:
    try:
        data = pd.read_csv(uploaded, low_memory=False)
        st.write("Preview", data.head())
        label_options = list(data.columns)
        default_idx = next((i for i, c in enumerate(label_options) if c.strip().lower() == "label"), 0)
        target = st.selectbox("Select target/label column", label_options, index=default_idx)
        if st.button("Train IDS model", type="primary"):
            with st.spinner("Training model..."):
                result = train_model(data, target)
                st.session_state.trained_model = result.model
                st.session_state.feature_columns = result.feature_columns
                st.session_state.training_result = result
            st.success("Training completed.")
    except Exception as exc:
        st.error(f"Could not process training file: {exc}")

result = st.session_state.training_result
if result:
    st.subheader("Model evaluation")
    cols = st.columns(4)
    for col, key, title in zip(
        cols, ["accuracy", "precision", "recall", "f1_score"],
        ["Accuracy", "Precision", "Recall", "F1-score"]
    ):
        col.metric(title, f"{result.metrics[key] * 100:.2f}%")
    st.write({
        "Training rows": result.metrics["train_rows"],
        "Testing rows": result.metrics["test_rows"],
        "Classes": result.labels
    })
    st.text("Classification report")
    st.code(result.report)
    st.write("Confusion matrix (rows = actual, columns = predicted)")
    st.dataframe(pd.DataFrame(result.matrix, index=result.labels, columns=result.labels))

    st.divider()
    st.subheader("Analyze another CSV")
    test_file = st.file_uploader("Upload feature CSV (same columns; label column optional)", type=["csv"], key="predict_file")
    if test_file:
        try:
            test_data = pd.read_csv(test_file, low_memory=False)
            predictions = predict_frame(
                st.session_state.trained_model,
                st.session_state.feature_columns,
                test_data
            )
            st.dataframe(predictions.head(100), use_container_width=True)
            csv_bytes = predictions.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download predictions CSV",
                data=csv_bytes,
                file_name="ids_predictions.csv",
                mime="text/csv"
            )
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

st.sidebar.header("About")
st.sidebar.write("Model: Random Forest")
st.sidebar.write("Input: numeric network-flow features")
st.sidebar.write("Output: predicted traffic class")
st.sidebar.warning("Validate results on a separate dataset before making any security decision.")
