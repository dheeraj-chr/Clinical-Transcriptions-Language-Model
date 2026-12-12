
import io
import time
from datetime import datetime

import pandas as pd
import requests
import streamlit as st


# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Clinical Specialty Classifier",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_URL = "http://127.0.0.1:8000"

MODEL_NAMES = {
    "BiLSTM + Word2Vec": "bilstm",
    "Bio_ClinicalBERT": "bio_clinicalbert",
    "BERT-base-cased": "bert_base_cased",
}

MODEL_OPTIONS = list(MODEL_NAMES.keys())


# ============================================================
# API HELPERS
# ============================================================

def check_api_health():
    """Check whether the FastAPI backend is running."""
    try:
        response = requests.get(
            f"{API_URL}/health",
            timeout=5,
        )
        response.raise_for_status()
        return True, response.json()
    except requests.RequestException as exc:
        return False, str(exc)


def predict_transcription(transcription, model_id):
    """Send one transcription to the FastAPI prediction endpoint."""

    response = requests.post(
        f"{API_URL}/predict",
        json={
            "transcription": transcription,
            "model": model_id,
        },
        timeout=180,
    )

    response.raise_for_status()
    return response.json()


def run_prediction(transcription, selected_models):
    """Run one transcription through one or more models."""

    results = []

    for display_name in selected_models:
        model_id = MODEL_NAMES[display_name]

        start_time = time.perf_counter()

        result = predict_transcription(
            transcription,
            model_id,
        )

        elapsed = time.perf_counter() - start_time

        results.append({
            "model": display_name,
            "model_id": model_id,
            "predicted_specialty": result["predicted_specialty"],
            "confidence": result["confidence"],
            "top_predictions": result["top_predictions"],
            "latency_seconds": round(elapsed, 3),
        })

    return results


# ============================================================
# SESSION STATE
# ============================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "last_results" not in st.session_state:
    st.session_state.last_results = []

if "transcription_text" not in st.session_state:
    st.session_state.transcription_text = ""


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("🩺 Clinical NLP")

st.sidebar.caption(
    "Medical specialty classification from clinical transcriptions"
)

st.sidebar.divider()

api_ok, api_status = check_api_health()

if api_ok:
    st.sidebar.success("FastAPI backend connected")
else:
    st.sidebar.error("FastAPI backend unavailable")
    st.sidebar.caption(str(api_status))

st.sidebar.markdown("### Navigation")

page = st.sidebar.radio(
    "Choose a workspace",
    [
        "Single Prediction",
        "Model Comparison",
        "Batch Inference",
        "Prediction History",
    ],
)

st.sidebar.divider()

st.sidebar.markdown("### Available models")

for model_name in MODEL_OPTIONS:
    st.sidebar.write(f"• {model_name}")

st.sidebar.divider()

st.sidebar.caption(
    "Research prototype only. Predictions are not medical diagnoses "
    "or substitutes for clinical review."
)


# ============================================================
# REUSABLE DISPLAY FUNCTIONS
# ============================================================

def display_prediction_results(results):
    """Display prediction cards and top-k confidence charts."""

    if not results:
        return

    st.markdown("### Prediction results")

    columns = st.columns(len(results))

    for column, result in zip(columns, results):
        with column:
            st.metric(
                label=result["model"],
                value=result["predicted_specialty"],
                delta=f'{result["confidence"]:.1%} model confidence',
            )

            st.caption(
                f'Inference time: {result["latency_seconds"]:.3f}s'
            )

    st.divider()

    for result in results:
        st.markdown(f"#### {result['model']}")

        chart_data = pd.DataFrame(
            result["top_predictions"]
        )

        chart_data["confidence_percent"] = (
            chart_data["confidence"] * 100
        )

        chart_data = chart_data.sort_values(
            "confidence_percent",
            ascending=True,
        )

        st.bar_chart(
            chart_data.set_index("specialty")[
                "confidence_percent"
            ],
            horizontal=True,
        )

        st.caption(
            "Top predictions only. Percentages represent the model's "
            "softmax scores, not calibrated clinical certainty."
        )


def add_to_history(transcription, results):
    """Save each model's prediction to session history."""

    timestamp = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    for result in results:
        st.session_state.history.append({
            "timestamp": timestamp,
            "transcription": transcription,
            "model": result["model"],
            "predicted_specialty": result["predicted_specialty"],
            "confidence": result["confidence"],
            "latency_seconds": result["latency_seconds"],
        })


def make_history_dataframe():
    return pd.DataFrame(st.session_state.history)


# ============================================================
# PAGE 1: SINGLE PREDICTION
# ============================================================


if page == "Single Prediction":

    st.title("Clinical Transcription Editor")

    st.write(
        "Enter or paste a clinical transcription and classify "
        "it using one of the trained models."
    )

    # Clear button BEFORE the text area
    if st.button("Clear transcription"):
        st.session_state.transcription_text = ""
        st.session_state.last_results = []
        st.rerun()

    transcription = st.text_area(
        "Clinical transcription",
        key="transcription_text",
        height=280,
        placeholder=(
            "Example: The patient presents with recurrent chest pain "
            "radiating to the left arm, accompanied by shortness "
            "of breath..."
        ),
    )


    word_count = len(transcription.split())

    st.caption(
        f"Word count: {word_count}"
    )

    col1, col2 = st.columns([1, 1])

    with col1:
        selected_model = st.selectbox(
            "Select classification model",
            MODEL_OPTIONS,
        )

    with col2:
        st.write("")
        st.write("")
        compare_instead = st.checkbox(
            "Run all models instead",
            value=False,
        )

    run_button = st.button(
        "Classify transcription",
        type="primary",
        use_container_width=True,
    )



    if run_button:

        if not transcription.strip():
            st.warning("Please enter a transcription first.")

        elif not api_ok:
            st.error(
                "The FastAPI backend is not available. "
                "Start the backend and try again."
            )

        else:
            selected_models = (
                MODEL_OPTIONS
                if compare_instead
                else [selected_model]
            )

            try:
                with st.spinner("Running model inference..."):
                    results = run_prediction(
                        transcription,
                        selected_models,
                    )

                st.session_state.last_results = results

                add_to_history(
                    transcription,
                    results,
                )

            except requests.RequestException as exc:
                st.error(f"Prediction request failed: {exc}")

    if st.session_state.last_results:
        display_prediction_results(
            st.session_state.last_results
        )


# ============================================================
# PAGE 2: MODEL COMPARISON
# ============================================================

elif page == "Model Comparison":

    st.title("Model Comparison")

    st.write(
        "Run the same clinical transcription through all three "
        "models and compare their predicted specialties."
    )

    if st.button("Clear transcription"):
        st.session_state.comparison_text = ""
        st.session_state.last_results = []
        st.rerun()

    comparison_text = st.text_area(
        "Clinical transcription",
        height=250,
        placeholder="Paste a clinical transcription here...",
        key="comparison_text",
    )

    if st.button(
        "Compare all models",
        type="primary",
        use_container_width=True,
    ):

        if not comparison_text.strip():
            st.warning("Please enter a transcription.")

        elif not api_ok:
            st.error("FastAPI backend is unavailable.")

        else:
            try:
                with st.spinner("Comparing all models..."):
                    results = run_prediction(
                        comparison_text,
                        MODEL_OPTIONS,
                    )

                st.session_state.last_results = results

                add_to_history(
                    comparison_text,
                    results,
                )

                st.success("Comparison completed.")

            except requests.RequestException as exc:
                st.error(f"Comparison failed: {exc}")

    results = st.session_state.last_results

    if results:

        display_prediction_results(results)

        comparison_df = pd.DataFrame([
            {
                "Model": r["model"],
                "Predicted specialty": r["predicted_specialty"],
                "Confidence": r["confidence"],
                "Inference time (seconds)": r["latency_seconds"],
            }
            for r in results
        ])

        st.markdown("### Comparison table")

        st.dataframe(
            comparison_df,
            use_container_width=True,
            hide_index=True,
        )

        predictions = [
            r["predicted_specialty"]
            for r in results
        ]

        if len(set(predictions)) == 1:
            st.success(
                "All selected models predicted the same specialty."
            )
        else:
            st.warning(
                "The models disagree. This example may be useful "
                "for error analysis and model comparison."
            )


# ============================================================
# PAGE 3: BATCH INFERENCE
# ============================================================

elif page == "Batch Inference":

    st.title("Batch Inference")

    st.write(
        "Upload a CSV containing a `transcription` column. "
        "The application will classify each row and produce "
        "a downloadable results file."
    )

    uploaded_file = st.file_uploader(
        "Upload transcription CSV",
        type=["csv"],
    )

    batch_models = st.multiselect(
        "Models to run",
        MODEL_OPTIONS,
        default=["Bio_ClinicalBERT"],
    )

    if uploaded_file is not None:

        try:
            batch_df = pd.read_csv(uploaded_file)

            st.markdown("### Uploaded data")

            st.dataframe(
                batch_df.head(10),
                use_container_width=True,
            )

            if "transcription" not in batch_df.columns:
                st.error(
                    "Your CSV must contain a column named "
                    "`transcription`."
                )

            else:
                valid_rows = batch_df[
                    batch_df["transcription"].notna()
                ].copy()

                valid_rows["transcription"] = (
                    valid_rows["transcription"].astype(str).str.strip()
                )

                valid_rows = valid_rows[
                    valid_rows["transcription"] != ""
                ]

                st.info(
                    f"{len(valid_rows)} valid transcriptions found."
                )

                if st.button(
                    "Run batch inference",
                    type="primary",
                    use_container_width=True,
                ):

                    if not batch_models:
                        st.warning("Select at least one model.")

                    elif not api_ok:
                        st.error("FastAPI backend is unavailable.")

                    else:
                        output_rows = []

                        progress = st.progress(0)
                        status = st.empty()

                        total = len(valid_rows) * len(batch_models)
                        completed = 0

                        for row_index, row in valid_rows.iterrows():

                            text = row["transcription"]

                            for model_name in batch_models:

                                model_id = MODEL_NAMES[model_name]

                                try:
                                    start = time.perf_counter()

                                    result = predict_transcription(
                                        text,
                                        model_id,
                                    )

                                    elapsed = (
                                        time.perf_counter() - start
                                    )

                                    output_rows.append({
                                        "row_id": row_index,
                                        "transcription": text,
                                        "model": model_name,
                                        "predicted_specialty":
                                            result["predicted_specialty"],
                                        "confidence":
                                            result["confidence"],
                                        "top_predictions": str(
                                            result["top_predictions"]
                                        ),
                                        "latency_seconds": round(
                                            elapsed, 3
                                        ),
                                        "error": None,
                                    })

                                except requests.RequestException as exc:
                                    output_rows.append({
                                        "row_id": row_index,
                                        "transcription": text,
                                        "model": model_name,
                                        "predicted_specialty": None,
                                        "confidence": None,
                                        "top_predictions": None,
                                        "latency_seconds": None,
                                        "error": str(exc),
                                    })

                                completed += 1

                                progress.progress(
                                    completed / total
                                )

                                status.write(
                                    f"Processed {completed} of {total} "
                                    "predictions..."
                                )

                        output_df = pd.DataFrame(output_rows)

                        st.session_state.batch_results = output_df

                        st.success("Batch inference completed.")

        except Exception as exc:
            st.error(f"Could not read CSV: {exc}")

    if "batch_results" in st.session_state:

        output_df = st.session_state.batch_results

        st.markdown("### Batch prediction results")

        st.dataframe(
            output_df,
            use_container_width=True,
            hide_index=True,
        )

        csv_bytes = output_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download prediction results",
            data=csv_bytes,
            file_name="clinical_specialty_predictions.csv",
            mime="text/csv",
            use_container_width=True,
        )

        successful = output_df[
            output_df["error"].isna()
        ]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total predictions",
            len(output_df),
        )

        col2.metric(
            "Successful",
            len(successful),
        )

        col3.metric(
            "Failed",
            output_df["error"].notna().sum(),
        )


# ============================================================
# PAGE 4: PREDICTION HISTORY
# ============================================================

elif page == "Prediction History":

    st.title("Prediction History")

    st.write(
        "Review predictions made during this Streamlit session."
    )

    history_df = make_history_dataframe()

    if history_df.empty:

        st.info(
            "No predictions yet. Run a single prediction or "
            "model comparison first."
        )

    else:

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total predictions",
            len(history_df),
        )

        col2.metric(
            "Unique transcriptions",
            history_df["transcription"].nunique(),
        )

        col3.metric(
            "Models used",
            history_df["model"].nunique(),
        )

        st.markdown("### Prediction records")

        st.dataframe(
            history_df.sort_values(
                "timestamp",
                ascending=False,
            ),
            use_container_width=True,
            hide_index=True,
        )

        csv_data = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Export history as CSV",
            data=csv_data,
            file_name="prediction_history.csv",
            mime="text/csv",
        )

        if st.button(
            "Clear prediction history",
            type="secondary",
        ):
            st.session_state.history = []
            st.session_state.last_results = []
            st.rerun()
