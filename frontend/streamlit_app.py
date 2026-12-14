"""Streamlit frontend for the clinical specialty classifier.

Talks to the FastAPI backend (start it first with `uvicorn app.main:app`), then run:

    streamlit run frontend/streamlit_app.py
"""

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


# ============================================================
# API HELPERS
# ============================================================

def check_api_health():
    """Check whether the FastAPI backend is running.

    Returns:
        (True, /health JSON) if the backend answered, otherwise (False, error message).
    """
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        response.raise_for_status()
        return True, response.json()
    except requests.RequestException as exc:
        return False, str(exc)


def fetch_models():
    """Ask the backend which models it has loaded (best first)."""
    try:
        response = requests.get(f"{API_URL}/models", timeout=5)
        response.raise_for_status()
        return response.json()["models"]
    except (requests.RequestException, KeyError, ValueError):
        return []


def predict_transcription(transcription, model_id):
    """Send one transcription to the FastAPI prediction endpoint.

    Returns:
        the /predict JSON response.

    Raises:
        requests.RequestException: the request failed or returned an error status.
    """

    response = requests.post(
        f"{API_URL}/predict",
        json={"transcription": transcription, "model": model_id},
        timeout=180,
    )

    response.raise_for_status()
    return response.json()


def run_prediction(transcription, selected_models):
    """Run one transcription through one or more models.

    Args:
        transcription: text to classify.
        selected_models: display labels of the models to use.

    Returns:
        one dict per model with the prediction, top predictions and latency.
    """

    results = []

    for display_name in selected_models:
        model_id = MODEL_NAMES[display_name]

        start_time = time.perf_counter()
        result = predict_transcription(transcription, model_id)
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

if "last_results_single" not in st.session_state:
    st.session_state.last_results_single = []

if "last_results_compare" not in st.session_state:
    st.session_state.last_results_compare = []

if "transcription_text" not in st.session_state:
    st.session_state.transcription_text = ""


# ============================================================
# BACKEND STATUS + MODEL LIST (loaded dynamically from the API)
# ============================================================

api_ok, api_status = check_api_health()

MODELS = fetch_models() if api_ok else []

BEST_MARK = "★"


def display_label(model):
    """Label shown in the UI; the best configuration of each family gets a ★ prefix."""
    return f"{BEST_MARK} {model['label']}" if model.get("best_in_family") else model["label"]


# display label -> model id, and display label -> metadata (API order: by family)
MODEL_NAMES = {display_label(m): m["id"] for m in MODELS}
MODEL_INFO = {display_label(m): m for m in MODELS}
MODEL_OPTIONS = list(MODEL_NAMES.keys())

# The best model of each family (strongest family first)
BEST_OPTIONS = [label for label, m in MODEL_INFO.items() if m.get("best_in_family")]
DEFAULT_OPTION = BEST_OPTIONS[0] if BEST_OPTIONS else (MODEL_OPTIONS[0] if MODEL_OPTIONS else None)


def format_metric(mean, std=None):
    """Format a test metric as "0.857 ± 0.012" ("n/a" if the metric is not recorded)."""
    if mean is None:
        return "n/a"
    return f"{mean:.3f}" if std is None else f"{mean:.3f} ± {std:.3f}"


def require_models():
    """Stop the page with a clear message if no model is available."""
    if not MODEL_OPTIONS:
        st.error(
            "No models are available. Start the FastAPI backend and make "
            "sure the model files are in `models/` at the repo root."
        )
        st.stop()


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("🩺 Clinical NLP")

st.sidebar.caption(
    "Medical specialty classification from clinical transcriptions"
)

st.sidebar.divider()

if api_ok:
    st.sidebar.success("FastAPI backend connected")

    failed = api_status.get("failed_models", {})
    if failed:
        st.sidebar.warning(
            "Some models failed to load: " + ", ".join(failed.keys())
        )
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
        "Model Performance",
        "Prediction History",
    ],
)

st.sidebar.divider()

st.sidebar.markdown("### Available models")

families = {}
for m in MODELS:
    families.setdefault(m.get("family_label", m["label"]), []).append(m)

for family_label, variants in families.items():
    lines = []
    for m in variants:
        variant = f'{m.get("truncation")} {m.get("max_seq_len")}'
        line = f'{variant} · test F1 {format_metric(m.get("test_macro_f1"))}'
        lines.append(f"- **{BEST_MARK} {line}**" if m.get("best_in_family") else f"- {line}")
    st.sidebar.markdown(f"**{family_label}**\n" + "\n".join(lines))

st.sidebar.caption(
    f"{BEST_MARK} = best configuration of its family, selected by mean "
    "validation macro-F1."
)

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

    # At most 3 cards per row so long specialty names stay readable
    for start in range(0, len(results), 3):
        chunk = results[start:start + 3]
        columns = st.columns(len(chunk))

        for column, result in zip(columns, chunk):
            with column:
                st.metric(
                    label=result["model"],
                    value=result["predicted_specialty"],
                    delta=f'{result["confidence"]:.1%} model confidence',
                    delta_color="off",
                )

                st.caption(
                    f'Inference time: {result["latency_seconds"]:.3f}s'
                )

    st.divider()

    for result in results:
        st.markdown(f"#### {result['model']}")

        chart_data = pd.DataFrame(result["top_predictions"])

        chart_data["confidence_percent"] = chart_data["confidence"] * 100

        chart_data = chart_data.sort_values(
            "confidence_percent",
            ascending=True,
        )

        st.bar_chart(
            chart_data.set_index("specialty")["confidence_percent"],
            horizontal=True,
        )

        st.caption(
            "Top predictions only. Percentages represent the model's "
            "softmax scores, not calibrated clinical certainty."
        )


def add_to_history(transcription, results):
    """Save each model's prediction to session history."""

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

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
    """Session prediction history as a DataFrame (empty if nothing was predicted)."""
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

    require_models()

    # Clear button BEFORE the text area
    if st.button("Clear transcription"):
        st.session_state.transcription_text = ""
        st.session_state.last_results_single = []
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

    st.caption(f"Word count: {len(transcription.split())}")

    col1, col2 = st.columns([1, 1])

    with col1:
        selected_model = st.selectbox(
            "Select classification model",
            MODEL_OPTIONS,
            index=MODEL_OPTIONS.index(DEFAULT_OPTION),
            help=f"{BEST_MARK} marks the best configuration of each model family.",
        )

    with col2:
        run_scope = st.radio(
            "Models to run",
            ["Selected model", "Best of each family", "All models"],
            horizontal=True,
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
            selected_models = {
                "Selected model": [selected_model],
                "Best of each family": BEST_OPTIONS,
                "All models": MODEL_OPTIONS,
            }[run_scope]

            try:
                with st.spinner("Running model inference..."):
                    results = run_prediction(transcription, selected_models)

                st.session_state.last_results_single = results

                add_to_history(transcription, results)

            except requests.RequestException as exc:
                st.error(f"Prediction request failed: {exc}")

    if st.session_state.last_results_single:
        display_prediction_results(st.session_state.last_results_single)


# ============================================================
# PAGE 2: MODEL COMPARISON
# ============================================================

elif page == "Model Comparison":

    st.title("Model Comparison")

    st.write(
        "Run the same clinical transcription through several models "
        "and compare their predicted specialties."
    )

    require_models()

    if st.button("Clear transcription"):
        st.session_state.comparison_text = ""
        st.session_state.last_results_compare = []
        st.rerun()

    comparison_text = st.text_area(
        "Clinical transcription",
        height=250,
        placeholder="Paste a clinical transcription here...",
        key="comparison_text",
    )

    compare_models = st.multiselect(
        "Models to compare",
        MODEL_OPTIONS,
        default=BEST_OPTIONS,
        help=f"Defaults to the best ({BEST_MARK}) configuration of each family.",
    )

    if st.button(
        "Compare models",
        type="primary",
        use_container_width=True,
    ):

        if not comparison_text.strip():
            st.warning("Please enter a transcription.")

        elif not compare_models:
            st.warning("Select at least one model.")

        elif not api_ok:
            st.error("FastAPI backend is unavailable.")

        else:
            try:
                with st.spinner("Comparing models..."):
                    results = run_prediction(comparison_text, compare_models)

                st.session_state.last_results_compare = results

                add_to_history(comparison_text, results)

                st.success("Comparison completed.")

            except requests.RequestException as exc:
                st.error(f"Comparison failed: {exc}")

    results = st.session_state.last_results_compare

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

        predictions = [r["predicted_specialty"] for r in results]

        if len(set(predictions)) == 1:
            st.success("All selected models predicted the same specialty.")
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

    require_models()

    uploaded_file = st.file_uploader(
        "Upload transcription CSV",
        type=["csv"],
    )

    batch_models = st.multiselect(
        "Models to run",
        MODEL_OPTIONS,
        default=[DEFAULT_OPTION],  # best model by default
    )

    if uploaded_file is not None:

        try:
            batch_df = pd.read_csv(uploaded_file)

            st.markdown("### Uploaded data")

            st.dataframe(batch_df.head(10), use_container_width=True)

            if "transcription" not in batch_df.columns:
                st.error(
                    "Your CSV must contain a column named `transcription`."
                )

            else:
                valid_rows = batch_df[batch_df["transcription"].notna()].copy()

                valid_rows["transcription"] = (
                    valid_rows["transcription"].astype(str).str.strip()
                )

                valid_rows = valid_rows[valid_rows["transcription"] != ""]

                st.info(f"{len(valid_rows)} valid transcriptions found.")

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
                                    result = predict_transcription(text, model_id)
                                    elapsed = time.perf_counter() - start

                                    output_rows.append({
                                        "row_id": row_index,
                                        "transcription": text,
                                        "model": model_name,
                                        "predicted_specialty":
                                            result["predicted_specialty"],
                                        "confidence": result["confidence"],
                                        "top_predictions": str(
                                            result["top_predictions"]
                                        ),
                                        "latency_seconds": round(elapsed, 3),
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

                                progress.progress(completed / total)

                                status.write(
                                    f"Processed {completed} of {total} "
                                    "predictions..."
                                )

                        st.session_state.batch_results = pd.DataFrame(
                            output_rows
                        )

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

        st.download_button(
            "Download prediction results",
            data=output_df.to_csv(index=False).encode("utf-8"),
            file_name="clinical_specialty_predictions.csv",
            mime="text/csv",
            use_container_width=True,
        )

        successful = output_df[output_df["error"].isna()]

        col1, col2, col3 = st.columns(3)

        col1.metric("Total predictions", len(output_df))
        col2.metric("Successful", len(successful))
        col3.metric("Failed", output_df["error"].notna().sum())


# ============================================================
# PAGE 4: MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    st.title("Model Performance")

    st.write(
        "Results on the held-out, stratified test split from the "
        "training notebook: mean ± std over 3 training seeds. "
        f"{BEST_MARK} marks the configuration of each family with the highest "
        "mean validation macro-F1, the selection rule used in the notebook."
    )

    require_models()

    perf_df = pd.DataFrame([
        {
            "Model": display_label(m),
            "Family": m.get("family_label", ""),
            "Best in family": BEST_MARK if m.get("best_in_family") else "",
            "Truncation": f'{m.get("truncation")} {m.get("max_seq_len")}',
            "Val macro-F1 (mean ± std)": format_metric(
                m.get("val_macro_f1"), m.get("val_macro_f1_std")
            ),
            "Test accuracy": m["test_accuracy"],
            "Test macro-F1": m["test_macro_f1"],
            "Accuracy (mean ± std)": format_metric(
                m["test_accuracy"], m.get("test_accuracy_std")
            ),
            "Macro-F1 (mean ± std)": format_metric(
                m["test_macro_f1"], m.get("test_macro_f1_std")
            ),
        }
        for m in MODELS
    ])

    st.dataframe(
        perf_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Test accuracy": st.column_config.ProgressColumn(
                "Test accuracy", min_value=0.0, max_value=1.0, format="%.3f"
            ),
            "Test macro-F1": st.column_config.ProgressColumn(
                "Test macro-F1", min_value=0.0, max_value=1.0, format="%.3f"
            ),
        },
    )

    chart_df = (
        perf_df.set_index("Model")[["Test accuracy", "Test macro-F1"]]
        .astype(float)
        .dropna()
    )

    # Metrics are filled in from the final training run; skip the chart until then.
    if chart_df.empty:
        st.info("Test metrics have not been recorded for the loaded models yet.")
    else:
        st.bar_chart(chart_df, horizontal=True)

    st.caption(
        "Macro-F1 weights every specialty equally, so it is lower than "
        "accuracy when small classes are harder to predict. The best "
        "configuration is chosen on validation data, so a non-starred variant "
        "can score slightly higher on the test split (e.g. Bio_ClinicalBERT "
        "head_tail); such gaps are within the seed-to-seed spread."
    )


# ============================================================
# PAGE 5: PREDICTION HISTORY
# ============================================================

elif page == "Prediction History":

    st.title("Prediction History")

    st.write("Review predictions made during this Streamlit session.")

    history_df = make_history_dataframe()

    if history_df.empty:

        st.info(
            "No predictions yet. Run a single prediction or "
            "model comparison first."
        )

    else:

        col1, col2, col3 = st.columns(3)

        col1.metric("Total predictions", len(history_df))
        col2.metric("Unique transcriptions", history_df["transcription"].nunique())
        col3.metric("Models used", history_df["model"].nunique())

        st.markdown("### Prediction records")

        st.dataframe(
            history_df.sort_values("timestamp", ascending=False),
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "Export history as CSV",
            data=history_df.to_csv(index=False).encode("utf-8"),
            file_name="prediction_history.csv",
            mime="text/csv",
        )

        if st.button("Clear prediction history", type="secondary"):
            st.session_state.history = []
            st.session_state.last_results_single = []
            st.session_state.last_results_compare = []
            st.rerun()