"""Upload Image page — dissertation inference demonstration."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.components.inference_display import (
    render_adaptive_beta_section,
    render_compare_all_models,
    render_experiment_metrics,
    render_image_information,
    render_model_about,
    render_performance_dashboard,
    render_prediction_card,
    render_prediction_explanation,
    render_section_header,
    render_training_summary_card,
)
from dashboard.components.page_header import render_page_header
from dashboard.components.styles import inject_global_styles
from dashboard.services.checkpoint_loader import (
    CheckpointLoadError,
    CheckpointNotFoundError,
    get_model_definitions,
    load_model,
)
from dashboard.services.experiment_reader import get_experiment_report
from dashboard.services.image_info import get_image_information
from dashboard.services.model_about import build_model_about_info
from dashboard.services.model_comparison import predict_all_models
from dashboard.services.performance_stats import build_performance_snapshot
from dashboard.services.prediction_explanation import build_prediction_explanation
from dashboard.services.predictor import InferenceError, predict_image
from dashboard.services.preprocessing import (
    InvalidImageError,
    UnsupportedImageFormatError,
    load_uploaded_image,
)
from dashboard.utils.presentation import is_presentation_mode

inject_global_styles(presentation_mode=is_presentation_mode())

render_page_header(
    "Upload Image",
    "Upload an external image, run inference with trained TRADES defense models, "
    "and explore experiment metrics for your dissertation demonstration.",
)

model_definitions = get_model_definitions()
model_options = {definition.display_name: definition.key for definition in model_definitions}

upload_col, preview_col = st.columns([1, 1], gap="large")

with upload_col:
    render_section_header("Step 1", "Upload image")
    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png", "bmp"],
        help="Supported formats: JPG, JPEG, PNG, BMP.",
    )

    render_section_header("Step 2", "Select model")
    selected_label = st.selectbox(
        "Defense model",
        options=list(model_options.keys()),
    )
    selected_model_key = model_options[selected_label]

    action_col1, _ = st.columns([1, 1])
    with action_col1:
        predict_clicked = st.button("Predict", type="primary", use_container_width=True)

uploaded_image: Image.Image | None = None
upload_error: str | None = None
image_info = None

if uploaded_file is not None:
    try:
        uploaded_image = load_uploaded_image(uploaded_file.getvalue(), uploaded_file.name)
        image_info = get_image_information(uploaded_image, uploaded_file.name)
    except UnsupportedImageFormatError as exc:
        upload_error = str(exc)
    except InvalidImageError as exc:
        upload_error = str(exc)

with preview_col:
    render_section_header("Preview")
    if upload_error:
        st.error(upload_error)
    elif uploaded_image is not None:
        st.image(uploaded_image, caption="Uploaded image", use_container_width=True)
        if image_info is not None:
            render_image_information(image_info)
    else:
        st.markdown(
            """
            <div class="placeholder-box" style="min-height: 280px;">
                Upload an image to preview it here.<br><br>
                Image metadata and preprocessing details will appear beside the preview.
            </div>
            """,
            unsafe_allow_html=True,
        )


def _require_image() -> bool:
    if uploaded_file is None or uploaded_image is None:
        st.warning("Please upload a valid image before running inference.")
        return False
    return True


if predict_clicked:
    if _require_image() and uploaded_image is not None:
        try:
            prediction = predict_image(selected_model_key, uploaded_image)
            loaded_model = load_model(selected_model_key)
            experiment = get_experiment_report(
                model_name=loaded_model.definition.display_name,
                checkpoint_path=loaded_model.checkpoint_path,
                checkpoint_metadata=loaded_model.checkpoint_metadata,
            )
            explanation = build_prediction_explanation(prediction)
            performance = build_performance_snapshot(loaded_model, prediction)
            about_info = build_model_about_info(loaded_model, experiment)

            st.session_state["last_prediction"] = prediction
            st.session_state["last_loaded_model_key"] = selected_model_key
            st.session_state["last_experiment"] = experiment
            st.session_state["last_explanation"] = explanation
            st.session_state["last_performance"] = performance
            st.session_state["last_about"] = about_info
        except CheckpointNotFoundError as exc:
            st.error(str(exc))
        except CheckpointLoadError:
            st.error("The selected checkpoint could not be loaded. Please verify the file on disk.")
        except InferenceError:
            st.error("Inference failed for the uploaded image. Please try another image or model.")
        except Exception:
            st.error("An unexpected error occurred during prediction.")

if "last_prediction" in st.session_state:
    st.markdown("---")
    render_section_header("Prediction Results")
    render_prediction_card(st.session_state["last_prediction"])
    render_prediction_explanation(st.session_state["last_explanation"])
    render_performance_dashboard(st.session_state["last_performance"])
    render_experiment_metrics(st.session_state["last_experiment"])
    render_training_summary_card(st.session_state["last_experiment"])
    render_adaptive_beta_section(st.session_state["last_experiment"].adaptive_summary)
    render_model_about(st.session_state["last_about"])

    st.markdown("---")
    render_section_header("Compare All Models")
    run_all_clicked = st.button("Run All Models", type="secondary", use_container_width=False)
    if run_all_clicked and uploaded_image is not None:
        try:
            st.session_state["comparison_rows"] = predict_all_models(uploaded_image)
        except Exception:
            st.warning("Unable to complete the all-models comparison. Please try again.")

if "comparison_rows" in st.session_state:
    st.markdown("---")
    render_compare_all_models(st.session_state["comparison_rows"])
