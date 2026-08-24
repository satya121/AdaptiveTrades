"""Attack Simulator page — adversarial attack demonstration."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.components.attack_display import (
    render_adaptive_controller_insights,
    render_attack_evaluation_report,
    render_attack_statistics,
    render_before_after_cards,
    render_export_section,
    render_perturbation_visualization,
    render_robustness_comparison_table,
    render_robustness_score,
)
from dashboard.components.page_header import render_page_header
from dashboard.components.styles import inject_global_styles
from dashboard.services.adversarial_attack import AttackParameters, generate_adversarial_example
from dashboard.services.checkpoint_loader import get_model_definitions, load_model
from dashboard.services.experiment_reader import get_experiment_report
from dashboard.services.preprocessing import (
    InvalidImageError,
    UnsupportedImageFormatError,
    get_normalization_stats,
    load_uploaded_image,
)
from dashboard.services.robustness_comparison import compare_all_models_under_attack
from dashboard.services.robustness_scoring import compute_robustness_score
from dashboard.utils.presentation import is_presentation_mode
from dashboard.utils.tensor_viz import compute_perturbation_stats, perturbation_heatmap
from utils.config_loader import load_config

inject_global_styles(presentation_mode=is_presentation_mode())

render_page_header(
    "Attack Simulator",
    "Generate FGSM or PGD adversarial examples, compare predictions before and after attack, "
    "and evaluate robustness across all trained defense models.",
)

config = load_config()
eval_attack = config["evaluation_attack"]
model_definitions = get_model_definitions()
model_options = {d.display_name: d.key for d in model_definitions}

st.markdown(
    '<div class="info-banner">Workflow: upload an image, configure model and attack settings, '
    "generate the adversarial sample, then run cross-model prediction for a full evaluation report.</div>",
    unsafe_allow_html=True,
)

setup_col, preview_col = st.columns([1.05, 0.95], gap="large")

with setup_col:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.markdown('<p class="panel-card-title"><span class="step-badge">1</span>Image Upload</p>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Select image (JPG, PNG, BMP)",
        type=["jpg", "jpeg", "png", "bmp"],
        label_visibility="collapsed",
    )
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.markdown('<p class="panel-card-title"><span class="step-badge">2</span>Model & Attack</p>', unsafe_allow_html=True)
    selected_label = st.selectbox("Defense model", list(model_options.keys()))
    selected_model_key = model_options[selected_label]
    attack_choice = st.selectbox("Attack method", ["None", "FGSM", "PGD"])
    attack_type = attack_choice.lower()
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.markdown('<p class="panel-card-title"><span class="step-badge">3</span>Attack Parameters</p>', unsafe_allow_html=True)
    epsilon = st.slider(
        "Epsilon (ε)",
        min_value=0.0,
        max_value=0.1,
        value=float(eval_attack["fgsm_epsilon"]),
        step=0.001,
        format="%.3f",
    )
    alpha = float(eval_attack["pgd_alpha"])
    steps = int(eval_attack["pgd_steps"])
    restarts = 1
    if attack_type == "pgd":
        alpha = st.slider("Alpha (α)", 0.001, 0.02, float(eval_attack["pgd_alpha"]), 0.001, format="%.3f")
        steps = st.slider("PGD steps", 1, 40, int(eval_attack["pgd_steps"]))
        restarts = int(eval_attack.get("pgd_restarts", 1))
        st.caption(f"Evaluation-aligned settings: {steps} steps · {restarts} restarts")
    elif attack_type == "fgsm":
        st.caption("Single-step FGSM attack using signed gradient perturbation.")
    else:
        st.caption("Clean inference only — no perturbation applied.")
    st.markdown("</div>", unsafe_allow_html=True)

    action_col1, action_col2 = st.columns(2)
    with action_col1:
        generate_clicked = st.button("Generate Adversarial Image", type="primary", use_container_width=True)
    with action_col2:
        run_prediction_clicked = st.button("Run Cross-Model Analysis", type="secondary", use_container_width=True)

uploaded_image: Image.Image | None = None
upload_error: str | None = None

if uploaded_file is not None:
    try:
        uploaded_image = load_uploaded_image(uploaded_file.getvalue(), uploaded_file.name)
    except UnsupportedImageFormatError as exc:
        upload_error = str(exc)
    except InvalidImageError as exc:
        upload_error = str(exc)

with preview_col:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.markdown('<p class="panel-card-title">Input Preview</p>', unsafe_allow_html=True)
    if upload_error:
        st.error(upload_error)
    elif uploaded_image is not None:
        st.image(uploaded_image, use_container_width=True)
        st.caption(f"{uploaded_file.name} · {uploaded_image.size[0]}×{uploaded_image.size[1]} px")
    else:
        st.markdown(
            '<div class="placeholder-box" style="min-height:240px;">Upload an image to preview it here.</div>',
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)

if generate_clicked:
    if uploaded_image is None:
        st.warning("Please upload a valid image before generating an adversarial example.")
    else:
        try:
            attack = AttackParameters(
                attack_type=attack_type,  # type: ignore[arg-type]
                epsilon=epsilon,
                alpha=alpha,
                steps=steps,
                random_start=bool(eval_attack.get("random_start", True)),
                restarts=restarts,
            )
            result = generate_adversarial_example(selected_model_key, uploaded_image, attack)
            score = compute_robustness_score(result.clean_prediction, result.adv_prediction)
            mean, std = get_normalization_stats()
            heatmap = perturbation_heatmap(result.clean_tensor, result.adv_tensor, list(mean), list(std))
            stats = compute_perturbation_stats(result.clean_tensor, result.adv_tensor, list(mean), list(std))
            loaded = load_model(selected_model_key)
            experiment = get_experiment_report(
                model_name=loaded.definition.display_name,
                checkpoint_path=loaded.checkpoint_path,
                checkpoint_metadata=loaded.checkpoint_metadata,
            )
            st.session_state["attack_result"] = result
            st.session_state["attack_score"] = score
            st.session_state["attack_heatmap"] = heatmap
            st.session_state["attack_stats"] = stats
            st.session_state["attack_experiment"] = experiment
            st.session_state["attack_original_image"] = uploaded_image
            st.session_state.pop("attack_comparison_rows", None)
            st.success("Adversarial example generated successfully.")
        except Exception:
            st.error("Failed to generate adversarial image. Check the uploaded image and selected model.")

if run_prediction_clicked:
    if "attack_result" not in st.session_state:
        st.warning("Generate an adversarial image first.")
    else:
        original = st.session_state.get("attack_original_image")
        attack_result = st.session_state["attack_result"]
        if original is not None:
            try:
                rows = compare_all_models_under_attack(original, attack_result.adv_image)
                st.session_state["attack_comparison_rows"] = rows
                st.success("Cross-model robustness analysis completed.")
            except Exception:
                st.warning("Cross-model robustness comparison failed.")

if "attack_result" in st.session_state:
    attack_result = st.session_state["attack_result"]
    score = st.session_state["attack_score"]
    heatmap = st.session_state["attack_heatmap"]
    stats = st.session_state["attack_stats"]
    experiment = st.session_state["attack_experiment"]
    comparison_rows = st.session_state.get("attack_comparison_rows")

    st.markdown("---")
    st.markdown(
        f"""
        <div class="attack-summary-bar">
            <strong>Selected model:</strong> {attack_result.clean_prediction.model_name} &nbsp;|&nbsp;
            <strong>Attack:</strong> {attack_result.attack_type} &nbsp;|&nbsp;
            <strong>Robustness score:</strong> {score.robustness_score:.1f}/100 &nbsp;|&nbsp;
            <strong>Prediction changed:</strong> {"YES" if score.prediction_changed else "NO"}
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_overview, tab_perturb, tab_robust, tab_report, tab_export = st.tabs(
        ["Overview", "Perturbation Analysis", "Robustness", "Evaluation Report", "Export"]
    )

    with tab_overview:
        render_before_after_cards(attack_result, score)
        render_attack_statistics(attack_result)
        render_robustness_score(score)

    with tab_perturb:
        render_perturbation_visualization(attack_result, heatmap, stats)

    with tab_robust:
        render_adaptive_controller_insights(experiment)
        if comparison_rows:
            render_robustness_comparison_table(comparison_rows)
        else:
            st.info("Click **Run Cross-Model Analysis** to compare all five defense models.")

    with tab_report:
        render_attack_evaluation_report(attack_result, score, comparison_rows)

    with tab_export:
        render_export_section(attack_result, score, comparison_rows)
