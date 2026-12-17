"""FreshVision AI - Streamlit Web Application.

Intelligent Food Freshness Detection and Quality Inspection System.
Run with: python -m streamlit run app.py
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from modules.auth import (
    AuthError,
    UserAccount,
    authenticate_user,
    init_auth_db,
    register_user,
)
from modules.dashboard import (
    clear_inspection_history,
    compute_dashboard_metrics,
    load_inspection_history,
    record_inspection,
)
from modules.gradcam import generate_gradcam_overlay
from modules.prediction import (
    ModelNotFoundError,
    load_trained_model,
    predict_image,
)
from modules.preprocessing import InvalidImageError, preprocess_for_model
from modules.report_generator import (
    ReportGenerationError,
    generate_csv_report_bytes,
    generate_pdf_report_bytes,
)
from utils.helpers import (
    FOOD_SAFETY_DISCLAIMER,
    HISTORY_PATH,
    LOGO_PATH,
    METRICS_PATH,
    check_dataset_status,
    check_model_artifacts,
    ensure_project_directories,
    generate_inspection_id,
    get_supported_foods,
    load_json_if_exists,
)

# ---------------------------------------------------------------------------
# Page Configuration & Custom Theme Styling (Green, White, Dark Teal)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="FreshVision AI | Check Freshness. Ensure Quality.",
    page_icon="🍏",
    layout="wide",
    initial_sidebar_state="expanded",
)

ensure_project_directories()
init_auth_db()

CUSTOM_CSS = """
<style>
    :root {
        --fv-teal: #0F4C5C;
        --fv-teal-deep: #093540;
        --fv-green: #2E7D32;
        --fv-emerald: #10B981;
        --fv-green-light: #E8F5E9;
        --fv-bg: #F4FAF6;
        --fv-card: #FFFFFF;
        --fv-border: #D5E8DC;
    }
    .stApp {
        background: radial-gradient(circle at top right, #ECFDF5 0%, #F6FBF8 48%, #F8FAFC 100%);
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0F4C5C 0%, #08303B 100%);
        color: #FFFFFF;
    }
    section[data-testid="stSidebar"] * {
        color: #F1F5F9 !important;
    }
    section[data-testid="stSidebar"] .stRadio label {
        padding: 7px 10px;
        border-radius: 10px;
        transition: background-color 0.2s ease;
    }
    .fv-hero {
        background: linear-gradient(135deg, #093540 0%, #0F4C5C 48%, #2E7D32 100%);
        color: #FFFFFF;
        padding: 32px 36px;
        border-radius: 20px;
        margin-bottom: 22px;
        box-shadow: 0 14px 34px rgba(15, 76, 92, 0.18);
        border: 1px solid rgba(255, 255, 255, 0.14);
    }
    .fv-hero h1 {
        color: #FFFFFF !important;
        margin: 0 0 8px 0;
        font-size: 2.25rem;
        letter-spacing: -0.02em;
    }
    .fv-hero p {
        color: #DCFCE7 !important;
        margin: 0;
        font-size: 1.05rem;
        line-height: 1.5;
    }
    .fv-pill-row {
        margin-top: 16px;
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
    }
    .fv-status-pill {
        display: inline-block;
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.26);
        color: #FFFFFF;
        padding: 5px 13px;
        border-radius: 999px;
        font-size: 0.84rem;
        font-weight: 600;
    }
    .fv-card {
        background-color: #FFFFFF;
        border: 1px solid #D8ECE1;
        border-radius: 16px;
        padding: 22px 24px;
        box-shadow: 0 6px 20px rgba(15, 76, 92, 0.06);
        margin-bottom: 18px;
    }
    .fv-clarify-box {
        background: linear-gradient(180deg, #FFFFFF 0%, #F4FBF7 100%);
        border: 1px solid #B7DEC5;
        border-left: 5px solid #0F4C5C;
        border-radius: 14px;
        padding: 18px 20px;
        margin-top: 12px;
        box-shadow: 0 4px 14px rgba(15, 76, 92, 0.05);
    }
    .fv-step-card {
        background-color: #FFFFFF;
        border: 1px solid #DCEEE3;
        border-top: 4px solid #2E7D32;
        border-radius: 14px;
        padding: 18px;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.04);
        height: 100%;
    }
    .fv-user-card {
        background: rgba(255, 255, 255, 0.10);
        border: 1px solid rgba(255, 255, 255, 0.20);
        border-radius: 12px;
        padding: 12px 14px;
        margin: 8px 0 12px 0;
    }
    .fv-badge-fresh {
        display: inline-block;
        background-color: #E8F5E9;
        color: #1B5E20;
        border: 1px solid #81C784;
        padding: 6px 14px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.95rem;
    }
    .fv-badge-rotten {
        display: inline-block;
        background-color: #FFEBEE;
        color: #B71C1C;
        border: 1px solid #E57373;
        padding: 6px 14px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.95rem;
    }
    .fv-badge-uncertain {
        display: inline-block;
        background-color: #FFF8E1;
        color: #92400E;
        border: 1px solid #FBBF24;
        padding: 6px 14px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.95rem;
    }
    .fv-chip {
        display: inline-block;
        background-color: #E8F5E9;
        color: #0F4C5C;
        border: 1px solid #B7DEC5;
        padding: 6px 13px;
        border-radius: 999px;
        margin: 4px 6px 4px 0;
        font-weight: 600;
        font-size: 0.88rem;
    }
    .fv-disclaimer {
        background-color: #FEF2F2;
        border-left: 5px solid #C62828;
        color: #7F1D1D;
        padding: 13px 18px;
        border-radius: 10px;
        font-size: 0.9rem;
        margin-top: 14px;
    }
    .fv-auth-feature {
        background: #FFFFFF;
        border: 1px solid #D8ECE1;
        border-radius: 12px;
        padding: 14px 16px;
        margin-bottom: 10px;
        box-shadow: 0 3px 10px rgba(15, 76, 92, 0.04);
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

NAV_PAGES = [
    "Home",
    "Freshness Detection",
    "AI Analysis",
    "Grad-CAM Explanation",
    "Inspection Dashboard",
    "Reports",
    "About Project",
]

PRODUCE_STORAGE_TIPS: dict[str, str] = {
    "Apple": "Store apples in a cool, dry place or the refrigerator crisper drawer (1–4 °C), away from ethylene-sensitive leafy greens.",
    "Banana": "Keep bananas at room temperature until ripe; once yellow, refrigerating slows peel browning while keeping the flesh firmer.",
    "Orange": "Store oranges in a breathable mesh bag in the fridge for up to 2–3 weeks to prevent moisture buildup and mold.",
    "Mango": "Ripen firm mangoes at room temperature; transfer ripe mangoes to the refrigerator and consume within 3–5 days.",
    "Tomato": "Keep ripe tomatoes stem-side down at room temperature out of direct sunlight; refrigerate only when fully ripe to extend life.",
    "Potato": "Store potatoes in a cool, dark, well-ventilated pantry (never refrigerate or expose to light, which causes greening).",
    "Onion": "Keep whole dry onions in a cool, dark, ventilated basket—separate from potatoes so moisture doesn't accelerate sprouting.",
    "Cucumber": "Store cucumbers in the crisper drawer wrapped loosely in a paper towel to prevent condensation and soft spots.",
    "Capsicum": "Keep bell peppers/capsicum dry and unwashed in the refrigerator crisper drawer; use within 5–7 days.",
    "Bitter Gourd": "Store bitter gourd wrapped in a perforated bag in the refrigerator vegetable drawer and use within 3–4 days.",
    "Okra": "Keep okra completely dry in a paper bag inside the fridge; moisture quickly causes sliminess and dark spots.",
}


def format_inspection_clarification(inspection: dict[str, Any]) -> str:
    """Format a clear, structured explanation of an inspection result."""
    pred = inspection["prediction"]
    gradcam = inspection.get("gradcam")
    prep = inspection["preprocessed"]

    if pred.freshness == "FRESH":
        verdict_headline = "**FRESH** — Passed visual quality screening"
        action_line = (
            "Visual appearance matches healthy training samples. Still rinse before eating and "
            "perform a quick smell/touch check."
        )
    elif pred.freshness == "ROTTEN":
        verdict_headline = "**ROTTEN** — Flagged for visible spoilage cues"
        action_line = (
            "Visible signs associated with decay, bruising, discoloration, or mold were detected. "
            "Discard or manually inspect closely before any use."
        )
    else:
        verdict_headline = "**UNCERTAIN** — Manual review recommended"
        action_line = (
            "The model could not reach a high-confidence, unambiguous decision. "
            "Retake a well-lit close-up photo against a plain background."
        )

    lines = [
        f"### Clarified Inspection Summary — `{inspection['inspection_id']}`",
        "",
        f"- **Identified Produce:** `{pred.food_category}`",
        f"- **Freshness Verdict:** {verdict_headline}",
        f"- **Model Visual Confidence:** **{pred.confidence_pct:.2f}%** ({pred.confidence_indicator['level']})",
        f"- **Fresh vs. Rotten Split:** Fresh `{pred.fresh_prob * 100:.1f}%` | Rotten `{pred.rotten_prob * 100:.1f}%` (Margin over #2: `{pred.margin * 100:.1f}%`)",
        f"- **Image Quality Check:** `{prep.width}×{prep.height}px` `{prep.image_format}`, sharpness `{prep.sharpness_score:.1f}`, brightness `{prep.mean_brightness:.1f}`",
        "",
    ]
    if gradcam is not None:
        lines.extend(
            [
                "#### Why the AI Predicted This (Grad-CAM Clarification)",
                f"{gradcam.explanation}",
                "",
            ]
        )
    if pred.warnings:
        lines.append("#### Warnings & Quality Notes")
        for w in pred.warnings:
            lines.append(f"- {w}")
        lines.append("")
    storage_tip = PRODUCE_STORAGE_TIPS.get(pred.food_category)
    if storage_tip:
        lines.extend([f"#### Storage Tip ({pred.food_category})", f"{storage_tip}", ""])
    lines.extend(
        [
            "#### Recommended Next Step",
            f"{action_line}",
            "",
            f"> *{FOOD_SAFETY_DISCLAIMER}*",
        ]
    )
    return "\n".join(lines)


@st.cache_resource(show_spinner="Loading FreshVision AI CNN model...")
def get_cached_model():
    """Cache the loaded Keras model across Streamlit reruns."""
    return load_trained_model()


def init_session_state() -> None:
    """Initialize required Streamlit session state variables."""
    defaults: dict[str, Any] = {
        "nav_page": "Home",
        "current_user": None,
        "last_inspection": None,
        "pending_upload_bytes": None,
        "pending_upload_name": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def complete_user_login(user: UserAccount) -> None:
    """Persist authenticated account in session state."""
    st.session_state["current_user"] = user
    st.session_state["nav_page"] = "Home"


def sign_out_user() -> None:
    """Clear active user session cleanly."""
    st.session_state["current_user"] = None
    st.session_state["nav_page"] = "Home"


def render_auth_portal(model_status: dict[str, Any], supported_foods: list[str]) -> None:
    """Render an elegant Sign In / Create Account entry screen."""
    col_brand, col_form = st.columns([1.15, 0.95], gap="large")

    with col_brand:
        hero_col1, hero_col2 = st.columns([0.18, 0.82])
        with hero_col1:
            if LOGO_PATH.is_file():
                st.image(str(LOGO_PATH), width=96)
        with hero_col2:
            st.markdown(
                """
                <div class="fv-hero" style="margin-bottom:14px;">
                    <h1>FreshVision AI</h1>
                    <p>Check Freshness. Ensure Quality. — Intelligent Produce Screening & Explainable AI</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            f"""
            <div class="fv-auth-feature">
                <b style="color:#0F4C5C;">1. Instant CNN Quality Inspection</b><br/>
                <span style="color:#475569;font-size:0.93rem;">
                    Identifies {len(supported_foods)} produce categories and classifies <b>FRESH</b> vs <b>ROTTEN</b>
                    with MobileNetV2 transfer learning.
                </span>
            </div>
            <div class="fv-auth-feature">
                <b style="color:#0F4C5C;">2. Clear & Clarified Visual Explanations</b><br/>
                <span style="color:#475569;font-size:0.93rem;">
                    Inspect Grad-CAM attention heatmaps side by side with plain-language reasoning,
                    confidence scores, and storage guidance.
                </span>
            </div>
            <div class="fv-auth-feature">
                <b style="color:#0F4C5C;">3. Live Dashboard & PDF/CSV Reports</b><br/>
                <span style="color:#475569;font-size:0.93rem;">
                    Track inspection analytics per account and export branded ReportLab PDF & Pandas CSV reports.
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(f'<div class="fv-disclaimer">{FOOD_SAFETY_DISCLAIMER}</div>', unsafe_allow_html=True)

    with col_form:
        st.markdown('<div class="fv-card">', unsafe_allow_html=True)
        st.subheader("Account Portal")
        st.caption("Sign in to your account or register a new FreshVision AI account to begin.")

        tab_login, tab_register = st.tabs(["Sign In", "Create Account"])

        with tab_login:
            with st.form("login_form", clear_on_submit=False):
                identifier = st.text_input("Username or Email", placeholder="e.g. alex_student")
                password = st.text_input("Password", type="password", placeholder="Enter your password")
                submitted = st.form_submit_button("Sign In", type="primary", use_container_width=True)
            if submitted:
                try:
                    user = authenticate_user(identifier, password)
                    complete_user_login(user)
                    st.rerun()
                except AuthError as exc:
                    st.error(str(exc))

        with tab_register:
            with st.form("register_form", clear_on_submit=False):
                reg_name = st.text_input("Full Name", placeholder="e.g. Priya Sharma")
                reg_user = st.text_input("Username", placeholder="e.g. priya_s (3–24 chars, letters/numbers/_)")
                reg_email = st.text_input("Email Address", placeholder="e.g. priya@college.edu")
                reg_role = st.selectbox("Role", ["Student", "Quality Inspector", "Faculty Reviewer", "Guest"])
                reg_pass = st.text_input("Password", type="password", placeholder="Minimum 6 characters")
                reg_pass2 = st.text_input("Confirm Password", type="password", placeholder="Re-enter password")
                reg_submitted = st.form_submit_button("Create Account & Sign In", type="primary", use_container_width=True)
            if reg_submitted:
                if reg_pass != reg_pass2:
                    st.error("Passwords do not match. Please re-enter them.")
                else:
                    try:
                        user = register_user(
                            username=reg_user,
                            full_name=reg_name,
                            email=reg_email,
                            password=reg_pass,
                            role=reg_role,
                        )
                        complete_user_login(user)
                        st.rerun()
                    except AuthError as exc:
                        st.error(str(exc))

        if model_status["ready"]:
            st.caption(f"System ready: {len(model_status['class_names'])} trained classes loaded.")
        else:
            st.caption("Model not trained yet — login still lets you explore setup & analytics.")
        st.markdown("</div>", unsafe_allow_html=True)


def render_missing_model_guide() -> None:
    """Display clear instructions when models/freshness_model.keras is not yet trained."""
    st.error(
        "Trained CNN model (`models/freshness_model.keras`) or class labels "
        "(`models/class_names.json`) were not found. FreshVision AI will never fabricate "
        "or randomize predictions."
    )
    dataset_status = check_dataset_status()
    with st.expander("How to train the FreshVision AI model (Step-by-Step)", expanded=True):
        st.markdown(
            """
            1. **Download a labelled Fruit & Vegetable Freshness Dataset** (e.g., from Kaggle):
               - *Fruits Fresh and Rotten for Classification* (`sriramr/fruits-fresh-and-rotten-for-classification`)
               - *Fresh and Stale Images of Fruits and Vegetables* (`raghavrpotdar/fresh-and-stale-images-of-fruits-and-vegetables`)
            2. **Organize the dataset** into `dataset/train/`, `dataset/validation/`, and `dataset/test/`:
               ```bash
               python prepare_dataset.py --source raw__dataset --clear
               ```
            3. **Train the MobileNetV2 Transfer Learning model**:
               ```bash
               python train_model.py --epochs 12 --fine-tune-epochs 5
               ```
            4. **Refresh this page** once `models/freshness_model.keras` is created.
            """
        )
        train_info = dataset_status["splits"]["train"]
        st.info(
            f"Current dataset status — Train classes: {train_info['num_classes']}, "
            f"Train images: {train_info['total_images']}"
        )


def run_full_inspection(image_bytes: bytes, image_name: str) -> dict[str, Any] | None:
    """Validate image, run CNN prediction, compute Grad-CAM, and log inspection."""
    try:
        preprocessed = preprocess_for_model(image_bytes, filename=image_name)
    except InvalidImageError as exc:
        st.error(f"Invalid Image Upload: {exc}")
        return None

    try:
        model, class_names = get_cached_model()
    except ModelNotFoundError:
        render_missing_model_guide()
        return None
    except ImportError as exc:
        st.error(f"TensorFlow is required for inference: {exc}")
        return None
    except Exception as exc:
        st.error(f"Unexpected error loading model: {exc}")
        return None

    with st.spinner("Running CNN classification and Grad-CAM analysis..."):
        prediction = predict_image(model, class_names, preprocessed)
        try:
            gradcam = generate_gradcam_overlay(
                model=model,
                model_input=preprocessed.model_input,
                original_rgb=preprocessed.resized_rgb,
                class_index=prediction.class_index,
                food_category=prediction.food_category,
                freshness=prediction.freshness,
            )
        except Exception as exc:
            gradcam = None
            prediction.warnings.append(f"Grad-CAM generation warning: {exc}")

    inspection_id = generate_inspection_id()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    focus_region = gradcam.focus_region if gradcam else "N/A"
    user: UserAccount | None = st.session_state.get("current_user")
    inspected_by = user.username if user else "anonymous"

    record_inspection(
        inspection_id=inspection_id,
        image_name=image_name,
        food_category=prediction.food_category,
        freshness=prediction.freshness,
        confidence_pct=prediction.confidence_pct,
        inspection_status=prediction.inspection_status,
        focus_region=focus_region,
        timestamp=timestamp,
        inspected_by=inspected_by,
    )

    payload = {
        "inspection_id": inspection_id,
        "timestamp": timestamp,
        "image_name": image_name,
        "inspected_by": inspected_by,
        "preprocessed": preprocessed,
        "prediction": prediction,
        "gradcam": gradcam,
    }
    st.session_state["last_inspection"] = payload
    return payload


def render_inspection_results(result: dict[str, Any]) -> None:
    """Display food category, freshness badge, clarified explanation, confidence bar, and Grad-CAM."""
    pred = result["prediction"]
    prep = result["preprocessed"]
    gradcam = result["gradcam"]

    st.success(f"Inspection Completed — ID: `{result['inspection_id']}` ({result['timestamp']})")

    for warn in pred.warnings:
        st.warning(warn)

    col_img, col_metrics = st.columns([1.0, 1.35], gap="large")
    with col_img:
        st.image(
            prep.original_pil,
            caption=f"Uploaded: {result['image_name']} ({prep.width}x{prep.height}px, {prep.image_format})",
            use_container_width=True,
        )

    with col_metrics:
        st.markdown("### Inspection Result")
        m1, m2, m3 = st.columns(3)
        m1.metric("Detected Produce", pred.food_category)
        m2.metric("Model Confidence", f"{pred.confidence_pct:.2f}%")
        m3.metric("Top-2 Margin", f"{pred.margin * 100:.1f}%")

        if pred.freshness == "FRESH":
            badge_html = '<span class="fv-badge-fresh">FRESH — PASSED SCREENING</span>'
        elif pred.freshness == "ROTTEN":
            badge_html = '<span class="fv-badge-rotten">ROTTEN — FLAGGED SPOILAGE</span>'
        else:
            badge_html = '<span class="fv-badge-uncertain">UNCERTAIN — MANUAL REVIEW</span>'

        st.markdown(f"**Freshness Status:** &nbsp; {badge_html}", unsafe_allow_html=True)
        st.markdown(f"**Inspection Status:** `{pred.inspection_status}`")

        st.markdown("**Confidence Meter:**")
        st.progress(min(max(float(pred.confidence), 0.0), 1.0))
        st.caption(f"**{pred.confidence_indicator['level']}** — {pred.confidence_indicator['note']}")

        st.markdown(
            f"**Freshness vs Spoilage Probability:** Fresh `{pred.fresh_prob*100:.1f}%` | "
            f"Rotten `{pred.rotten_prob*100:.1f}%`"
        )

        c_btn1, c_btn2 = st.columns(2)
        with c_btn1:
            if st.button("View Grad-CAM Explanation", type="primary", use_container_width=True):
                st.session_state["nav_page"] = "Grad-CAM Explanation"
                st.rerun()
        with c_btn2:
            if st.button("Download PDF / CSV Report", use_container_width=True):
                st.session_state["nav_page"] = "Reports"
                st.rerun()

    st.markdown('<div class="fv-clarify-box">', unsafe_allow_html=True)
    st.markdown(format_inspection_clarification(result))
    st.markdown("</div>", unsafe_allow_html=True)

    if gradcam is not None:
        st.markdown("---")
        st.markdown("### Grad-CAM Visual Explanation Preview")
        g1, g2 = st.columns(2)
        with g1:
            st.image(prep.resized_rgb, caption="Model Input (224x224)", use_container_width=True)
        with g2:
            st.image(
                gradcam.overlay_rgb,
                caption=f"Grad-CAM Overlay (Layer: {gradcam.layer_name})",
                use_container_width=True,
            )


# ---------------------------------------------------------------------------
# Page Renderers
# ---------------------------------------------------------------------------
def page_home(supported_foods: list[str], model_status: dict[str, Any]) -> None:
    """Elegant Home landing screen with quick inspection, live quality overview, and workflow."""
    user: UserAccount | None = st.session_state.get("current_user")
    metrics_data = load_json_if_exists(METRICS_PATH)
    history_df = load_inspection_history()
    dash_metrics = compute_dashboard_metrics(history_df)

    test_acc_pill = (
        f"Test Accuracy: {metrics_data['accuracy'] * 100:.2f}%"
        if isinstance(metrics_data, dict) and "accuracy" in metrics_data
        else "MobileNetV2 Transfer Learning"
    )
    model_pill = (
        f"Model Active • {len(model_status['class_names'])} Classes"
        if model_status["ready"]
        else "Model Setup Required"
    )
    greeting = f"Welcome back, {user.full_name}" if user else "Welcome to FreshVision AI"

    col_logo, col_hero = st.columns([0.14, 0.86])
    with col_logo:
        if LOGO_PATH.is_file():
            st.image(str(LOGO_PATH), width=110)
    with col_hero:
        st.markdown(
            f"""
            <div class="fv-hero">
                <h1>FreshVision AI</h1>
                <p>{greeting} — Check Freshness. Ensure Quality. Instant visual produce inspection,
                   clarified AI explanations, and Grad-CAM heatmaps.</p>
                <div class="fv-pill-row">
                    <span class="fv-status-pill">{model_pill}</span>
                    <span class="fv-status-pill">{test_acc_pill}</span>
                    <span class="fv-status-pill">Inspections Logged: {dash_metrics['total_inspected']}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if not model_status["ready"]:
        st.warning(
            "Model file `models/freshness_model.keras` is not trained yet. "
            "See setup instructions in **Freshness Detection** or **README.md**."
        )

    col_inspect, col_overview = st.columns([1.05, 0.95], gap="large")

    with col_inspect:
        st.markdown('<div class="fv-card">', unsafe_allow_html=True)
        st.subheader("Quick Quality Inspection")
        st.caption("Upload a clear fruit or vegetable photo for instant Fresh/Rotten screening & Grad-CAM.")
        uploaded_file = st.file_uploader(
            "Choose an image (JPG, JPEG, PNG)",
            type=["jpg", "jpeg", "png"],
            key="home_uploader",
        )
        if uploaded_file is not None:
            st.image(uploaded_file, caption="Selected Image Preview", width=250)

        if st.button("Start Inspection", type="primary", use_container_width=True):
            if uploaded_file is None:
                st.warning("Please upload a JPG, JPEG, or PNG image before starting inspection.")
            else:
                st.session_state["pending_upload_bytes"] = uploaded_file.getvalue()
                st.session_state["pending_upload_name"] = uploaded_file.name
                st.session_state["nav_page"] = "Freshness Detection"
                st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    with col_overview:
        st.markdown('<div class="fv-card">', unsafe_allow_html=True)
        st.subheader("Quality Overview & Quick Actions")
        st.caption("Live inspection summary and direct access to explainability, metrics, and reports.")

        q1, q2, q3 = st.columns(3)
        q1.metric("Inspected", dash_metrics["total_inspected"])
        q2.metric("Fresh", dash_metrics["fresh_count"])
        q3.metric("Freshness Rate", f"{dash_metrics['freshness_pct']:.1f}%")

        st.markdown("")
        b1, b2 = st.columns(2)
        with b1:
            if st.button("Inspection Dashboard", use_container_width=True):
                st.session_state["nav_page"] = "Inspection Dashboard"
                st.rerun()
            if st.button("AI Model Analysis", use_container_width=True):
                st.session_state["nav_page"] = "AI Analysis"
                st.rerun()
        with b2:
            if st.button("Grad-CAM Heatmaps", use_container_width=True):
                st.session_state["nav_page"] = "Grad-CAM Explanation"
                st.rerun()
            if st.button("PDF & CSV Reports", type="primary", use_container_width=True):
                st.session_state["nav_page"] = "Reports"
                st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    st.subheader("Supported Food Categories")
    chips_html = "".join(f'<span class="fv-chip">{food}</span>' for food in supported_foods)
    st.markdown(f'<div class="fv-card">{chips_html}</div>', unsafe_allow_html=True)

    st.subheader("How FreshVision AI Works")
    s1, s2, s3, s4 = st.columns(4)
    steps_info = [
        ("Step 1", "Upload Food Image", "Upload or capture a clear JPG/PNG photo of a fruit or vegetable."),
        ("Step 2", "AI Analyses Quality", "Image is validated, resized to 224x224, and analyzed by MobileNetV2."),
        ("Step 3", "Clarified Verdict", "Get FRESH/ROTTEN status, confidence score, Grad-CAM heatmap & clear summary."),
        ("Step 4", "Reports & History", "Results save to your dashboard with downloadable PDF & CSV reports."),
    ]
    for col, (num, title, desc) in zip((s1, s2, s3, s4), steps_info):
        with col:
            st.markdown(
                f"""
                <div class="fv-step-card">
                    <small style="color:#2E7D32;font-weight:700;">{num}</small>
                    <h5 style="color:#0F4C5C;margin:4px 0 8px 0;">{title}</h5>
                    <p style="font-size:0.9rem;color:#334155;margin:0;">{desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(f'<div class="fv-disclaimer">{FOOD_SAFETY_DISCLAIMER}</div>', unsafe_allow_html=True)


def page_freshness_detection(model_status: dict[str, Any]) -> None:
    """Dedicated page for image upload/capture, validation, and CNN freshness detection."""
    st.title("Freshness Detection & Quality Screening")
    st.caption("Upload or capture a produce image to run real CNN classification and Grad-CAM.")

    if not model_status["ready"]:
        render_missing_model_guide()
        return

    input_mode = st.radio(
        "Choose Input Method",
        ["Upload Image File", "Use Camera Capture"],
        horizontal=True,
    )

    image_bytes: bytes | None = None
    image_name: str = "uploaded_image.png"

    if input_mode == "Upload Image File":
        uploaded = st.file_uploader(
            "Select JPG, JPEG, or PNG image",
            type=["jpg", "jpeg", "png"],
            key="detect_uploader",
        )
        if uploaded is not None:
            image_bytes = uploaded.getvalue()
            image_name = uploaded.name
    else:
        captured = st.camera_input("Capture fruit or vegetable photo")
        if captured is not None:
            image_bytes = captured.getvalue()
            image_name = f"camera_{datetime.now().strftime('%H%M%S')}.jpg"

    # Handle image passed from Home page's "Start Inspection" button
    if image_bytes is None and st.session_state.get("pending_upload_bytes"):
        pending_bytes = st.session_state.pop("pending_upload_bytes")
        pending_name = st.session_state.pop("pending_upload_name", "home_upload.png")
        run_full_inspection(pending_bytes, pending_name)
    elif image_bytes is not None:
        if st.button("Run Quality Inspection", type="primary"):
            run_full_inspection(image_bytes, image_name)

    if st.session_state.get("last_inspection"):
        st.markdown("---")
        render_inspection_results(st.session_state["last_inspection"])


def page_ai_analysis() -> None:
    """Display real training/validation curves, confusion matrix, and classification report."""
    st.title("AI Model Analysis & Evaluation Metrics")
    st.caption("Performance metrics recorded from actual MobileNetV2 training and evaluation runs.")

    history_data = load_json_if_exists(HISTORY_PATH)
    metrics_data = load_json_if_exists(METRICS_PATH)

    if not history_data and not metrics_data:
        st.info(
            "No real training history or evaluation metrics are available yet because "
            "`models/training_history.json` and `models/evaluation_metrics.json` do not exist. "
            "Run `python train_model.py` after preparing your dataset to populate real metrics here."
        )
    else:
        if isinstance(metrics_data, dict):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Evaluation Split", str(metrics_data.get("split", "test")).title())
            c2.metric("Test Accuracy", f"{metrics_data.get('accuracy', 0.0) * 100:.2f}%")
            c3.metric("Test Loss", f"{metrics_data.get('loss', 0.0):.4f}")
            c4.metric("Evaluated Samples", int(metrics_data.get("num_samples", 0)))

        if isinstance(history_data, dict) and "history" in history_data:
            hist = history_data["history"]
            epochs = list(range(1, len(hist.get("accuracy", [])) + 1))
            if epochs:
                st.subheader("Training vs Validation Curves")
                col_acc, col_loss = st.columns(2)
                with col_acc:
                    fig_acc, ax = plt.subplots(figsize=(6, 4))
                    ax.plot(epochs, hist.get("accuracy", []), label="Train Accuracy", color="#2E7D32", marker="o")
                    if "val_accuracy" in hist:
                        ax.plot(epochs, hist["val_accuracy"], label="Val Accuracy", color="#0F4C5C", marker="s")
                    ax.set_title("Model Accuracy")
                    ax.set_xlabel("Epoch")
                    ax.set_ylabel("Accuracy")
                    ax.legend()
                    ax.grid(alpha=0.25)
                    st.pyplot(fig_acc)
                    plt.close(fig_acc)

                with col_loss:
                    fig_loss, ax = plt.subplots(figsize=(6, 4))
                    ax.plot(epochs, hist.get("loss", []), label="Train Loss", color="#2E7D32", marker="o")
                    if "val_loss" in hist:
                        ax.plot(epochs, hist["val_loss"], label="Val Loss", color="#C62828", marker="s")
                    ax.set_title("Model Loss")
                    ax.set_xlabel("Epoch")
                    ax.set_ylabel("Loss")
                    ax.legend()
                    ax.grid(alpha=0.25)
                    st.pyplot(fig_loss)
                    plt.close(fig_loss)

        if isinstance(metrics_data, dict) and "confusion_matrix" in metrics_data:
            st.subheader("Confusion Matrix & Classification Report")
            cls_names = metrics_data.get("class_names", [])
            cm = np.array(metrics_data["confusion_matrix"])
            fig_cm = px.imshow(
                cm,
                x=cls_names,
                y=cls_names,
                text_auto=True,
                color_continuous_scale="Tealgrn",
                labels={"x": "Predicted Class", "y": "Actual Class", "color": "Count"},
            )
            fig_cm.update_layout(height=460)
            st.plotly_chart(fig_cm, use_container_width=True)

            report = metrics_data.get("classification_report", {})
            if isinstance(report, dict):
                rows = []
                for label, vals in report.items():
                    if isinstance(vals, dict):
                        rows.append(
                            {
                                "Class / Metric": label,
                                "Precision": round(float(vals.get("precision", 0.0)), 4),
                                "Recall": round(float(vals.get("recall", 0.0)), 4),
                                "F1-Score": round(float(vals.get("f1-score", 0.0)), 4),
                                "Support": int(vals.get("support", 0)),
                            }
                        )
                if rows:
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    last = st.session_state.get("last_inspection")
    if last is not None:
        st.markdown("---")
        st.subheader(f"Latest Sample Probability Breakdown ({last['image_name']})")
        pred = last["prediction"]
        prob_df = pd.DataFrame(
            [
                {"Class": k, "Probability (%)": round(v * 100.0, 2)}
                for k, v in pred.class_probabilities.items()
            ]
        )
        fig_probs = px.bar(
            prob_df.head(10),
            x="Probability (%)",
            y="Class",
            orientation="h",
            color="Probability (%)",
            color_continuous_scale="Emrld",
        )
        fig_probs.update_layout(yaxis={"categoryorder": "total ascending"}, height=360)
        st.plotly_chart(fig_probs, use_container_width=True)


def page_gradcam() -> None:
    """Explainable AI page showing side-by-side Grad-CAM heatmaps and interpretation."""
    st.title("Grad-CAM Explainable AI Visualization")
    st.caption("Understand which visual regions influenced the CNN's freshness decision.")

    last = st.session_state.get("last_inspection")
    if not last:
        st.info(
            "No image has been inspected in this session yet. Go to **Freshness Detection** "
            "or **Home** to inspect a fruit or vegetable image first."
        )
        return

    gradcam = last.get("gradcam")
    prep = last["preprocessed"]
    pred = last["prediction"]

    if gradcam is None:
        st.warning("Grad-CAM heatmap could not be generated for this inspection.")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Target Class", pred.raw_class)
    c2.metric("Primary Focus Region", gradcam.focus_region.title())
    c3.metric("High-Attention Coverage", f"{gradcam.high_attention_pct:.1f}%")

    col_orig, col_overlay = st.columns(2)
    with col_orig:
        st.image(prep.resized_rgb, caption="Original Preprocessed Image (224x224)", use_container_width=True)
    with col_overlay:
        st.image(
            gradcam.overlay_rgb,
            caption=f"Grad-CAM Overlay (Conv Layer: {gradcam.layer_name})",
            use_container_width=True,
        )

    st.success(f"**Plain-Language Explanation:** {gradcam.explanation}")
    with st.expander("How Grad-CAM Works (For Project Viva / Explanation)"):
        st.markdown(
            """
            1. **Forward Pass:** The image passes through MobileNetV2 up to the final convolutional
               activation layer (`out_relu`), producing 7x7 spatial feature maps.
            2. **Gradient Computation:** TensorFlow `GradientTape` computes gradients of the
               predicted class score with respect to those feature maps.
            3. **Global Average Pooling of Gradients:** Channels with stronger positive influence
               receive higher weights.
            4. **Heatmap Overlay:** Weighted feature maps are summed, passed through ReLU, normalized
               to `[0, 1]`, color-mapped (Red = high importance, Blue = low importance), and overlaid
               onto the original image.
            """
        )


def page_dashboard() -> None:
    """Interactive inspection analytics dashboard backed by reports/inspection_history.csv."""
    user: UserAccount | None = st.session_state.get("current_user")
    st.title("Quality Inspection Dashboard")
    st.caption("Real-time analytics aggregated from logged inspections in `reports/inspection_history.csv`.")

    full_df = load_inspection_history()
    if user and not full_df.empty and "inspected_by" in full_df.columns:
        scope = st.radio(
            "Filter Inspections",
            ["All Accounts", f"My Inspections (@{user.username})"],
            horizontal=True,
        )
        history_df = (
            full_df[full_df["inspected_by"] == user.username].reset_index(drop=True)
            if scope.startswith("My")
            else full_df
        )
    else:
        history_df = full_df

    metrics = compute_dashboard_metrics(history_df)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Images Inspected", metrics["total_inspected"])
    k2.metric("Fresh Food Count", metrics["fresh_count"])
    k3.metric("Rotten Food Count", metrics["rotten_count"])
    k4.metric("Freshness Rate (%)", f"{metrics['freshness_pct']:.1f}%")

    if history_df.empty:
        st.info("No inspections recorded yet for this view. Inspect a fruit or vegetable image to populate the dashboard.")
        return

    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("Freshness Distribution")
        status_counts = (
            history_df.groupby("freshness", as_index=False)
            .size()
            .rename(columns={"size": "Count", "freshness": "Condition"})
        )
        fig_pie = px.pie(
            status_counts,
            names="Condition",
            values="Count",
            color="Condition",
            color_discrete_map={
                "FRESH": "#2E7D32",
                "ROTTEN": "#C62828",
                "UNCERTAIN": "#D97706",
            },
            hole=0.42,
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with c_right:
        st.subheader("Food Category Distribution")
        cat_df = metrics["freshness_by_category"]
        fig_bar = px.bar(
            cat_df,
            x="food_category",
            y="count",
            color="freshness",
            barmode="group",
            color_discrete_map={
                "FRESH": "#2E7D32",
                "ROTTEN": "#C62828",
                "UNCERTAIN": "#D97706",
            },
            labels={"food_category": "Food Category", "count": "Inspections", "freshness": "Condition"},
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    st.subheader("Recent Inspection History")
    st.dataframe(metrics["recent_history"], use_container_width=True, hide_index=True)

    with st.expander("Manage Inspection Log"):
        if st.button("Clear Inspection History"):
            clear_inspection_history()
            st.success("Inspection history cleared.")
            st.rerun()


def page_reports() -> None:
    """Generate and download PDF and CSV inspection reports."""
    st.title("Inspection Reports (PDF & CSV)")
    st.caption("Download formatted ReportLab PDF certificates and Pandas CSV inspection logs.")

    history_df = load_inspection_history()
    last = st.session_state.get("last_inspection")

    col_pdf, col_csv = st.columns(2, gap="large")

    with col_pdf:
        st.subheader("PDF Inspection Report (Current Sample)")
        if last is None:
            st.info("Run an inspection first to generate a detailed PDF report with images and Grad-CAM.")
        else:
            pred = last["prediction"]
            prep = last["preprocessed"]
            gradcam = last["gradcam"]
            try:
                pdf_bytes = generate_pdf_report_bytes(
                    inspection_id=last["inspection_id"],
                    timestamp=last["timestamp"],
                    image_name=last["image_name"],
                    food_category=pred.food_category,
                    freshness=pred.freshness,
                    confidence_pct=pred.confidence_pct,
                    inspection_status=pred.inspection_status,
                    original_rgb=prep.original_rgb,
                    gradcam_overlay_rgb=gradcam.overlay_rgb if gradcam else None,
                    gradcam_explanation=(
                        gradcam.explanation if gradcam else "Grad-CAM was not generated."
                    ),
                    warnings=pred.warnings,
                )
                st.write(
                    f"**Ready:** `{last['inspection_id']}` — {pred.food_category} "
                    f"({pred.freshness}, {pred.confidence_pct:.1f}%)"
                )
                st.download_button(
                    label="Download PDF Inspection Report",
                    data=pdf_bytes,
                    file_name=f"FreshVision_Report_{last['inspection_id']}.pdf",
                    mime="application/pdf",
                    type="primary",
                )
            except ReportGenerationError as exc:
                st.error(str(exc))

    with col_csv:
        st.subheader("CSV Inspection Reports")
        if last is not None:
            pred = last["prediction"]
            single_record = [
                {
                    "inspection_id": last["inspection_id"],
                    "timestamp": last["timestamp"],
                    "food_category": pred.food_category,
                    "freshness": pred.freshness,
                    "confidence_pct": round(pred.confidence_pct, 2),
                    "inspection_status": pred.inspection_status,
                }
            ]
            try:
                single_csv = generate_csv_report_bytes(single_record)
                st.download_button(
                    label="Download Current Inspection CSV",
                    data=single_csv,
                    file_name=f"FreshVision_Inspection_{last['inspection_id']}.csv",
                    mime="text/csv",
                )
            except ReportGenerationError as exc:
                st.error(str(exc))

        if not history_df.empty:
            try:
                full_csv = generate_csv_report_bytes(history_df)
                st.download_button(
                    label=f"Download Full History CSV ({len(history_df)} records)",
                    data=full_csv,
                    file_name="FreshVision_Inspection_History.csv",
                    mime="text/csv",
                )
            except ReportGenerationError as exc:
                st.error(str(exc))
        else:
            st.info("Inspection history is currently empty.")


def page_about() -> None:
    """Project documentation, architecture diagram, and module overview."""
    st.title("About FreshVision AI")
    st.caption("B.Tech Mini Project & SmartBridge Generative AI Developer Showcase")

    st.markdown(
        """
        ### System Architecture Workflow
        ```
        [Account Login (modules/auth.py)] ──► SQLite PBKDF2 Auth
                │
                ▼
        [Uploaded JPG/PNG Image]
                │
                ▼
        [modules/preprocessing.py] ──► Format, EXIF, Blur/Lighting Checks, 224x224 Resize, [-1, 1] Norm
                │
                ▼
        [models/freshness_model.keras] ──► MobileNetV2 Transfer Learning CNN Inference
                │
                ├──► [modules/prediction.py]       ──► Food Identification, FRESH/ROTTEN, Confidence & Warnings
                ├──► [modules/gradcam.py]          ──► GradientTape Heatmap + Plain-English Visual Explanation
                ├──► [modules/dashboard.py]        ──► CSV Logging + KPIs + Quality Analytics Charts
                └──► [modules/report_generator.py] ──► ReportLab PDF + Pandas CSV Downloads
        ```
        """
    )

    st.markdown(
        """
        ### Module Breakdown
        - **`modules/auth.py`**: Local SQLite account registration/login with salted PBKDF2-SHA256 hashing.
        - **`modules/preprocessing.py`**: Validates JPG/JPEG/PNG files, fixes camera EXIF orientation, computes blur and brightness quality warnings, resizes to `224x224`, and normalizes pixels for MobileNetV2.
        - **`train_model.py` & `evaluate_model.py`**: Trains a two-stage MobileNetV2 transfer learning model with data augmentation, saves `freshness_model.keras`, and records real confusion matrix and classification metrics.
        - **`modules/prediction.py`**: Parses joint `(food, freshness)` probabilities, aggregates food confidence, and flags uncertain/unsupported images rather than forcing guesses.
        - **`modules/gradcam.py`**: Extracts gradients from MobileNetV2's final convolutional layer (`out_relu`) to highlight the image regions driving the prediction.
        - **`modules/dashboard.py`**: Logs every real inspection to `reports/inspection_history.csv` and builds live KPIs and Plotly charts.
        - **`modules/report_generator.py`**: Builds branded PDF certificates with ReportLab and structured CSV exports with Pandas.
        """
    )
    st.markdown(f'<div class="fv-disclaimer">{FOOD_SAFETY_DISCLAIMER}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar Navigation & Router
# ---------------------------------------------------------------------------
def main() -> None:
    init_session_state()
    model_status = check_model_artifacts()
    supported_foods = get_supported_foods(model_status.get("class_names"))

    current_user: UserAccount | None = st.session_state.get("current_user")
    if current_user is None:
        render_auth_portal(model_status, supported_foods)
        return

    with st.sidebar:
        if LOGO_PATH.is_file():
            st.image(str(LOGO_PATH), width=74)
        st.markdown("## FreshVision AI")
        st.caption("Check Freshness. Ensure Quality.")

        st.markdown(
            f"""
            <div class="fv-user-card">
                <div style="font-weight:700;font-size:0.98rem;">{current_user.full_name}</div>
                <div style="font-size:0.82rem;opacity:0.88;">@{current_user.username} • {current_user.role}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Sign Out", use_container_width=True):
            sign_out_user()
            st.rerun()

        st.markdown("---")
        selected_page = st.radio(
            "Navigation",
            NAV_PAGES,
            index=NAV_PAGES.index(st.session_state["nav_page"]),
        )
        st.session_state["nav_page"] = selected_page

        st.markdown("---")
        if model_status["ready"]:
            st.success(f"Model Ready ({len(model_status['class_names'])} classes)")
        else:
            st.warning("Model Not Trained Yet")

    if selected_page == "Home":
        page_home(supported_foods, model_status)
    elif selected_page == "Freshness Detection":
        page_freshness_detection(model_status)
    elif selected_page == "AI Analysis":
        page_ai_analysis()
    elif selected_page == "Grad-CAM Explanation":
        page_gradcam()
    elif selected_page == "Inspection Dashboard":
        page_dashboard()
    elif selected_page == "Reports":
        page_reports()
    elif selected_page == "About Project":
        page_about()


if __name__ == "__main__":
    main()
