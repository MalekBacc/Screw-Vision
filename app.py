from datetime import datetime
from html import escape
from pathlib import Path

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from config import APP_NAME, APP_VERSION
from inference import predict_image
from patchcore_inference import predict_patchcore
from history import (
    save_inspection,
    get_inspections,
    delete_inspection
)
from theme import (
    PALETTE,
    apply_theme,
    badge,
    notice,
    page_header,
    section_title,
    sidebar_brand,
    stat_strip,
    verdict_banner,
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title=APP_NAME,
    page_icon="🔩",
    layout="wide",
    initial_sidebar_state="expanded"
)

apply_theme()


# --------------------------------------------------
# CONSTANTS
# --------------------------------------------------

PAGES = [
    "Overview",
    "New inspection",
    "Model comparison",
    "Inspection history",
]

PAGE_SUBTITLES = {
    "Overview": "Live statistics from your inspection database.",
    "New inspection": "Upload a screw image to check it for defects.",
    "Model comparison": "Run one screw image through three CNN models and compare their verdicts.",
    "Inspection history": "Search, filter and manage saved inspections.",
}

CNN_MODELS = ["ResNet18", "EfficientNet-B0", "MobileNetV3-Small"]
ALL_MODELS = CNN_MODELS + ["PatchCore"]

MODEL_INFO = {
    "ResNet18": {
        "architecture": "Residual CNN",
        "role": "CNN classification",
        "description": "Deep residual CNN for binary classification.",
    },
    "EfficientNet-B0": {
        "architecture": "Compound-scaled CNN",
        "role": "CNN classification",
        "description": "Efficient CNN architecture for image classification.",
    },
    "MobileNetV3-Small": {
        "architecture": "Lightweight mobile CNN",
        "role": "CNN classification",
        "description": "Lightweight CNN optimized for efficient inference.",
    },
    "PatchCore": {
        "architecture": "Patch-feature memory bank",
        "role": "Anomaly detection",
        "description": "Anomaly detection with image-level scoring and localization.",
    },
}

# Model colours are deliberately neutral. Green and red are reserved for status.
MODEL_COLORS = {
    "ResNet18": "#0E6E7A",
    "EfficientNet-B0": "#4A6FA5",
    "MobileNetV3-Small": "#7C8B5A",
    "PatchCore": "#5B6673",
}

CLASS_SCALE = alt.Scale(
    domain=["Normal", "Defective"],
    range=[PALETTE["success"], PALETTE["danger"]],
)


# --------------------------------------------------
# CHART HELPERS
# --------------------------------------------------

def style_chart(chart):
    return (
        chart
        .configure_view(strokeWidth=0)
        .configure_axis(
            labelColor=PALETTE["muted"],
            titleColor=PALETTE["muted"],
            gridColor=PALETTE["rule"],
            domainColor=PALETTE["rule"],
        )
        .configure_legend(
            labelColor=PALETTE["ink"],
            titleColor=PALETTE["muted"],
        )
    )


def class_bar_chart(df, x_field, y_field, y_title):
    chart = (
        alt.Chart(df)
        .mark_bar(size=56, cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X(
                f"{x_field}:N",
                title=None,
                sort=["Normal", "Defective"],
                axis=alt.Axis(labelAngle=0),
            ),
            y=alt.Y(f"{y_field}:Q", title=y_title),
            color=alt.Color(f"{x_field}:N", scale=CLASS_SCALE, legend=None),
            tooltip=[f"{x_field}:N", alt.Tooltip(f"{y_field}:Q", format=".2f")],
        )
        .properties(height=260)
    )
    return style_chart(chart)


def comparison_chart(long_df):
    chart = (
        alt.Chart(long_df)
        .mark_bar(size=28, cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("Model:N", title=None, axis=alt.Axis(labelAngle=0)),
            xOffset="Class:N",
            y=alt.Y("Probability:Q", title="Probability (%)"),
            color=alt.Color(
                "Class:N",
                scale=CLASS_SCALE,
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                "Model:N",
                "Class:N",
                alt.Tooltip("Probability:Q", format=".2f"),
            ],
        )
        .properties(height=300)
    )
    return style_chart(chart)


def model_usage_donut(model_counts):
    fig, ax = plt.subplots(figsize=(5, 4))
    fig.patch.set_alpha(0)

    colors = [MODEL_COLORS.get(name, PALETTE["muted"]) for name in model_counts.index]

    _, _, autotexts = ax.pie(
        model_counts.values,
        labels=model_counts.index,
        colors=colors,
        autopct="%1.1f%%",
        startangle=90,
        pctdistance=0.8,
        labeldistance=1.12,
        textprops={"fontsize": 9, "color": PALETTE["ink"]},
        wedgeprops={"width": 0.42, "edgecolor": "white", "linewidth": 2},
    )

    for autotext in autotexts:
        autotext.set_color("white")
        autotext.set_fontsize(9)
        autotext.set_fontweight("bold")

    ax.axis("equal")
    fig.tight_layout()
    return fig


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "current_result" not in st.session_state:
    st.session_state.current_result = None

if "page" not in st.session_state:
    st.session_state.page = "Overview"

if "selected_model" not in st.session_state:
    st.session_state.selected_model = ALL_MODELS[0]


def navigate_to(selected_page):
    st.session_state.page = selected_page


def open_model_for_inspection(model_name):
    # Runs before the rerun, so the New inspection selectbox picks this up
    st.session_state.page = "New inspection"
    st.session_state.selected_model = model_name


def model_card_html(name, model_info, is_active):
    css_class = "sv-model-card is-active" if is_active else "sv-model-card"
    return (
        f'<div class="{css_class}">'
        f'<div class="sv-model-name"><span class="sv-dot"></span>{escape(name)}</div>'
        f'<div class="sv-model-arch">{escape(model_info["architecture"])}</div>'
        f'<div class="sv-model-role">{escape(model_info["role"])}</div>'
        "</div>"
    )


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

sidebar_brand(name=APP_NAME, tagline="Industrial AI inspection")

with st.sidebar:

    st.markdown('<div class="sv-side-label">Pages</div>', unsafe_allow_html=True)

    for menu_page in PAGES:

        st.button(
            menu_page,
            key=f"nav_{menu_page}",
            on_click=navigate_to,
            args=(menu_page,),
            type="primary" if st.session_state.page == menu_page else "secondary",
            use_container_width=True
        )

    st.markdown('<div class="sv-side-label">Models</div>', unsafe_allow_html=True)

    for model_name in ALL_MODELS:

        model_info = MODEL_INFO[model_name]

        # Highlight the model that is currently selected on New inspection
        is_active = (
            st.session_state.page == "New inspection"
            and st.session_state.selected_model == model_name
        )

        with st.container(border=True):

            st.markdown(
                model_card_html(model_name, model_info, is_active),
                unsafe_allow_html=True,
            )

            # Invisible button that covers the whole card (see theme.py).
            # If the overlay styles don't apply, this shows as a plain button.
            st.button(
                f"Inspect with {model_name}",
                key=f"model_card_{model_name.lower().replace('-', '_')}",
                on_click=open_model_for_inspection,
                args=(model_name,),
            )

    st.markdown(
        f'<div class="sv-side-foot">Version {escape(str(APP_VERSION))}'
        '<br>Computer vision project <br>By<b>Malek Baccouche</b> </div>',
        unsafe_allow_html=True,
    )

page = st.session_state.page


# --------------------------------------------------
# HEADER
# --------------------------------------------------

page_header(page, PAGE_SUBTITLES[page])


# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------

if page == "Overview":

    history = get_inspections()

    total = len(history)

    normal_count = sum(
        item["prediction"] == "Normal"
        for item in history
    )

    defective_count = sum(
        item["prediction"] == "Defective"
        for item in history
    )

    defect_rate = (
        defective_count / total * 100
        if total > 0 else 0
    )

    stat_strip([
        {"label": "Total inspections", "value": total, "hint": "Saved to the archive"},
        {"label": "Normal screws", "value": normal_count, "tone": "success", "hint": "Passed inspection"},
        {"label": "Defective screws", "value": defective_count, "tone": "danger", "hint": "Flagged for review"},
        {
            "label": "Defect rate",
            "value": f"{defect_rate:.1f}%",
            "tone": "warning" if defect_rate > 0 else "neutral",
            "hint": "Share of all inspections",
        },
    ])

    left_col, right_col = st.columns(2, gap="medium")

    with left_col:

        with st.container(border=True):

            section_title("Inspection distribution")

            if total > 0:

                distribution_df = pd.DataFrame({
                    "Result": ["Normal", "Defective"],
                    "Inspections": [normal_count, defective_count],
                })

                st.altair_chart(
                    class_bar_chart(distribution_df, "Result", "Inspections", "Inspections"),
                    use_container_width=True,
                )

            else:
                st.info("No inspections yet. Run one to see the distribution.")

    with right_col:

        with st.container(border=True):

            section_title("Model usage")

            if total > 0:

                model_counts = pd.Series([
                    item["model"] for item in history
                ]).value_counts()

                fig = model_usage_donut(model_counts)

                st.pyplot(fig, width="stretch")
                plt.close(fig)

            else:
                st.info("No model usage yet. Inspections will appear here.")

    with st.container(border=True):

        section_title("Recent inspections")

        if history:

            recent = pd.DataFrame(history[:5])

            recent = recent.rename(columns={
                "inspection_date": "Date",
                "image_name": "Image",
                "model": "Model",
                "prediction": "Prediction",
                "confidence": "Score"
            })

            st.dataframe(
                recent[
                    ["Date", "Image", "Model", "Prediction", "Score"]
                ],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Score": st.column_config.NumberColumn("Score", format="%.3f"),
                },
            )

        else:
            st.info("Your inspection history will appear here.")


# --------------------------------------------------
# NEW INSPECTION
# --------------------------------------------------

elif page == "New inspection":

    upload_col, setup_col = st.columns([1, 1], gap="large")

    with upload_col:

        section_title(
            "1. Upload an image",
            "JPG or PNG. Use one screw per image for the most reliable result.",
        )

        uploaded_file = st.file_uploader(
            "Screw image",
            type=["jpg", "jpeg", "png"],
            help="Supported formats: JPG and PNG"
        )

        image = (
            Image.open(uploaded_file).convert("RGB")
            if uploaded_file else None
        )

        if image is not None:

            st.image(
                image,
                caption="Uploaded image",
                use_container_width=True
            )

    with setup_col:

        section_title("2. Choose a model")

        selected_model = st.selectbox(
            "AI model",
            ALL_MODELS,
            key="selected_model",
        )

        selected_info = MODEL_INFO[selected_model]

        st.markdown(
            badge(
                selected_info["role"],
                "info" if selected_model == "PatchCore" else "primary",
            ),
            unsafe_allow_html=True,
        )

        st.write(selected_info["description"])
        st.caption(f"Architecture: {selected_info['architecture']}")

        section_title("3. Run the inspection")

        run_button = st.button(
            "Run inspection",
            type="primary",
            use_container_width=True,
            disabled=uploaded_file is None
        )

        if uploaded_file is None:
            st.caption("Upload an image to enable the inspection.")

    # ----------------------------------------------
    # RUN PREDICTION
    # ----------------------------------------------

    if uploaded_file and run_button:

        with st.spinner(
            f"Analyzing screw using {selected_model}..."
        ):

            if selected_model == "PatchCore":

                result = predict_patchcore(image)

                prediction = result["prediction"]
                confidence = result["score"]

            else:

                result = predict_image(
                    selected_model,
                    image
                )

                prediction = result["prediction"]
                confidence = result["confidence"]

        # Save inspection permanently
        save_inspection(
            image_name=uploaded_file.name,
            image_bytes=uploaded_file.getvalue(),
            model=selected_model,
            prediction=prediction,
            confidence=confidence
        )

        st.session_state.current_result = result

        st.session_state.current_result["model"] = selected_model

    # ----------------------------------------------
    # DISPLAY RESULT
    # ----------------------------------------------

    current_result = st.session_state.current_result

    if (
        current_result is not None
        and uploaded_file is not None
        and current_result.get("model") == selected_model
    ):

        is_defect = current_result["prediction"] == "Defective"

        st.divider()

        verdict_banner(
            is_defect,
            "Defective screw detected" if is_defect else "Normal screw",
            detail=f"Analyzed with {selected_model}.",
        )

        if selected_model == "PatchCore":

            stat_strip([{
                "label": "Anomaly score",
                "value": f'{current_result["score"]:.4f}',
                "tone": "danger" if is_defect else "success",
                "hint": "Higher values mean a stronger anomaly",
            }])

            with st.container(border=True):

                original_col, heatmap_col = st.columns(2, gap="medium")

                with original_col:

                    st.image(
                        image,
                        caption="Original image",
                        use_container_width=True
                    )

                with heatmap_col:

                    section_title("Anomaly localization")

                    anomaly_map = current_result["anomaly_map"]

                    # Resize heatmap to original image dimensions
                    heatmap_image = Image.fromarray(
                        np.uint8(
                            np.clip(anomaly_map, 0, 1) * 255
                        )
                    ).resize(image.size)

                    heatmap_array = np.asarray(heatmap_image) / 255.0

                    fig, ax = plt.subplots(figsize=(6, 6))
                    fig.patch.set_alpha(0)

                    ax.imshow(image)
                    ax.imshow(
                        heatmap_array,
                        cmap="turbo",
                        alpha=0.45,
                        vmin=0,
                        vmax=1
                    )

                    ax.axis("off")

                    st.pyplot(fig)
                    plt.close(fig)

        else:

            confidence = current_result["confidence"]

            stat_strip([{
                "label": "Prediction confidence",
                "value": f"{confidence * 100:.2f}%",
                "tone": "danger" if is_defect else "success",
                "hint": f"Model: {selected_model}",
            }])

            probabilities = current_result["probabilities"]

            probability_data = pd.DataFrame({
                "Class": list(probabilities.keys()),
                "Probability": [
                    value * 100
                    for value in probabilities.values()
                ]
            })

            with st.container(border=True):

                section_title("Class probabilities")

                st.altair_chart(
                    class_bar_chart(probability_data, "Class", "Probability", "Probability (%)"),
                    use_container_width=True,
                )


# --------------------------------------------------
# MODEL COMPARISON
# --------------------------------------------------

elif page == "Model comparison":

    comparison_file = st.file_uploader(
        "Upload a screw image to compare",
        type=["jpg", "jpeg", "png"],
        key="comparison_upload"
    )

    if comparison_file:

        comparison_image = Image.open(
            comparison_file
        ).convert("RGB")

        preview_col, info_col = st.columns([1, 1], gap="large")

        with preview_col:

            st.image(
                comparison_image,
                caption="Input image",
                width=400
            )

        with info_col:

            section_title("Models to compare")

            st.markdown(
                " ".join(badge(name, "primary") for name in CNN_MODELS),
                unsafe_allow_html=True,
            )

            st.write(
                "Each model returns a verdict and class probabilities for this image."
            )

        if st.button(
            "Compare models",
            type="primary",
            use_container_width=True
        ):

            comparison_results = []

            progress = st.progress(0)

            for index, model_name in enumerate(CNN_MODELS):

                with st.spinner(f"Running {model_name}..."):

                    result = predict_image(
                        model_name,
                        comparison_image
                    )

                    comparison_results.append({
                        "Model": model_name,
                        "Prediction": result["prediction"],
                        "Confidence": result["confidence"] * 100,
                        "Normal Probability": (
                            result["probabilities"]["Normal"] * 100
                        ),
                        "Defective Probability": (
                            result["probabilities"]["Defective"] * 100
                        )
                    })

                progress.progress(
                    (index + 1) / len(CNN_MODELS)
                )

            st.session_state.comparison_results = (
                comparison_results
            )

            st.session_state.comparison_image = (
                comparison_image.copy()
            )

    if "comparison_results" in st.session_state:

        results = st.session_state.comparison_results

        result_df = pd.DataFrame(results)

        st.divider()

        section_title("Results")

        stat_strip([
            {
                "label": result["Model"],
                "value": f"{result['Confidence']:.2f}%",
                "tone": "danger" if result["Prediction"] == "Defective" else "success",
                "hint": f"Verdict: {result['Prediction']}",
            }
            for result in results
        ])

        long_df = result_df.melt(
            id_vars="Model",
            value_vars=["Normal Probability", "Defective Probability"],
            var_name="Class",
            value_name="Probability",
        )
        long_df["Class"] = long_df["Class"].str.replace(" Probability", "", regex=False)

        with st.container(border=True):

            section_title("Class probabilities by model")

            st.altair_chart(
                comparison_chart(long_df),
                use_container_width=True,
            )

        predictions = [
            result["Prediction"]
            for result in results
        ]

        if len(set(predictions)) == 1:

            agreed = predictions[0]

            notice(
                f"All three models agree: {agreed}.",
                tone="danger" if agreed == "Defective" else "success",
            )

        else:

            notice(
                "The models disagree.",
                "Review their individual probabilities before making a decision.",
                tone="warning",
            )

        with st.container(border=True):

            section_title("Detailed results")

            st.dataframe(
                result_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Confidence": st.column_config.NumberColumn(format="%.2f"),
                    "Normal Probability": st.column_config.NumberColumn(format="%.2f"),
                    "Defective Probability": st.column_config.NumberColumn(format="%.2f"),
                },
            )


# --------------------------------------------------
# INSPECTION HISTORY
# --------------------------------------------------

elif page == "Inspection history":

    history = get_inspections()

    if history:

        with st.container(border=True):

            section_title("Search and filter")

            col1, col2, col3 = st.columns(3)

            with col1:
                search_text = st.text_input(
                    "Search by image name",
                    placeholder="Enter a file name..."
                )

            with col2:
                model_options = ["All"] + sorted({
                    item["model"] for item in history
                })

                selected_model = st.selectbox(
                    "AI model",
                    model_options
                )

            with col3:
                prediction_options = ["All"] + sorted({
                    item["prediction"] for item in history
                })

                selected_prediction = st.selectbox(
                    "Prediction",
                    prediction_options
                )

            record_dates = [
                datetime.strptime(
                    item["inspection_date"], "%Y-%m-%d %H:%M:%S"
                ).date()
                for item in history
            ]

            date_col1, date_col2 = st.columns(2)

            with date_col1:
                start_date = st.date_input(
                    "From",
                    value=min(record_dates)
                )

            with date_col2:
                end_date = st.date_input(
                    "To",
                    value=max(record_dates)
                )

        if start_date > end_date:
            st.error("The start date must be before the end date.")
            filtered_history = []
        else:
            filtered_history = [
                item for item in history
                if (
                    selected_model == "All"
                    or item["model"] == selected_model
                )
                and (
                    selected_prediction == "All"
                    or item["prediction"] == selected_prediction
                )
                and (
                    search_text.lower() in item["image_name"].lower()
                )
                and (
                    start_date <= datetime.strptime(
                        item["inspection_date"],
                        "%Y-%m-%d %H:%M:%S"
                    ).date() <= end_date
                )
            ]

        st.markdown(
            badge(f"{len(filtered_history)} inspection(s) found", "primary"),
            unsafe_allow_html=True,
        )

        if not filtered_history:
            st.info("No inspections match these filters.")

        # ------------------------------------------
        # INSPECTION RECORDS
        # ------------------------------------------

        for item in filtered_history:

            st.divider()

            image_path = item.get("image_path")

            image_col, details_col = st.columns([1, 2], gap="large")

            with image_col:

                if image_path and Path(image_path).is_file():
                    st.image(
                        image_path,
                        caption=item["image_name"],
                        width=220
                    )
                else:
                    st.caption("Image unavailable for this record.")

            with details_col:

                is_defect = item["prediction"] == "Defective"

                st.markdown(f"#### Inspection #{item['id']}")

                st.markdown(
                    badge(
                        "Defective screw" if is_defect else "Normal screw",
                        "danger" if is_defect else "success",
                    ),
                    unsafe_allow_html=True,
                )

                meta_date, meta_image, meta_model = st.columns(3)

                meta_date.caption("Date")
                meta_date.write(item["inspection_date"])

                meta_image.caption("Image")
                meta_image.write(item["image_name"])

                meta_model.caption("Model")
                meta_model.write(item["model"])

                if item["model"] == "PatchCore":
                    st.metric(
                        "Anomaly score",
                        f"{item['confidence']:.4f}"
                    )
                else:
                    st.metric(
                        "Prediction confidence",
                        f"{item['confidence'] * 100:.2f}%"
                    )

                with st.expander("Inspection details"):

                    st.write("**Record ID:**", item["id"])
                    st.write("**Model:**", item["model"])
                    st.write("**Prediction:**", item["prediction"])

                    if image_path and Path(image_path).is_file():
                        st.image(
                            image_path,
                            caption="Full inspection image",
                            width=450
                        )

                # Individual deletion with confirmation
                with st.popover("Delete inspection"):

                    st.warning(
                        "This permanently deletes this inspection record "
                        "and its saved image."
                    )

                    if st.button(
                        "Confirm deletion",
                        key=f"delete_{item['id']}",
                        type="primary"
                    ):
                        delete_inspection(item["id"])
                        st.success("Inspection deleted.")
                        st.rerun()

        # ------------------------------------------
        # CSV EXPORT
        # ------------------------------------------

        if filtered_history:

            st.divider()

            export_df = pd.DataFrame(filtered_history)

            st.download_button(
                "Download filtered CSV report",
                data=export_df.to_csv(index=False),
                file_name="screw_inspection_history.csv",
                mime="text/csv"
            )

    else:

        st.info(
            "No inspections have been recorded yet. "
            "Start a new inspection to build your archive."
        )