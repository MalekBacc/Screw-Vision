
import json
import tempfile
import torch
import streamlit as st
import numpy as np

from PIL import Image
from anomalib.models import Patchcore
from anomalib.engine import Engine
import gdown
from config import (
    DEVICE,
    PATCHCORE_PATH,
    PATCHCORE_THRESHOLDS_PATH
)


@st.cache_resource
def load_patchcore():

    if not PATCHCORE_PATH.exists():

        st.info("Downloading PatchCore model from Google Drive...")

        downloaded_file = gdown.download(
            id="1LeWrb0H-DTtrsVuXygheUnwRgRXLmSgL",
            output=str(PATCHCORE_PATH),
            quiet=False
        )

        if downloaded_file is None:
            raise RuntimeError(
                "Failed to download PatchCore checkpoint."
            )

        if not PATCHCORE_PATH.exists():
            raise FileNotFoundError(
                "PatchCore checkpoint download was unsuccessful."
            )

        st.success("PatchCore model downloaded successfully!")

    if not PATCHCORE_THRESHOLDS_PATH.exists():
        raise FileNotFoundError(
            f"Thresholds not found: {PATCHCORE_THRESHOLDS_PATH}"
        )

    model = Patchcore(
        backbone="wide_resnet50_2",
        layers=["layer2", "layer3"],
        pre_trained=False,
        coreset_sampling_ratio=0.1,
        num_neighbors=9
    )

    checkpoint = torch.load(
        PATCHCORE_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint, strict=True)
    model.to(DEVICE)
    model.eval()

    with open(PATCHCORE_THRESHOLDS_PATH, "r") as file:
        thresholds = json.load(file)

    engine = Engine(
        max_epochs=1,
        enable_progress_bar=False
    )

    return model, thresholds, engine


def predict_patchcore(image):

    model, thresholds, engine = load_patchcore()

    if image.mode != "RGB":
        image = image.convert("RGB")

    # Save uploaded image temporarily.
    with tempfile.NamedTemporaryFile(
        suffix=".png",
        delete=False
    ) as temp_file:

        image.save(temp_file.name)
        image_path = temp_file.name

    try:
        predictions = engine.predict(
            model=model,
            data_path=image_path,
            return_predictions=True
        )

        if not predictions:
            raise RuntimeError(
                "PatchCore returned no predictions."
            )

        output = predictions[0]

        anomaly_map = output.anomaly_map.detach().cpu().numpy()
        anomaly_map = np.squeeze(anomaly_map)

        score = float(
            output.pred_score.detach().cpu().reshape(-1)[0]
        )

        predicted_label = bool(
            output.pred_label.detach().cpu().reshape(-1)[0]
        )

        return {
            "prediction": (
                "Defective" if predicted_label else "Normal"
            ),
            "score": score,
            "anomaly_map": anomaly_map,
            "original_size": image.size,
            "image_threshold": thresholds["image_threshold"],
            "pixel_threshold": thresholds["pixel_threshold"]
        }

    finally:
        import os
        if os.path.exists(image_path):
            os.remove(image_path)
