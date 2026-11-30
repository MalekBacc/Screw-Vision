
import torch
import torch.nn as nn
import streamlit as st
from torchvision import models

from config import DEVICE, MODEL_PATHS


def create_model(model_name):
    """Create the CNN architecture with a two-class output."""

    if model_name == "ResNet18":
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 2)

    elif model_name == "EfficientNet-B0":
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features, 2
        )

    elif model_name == "MobileNetV3-Small":
        model = models.mobilenet_v3_small(weights=None)
        model.classifier[3] = nn.Linear(
            model.classifier[3].in_features, 2
        )

    else:
        raise ValueError(f"Unknown model: {model_name}")

    return model


@st.cache_resource
def load_model(model_name):
    """Load a trained CNN checkpoint and cache the model."""

    if model_name not in MODEL_PATHS:
        raise ValueError(f"Unknown model: {model_name}")

    checkpoint_path = MODEL_PATHS[model_name]

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    model = create_model(model_name)

    state_dict = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict, strict=True)
    model.to(DEVICE)
    model.eval()

    return model
