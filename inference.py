
import torch
from PIL import Image
from torchvision import transforms

from config import (
    DEVICE,
    IMAGE_SIZE,
    IMAGE_MEAN,
    IMAGE_STD,
    CLASS_NAMES
)
from models import load_model


# Preprocessing must match the training pipeline
IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=IMAGE_MEAN,
        std=IMAGE_STD
    )
])


def predict_image(model_name, image):
    """
    Predict whether a screw is normal or defective.

    Returns the predicted class, confidence and
    probabilities for both classes.
    """

    model = load_model(model_name)

    if image.mode != "RGB":
        image = image.convert("RGB")

    input_tensor = IMAGE_TRANSFORM(image)
    input_tensor = input_tensor.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)

    confidence, predicted_class = torch.max(
        probabilities, dim=1
    )

    predicted_class = predicted_class.item()
    confidence = confidence.item()

    return {
        "model": model_name,
        "prediction": CLASS_NAMES[predicted_class],
        "confidence": confidence,
        "probabilities": {
            CLASS_NAMES[i]: probabilities[0, i].item()
            for i in range(len(CLASS_NAMES))
        }
    }
