"""Model loading and prediction utilities for VGG16."""

import json
import logging
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torchvision.models import vgg16, VGG16_Weights

from .exceptions import ModelLoadError

logger = logging.getLogger(__name__)


def load_vgg16(device: str = 'auto') -> nn.Module:
    """
    Load VGG16 pre-trained on ImageNet.

    Args:
        device: Device to load model on. 'auto' for automatic GPU/CPU detection,
                'cuda' for GPU, 'cpu' for CPU.

    Returns:
        VGG16 model in evaluation mode.

    Raises:
        ModelLoadError: If model loading fails.
    """
    try:
        logger.info("Loading VGG16 model with ImageNet weights...")

        # Use new weights API (not deprecated pretrained=True)
        model = vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
        model.eval()

        # Determine device
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'

        device_obj = torch.device(device)
        model = model.to(device_obj)

        logger.info(f"Model loaded successfully on device: {device}")
        return model

    except Exception as e:
        raise ModelLoadError(f"Failed to load VGG16 model: {str(e)}")


def load_imagenet_labels(labels_path: str = 'data/imagenet_class_index.json') -> Dict[int, str]:
    """
    Load ImageNet class labels from JSON file.

    Args:
        labels_path: Path to imagenet_class_index.json file.

    Returns:
        Dictionary mapping class index to class name.

    Raises:
        ModelLoadError: If labels file cannot be loaded.
    """
    try:
        labels_path = Path(labels_path)
        if not labels_path.exists():
            raise FileNotFoundError(f"Labels file not found: {labels_path}")

        with open(labels_path, 'r') as f:
            labels_data = json.load(f)

        # Convert to {index: class_name} format
        # Original format: {"0": ["n01440764", "tench"], ...}
        labels = {int(k): v[1] for k, v in labels_data.items()}

        logger.info(f"Loaded {len(labels)} ImageNet class labels")
        return labels

    except Exception as e:
        raise ModelLoadError(f"Failed to load ImageNet labels: {str(e)}")


def predict(
    model: nn.Module,
    input_tensor: torch.Tensor,
    labels_dict: Dict[int, str]
) -> Tuple[int, str, float]:
    """
    Predict class for input tensor.

    Args:
        model: VGG16 model in eval mode.
        input_tensor: Input tensor of shape [1, 3, 224, 224], normalized.
        labels_dict: Dictionary mapping class indices to class names.

    Returns:
        Tuple of (class_index, class_name, confidence).
    """
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, class_idx = torch.max(probabilities, 1)

        class_idx = class_idx.item()
        confidence = confidence.item()
        class_name = labels_dict.get(class_idx, f"unknown_class_{class_idx}")

        logger.info(f"Prediction: {class_name} (idx={class_idx}, conf={confidence:.3f})")

    return class_idx, class_name, confidence


def get_model_for_captum(model: nn.Module) -> nn.Module:
    """
    Prepare model for Captum attribution methods.

    Args:
        model: VGG16 model.

    Returns:
        Model in evaluation mode, ready for Captum.
    """
    model.eval()
    return model