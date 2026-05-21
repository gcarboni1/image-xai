"""Attribution methods for explainable AI using Captum."""

import logging
import warnings
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from captum.attr import IntegratedGradients, DeepLift

from .exceptions import AttributionError

logger = logging.getLogger(__name__)

# Suppress DeepLift warnings about unsupported layers
warnings.filterwarnings('ignore', category=UserWarning, module='captum')


def _create_baseline(
    input_tensor: torch.Tensor,
    baseline_type: str = 'zero'
) -> torch.Tensor:
    """
    Create baseline tensor for attribution methods.

    Args:
        input_tensor: Input tensor of shape [1, 3, H, W].
        baseline_type: Type of baseline - 'zero', 'random', or 'mean'.

    Returns:
        Baseline tensor of the same shape as input.
    """
    if baseline_type == 'zero':
        return torch.zeros_like(input_tensor)
    elif baseline_type == 'random':
        return torch.randn_like(input_tensor) * 0.1  # Small random noise
    elif baseline_type == 'mean':
        # Use ImageNet mean as baseline
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        mean = mean.to(input_tensor.device)
        return mean.expand_as(input_tensor)
    else:
        raise ValueError(f"Unknown baseline type: {baseline_type}")


def compute_integrated_gradients(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_class: int,
    baseline: torch.Tensor,
    n_steps: int = 50
) -> np.ndarray:
    """
    Compute Integrated Gradients attribution.

    Args:
        model: VGG16 model in eval mode.
        input_tensor: Input tensor [1, 3, 224, 224] with requires_grad=True.
        target_class: Target class index for attribution.
        baseline: Baseline tensor for integration path.
        n_steps: Number of integration steps.

    Returns:
        Attribution map as numpy array [H, W] (aggregated over channels).

    Raises:
        AttributionError: If attribution computation fails.
    """
    try:
        logger.info(f"Computing Integrated Gradients (n_steps={n_steps})...")

        ig = IntegratedGradients(model)

        attributions = ig.attribute(
            input_tensor,
            baselines=baseline,
            target=target_class,
            n_steps=n_steps
        )

        # Aggregate over RGB channels: [1, 3, H, W] -> [H, W]
        # Use absolute value for aggregation
        attr_map = attributions.abs().sum(dim=1).squeeze(0)
        attr_map = attr_map.detach().cpu().numpy()

        logger.info("Integrated Gradients computation completed")
        return attr_map

    except Exception as e:
        raise AttributionError(f"Integrated Gradients failed: {str(e)}")


def compute_deeplift(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_class: int,
    baseline: torch.Tensor
) -> np.ndarray:
    """
    Compute DeepLIFT attribution.

    Args:
        model: VGG16 model in eval mode.
        input_tensor: Input tensor [1, 3, 224, 224] with requires_grad=True.
        target_class: Target class index for attribution.
        baseline: Baseline tensor for reference.

    Returns:
        Attribution map as numpy array [H, W] (aggregated over channels).

    Raises:
        AttributionError: If attribution computation fails.
    """
    try:
        logger.info("Computing DeepLIFT...")

        deeplift = DeepLift(model)

        attributions = deeplift.attribute(
            input_tensor,
            baselines=baseline,
            target=target_class
        )

        # Aggregate over RGB channels: [1, 3, H, W] -> [H, W]
        attr_map = attributions.abs().sum(dim=1).squeeze(0)
        attr_map = attr_map.detach().cpu().numpy()

        logger.info("DeepLIFT computation completed")
        return attr_map

    except Exception as e:
        raise AttributionError(f"DeepLIFT failed: {str(e)}")


def rank_features(
    attr_map: np.ndarray,
    top_k: int = 500,
    keep_sign: bool = False,
    original_attr: Optional[np.ndarray] = None
) -> pd.DataFrame:
    """
    Rank pixels by attribution score.

    Args:
        attr_map: Attribution map [H, W] (absolute values).
        top_k: Number of top features to return.
        keep_sign: Whether to include signed attribution scores.
        original_attr: Original attribution with signs (before abs aggregation).

    Returns:
        DataFrame with columns: pixel_idx, row, col, attribution_score.
        Sorted by absolute score in descending order.
    """
    H, W = attr_map.shape

    # Flatten and get indices
    flat_attr = attr_map.flatten()
    flat_indices = np.arange(len(flat_attr))

    # Sort by absolute value descending
    sorted_indices = np.argsort(-flat_attr)[:top_k]

    # Convert flat indices to (row, col)
    rows = sorted_indices // W
    cols = sorted_indices % W

    # Create DataFrame
    df = pd.DataFrame({
        'pixel_idx': sorted_indices,
        'row': rows,
        'col': cols,
        'attribution_score': flat_attr[sorted_indices]
    })

    return df


def run_attribution(
    model: nn.Module,
    input_tensor: torch.Tensor,
    config: Dict
) -> Dict:
    """
    Run attribution analysis using multiple methods.

    This is the main public interface for the attribution module.

    Args:
        model: VGG16 model in eval mode.
        input_tensor: Preprocessed input tensor [1, 3, 224, 224].
        config: Configuration dictionary with experiment parameters.

    Returns:
        Dictionary with structure:
        {
            'integrated_gradients': {
                'attr_map': np.ndarray [H, W],
                'ranking': pd.DataFrame
            },
            'deeplift': {
                'attr_map': np.ndarray [H, W],
                'ranking': pd.DataFrame
            },
            'predicted_class': str,
            'predicted_idx': int,
            'confidence': float
        }

    Raises:
        AttributionError: If attribution computation fails.
    """
    try:
        # Ensure input has gradients enabled
        if not input_tensor.requires_grad:
            input_tensor.requires_grad = True

        # Get prediction first (for target class)
        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted_idx = torch.max(probabilities, 1)
            predicted_idx = predicted_idx.item()
            confidence = confidence.item()

        logger.info(f"Target class for attribution: {predicted_idx} (confidence: {confidence:.3f})")

        # Create baseline
        baseline_type = config['experiment']['baseline']
        baseline = _create_baseline(input_tensor, baseline_type)

        # Get parameters
        methods = config['experiment']['methods']
        top_k = config['experiment']['top_k_features']
        n_steps = config['experiment']['n_steps']

        results = {
            'predicted_idx': predicted_idx,
            'confidence': confidence
        }

        # Compute Integrated Gradients
        if 'integrated_gradients' in methods:
            ig_attr = compute_integrated_gradients(
                model, input_tensor, predicted_idx, baseline, n_steps
            )
            ig_ranking = rank_features(ig_attr, top_k)
            results['integrated_gradients'] = {
                'attr_map': ig_attr,
                'ranking': ig_ranking
            }

        # Compute DeepLIFT
        if 'deeplift' in methods:
            dl_attr = compute_deeplift(
                model, input_tensor, predicted_idx, baseline
            )
            dl_ranking = rank_features(dl_attr, top_k)
            results['deeplift'] = {
                'attr_map': dl_attr,
                'ranking': dl_ranking
            }

        return results

    except AttributionError:
        raise
    except Exception as e:
        raise AttributionError(f"Attribution analysis failed: {str(e)}")