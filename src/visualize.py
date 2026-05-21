"""Visualization utilities for attribution maps and heatmaps."""

import logging
from pathlib import Path
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

logger = logging.getLogger(__name__)


def denormalize_image(
    tensor: np.ndarray,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
) -> np.ndarray:
    """
    Denormalize image tensor for visualization.

    Args:
        tensor: Image tensor of shape [3, H, W] or [H, W, 3].
        mean: Mean used for normalization.
        std: Std used for normalization.

    Returns:
        Denormalized image as numpy array [H, W, 3] in range [0, 1].
    """
    # Convert to [H, W, 3] if needed
    if tensor.shape[0] == 3:
        tensor = np.transpose(tensor, (1, 2, 0))

    mean = np.array(mean)
    std = np.array(std)

    # Denormalize
    denormalized = tensor * std + mean

    # Clip to valid range
    denormalized = np.clip(denormalized, 0, 1)

    return denormalized


def create_heatmap_overlay(
    original_img: np.ndarray,
    attr_map: np.ndarray,
    colormap: str = 'RdYlGn',
    alpha: float = 0.5
) -> np.ndarray:
    """
    Create heatmap overlay on original image.

    Args:
        original_img: Original image [H, W, 3] in range [0, 1].
        attr_map: Attribution map [H, W] (non-negative values).
        colormap: Matplotlib colormap name.
        alpha: Alpha blending factor for overlay.

    Returns:
        Overlaid image as numpy array [H, W, 3] in range [0, 1].
    """
    # Normalize attribution map to [0, 1]
    attr_normalized = (attr_map - attr_map.min()) / (attr_map.max() - attr_map.min() + 1e-8)

    # Apply colormap
    cmap = plt.get_cmap(colormap)
    heatmap = cmap(attr_normalized)[:, :, :3]  # Remove alpha channel

    # Blend with original image
    overlay = alpha * heatmap + (1 - alpha) * original_img

    return overlay


def plot_comparison(
    original_img: np.ndarray,
    attr_ig: np.ndarray,
    attr_deeplift: np.ndarray,
    class_name: str,
    confidence: float,
    save_path: Path,
    colormap: str = 'RdYlGn'
) -> None:
    """
    Create comparison plot with three panels: Original | IG | DeepLIFT.

    Args:
        original_img: Original image [H, W, 3] in range [0, 1].
        attr_ig: Integrated Gradients attribution map [H, W].
        attr_deeplift: DeepLIFT attribution map [H, W].
        class_name: Predicted class name.
        confidence: Prediction confidence.
        save_path: Path to save the plot.
        colormap: Matplotlib colormap for heatmaps.
    """
    logger.info(f"Creating comparison plot: {save_path}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Original image
    axes[0].imshow(original_img)
    axes[0].set_title('Original Image', fontsize=12, fontweight='bold')
    axes[0].axis('off')

    # Integrated Gradients heatmap
    overlay_ig = create_heatmap_overlay(original_img, attr_ig, colormap)
    im1 = axes[1].imshow(overlay_ig)
    axes[1].set_title('Integrated Gradients', fontsize=12, fontweight='bold')
    axes[1].axis('off')

    # DeepLIFT heatmap
    overlay_dl = create_heatmap_overlay(original_img, attr_deeplift, colormap)
    im2 = axes[2].imshow(overlay_dl)
    axes[2].set_title('DeepLIFT', fontsize=12, fontweight='bold')
    axes[2].axis('off')

    # Add colorbar
    cbar = plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    cbar.set_label('Attribution', rotation=270, labelpad=15)

    # Overall title
    fig.suptitle(
        f'Prediction: {class_name} (confidence: {confidence:.3f})',
        fontsize=14,
        fontweight='bold',
        y=0.98
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    logger.info(f"Comparison plot saved to {save_path}")


def plot_top_features_overlay(
    original_img: np.ndarray,
    ranking_df: pd.DataFrame,
    save_path: Path,
    top_k: int = 50
) -> None:
    """
    Plot top-K features as colored points on the original image.

    Args:
        original_img: Original image [H, W, 3] in range [0, 1].
        ranking_df: DataFrame with columns 'row', 'col', 'attribution_score'.
        save_path: Path to save the plot.
        top_k: Number of top features to visualize.
    """
    logger.info(f"Creating top features overlay plot: {save_path}")

    fig, ax = plt.subplots(figsize=(8, 8))

    # Show original image
    ax.imshow(original_img)

    # Get top-K features
    top_features = ranking_df.head(top_k)

    # Create color scale (red = high, blue = low)
    colors = plt.cm.RdYlBu_r(np.linspace(0, 1, top_k))

    # Plot points
    scatter = ax.scatter(
        top_features['col'],
        top_features['row'],
        c=colors,
        s=100,
        alpha=0.7,
        edgecolors='black',
        linewidths=1
    )

    ax.set_title(f'Top {top_k} Most Relevant Pixels', fontsize=14, fontweight='bold')
    ax.axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    logger.info(f"Top features overlay saved to {save_path}")


def plot_attribution_distribution(
    ranking_ig: pd.DataFrame,
    ranking_deeplift: pd.DataFrame,
    save_path: Path
) -> None:
    """
    Plot attribution score distribution for both methods.

    Args:
        ranking_ig: Integrated Gradients ranking DataFrame.
        ranking_deeplift: DeepLIFT ranking DataFrame.
        save_path: Path to save the plot.
    """
    logger.info(f"Creating attribution distribution plot: {save_path}")

    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot histograms
    ax.hist(
        ranking_ig['attribution_score'],
        bins=50,
        alpha=0.6,
        label='Integrated Gradients',
        color='blue',
        edgecolor='black'
    )

    ax.hist(
        ranking_deeplift['attribution_score'],
        bins=50,
        alpha=0.6,
        label='DeepLIFT',
        color='red',
        edgecolor='black'
    )

    ax.set_xlabel('Attribution Score', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Attribution Score Distribution', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    logger.info(f"Distribution plot saved to {save_path}")


def visualize_all(
    original_img: np.ndarray,
    attr_results: dict,
    class_name: str,
    confidence: float,
    output_dir: Path,
    colormap: str = 'RdYlGn'
) -> None:
    """
    Generate all visualizations for an image.

    Args:
        original_img: Original image [H, W, 3] in range [0, 1].
        attr_results: Attribution results dict from run_attribution().
        class_name: Predicted class name.
        confidence: Prediction confidence.
        output_dir: Directory to save visualizations.
        colormap: Matplotlib colormap.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Comparison plot
    if 'integrated_gradients' in attr_results and 'deeplift' in attr_results:
        plot_comparison(
            original_img,
            attr_results['integrated_gradients']['attr_map'],
            attr_results['deeplift']['attr_map'],
            class_name,
            confidence,
            output_dir / 'heatmap_comparison.png',
            colormap
        )

    # Top features overlay (using IG)
    if 'integrated_gradients' in attr_results:
        plot_top_features_overlay(
            original_img,
            attr_results['integrated_gradients']['ranking'],
            output_dir / 'top_features_overlay.png',
            top_k=50
        )

    # Attribution distribution
    if 'integrated_gradients' in attr_results and 'deeplift' in attr_results:
        plot_attribution_distribution(
            attr_results['integrated_gradients']['ranking'],
            attr_results['deeplift']['ranking'],
            output_dir / 'attribution_distribution.png'
        )

    logger.info(f"All visualizations saved to {output_dir}")