"""VGG + Captum XAI Experiment Package.

This package provides tools for running explainable AI experiments
using VGG16 and Captum attribution methods (Integrated Gradients, DeepLIFT).
"""

__version__ = "1.0.0"
__author__ = "Claude Code"
__license__ = "MIT"

from .attribution import run_attribution
from .model import load_imagenet_labels, load_vgg16, predict
from .pipeline import XAIPipeline

__all__ = [
    # Main pipeline
    'XAIPipeline',

    # Model utilities
    'load_vgg16',
    'load_imagenet_labels',
    'predict',

    # Attribution
    'run_attribution',
]