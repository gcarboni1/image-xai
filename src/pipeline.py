"""Main pipeline orchestrator for XAI experiments."""

import logging
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import yaml
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

from .attribution import run_attribution
from .exceptions import ImageLoadError, XAIExperimentError
from .model import load_imagenet_labels, load_vgg16, predict
from .report import export_all_results, generate_report
from .visualize import denormalize_image, visualize_all

logger = logging.getLogger(__name__)


class XAIPipeline:
    """
    Main pipeline for running XAI experiments with VGG16 + Captum.

    This class orchestrates the entire workflow from loading the model
    to generating final reports and visualizations.
    """

    def __init__(self, config_path: str = 'config.yaml'):
        """
        Initialize the XAI pipeline.

        Args:
            config_path: Path to YAML configuration file.

        Raises:
            XAIExperimentError: If initialization fails.
        """
        logger.info("Initializing XAI Pipeline...")

        # Load configuration
        self.config = self._load_config(config_path)
        self.config_path = Path(config_path).parent  # For relative paths

        # Set random seeds for reproducibility
        self._set_random_seeds()

        # Load model
        device = self.config['model']['device']
        self.device = self._determine_device(device)
        self.model = load_vgg16(device=self.device)

        # Load ImageNet labels
        labels_path = self.config_path / self.config.get('labels_path', 'data/imagenet_class_index.json')
        self.labels = load_imagenet_labels(str(labels_path))

        # Setup preprocessing transforms
        self.preprocess_transform = self._create_preprocess_transform()
        self.normalize_params = {
            'mean': self.config['data']['normalize']['mean'],
            'std': self.config['data']['normalize']['std']
        }

        logger.info("XAI Pipeline initialized successfully")

    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from YAML file."""
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            logger.info(f"Configuration loaded from {config_path}")
            return config
        except Exception as e:
            raise XAIExperimentError(f"Failed to load config: {str(e)}")

    def _set_random_seeds(self, seed: int = 42):
        """Set random seeds for reproducibility."""
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        random.seed(seed)
        torch.backends.cudnn.deterministic = True
        logger.info(f"Random seeds set to {seed} for reproducibility")

    def _determine_device(self, device: str) -> str:
        """Determine the device to use (GPU/CPU)."""
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        return device

    def _create_preprocess_transform(self) -> transforms.Compose:
        """Create preprocessing transform pipeline."""
        resize = self.config['data']['resize']
        mean = self.config['data']['normalize']['mean']
        std = self.config['data']['normalize']['std']

        return transforms.Compose([
            transforms.Resize(resize),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])

    def load_and_preprocess_image(
        self,
        image_path: Path
    ) -> Tuple[torch.Tensor, np.ndarray]:
        """
        Load and preprocess an image.

        Args:
            image_path: Path to image file.

        Returns:
            Tuple of (preprocessed_tensor, original_image_array).
            - preprocessed_tensor: [1, 3, 224, 224] normalized tensor
            - original_image_array: [H, W, 3] denormalized array for visualization

        Raises:
            ImageLoadError: If image loading or preprocessing fails.
        """
        try:
            # Load image
            image = Image.open(image_path).convert('RGB')
            logger.info(f"Loaded image: {image_path} (size: {image.size})")

            # Preprocess
            tensor = self.preprocess_transform(image)

            # Add batch dimension and move to device
            tensor = tensor.unsqueeze(0).to(self.device)

            # Keep original for visualization (denormalized)
            original_array = denormalize_image(
                tensor.squeeze(0).cpu().numpy(),
                mean=self.normalize_params['mean'],
                std=self.normalize_params['std']
            )

            return tensor, original_array

        except Exception as e:
            raise ImageLoadError(f"Failed to load image {image_path}: {str(e)}")

    def process_single_image(
        self,
        image_path: Path,
        output_dir: Path = None
    ) -> Dict:
        """
        Process a single image through the entire pipeline.

        Args:
            image_path: Path to image file.
            output_dir: Directory to save outputs. If None, uses default from config.

        Returns:
            Dictionary with results and statistics.

        Raises:
            ImageLoadError: If image processing fails.
        """
        image_name = image_path.stem
        logger.info(f"\n{'='*60}")
        logger.info(f"Processing image: {image_name}")
        logger.info(f"{'='*60}")

        # Determine output directory
        if output_dir is None:
            output_base = self.config_path / self.config['output']['results_dir']
            output_dir = output_base / image_name
        else:
            output_dir = Path(output_dir) / image_name

        output_dir.mkdir(parents=True, exist_ok=True)

        # Load and preprocess image
        input_tensor, original_img = self.load_and_preprocess_image(image_path)

        # Get prediction
        class_idx, class_name, confidence = predict(
            self.model, input_tensor, self.labels
        )

        logger.info(f"Prediction: {class_name} (confidence: {confidence:.3f})")

        # Run attribution analysis
        attr_results = run_attribution(self.model, input_tensor, self.config)

        # Add class name to results
        attr_results['predicted_class'] = class_name

        # Generate visualizations if enabled
        if self.config['output']['save_heatmap']:
            visualize_all(
                original_img,
                attr_results,
                class_name,
                confidence,
                output_dir,
                colormap=self.config['output']['colormap']
            )

        # Export results (CSVs) and compute statistics
        if self.config['output']['save_csv']:
            stats = export_all_results(
                attr_results,
                image_name,
                class_name,
                output_dir
            )
        else:
            stats = {
                'predicted_class': class_name,
                'confidence': confidence
            }

        logger.info(f"Results saved to {output_dir}")
        logger.info(f"{'='*60}\n")

        return stats

    def run_experiment(
        self,
        image_paths: List[Path] = None
    ) -> None:
        """
        Run the complete experiment on multiple images.

        Args:
            image_paths: List of image paths to process. If None, uses paths from config.
        """
        logger.info("\n" + "="*80)
        logger.info("STARTING XAI EXPERIMENT")
        logger.info("="*80 + "\n")

        # Get image paths
        if image_paths is None:
            image_paths = self._get_image_paths_from_config()

        if not image_paths:
            logger.warning("No images found to process")
            return

        logger.info(f"Found {len(image_paths)} image(s) to process\n")

        # Process each image
        results_dict = {}

        for image_path in tqdm(image_paths, desc="Processing images"):
            try:
                stats = self.process_single_image(image_path)
                results_dict[image_path.stem] = stats

            except ImageLoadError as e:
                logger.error(f"Skipping {image_path.name}: {str(e)}")
                continue

            except Exception as e:
                logger.error(f"Unexpected error processing {image_path.name}: {str(e)}")
                continue

        # Generate final report if enabled
        if self.config['output']['save_report'] and results_dict:
            output_base = self.config_path / self.config['output']['results_dir']
            generate_report(results_dict, output_base, self.config)

        logger.info("\n" + "="*80)
        logger.info("EXPERIMENT COMPLETED")
        logger.info(f"Processed {len(results_dict)} / {len(image_paths)} images successfully")
        logger.info("="*80 + "\n")

    def _get_image_paths_from_config(self) -> List[Path]:
        """Get list of image paths from configuration."""
        image_paths = []
        paths_config = self.config['data']['image_paths']

        for path_str in paths_config:
            path = self.config_path / path_str

            if path.is_dir():
                # Add all images from directory
                for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
                    image_paths.extend(path.glob(ext))
            elif path.is_file():
                image_paths.append(path)
            else:
                logger.warning(f"Path not found: {path}")

        return sorted(image_paths)