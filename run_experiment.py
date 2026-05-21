#!/usr/bin/env python3
"""CLI entry point for running XAI experiments."""

import argparse
import logging
import sys
from pathlib import Path
from urllib.request import urlretrieve

import yaml

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.pipeline import XAIPipeline


# Demo images to download
DEMO_IMAGES = [
    {
        "url": "https://upload.wikimedia.org/wikipedia/commons/thumb/4/43/Cute_dog.jpg/320px-Cute_dog.jpg",
        "filename": "dog.jpg",
        "description": "Golden Retriever dog"
    },
    {
        "url": "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3a/Cat03.jpg/320px-Cat03.jpg",
        "filename": "cat_demo.jpg",
        "description": "Tabby cat"
    },
    {
        "url": "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3f/Bikesgray.jpg/320px-Bikesgray.jpg",
        "filename": "bicycle.jpg",
        "description": "Bicycles"
    }
]


def setup_logging(verbose: bool = False) -> None:
    """
    Setup logging configuration.

    Args:
        verbose: If True, set log level to DEBUG, otherwise INFO.
    """
    log_level = logging.DEBUG if verbose else logging.INFO

    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )


def download_demo_images(data_dir: Path) -> list:
    """
    Download demo images for testing.

    Args:
        data_dir: Directory to save downloaded images.

    Returns:
        List of paths to downloaded images.
    """
    logger = logging.getLogger(__name__)
    data_dir.mkdir(parents=True, exist_ok=True)

    downloaded_paths = []

    logger.info("Downloading demo images...")

    for image_info in DEMO_IMAGES:
        url = image_info['url']
        filename = image_info['filename']
        output_path = data_dir / filename

        # Skip if already exists
        if output_path.exists():
            logger.info(f"  {filename} already exists, skipping download")
            downloaded_paths.append(output_path)
            continue

        try:
            logger.info(f"  Downloading {image_info['description']} from {url}...")
            urlretrieve(url, output_path)
            logger.info(f"  Saved to {output_path}")
            downloaded_paths.append(output_path)

        except Exception as e:
            logger.warning(f"  Failed to download {filename}: {str(e)}")
            continue

    if not downloaded_paths:
        logger.warning("No demo images were downloaded successfully")
    else:
        logger.info(f"Downloaded {len(downloaded_paths)} demo image(s)")

    return downloaded_paths


def override_config(config_path: Path, args: argparse.Namespace) -> Path:
    """
    Override configuration with command-line arguments.

    Args:
        config_path: Path to original config file.
        args: Parsed command-line arguments.

    Returns:
        Path to (potentially modified) config file.
    """
    if args.method == 'both' and args.top_k is None:
        # No overrides needed
        return config_path

    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Override method if specified
    if args.method != 'both':
        if args.method == 'integrated_gradients':
            config['experiment']['methods'] = ['integrated_gradients']
        elif args.method == 'deeplift':
            config['experiment']['methods'] = ['deeplift']

    # Override top_k if specified
    if args.top_k is not None:
        config['experiment']['top_k_features'] = args.top_k

    # Save temporary config
    temp_config_path = config_path.parent / 'config_override.yaml'
    with open(temp_config_path, 'w') as f:
        yaml.dump(config, f)

    return temp_config_path


def main():
    """Main entry point for CLI."""
    parser = argparse.ArgumentParser(
        description='Run XAI experiments with VGG16 and Captum',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Path to configuration YAML file'
    )

    parser.add_argument(
        '--image',
        type=str,
        help='Path to single image to process (overrides config)'
    )

    parser.add_argument(
        '--method',
        choices=['integrated_gradients', 'deeplift', 'both'],
        default='both',
        help='Attribution method to use'
    )

    parser.add_argument(
        '--top_k',
        type=int,
        help='Number of top features to extract (overrides config)'
    )

    parser.add_argument(
        '--demo',
        action='store_true',
        help='Download and use demo images from public URLs'
    )

    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable DEBUG logging'
    )

    args = parser.parse_args()

    # Setup logging
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)

    try:
        # Get config path
        config_path = Path(args.config)
        if not config_path.exists():
            logger.error(f"Config file not found: {config_path}")
            sys.exit(1)

        # Handle config overrides
        if args.method != 'both' or args.top_k is not None:
            config_path = override_config(config_path, args)
            logger.info(f"Using overridden configuration")

        # Initialize pipeline
        pipeline = XAIPipeline(config_path=str(config_path))

        # Determine which images to process
        image_paths = None

        if args.demo:
            # Download demo images
            data_dir = config_path.parent / 'data' / 'sample_images'
            demo_paths = download_demo_images(data_dir)

            if not demo_paths:
                logger.error("Failed to download any demo images")
                sys.exit(1)

            image_paths = demo_paths

        elif args.image:
            # Single image mode
            image_path = Path(args.image)
            if not image_path.exists():
                logger.error(f"Image file not found: {image_path}")
                sys.exit(1)

            image_paths = [image_path]

        # Run experiment
        pipeline.run_experiment(image_paths=image_paths)

        logger.info("\nExperiment completed successfully!")
        logger.info(f"Results saved to: {config_path.parent / pipeline.config['output']['results_dir']}")

    except KeyboardInterrupt:
        logger.info("\nExperiment interrupted by user")
        sys.exit(0)

    except Exception as e:
        logger.error(f"Experiment failed: {str(e)}", exc_info=args.verbose)
        sys.exit(1)


if __name__ == '__main__':
    main()