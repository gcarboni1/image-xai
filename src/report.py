"""Report generation and data export utilities."""

import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import pandas as pd
import yaml
from scipy.stats import spearmanr

logger = logging.getLogger(__name__)


def save_ranking_csv(
    ranking_df: pd.DataFrame,
    method_name: str,
    output_dir: Path
) -> Path:
    """
    Save feature ranking to CSV file.

    Args:
        ranking_df: DataFrame with ranking data.
        method_name: Name of attribution method (e.g., 'IG', 'DeepLIFT').
        output_dir: Directory to save CSV.

    Returns:
        Path to saved CSV file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f'ranking_{method_name}.csv'

    ranking_df.to_csv(csv_path, index=False)
    logger.info(f"Ranking CSV saved to {csv_path}")

    return csv_path


def compute_correlation(
    ranking_ig: pd.DataFrame,
    ranking_deeplift: pd.DataFrame,
    top_n: int = 50
) -> float:
    """
    Compute Spearman correlation between two ranking methods.

    Args:
        ranking_ig: Integrated Gradients ranking DataFrame.
        ranking_deeplift: DeepLIFT ranking DataFrame.
        top_n: Number of top features to compare.

    Returns:
        Spearman correlation coefficient.
    """
    # Get top-N pixel indices from each method
    top_ig = set(ranking_ig.head(top_n)['pixel_idx'].values)
    top_dl = set(ranking_deeplift.head(top_n)['pixel_idx'].values)

    # Get intersection
    common = top_ig.intersection(top_dl)

    if len(common) < 2:
        logger.warning(f"Too few common features ({len(common)}) for correlation")
        return 0.0

    # Get scores for common pixels
    ig_scores = ranking_ig[ranking_ig['pixel_idx'].isin(common)].set_index('pixel_idx')['attribution_score']
    dl_scores = ranking_deeplift[ranking_deeplift['pixel_idx'].isin(common)].set_index('pixel_idx')['attribution_score']

    # Align by pixel_idx
    ig_scores = ig_scores.sort_index()
    dl_scores = dl_scores.sort_index()

    # Compute Spearman correlation
    correlation, p_value = spearmanr(ig_scores.values, dl_scores.values)

    logger.info(f"Spearman correlation (top-{top_n}): {correlation:.3f} (p={p_value:.4f})")

    return correlation


def compute_top_k_agreement(
    ranking_ig: pd.DataFrame,
    ranking_deeplift: pd.DataFrame,
    top_k: int = 50
) -> float:
    """
    Compute percentage agreement in top-K features.

    Args:
        ranking_ig: Integrated Gradients ranking DataFrame.
        ranking_deeplift: DeepLIFT ranking DataFrame.
        top_k: Number of top features to compare.

    Returns:
        Percentage of features in common (0-100).
    """
    top_ig = set(ranking_ig.head(top_k)['pixel_idx'].values)
    top_dl = set(ranking_deeplift.head(top_k)['pixel_idx'].values)

    agreement = len(top_ig.intersection(top_dl)) / top_k * 100

    return agreement


def generate_report(
    results_dict: Dict,
    output_dir: Path,
    config: Dict
) -> Path:
    """
    Generate comprehensive markdown report.

    Args:
        results_dict: Dictionary mapping image names to attribution results.
        output_dir: Directory to save report.
        config: Configuration dictionary.

    Returns:
        Path to generated report file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / 'report.md'

    logger.info(f"Generating report: {report_path}")

    with open(report_path, 'w') as f:
        # Header
        f.write("# XAI Experiment Report: VGG16 + Captum\n\n")
        f.write(f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("---\n\n")

        # Configuration
        f.write("## Configuration\n\n")
        f.write("```yaml\n")
        f.write(yaml.dump(config, default_flow_style=False))
        f.write("```\n\n")
        f.write("---\n\n")

        # Results per image
        f.write("## Results\n\n")

        for image_name, result in results_dict.items():
            f.write(f"### {image_name}\n\n")

            # Prediction info
            f.write(f"- **Predicted class**: {result.get('predicted_class', 'N/A')}\n")
            f.write(f"- **Confidence**: {result.get('confidence', 0):.4f}\n")

            # Correlation if both methods available
            if 'correlation' in result:
                f.write(f"- **Spearman correlation (IG vs DeepLIFT, top-50)**: {result['correlation']:.4f}\n")

            # Top-K agreement
            if 'agreement' in result:
                f.write(f"- **Top-50 agreement**: {result['agreement']:.1f}%\n")

            f.write("\n")

            # Observations
            if 'correlation' in result and 'agreement' in result:
                corr = result['correlation']
                agree = result['agreement']

                f.write("**Observations**:\n")

                if corr > 0.7:
                    f.write("- High correlation between methods suggests robust feature identification\n")
                elif corr > 0.5:
                    f.write("- Moderate correlation indicates some agreement on important features\n")
                else:
                    f.write("- Low correlation suggests methods capture different aspects\n")

                if agree > 70:
                    f.write(f"- Strong agreement ({agree:.1f}%) in top-50 features\n")
                elif agree > 50:
                    f.write(f"- Moderate agreement ({agree:.1f}%) in top-50 features\n")
                else:
                    f.write(f"- Limited agreement ({agree:.1f}%) in top-50 features\n")

                f.write("\n")

            f.write("---\n\n")

        # Summary
        f.write("## Summary\n\n")

        if results_dict:
            avg_corr = sum(r.get('correlation', 0) for r in results_dict.values()) / len(results_dict)
            avg_agree = sum(r.get('agreement', 0) for r in results_dict.values()) / len(results_dict)

            f.write(f"- **Number of images processed**: {len(results_dict)}\n")
            f.write(f"- **Average correlation**: {avg_corr:.4f}\n")
            f.write(f"- **Average top-50 agreement**: {avg_agree:.1f}%\n\n")

            if avg_corr > 0.5 and avg_agree > 50:
                f.write("Overall, the two attribution methods show good agreement, ")
                f.write("indicating reliable feature identification across the dataset.\n")
            else:
                f.write("The attribution methods show varying agreement, which may reflect ")
                f.write("different algorithmic approaches to feature importance.\n")

        f.write("\n---\n\n")
        f.write("*Generated with VGG16 + Captum XAI Pipeline*\n")

    logger.info(f"Report saved to {report_path}")
    return report_path


def export_all_results(
    attr_results: Dict,
    image_name: str,
    class_name: str,
    output_dir: Path
) -> Dict:
    """
    Export all results (CSVs) and compute statistics for an image.

    Args:
        attr_results: Attribution results from run_attribution().
        image_name: Name of the image being processed.
        class_name: Predicted class name.
        output_dir: Directory to save outputs.

    Returns:
        Dictionary with statistics (correlation, agreement).
    """
    stats = {
        'predicted_class': class_name,
        'confidence': attr_results.get('confidence', 0)
    }

    # Save CSVs
    if 'integrated_gradients' in attr_results:
        save_ranking_csv(
            attr_results['integrated_gradients']['ranking'],
            'IG',
            output_dir
        )

    if 'deeplift' in attr_results:
        save_ranking_csv(
            attr_results['deeplift']['ranking'],
            'DeepLIFT',
            output_dir
        )

    # Compute statistics if both methods available
    if 'integrated_gradients' in attr_results and 'deeplift' in attr_results:
        ranking_ig = attr_results['integrated_gradients']['ranking']
        ranking_dl = attr_results['deeplift']['ranking']

        stats['correlation'] = compute_correlation(ranking_ig, ranking_dl, top_n=50)
        stats['agreement'] = compute_top_k_agreement(ranking_ig, ranking_dl, top_k=50)

    return stats