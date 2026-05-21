#!/usr/bin/env python3
"""Validation script for XAI experiment results."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def test_attribution_nonzero(attr_map: np.ndarray, threshold: float = 0.01) -> tuple:
    """
    Test that attribution map is not all zeros.

    Args:
        attr_map: Attribution map [H, W].
        threshold: Minimum attribution value to consider.

    Returns:
        Tuple of (passed, message).
    """
    nonzero_ratio = (attr_map > threshold).sum() / attr_map.size

    if nonzero_ratio > 0.1:  # At least 10% of pixels
        return True, f"Attribution non-zero ratio: {nonzero_ratio:.2%} (> 10%)"
    else:
        return False, f"Attribution non-zero ratio: {nonzero_ratio:.2%} (< 10%)"


def test_correlation(
    ranking_ig: pd.DataFrame,
    ranking_dl: pd.DataFrame,
    threshold: float = 0.5
) -> tuple:
    """
    Test correlation between IG and DeepLIFT rankings.

    Args:
        ranking_ig: Integrated Gradients ranking DataFrame.
        ranking_dl: DeepLIFT ranking DataFrame.
        threshold: Minimum correlation coefficient.

    Returns:
        Tuple of (passed, message).
    """
    from scipy.stats import spearmanr

    # Get top 100 pixels from each
    top_n = min(100, len(ranking_ig), len(ranking_dl))

    top_ig = set(ranking_ig.head(top_n)['pixel_idx'].values)
    top_dl = set(ranking_dl.head(top_n)['pixel_idx'].values)

    common = top_ig.intersection(top_dl)

    if len(common) < 10:
        return False, f"Too few common features: {len(common)} (< 10)"

    # Get scores for common pixels
    ig_scores = ranking_ig[ranking_ig['pixel_idx'].isin(common)].set_index('pixel_idx')['attribution_score']
    dl_scores = ranking_dl[ranking_dl['pixel_idx'].isin(common)].set_index('pixel_idx')['attribution_score']

    # Align
    ig_scores = ig_scores.sort_index()
    dl_scores = dl_scores.sort_index()

    # Compute Spearman
    corr, p_value = spearmanr(ig_scores.values, dl_scores.values)

    if corr >= threshold:
        return True, f"Spearman correlation: {corr:.3f} (>= {threshold})"
    else:
        return False, f"Spearman correlation: {corr:.3f} (< {threshold})"


def test_centroid_location(
    ranking: pd.DataFrame,
    image_shape: tuple = (224, 224),
    top_k: int = 10
) -> tuple:
    """
    Test that centroid of top features is on the subject.

    Args:
        ranking: Feature ranking DataFrame.
        image_shape: Image dimensions (H, W).
        top_k: Number of top features to use.

    Returns:
        Tuple of (passed, message).
    """
    H, W = image_shape

    # Get top-K features
    top_features = ranking.head(top_k)

    # Compute centroid
    centroid_row = top_features['row'].mean()
    centroid_col = top_features['col'].mean()

    # Check if in central 60% (20%-80% on each axis)
    row_min, row_max = 0.2 * H, 0.8 * H
    col_min, col_max = 0.2 * W, 0.8 * W

    in_center = (row_min <= centroid_row <= row_max) and (col_min <= centroid_col <= col_max)

    centroid_pct = (centroid_row / H * 100, centroid_col / W * 100)

    if in_center:
        return True, f"Centroid at ({centroid_pct[0]:.1f}%, {centroid_pct[1]:.1f}%) within central 60%"
    else:
        return False, f"Centroid at ({centroid_pct[0]:.1f}%, {centroid_pct[1]:.1f}%) outside central 60%"


def test_prediction_confidence(confidence: float, threshold: float = 0.1) -> tuple:
    """
    Test that prediction confidence is reasonable.

    Args:
        confidence: Prediction confidence value.
        threshold: Minimum acceptable confidence.

    Returns:
        Tuple of (passed, message).
    """
    if confidence >= threshold:
        return True, f"Confidence: {confidence:.3f} (>= {threshold})"
    else:
        return False, f"Confidence: {confidence:.3f} (< {threshold})"


def validate_image_results(image_dir: Path) -> dict:
    """
    Validate results for a single image.

    Args:
        image_dir: Directory containing results for one image.

    Returns:
        Dictionary with test results.
    """
    results = {}
    image_name = image_dir.name

    print(f"\n{'='*60}")
    print(f"Validating: {image_name}")
    print(f"{'='*60}")

    # Load rankings
    ranking_ig_path = image_dir / 'ranking_IG.csv'
    ranking_dl_path = image_dir / 'ranking_DeepLIFT.csv'

    if not ranking_ig_path.exists() or not ranking_dl_path.exists():
        print("  ❌ SKIP - Missing ranking CSV files")
        return {'skipped': True}

    ranking_ig = pd.read_csv(ranking_ig_path)
    ranking_dl = pd.read_csv(ranking_dl_path)

    # Reconstruct attribution maps (approximate)
    H, W = 224, 224
    attr_ig = np.zeros(H * W)
    attr_ig[ranking_ig['pixel_idx'].values] = ranking_ig['attribution_score'].abs().values
    attr_ig = attr_ig.reshape(H, W)

    # Test 1: Attribution non-zero
    passed, msg = test_attribution_nonzero(attr_ig)
    results['attribution_nonzero'] = {'passed': passed, 'message': msg}
    print(f"  {'✅ PASS' if passed else '❌ FAIL'} - Attribution Non-Zero: {msg}")

    # Test 2: Correlation
    passed, msg = test_correlation(ranking_ig, ranking_dl)
    results['correlation'] = {'passed': passed, 'message': msg}
    print(f"  {'✅ PASS' if passed else '❌ FAIL'} - IG-DeepLIFT Correlation: {msg}")

    # Test 3: Centroid location
    passed, msg = test_centroid_location(ranking_ig)
    results['centroid'] = {'passed': passed, 'message': msg}
    print(f"  {'✅ PASS' if passed else '❌ FAIL'} - Centroid Location: {msg}")

    # Test 4: Prediction confidence (from report or infer)
    # Note: We don't have direct access to confidence from CSV, so this test is approximate
    # We'll check if top attributions are concentrated (sign of confident prediction)
    top_10_sum = ranking_ig.head(10)['attribution_score'].abs().sum()
    total_sum = ranking_ig['attribution_score'].abs().sum()
    concentration = top_10_sum / (total_sum + 1e-8)

    passed = concentration > 0.05  # Top-10 should have at least 5% of total attribution
    msg = f"Top-10 concentration: {concentration:.2%}"
    results['prediction_quality'] = {'passed': passed, 'message': msg}
    print(f"  {'✅ PASS' if passed else '❌ FAIL'} - Prediction Quality: {msg}")

    return results


def main():
    """Main validation entry point."""
    parser = argparse.ArgumentParser(
        description='Validate XAI experiment results'
    )

    parser.add_argument(
        '--results_dir',
        type=str,
        default='results',
        help='Directory containing experiment results'
    )

    args = parser.parse_args()

    results_dir = Path(args.results_dir)

    if not results_dir.exists():
        print(f"Error: Results directory not found: {results_dir}")
        sys.exit(1)

    # Find all image subdirectories
    image_dirs = [d for d in results_dir.iterdir() if d.is_dir()]

    if not image_dirs:
        print(f"No image result directories found in {results_dir}")
        sys.exit(1)

    print("\n" + "="*80)
    print("XAI EXPERIMENT VALIDATION")
    print("="*80)

    all_results = {}

    for image_dir in sorted(image_dirs):
        results = validate_image_results(image_dir)
        all_results[image_dir.name] = results

    # Summary
    print("\n" + "="*80)
    print("VALIDATION SUMMARY")
    print("="*80)

    total_images = len([r for r in all_results.values() if not r.get('skipped', False)])
    total_tests = 0
    passed_tests = 0

    for image_name, results in all_results.items():
        if results.get('skipped', False):
            continue

        for test_name, test_result in results.items():
            total_tests += 1
            if test_result['passed']:
                passed_tests += 1

    print(f"\nImages validated: {total_images}")
    print(f"Total tests run: {total_tests}")
    print(f"Tests passed: {passed_tests}")
    print(f"Tests failed: {total_tests - passed_tests}")
    print(f"Pass rate: {passed_tests / total_tests * 100:.1f}%")

    if passed_tests == total_tests:
        print("\n✅ ALL TESTS PASSED!")
        sys.exit(0)
    else:
        print(f"\n⚠️  {total_tests - passed_tests} test(s) failed")
        sys.exit(1)


if __name__ == '__main__':
    main()