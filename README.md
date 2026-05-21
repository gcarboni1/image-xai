# VGG16 + Captum: Explainable AI Experiment

An end-to-end pipeline for explainable AI (XAI) that uses a pre-trained VGG16 model and Captum's attribution methods to identify and visualize which image features are most relevant for classification decisions.

This project has been written using claude code, with my supervision.


## Overview

This project implements a reproducible XAI experiment that:

1. Loads a VGG16 model pre-trained on ImageNet
2. Accepts input images for classification
3. Computes pixel-level attribution scores using **Integrated Gradients** and **DeepLIFT**
4. Ranks features (pixels) by their relevance to the prediction
5. Generates interpretable visualizations (heatmaps overlaid on original images)
6. Exports structured results (CSV rankings, markdown reports)

**Key Features:**
- 🎯 Two attribution methods: Integrated Gradients & DeepLIFT
- 📊 Automatic feature ranking and top-K extraction
- 🎨 High-quality visualizations with customizable colormaps
- 📈 Correlation analysis between attribution methods
- ✅ Built-in validation tests
- ⚙️ Fully configurable via YAML
- 🐍 Clean, modular Python codebase

---

## Installation

### Requirements

- Python 3.10 or higher
- PyTorch 2.0+
- CUDA-capable GPU (optional, but recommended)

### Setup

1. **Clone or navigate to the project directory:**
   ```bash
   cd vgg_captum_xai
   ```

2. **Create and activate a virtual environment (recommended):**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify installation:**
   ```bash
   python run_experiment.py --help
   ```

---

## Usage

### Quick Start: Demo Mode

Run the experiment on automatically downloaded demo images:

```bash
python run_experiment.py --demo
```

This will:
- Download 3 sample images from public URLs
- Process each image through the XAI pipeline
- Save results to `results/`

### Process a Single Image

```bash
python run_experiment.py --image path/to/your/image.jpg
```

### Process All Images in a Directory

Edit `config.yaml` to specify the image directory, then run:

```bash
python run_experiment.py --config config.yaml
```

### Advanced Usage

**Use only Integrated Gradients:**
```bash
python run_experiment.py --method integrated_gradients
```

**Use only DeepLIFT:**
```bash
python run_experiment.py --method deeplift
```

**Extract top 200 features instead of default 500:**
```bash
python run_experiment.py --top_k 200
```

**Enable debug logging:**
```bash
python run_experiment.py --verbose
```

---

## Configuration

The experiment is configured via `config.yaml`:

```yaml
model:
  name: vgg16
  pretrained: true
  device: auto  # auto | cuda | cpu

experiment:
  methods:
    - integrated_gradients
    - deeplift
  top_k_features: 500       # Number of top pixels to extract
  n_steps: 50               # Integration steps (IG only)
  baseline: zero            # zero | random | mean

data:
  image_paths:
    - data/sample_images/   # Directory or list of paths
  resize: [224, 224]
  normalize:
    mean: [0.485, 0.456, 0.406]  # ImageNet normalization
    std: [0.229, 0.224, 0.225]

output:
  results_dir: results/
  save_heatmap: true
  save_csv: true
  save_report: true
  colormap: RdYlGn          # Matplotlib colormap
```

### Key Parameters

- **`top_k_features`**: Number of most relevant pixels to extract and rank
- **`n_steps`**: Number of integration steps for Integrated Gradients (higher = more accurate, slower)
- **`baseline`**: Reference point for attribution computation:
  - `zero`: Black image (default)
  - `random`: Small random noise
  - `mean`: ImageNet mean color
- **`colormap`**: Matplotlib colormap for heatmaps (e.g., `RdYlGn`, `hot`, `viridis`)

---

## Output Structure

After running an experiment, the `results/` directory will contain:

```
results/
├── report.md                          # Overall experiment report
├── cat/
│   ├── heatmap_comparison.png         # 3-panel: Original | IG | DeepLIFT
│   ├── top_features_overlay.png       # Top-50 pixels highlighted
│   ├── attribution_distribution.png   # Histogram of attribution scores
│   ├── ranking_IG.csv                 # Top-K features for IG
│   └── ranking_DeepLIFT.csv           # Top-K features for DeepLIFT
├── dog/
│   └── ...
└── teapot/
    └── ...
```

### Output Files Explained

**Visualizations:**
- `heatmap_comparison.png`: Side-by-side comparison showing which regions both methods consider important
- `top_features_overlay.png`: Scatter plot of the 50 most relevant pixels
- `attribution_distribution.png`: Distribution of attribution scores across all pixels

**Data Files:**
- `ranking_IG.csv` / `ranking_DeepLIFT.csv`: Ranked list of pixels with columns:
  - `pixel_idx`: Flattened pixel index
  - `row`: Y-coordinate
  - `col`: X-coordinate
  - `attribution_score`: Relevance score (higher = more important)

**Report:**
- `report.md`: Summary with predictions, confidence scores, and correlation analysis

---

## Interpreting Results

### Heatmaps

- **Red/Yellow regions**: High attribution (important for the prediction)
- **Green/Blue regions**: Low attribution (less important)
- **Dark regions**: Minimal attribution (ignored by the model)

### Attribution Scores

- Positive scores indicate pixels that **support** the predicted class
- Higher absolute values mean **stronger influence** on the decision
- The top-K pixels collectively explain the model's reasoning

### Correlation Between Methods

The report includes Spearman correlation between IG and DeepLIFT rankings:

- **ρ > 0.7**: High agreement (robust feature identification)
- **ρ > 0.5**: Moderate agreement (generally consistent)
- **ρ < 0.5**: Low agreement (methods capture different aspects)

### Top-K Agreement

Percentage of pixels appearing in both methods' top-50:

- **> 70%**: Strong consensus on important features
- **50-70%**: Moderate consensus
- **< 50%**: Limited consensus (may indicate complex attribution)

---

## Validation

Run built-in validation tests on your results:

```bash
python validate.py --results_dir results
```

This performs 4 sanity checks per image:

1. **Attribution Non-Zero**: At least 10% of pixels have non-trivial attribution
2. **IG-DeepLIFT Correlation**: Spearman ρ ≥ 0.5 on top-100 pixels
3. **Centroid Location**: Top-10 pixels are concentrated on the subject (central 60% of image)
4. **Prediction Quality**: Top features show clear concentration

### Example Output

```
✅ PASS - Attribution Non-Zero: 23.4% (> 10%)
✅ PASS - IG-DeepLIFT Correlation: 0.687 (>= 0.5)
✅ PASS - Centroid Location: (45.2%, 52.1%) within central 60%
✅ PASS - Prediction Quality: 12.3% concentration
```

---

## Project Structure

```
vgg_captum_xai/
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── config.yaml               # Configuration file
├── run_experiment.py         # CLI entry point
├── validate.py               # Validation script
├── src/
│   ├── __init__.py
│   ├── model.py              # VGG16 loading and prediction
│   ├── attribution.py        # IG & DeepLIFT implementation
│   ├── visualize.py          # Heatmap generation
│   ├── report.py             # CSV export and report generation
│   ├── pipeline.py           # Main orchestrator
│   └── exceptions.py         # Custom exceptions
├── data/
│   ├── sample_images/        # Test images
│   └── imagenet_class_index.json
└── results/                  # Generated outputs (auto-created)
```

---

## Troubleshooting

### Issue: `CUDA out of memory`

**Solution**: The pipeline processes one image at a time, so OOM is rare. If it occurs:
- Close other GPU-intensive applications
- Or force CPU mode: Edit `config.yaml` and set `device: cpu`

### Issue: `DeepLift warnings about unsupported layers`

**Status**: Expected behavior. DeepLIFT may emit warnings for certain VGG layers.

**Impact**: None. These warnings are suppressed internally and don't affect results.

### Issue: Low correlation between IG and DeepLIFT

**Explanation**: This is normal for some images. The methods use different approaches:
- **Integrated Gradients**: Path-based attribution along a straight line from baseline
- **DeepLIFT**: Compares activations to a reference state

Different architectures may emphasize different features. Low correlation doesn't indicate an error.

### Issue: `No images found to process`

**Solution**: Check that:
1. `data/sample_images/` contains `.jpg` or `.png` files
2. `config.yaml` has correct path in `data.image_paths`
3. Image paths are relative to the `config.yaml` location

### Issue: Heatmaps look noisy or scattered

**Explanation**: Some images (e.g., textures, abstract patterns) naturally produce diffuse attributions.

**Try**:
- Increase `n_steps` in config (e.g., 100 or 200) for smoother IG results
- Use `baseline: mean` instead of `zero` for better contrast

---

## Technical Details

### Model

- **Architecture**: VGG16 with batch normalization
- **Weights**: ImageNet1K v1 (via `torchvision.models`)
- **Input size**: 224×224 RGB
- **Classes**: 1000 ImageNet categories

### Attribution Methods

**Integrated Gradients:**
- Computes gradients along a path from baseline to input
- More computation (requires multiple forward passes)
- Generally smoother, more interpretable attributions

**DeepLIFT:**
- Backpropagates contribution scores through the network
- Faster (single pass)
- Can highlight finer details but may be noisier

### Reproducibility

Random seeds are fixed (`seed=42`) for:
- PyTorch (CPU and GPU)
- NumPy
- Python's `random` module

This ensures identical results across runs on the same hardware.

---

## Extending the Project

### Add a New Attribution Method

1. Implement the method in `src/attribution.py` (e.g., `compute_gradcam()`)
2. Add it to the `run_attribution()` function
3. Update `config.yaml` to include the new method name
4. Update visualizations in `src/visualize.py` if needed

### Use a Different Model

1. Replace `load_vgg16()` in `src/model.py` with your model loader
2. Ensure the model returns logits (not probabilities)
3. Update input size and normalization in `config.yaml`
4. Verify Captum compatibility (most PyTorch models work)

### Process Videos

Extend `pipeline.py` to:
1. Extract frames from video files
2. Process each frame independently
3. Aggregate attributions over time for temporal analysis

---

## Citation

If you use this code in your research, please cite:

- **Captum**: [https://captum.ai](https://captum.ai)
- **VGG**: Simonyan & Zisserman, "Very Deep Convolutional Networks for Large-Scale Image Recognition", ICLR 2015

---

## License

This project is for educational and research purposes. The VGG16 model weights are from torchvision (BSD license). Captum is Apache 2.0 licensed.

---

## Support

For issues or questions:
1. Check the Troubleshooting section above
2. Review the configuration in `config.yaml`
3. Run with `--verbose` flag for detailed logs
4. Open an issue with your log output and error message

---

**Version**: 1.0.0
**Last Updated**: May 2026
**Maintained by**: Claude Code