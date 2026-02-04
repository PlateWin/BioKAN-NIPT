# NIPT-BioKAN: BioKAN Models for Non-Invasive Prenatal Testing

This repository contains model architectures and training code for chromosome aneuploidy prediction in Non-Invasive Prenatal Testing (NIPT) using FasterKAN (Kolmogorov-Arnold Network) and baseline comparison models.

## Overview

This project implements and evaluates deep learning models for predicting chromosome aneuploidies from NIPT data, including:

- **FasterKAN**: Efficient Kolmogorov-Arnold Network with learnable activation functions
- **MLP**: Multi-layer Perceptron baseline
- **XGBoost**: Gradient boosting baseline

The models predict binary outcomes (aneuploidy vs. normal) from sequencing-derived chromosome features and maternal clinical data.

## Repository Structure

```
NIPT-BioKAN/
├── models/
│   ├── fasterkan.py          # FasterKAN architecture implementation
│   └── model.py              # Complete training pipeline with KAN/MLP/XGBoost
├── training/
│   ├── train_baseline.py     # Baseline model comparisons
│   ├── train_ablation.py     # Ablation study experiments
│   └── feature_analysis.py   # Feature importance analysis with SHAP
├── requirements.txt          # Python dependencies
├── .gitignore               # Git ignore rules
└── README.md                # This file
```

## Requirements

- Python 3.8+
- PyTorch 1.10+
- See `requirements.txt` for complete dependencies

### Installation

```bash
# Clone the repository
git clone https://github.com/your-username/NIPT-BioKAN.git
cd NIPT-BioKAN

# Install dependencies
pip install -r requirements.txt
```

## Data Format

The models expect Excel (`.xlsx`) files with the following columns:

### Required Features
- `18号染色体的Z值` (Chromosome 18 Z-score)
- `X染色体浓度` (X chromosome concentration)
- `13号染色体的GC含量` (Chromosome 13 GC content) 
- `21号染色体的Z值` (Chromosome 21 Z-score)
- `13号染色体的Z值` (Chromosome 13 Z-score)

### Required Label
- `染色体的非整倍体` (Chromosome aneuploidy status)
  - Normal samples: `NaN`, empty, or any value not containing aneuploidy markers
  - Abnormal samples: Should contain one of `T13`, `T18`, `T21`, `XXX`, `XXY`, or `XYY`

### Optional Clinical Features
- `孕妇BMI` (Maternal BMI)
- `检测孕周` or `检测孕周(周)` (Gestational week)
- Other sequencing quality metrics

**Note:** Data should be organized in separate sheets for different cohorts (e.g., male fetus, female fetus).

## Usage

### 1. Training KAN Model

```bash
python models/model.py \
    --data path/to/your/data.xlsx \
    --out_dir results/kan_experiment \
    --model_type kan \
    --epochs 30
```

### 2. Baseline Model Comparison

```bash
python training/train_baseline.py \
    --data path/to/your/data.xlsx \
    --output results/baseline \
    --epochs 50
```

### 3. Ablation Study

```bash
python training/train_ablation.py
```
*Note: You will need to modify the script to specify your data path*

### 4. Feature Importance Analysis

```bash
python training/feature_analysis.py
```
*Note: Generates SHAP plots and feature importance rankings*

## Model Architecture

### FasterKAN

The FasterKAN model uses learnable spline-based activation functions instead of fixed activations:

```python
from models.fasterkan import FasterKAN

model = FasterKAN(
    layers_hidden=[5, 64, 32, 1],  # input_dim=5, hidden layers, output_dim=1
    num_grids=8,                    # number of basis functions
    grid_min=-2.0,
    grid_max=2.0,
    denominator=0.33                # smoothness parameter
)
```

### Key Features
- **Reflectional Switch Functions**: Smooth, learnable basis functions
- **Layer Normalization**: Stabilizes training
- **Xavier Initialization**: Proper weight initialization for spline layers

## Training Configuration

Default hyperparameters in `models/model.py`:

```python
{
    "seed": None,                # No fixed seed by default
    "impute_strategy": "median",
    "batch_size": 128,
    "epochs": 30,
    "lr": 5e-4,
    "model_type": "kan",
    "kan_hidden":  4,
    "kan_num_grids": 4,
    "mlp_hidden": [64, 32],
    "mlp_dropout": 0.2,
    "xgb_n_estimators": 300,
    "xgb_max_depth": 4,
    "xgb_learning_rate": 0.05
}
```

## Evaluation Metrics

The models output the following metrics:

- **ACC**: Accuracy
- **AUC**: Area Under ROC Curve
- **PRECISION**: Positive Predictive Value
- **F1**: F1 Score
- **mAP**: Mean Average Precision

Results are saved as JSON files in the output directory.

## Reproducibility

**Important**: By default, random seeds are NOT fixed to allow for better generalization. If you need reproducible results for research purposes, you can explicitly set a seed:


## Citation

If you use this code in your research, please cite:

```bibtex
@article{your-paper,
  title={Your Paper Title},
  author={Your Name et al.},
  journal={Journal Name},
  year={2024}
}
```

## License

[Specify your license here, e.g., MIT, Apache 2.0, etc.]

## Contact

For questions or issues, please open an issue on GitHub or contact [xuhaoran2@stu.cqie.edu.cn].

## Acknowledgments

- FasterKAN implementation inspired by Kolmogorov-Arnold Networks
- SHAP library for feature importance visualization
