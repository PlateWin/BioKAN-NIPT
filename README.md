# NIPT-BioKAN

BioKAN models for chromosome aneuploidy prediction in Non-Invasive Prenatal Testing (NIPT). The main architecture uses **Mexican Hat wavelet** Kolmogorov-Arnold layers, with a dual-branch design and Triple Lock ensemble (RF + BioKAN + XGBoost).

## Overview

- **BioKAN Phase6**: Dual-branch fusion (Robust + Sensitive) with Mexican Hat wavelet KAN layers
- **Triple Lock**: Cascade arbitration using RF as base, BioKAN for rescue, XGBoost for confirmation
- **Data**: Combined male + female fetus sheets with BMI quintile stratification

## Repository Structure

```
NIPT-BioKAN/
├── model.py          # Model definitions (BioKAN, Mexican Hat KAN), data utils
├── train_engine.py   # Deep model training (BioKAN Phase6, MLP, RNN, Transformer)
├── train.py          # Main entry: full pipeline (Combined data → Triple Lock)
├── requirements.txt
├── data/             # Empty; pass data path via --data
└── README.md
```

**Note:** No dataset or results are stored in this repo. Provide data path at runtime; outputs go to `--out_dir`.

## Requirements

- Python 3.8+
- PyTorch 1.10+
- See `requirements.txt`

## Installation

```bash
git clone https://github.com/your-username/NIPT-BioKAN.git
cd NIPT-BioKAN
pip install -r requirements.txt
```

## Data Format

Excel (`.xlsx`) with sheets:
- `男胎检测数据` / `女胎检测数据` — combined automatically into `Combined`
- Required label: `染色体的非整倍体` (T13/T18/T21/XXX/XXY/XYY → 1, else 0)
- Required features: `18号染色体的Z值`, `X染色体浓度`, `13号染色体的GC含量`, `21号染色体的Z值`, `13号染色体的Z值`
- Optional: `孕妇BMI`, `检测孕周` (for BMI stratification)

## Usage

All parameters are passed via the command line.

```bash
python train.py --data /path/to/your/data.xlsx --out_dir results --epochs 150
```

### Arguments

| Argument    | Default   | Description                                              |
|------------|-----------|----------------------------------------------------------|
| `--data`   | (see model) | Path to Excel data file                                |
| `--out_dir`| results   | Output directory for metrics JSON files                  |
| `--sheet`  | Combined  | Sheet name (Combined = male + female merged)             |
| `--epochs` | 150       | Training epochs for deep models                          |
| `--num_seeds` | None   | Use first N seeds for speed (e.g. `--num_seeds 2`); omit for full 7 |
| `--seeds`  | None      | Custom seed list, comma-separated (e.g. `--seeds 42,123,2024`) |

### Examples

```bash
# Full run with default 7 seeds
python train.py --data D:/data/attachment.xlsx --out_dir results

# Fast run with 2 seeds
python train.py --data D:/data/attachment.xlsx --out_dir results --num_seeds 2 --epochs 50

# Custom seeds
python train.py --data D:/data/attachment.xlsx --out_dir results --seeds 42,123,2024
```

## Output Files

Written to `--out_dir`:

- `preprocess.json` — Feature columns used
- `RF_metrics.json`, `XGBoost_metrics.json` — Classical baselines
- `BioKAN_Phase6_metrics.json` — BioKAN Phase6 (best seed)
- `BioKAN_TripleLock_metrics.json` — Triple Lock ensemble (RF+BioKAN+XGB)
- `MLP_metrics.json` — MLP baseline
- `biokan_history.png` — Training history plot

## Model Architecture

### BioKAN Phase6 (Main Model)

- **Robust branch** (`BioKAN_NIPT`): Mexican Hat wavelet KAN + FiLM conditioning on metadata
- **Sensitive branch** (`BioKAN_NIPT_Phase3_Safe`): Deeper Mexican Hat KAN with BatchNorm
- **Fusion**: Learnable weights over the two branches

### Triple Lock

1. **Lock 1 (RF)**: Base prediction
2. **Lock 2 (BioKAN)**: Rescue when RF=0 and BioKAN prob > τ_bk
3. **Lock 3 (XGBoost)**: Confirm rescue when XGB prob > τ_xgb  
   Final positive only if all three agree under the threshold constraints.

Thresholds (τ_bk, τ_xgb) are chosen by grid search on validation with Precision ≥ 0.90 (fallback 0.85).

## Citation

If you use this code, please cite:

```bibtex
@article{tang2026biokan,
  title={BioKAN-NIPT: Physiology-Informed Kolmogorov-Arnold Networks for Robust Aneuploidy Detection},
  author={Tang, Shou Yuan and Xu, Haoran and Xiang, Jinbao and Wang, Mengjun and Zhou, Xianhui and Liu, Yichen},
  journal={School of Computer and Internet of Things, Chongqing Institute of Engineering},
  year={2026},
  url={https://github.com/PlateWin/BioKAN-NIPT}
}
```

## Contact

For questions: [xuhaoran2@stu.cqie.edu.cn](mailto:xuhaoran2@stu.cqie.edu.cn)
