import os
import json
import logging
import argparse
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score, average_precision_score

try:
    from xgboost import XGBClassifier
    _HAS_XGB = True
except Exception:
    _HAS_XGB = False

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger("NIPT_BioKAN")


# Repo-relative paths (GitHub-ready). Override via --data at runtime.
_REPO_DIR = os.path.abspath(os.path.dirname(__file__))
DATA_PATH = os.path.join(_REPO_DIR, "data", "attachment.xlsx")
OUT_DIR = os.path.join(_REPO_DIR, "results")
os.makedirs(OUT_DIR, exist_ok=True)


FEATURE_COLS = [
    "18号染色体的Z值",
    "X染色体浓度",
    "13号染色体的GC含量",
    "21号染色体的Z值",
    "13号染色体的Z值"
]
LABEL_COL = "染色体的非整倍体"

EXCLUDE_COLS = [
    "序号", "孕妇代码", "末次月经", "检测日期",
    "IVF妊娠", "胎儿是否健康", "染色体的非整倍体",
    "BMI_group", "BMI_week_residual", "BMI_week_pred",
]


def prepare_nipt_dataframe(df: pd.DataFrame, sheet_name: str) -> Tuple[Optional[pd.DataFrame], Optional[List[str]]]:
    """Prepare raw NIPT data: label, raw_bmi, raw_week, and numeric features."""
    if LABEL_COL not in df.columns:
        return None, None
    df = df.copy()
    df[LABEL_COL] = build_binary_label(df[LABEL_COL])
    if "孕妇BMI" in df.columns:
        df["raw_bmi"] = pd.to_numeric(df["孕妇BMI"], errors="coerce")
    else:
        df["raw_bmi"] = np.nan
    if "检测孕周(周)" in df.columns:
        df["raw_week"] = pd.to_numeric(df["检测孕周(周)"], errors="coerce")
    elif "检测孕周数值" in df.columns:
        df["raw_week"] = pd.to_numeric(df["检测孕周数值"], errors="coerce")
    elif "检测孕周" in df.columns:
        df["raw_week"] = df["检测孕周"].apply(parse_gest_week)
    else:
        df["raw_week"] = np.nan
    numeric_df = df.select_dtypes(include=[np.number])
    initial_features = [
        c for c in numeric_df.columns
        if c != LABEL_COL and c not in EXCLUDE_COLS
    ]
    return df[initial_features + [LABEL_COL]], initial_features


def apply_bmi_strategy_to_splits(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame,
    strategy: str, config: Dict[str, Any]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Apply BMI strategy (quintile/who) to train/val/test splits. Returns X_train, y_train, X_val, y_val, X_test, y_test, feature_cols."""
    boundaries = None
    tr_bmi = train_df["raw_bmi"].values
    tr_week = train_df["raw_week"].values
    if strategy in ("custom", "quintile"):
        _, _, boundaries = compute_bmi_groups(tr_bmi, tr_week, max_k=config.get("bmi_max_groups", 5))
    slope, intercept, _ = compute_bmi_week_residual_fit(tr_bmi, tr_week)

    def transform_one(target_df: pd.DataFrame, bmi_vals: np.ndarray, week_vals: np.ndarray):
        resid, pred = apply_bmi_week_residual(bmi_vals, week_vals, slope, intercept)
        target_df = target_df.copy()
        target_df["BMI_week_residual"] = resid
        target_df["BMI_week_pred"] = pred
        if strategy == "who":
            groups, _, _ = compute_who_bmi_groups(bmi_vals)
            target_df["BMI_group"] = groups
            n_groups = 6
        else:
            target_df["BMI_group"] = apply_bmi_groups(bmi_vals, boundaries) if boundaries else 0
            n_groups = len(boundaries) - 1 if boundaries else 0
        for g in range(n_groups):
            target_df[f"BMI_group_{g}"] = (target_df["BMI_group"] == g).astype(float)
        target_df.drop(columns=["raw_bmi", "raw_week", "BMI_group"], inplace=True, errors="ignore")
        feats = [c for c in target_df.columns if c != LABEL_COL]
        return target_df, feats

    train_df, _ = transform_one(train_df, tr_bmi, tr_week)
    val_df, _ = transform_one(val_df, val_df["raw_bmi"].values, val_df["raw_week"].values)
    test_df, _ = transform_one(test_df, test_df["raw_bmi"].values, test_df["raw_week"].values)
    final_feats = [c for c in train_df.columns if c != LABEL_COL]
    X_train = train_df[final_feats].values
    X_val = val_df[final_feats].values
    X_test = test_df[final_feats].values
    y_train = train_df[LABEL_COL].values
    y_val = val_df[LABEL_COL].values
    y_test = test_df[LABEL_COL].values
    # Drop Y-chromosome features for fair benchmark
    keep_idx = [i for i, c in enumerate(final_feats) if "Y" not in c and "y" not in c]
    if keep_idx != list(range(len(final_feats))):
        final_feats = [final_feats[i] for i in keep_idx]
        X_train, X_val, X_test = X_train[:, keep_idx], X_val[:, keep_idx], X_test[:, keep_idx]
    return X_train, y_train, X_val, y_val, X_test, y_test, final_feats


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def load_excel_data(path: str) -> Dict[str, pd.DataFrame]:
    logger.info(f"加载数据: {path}")
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到文件: {path}")
    xls = pd.ExcelFile(path)
    data = {}
    for sheet in xls.sheet_names:
        try:
            df = pd.read_excel(xls, sheet_name=sheet)
            data[sheet] = df
            logger.info(f"sheet {sheet}: 行={df.shape[0]}, 列={df.shape[1]}")
        except Exception as e:
            logger.exception(f"读取 sheet {sheet} 出错: {e}")
    return data


def build_binary_label(series: pd.Series) -> pd.Series:
    abnormal_tokens = ["T13", "T18", "T21", "XXX", "XXY", "XYY"]

    def map_func(x):
        if pd.isna(x):
            return 0
        s = str(x).upper().strip()
        for t in abnormal_tokens:
            if t in s:
                return 1
        return 0

    return series.apply(map_func).astype(int)


def compute_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    try:
        y_prob = np.clip(y_score, 0.0, 1.0)
    except Exception:
        y_prob = y_score
    y_pred = (y_prob >= threshold).astype(int)
    metrics = {}
    metrics["ACC"] = float(accuracy_score(y_true, y_pred))
    try:
        metrics["AUC"] = float(roc_auc_score(y_true, y_prob))
    except Exception:
        metrics["AUC"] = float("nan")
    metrics["PRECISION"] = float(precision_score(y_true, y_pred, zero_division=0))
    metrics["Recall"] = float(recall_score(y_true, y_pred, zero_division=0))
    metrics["F1"] = float(f1_score(y_true, y_pred, zero_division=0))
    try:
        metrics["mAP"] = float(average_precision_score(y_true, y_prob))
    except Exception:
        metrics["mAP"] = float("nan")
    return metrics


def parse_gest_week(value):
    if isinstance(value, str) and "w" in value:
        try:
            parts = value.split("w")
            weeks = int(parts[0])
            days_str = parts[1].replace("+", "")
            days = int(days_str) if days_str.isdigit() else 0
            return weeks + days / 7.0
        except Exception:
            return np.nan
    try:
        return float(value)
    except Exception:
        return np.nan


def risk_time(week: float) -> float:
    if not np.isfinite(week):
        return 1.0
    if week <= 12.0:
        return 0.0
    if week <= 27.0:
        return 1.0
    return 2.0


def compute_bmi_groups(bmi: np.ndarray, week: np.ndarray, max_k: int = 5):
    bmi = np.asarray(bmi, dtype=float)
    week = np.asarray(week, dtype=float)
    n = bmi.shape[0]
    group_full = np.zeros(n, dtype=int)
    mask = np.isfinite(bmi) & np.isfinite(week)
    if mask.sum() < 2:
        return group_full, []
    valid_idx = np.where(mask)[0]
    bmi_valid = bmi[mask]
    week_valid = week[mask]
    order = np.argsort(bmi_valid)
    bmi_sorted = bmi_valid[order]
    week_sorted = week_valid[order]
    m = len(bmi_sorted)
    if m == 0:
        return group_full, []
    min_group_size = 5
    max_groups_by_size = max(1, m // min_group_size)
    K = int(max(2, min(max_k, max_groups_by_size)))
    boundaries = [0]
    base = m // K
    extra = m % K
    start = 0
    for g in range(K):
        length = base + (1 if g < extra else 0)
        start += length
        boundaries.append(start)
    boundaries[-1] = m
    group_sorted = np.zeros(m, dtype=int)
    groups_info = []
    for label in range(K):
        start = boundaries[label]
        end = boundaries[label + 1]
        if end <= start:
            continue
        idx_slice = slice(start, end)
        group_sorted[idx_slice] = label
        bmi_min = float(bmi_sorted[start])
        bmi_max = float(bmi_sorted[end - 1])
        weeks_group = week_sorted[idx_slice]
        finite_weeks = weeks_group[np.isfinite(weeks_group)]
        if finite_weeks.size > 0:
            t_g = float(np.nanmax(finite_weeks))
        else:
            t_g = float("nan")
        groups_info.append(
            {
                "group_id": int(label),
                "bmi_min": bmi_min,
                "bmi_max": bmi_max,
                "n_samples": int(end - start),
                "T_g": t_g,
            }
        )
    group_sorted = group_sorted[:m]
    mapped_idx = valid_idx[order]
    group_full[mapped_idx] = group_sorted
    
    # BMI value boundaries for transform on new data
    val_boundaries = [float(bmi_sorted[0])]
    for i in range(1, K):
        val_boundaries.append(float(bmi_sorted[boundaries[i]]))
    val_boundaries.append(float(bmi_sorted[-1]) + 1e-6)
    
    return group_full, groups_info, val_boundaries


def apply_bmi_groups(bmi: np.ndarray, val_boundaries: list):
    """
    [TRANSFORM] 应用预定义的 BMI 分界点到新数据
    """
    if val_boundaries is None:
        return np.zeros_like(bmi, dtype=int)
    
    bmi = np.asarray(bmi, dtype=float)
    groups = np.zeros_like(bmi, dtype=int)
    K = len(val_boundaries) - 1
    
    for g in range(K):
        low = val_boundaries[g]
        high = val_boundaries[g+1]
        # For the last group, include the upper bound
        if g == K - 1:
            mask = (bmi >= low) & (np.isfinite(bmi))
        else:
            mask = (bmi >= low) & (bmi < high)
        groups[mask] = g
    return groups


def compute_who_bmi_groups(bmi: np.ndarray):
    """
    WHO BMI 分组策略 (6类)
    """
    bmi = np.asarray(bmi, dtype=float)
    groups = np.zeros_like(bmi, dtype=int)
    groups.fill(1) # Default to Normal
    
    mask = np.isfinite(bmi)
    b = bmi[mask]
    g = np.zeros_like(b, dtype=int)
    
    g[b < 18.5] = 0
    g[(b >= 18.5) & (b < 25.0)] = 1
    g[(b >= 25.0) & (b < 30.0)] = 2
    g[(b >= 30.0) & (b < 35.0)] = 3
    g[(b >= 35.0) & (b < 40.0)] = 4
    g[b >= 40.0] = 5
    
    groups[mask] = g
    
    groups_info = []
    labels = ["Underweight", "Normal", "Overweight", "Obese I", "Obese II", "Obese III"]
    for i in range(6):
        count = int((groups == i).sum())
        groups_info.append({
            "group_id": i,
            "label": labels[i],
            "n_samples": count
        })
        
    return groups, groups_info, None


def compute_bmi_week_residual_fit(bmi: np.ndarray, week: np.ndarray) -> Tuple[float, float, Dict]:
    bmi = np.asarray(bmi, dtype=float)
    week = np.asarray(week, dtype=float)
    mask = np.isfinite(bmi) & np.isfinite(week)
    if mask.sum() < 2:
        return 0.0, 0.0, {}
    x = week[mask]
    y = bmi[mask]
    A = np.vstack([x, np.ones_like(x)]).T
    coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    slope = float(coef[0])
    intercept = float(coef[1])
    stats = {
        "n": int(mask.sum()),
        "slope": slope,
        "intercept": intercept,
        "bmi_mean": float(np.nanmean(y)),
        "week_mean": float(np.nanmean(x)),
    }
    return slope, intercept, stats

def apply_bmi_week_residual(bmi: np.ndarray, week: np.ndarray, slope: float, intercept: float):
    bmi = np.asarray(bmi, dtype=float)
    week = np.asarray(week, dtype=float)
    pred = slope * week + intercept
    pred[np.isnan(pred)] = 0.0
    resid = bmi - pred
    resid[np.isnan(bmi)] = 0.0
    return resid, pred

def compute_bmi_week_residual(bmi: np.ndarray, week: np.ndarray, return_pred_and_stats: bool = False) -> Any:
    # Keep this wrapper for compatibility with model.py's own run_experiment
    slope, intercept, stats = compute_bmi_week_residual_fit(bmi, week)
    resid, pred = apply_bmi_week_residual(bmi, week, slope, intercept)
    return (resid, pred, stats) if return_pred_and_stats else resid


class SplineLinear(nn.Linear):
    def __init__(self, in_features: int, out_features: int, init_scale: float = 0.1, **kw) -> None:
        self.init_scale = init_scale
        super().__init__(in_features, out_features, bias=False, **kw)

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.weight)


class MexicanHatFunction(nn.Module):
    def __init__(self, grid_min: float = -2.0, grid_max: float = 2.0, num_grids: int = 8):
        super().__init__()
        grid = torch.linspace(grid_min, grid_max, num_grids)
        self.mu = nn.Parameter(grid, requires_grad=True)
        self.sigma = nn.Parameter(torch.ones(num_grids), requires_grad=True)

    def forward(self, x):
        x_exp = x.unsqueeze(-1)
        t = (x_exp - self.mu) / (self.sigma + 1e-5)
        psi = (1 - t**2) * torch.exp(-0.5 * t**2)
        return psi


class MexicanHatKANLayer(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, grid_min: float = -2.0, grid_max: float = 2.0, num_grids: int = 8, spline_weight_init_scale: float = 0.1):
        super().__init__()
        self.layernorm = nn.LayerNorm(input_dim)
        self.rbf = MexicanHatFunction(grid_min, grid_max, num_grids)
        self.spline_linear = SplineLinear(input_dim * num_grids, output_dim, spline_weight_init_scale)

    def forward(self, x):
        basis = self.rbf(self.layernorm(x)).view(x.shape[0], -1)
        return self.spline_linear(basis)


class LearnableGate(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(input_dim))
        self.bias = nn.Parameter(torch.ones(input_dim))

    def forward(self, x):
        gate = torch.sigmoid(x * self.weight + self.bias)
        return x * gate, gate


class MexicanHatKANLayerPhase3(nn.Module):
    def __init__(self, in_features, out_features, wavelet_width=1.0):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.translation = nn.Parameter(torch.zeros(out_features, in_features))
        self.scale = nn.Parameter(torch.ones(out_features, in_features))
        self.weights = nn.Parameter(torch.Tensor(out_features, in_features))
        self.base_weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.reset_parameters()

    def reset_parameters(self):
        import math
        nn.init.kaiming_uniform_(self.weights, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))
        with torch.no_grad():
            self.scale.fill_(1.0)
            self.translation.fill_(0.0)

    def forward(self, x):
        x_expanded = x.unsqueeze(1).expand(-1, self.out_features, -1)
        u = (x_expanded - self.translation) / (self.scale + 1e-6)
        C = 0.867325
        mexican_hat = C * (1 - u**2) * torch.exp(-0.5 * u**2)
        y = (mexican_hat * self.weights).sum(dim=2)
        base = F.linear(x, self.base_weight)
        return y + base


class FiLMConditioner(nn.Module):
    def __init__(self, metadata_dim, feature_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(metadata_dim, 16),
            nn.ELU(),
            nn.Dropout(0.1),
            nn.Linear(16, feature_dim * 2)
        )

    def forward(self, metadata):
        params = self.net(metadata)
        gamma, beta = torch.split(params, params.shape[1] // 2, dim=1)
        return gamma, beta


class LearnableGatePhase3(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.gate_weights = nn.Parameter(torch.randn(in_dim) * 0.1)

    def forward(self, x):
        mask = torch.sigmoid(self.gate_weights)
        return x * mask, mask


class BioKAN_NIPT(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, bottleneck_dim=8, num_grids=8, metadata_dim=0):
        super().__init__()
        self.metadata_dim = metadata_dim
        genomic_dim = input_dim - metadata_dim
        self.gating = LearnableGate(genomic_dim)
        self.kan1 = MexicanHatKANLayer(genomic_dim, hidden_dim, num_grids=num_grids)
        if metadata_dim > 0:
            self.conditioner = nn.Sequential(
                nn.Linear(metadata_dim, 16),
                nn.ReLU(),
                nn.Linear(16, hidden_dim * 2)
            )
        self.bottleneck = nn.Linear(hidden_dim, bottleneck_dim)
        self.act = nn.SiLU()
        self.classifier = nn.Linear(bottleneck_dim, 1)

    def forward(self, x):
        if self.metadata_dim > 0:
            x_genomic = x[:, :-self.metadata_dim]
            x_meta = x[:, -self.metadata_dim:]
        else:
            x_genomic = x
            x_meta = None
        x_g, gate_score = self.gating(x_genomic)
        x_kan = self.kan1(x_g)
        if self.metadata_dim > 0 and x_meta is not None:
            film_params = self.conditioner(x_meta)
            gamma, beta = torch.chunk(film_params, 2, dim=1)
            x_kan = x_kan * gamma + beta
        x = self.act(self.bottleneck(x_kan))
        x = self.classifier(x)
        return x, gate_score

    def extract_features(self, x):
        if self.metadata_dim > 0:
            x_genomic = x[:, :-self.metadata_dim]
            x_meta = x[:, -self.metadata_dim:]
        else:
            x_genomic = x
            x_meta = None
        x_g, _ = self.gating(x_genomic)
        x_kan = self.kan1(x_g)
        if self.metadata_dim > 0 and x_meta is not None:
            film_params = self.conditioner(x_meta)
            gamma, beta = torch.chunk(film_params, 2, dim=1)
            x_kan = x_kan * gamma + beta
        return x_kan


class BioKAN_NIPT_Phase3_Safe(nn.Module):
    def __init__(self, genomic_dim=3000, metadata_dim=3, hidden_dim=64, bottleneck_dim=8, num_classes=1):
        super().__init__()
        self.gating = LearnableGatePhase3(genomic_dim)
        self.wav_kan1 = MexicanHatKANLayerPhase3(genomic_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.wav_kan2 = MexicanHatKANLayerPhase3(hidden_dim, bottleneck_dim)
        self.bn2 = nn.BatchNorm1d(bottleneck_dim)
        self.film_conditioner = FiLMConditioner(metadata_dim, bottleneck_dim)
        self.classifier = nn.Linear(bottleneck_dim, num_classes)
        self.dropout = nn.Dropout(0.15)

    def forward(self, x, metadata_x=None):
        gated_x, gate_mask = self.gating(x)
        features = self.wav_kan1(gated_x)
        features = self.bn1(features)
        features = self.dropout(features)
        latent = self.wav_kan2(features)
        latent = self.bn2(latent)
        latent = F.leaky_relu(latent, 0.1)
        if metadata_x is not None:
            gamma, beta = self.film_conditioner(metadata_x)
            latent = latent * (1 + gamma) + beta
        logits = self.classifier(latent)
        return logits, gate_mask, None

    def extract_features(self, genomic_x, metadata_x=None):
        gated_x, _ = self.gating(genomic_x)
        features = self.wav_kan1(gated_x)
        features = self.bn1(features)
        features = self.dropout(features)
        latent = self.wav_kan2(features)
        latent = self.bn2(latent)
        latent = F.leaky_relu(latent, 0.1)
        if metadata_x is not None:
            gamma, beta = self.film_conditioner(metadata_x)
            latent = latent * (1 + gamma) + beta
        return latent

    def get_regularization_loss(self, l1_lambda=1e-5, entropy_lambda=1e-4):
        l1_loss = 0
        if hasattr(self.wav_kan1, 'weights'): l1_loss += self.wav_kan1.weights.abs().mean()
        if hasattr(self.wav_kan2, 'weights'): l1_loss += self.wav_kan2.weights.abs().mean()
        gate_w = self.gating.gate_weights
        prob = torch.sigmoid(gate_w)
        entropy = -prob * torch.log(prob + 1e-8) - (1 - prob) * torch.log(1 - prob + 1e-8)
        entropy_loss = entropy.mean()
        return l1_lambda * l1_loss + entropy_lambda * entropy_loss


class BioKAN_NIPT_Phase6(nn.Module):
    def __init__(self, genomic_dim, metadata_dim, hidden_dim=64, ablation_mode='full'):
        super(BioKAN_NIPT_Phase6, self).__init__()
        self.ablation_mode = ablation_mode
        self.net_robust = BioKAN_NIPT(
            input_dim=genomic_dim + metadata_dim,
            hidden_dim=hidden_dim,
            metadata_dim=metadata_dim
        )
        # In 'base' or 'rf' mode, we might still define net_sensitive to avoid attribute errors,
        # but we can skip its execution/update.
        self.net_sensitive = BioKAN_NIPT_Phase3_Safe(genomic_dim, metadata_dim, hidden_dim)
        self.fusion_weights = nn.Parameter(torch.tensor([0.5, 0.5]))

    def forward(self, genomic_x, metadata_x):
        if metadata_x is not None:
            x_cat = torch.cat([genomic_x, metadata_x], dim=1)
        else:
            x_cat = genomic_x
            
        # Architecture Ablation: 'base' mode only uses the robust branch
        if self.ablation_mode == 'base':
            out_robust, _ = self.net_robust(x_cat)
            return out_robust
            
        out_robust, _ = self.net_robust(x_cat)
        out_sensitive, _, _ = self.net_sensitive(genomic_x, metadata_x=metadata_x)
        weights = F.softmax(self.fusion_weights, dim=0)
        final_logit = weights[0] * out_robust + weights[1] * out_sensitive
        return final_logit

    def get_regularization_loss(self, l1_lambda=1e-5, entropy_lambda=1e-4):
        loss_robust_l1 = self.net_robust.kan1.spline_linear.weight.abs().mean()
        loss_sensitive = self.net_sensitive.get_regularization_loss(l1_lambda, entropy_lambda)
        return l1_lambda * loss_robust_l1 + loss_sensitive

    def extract_features(self, genomic_x, metadata_x):
        if metadata_x is not None:
            x_cat = torch.cat([genomic_x, metadata_x], dim=1)
        else:
            x_cat = genomic_x
        f_robust = self.net_robust.extract_features(x_cat)
        f_sensitive = self.net_sensitive.extract_features(genomic_x, metadata_x=metadata_x)
        return torch.cat([f_robust, f_sensitive], dim=1)


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: List[int], dropout: float = 0.0) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        in_dim = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class RNNClassifier(nn.Module):
    def __init__(self, input_dim, hidden_size=32, num_layers=1, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_size, num_layers=num_layers, batch_first=True,
                            bidirectional=True, dropout=dropout if num_layers > 1 else 0.)
        self.fc = nn.Linear(hidden_size * 2, 1)

    def forward(self, x):
        x_seq = x.unsqueeze(-1)
        out, _ = self.lstm(x_seq)
        pooled = out.mean(dim=1)
        return self.fc(pooled)


class TransformerClassifier(nn.Module):
    def __init__(self, input_dim, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.2):
        super().__init__()
        self.input_proj = nn.Linear(1, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                                   dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.out = nn.Linear(d_model, 1)

    def forward(self, x):
        x_seq = x.unsqueeze(-1)
        proj = self.input_proj(x_seq)
        enc = self.transformer(proj)
        pooled = enc.mean(dim=1)
        return self.out(pooled)


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        pt = torch.exp(-bce)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        focal = alpha_t * (1 - pt) ** self.gamma * bce
        if self.reduction == 'mean':
            return focal.mean()
        return focal.sum()


class LogitAdjustmentLoss(nn.Module):
    def __init__(self, cls_num_list, tau=1.0, reduction='mean'):
        super(LogitAdjustmentLoss, self).__init__()
        cls_num_list = torch.tensor(cls_num_list, dtype=torch.float32)
        prior = cls_num_list / cls_num_list.sum()
        self.prior = torch.log(prior)
        self.tau = tau
        self.reduction = reduction

    def forward(self, logits, targets):
        if self.prior.device != logits.device:
            self.prior = self.prior.to(logits.device)
        log_prior_diff = self.prior[1] - self.prior[0]
        adjusted_logits = logits + self.tau * log_prior_diff
        return F.binary_cross_entropy_with_logits(adjusted_logits, targets, reduction=self.reduction)


class SAM(torch.optim.Optimizer):
    def __init__(self, params, base_optimizer, rho=0.05, adaptive=False, **kwargs):
        assert rho >= 0.0, f"Invalid rho, should be non-negative: {rho}"
        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super(SAM, self).__init__(params, defaults)
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)
            for p in group["params"]:
                if p.grad is None: continue
                self.state[p]["old_p"] = p.data.clone()
                e_w = (torch.pow(p, 2) if group["adaptive"] else 1.0) * p.grad * scale.to(p)
                p.add_(e_w)
        if zero_grad: self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None: continue
                p.data = self.state[p]["old_p"]
        self.base_optimizer.step()
        if zero_grad: self.zero_grad()

    def _grad_norm(self):
        shared_device = self.param_groups[0]["params"][0].device
        norm = torch.norm(
                    torch.stack([
                        ((torch.abs(p) if group["adaptive"] else 1.0) * p.grad).norm(p=2).to(shared_device)
                        for group in self.param_groups for p in group["params"]
                        if p.grad is not None
                    ]),
                    p=2
               )
        return norm

    def zero_grad(self, set_to_none: bool = False):
        self.base_optimizer.zero_grad(set_to_none)

    def step(self, closure=None):
        raise NotImplementedError("SAM requires manual first_step and second_step calls")


class CLIMD_Sampler(torch.utils.data.Sampler):
    def __init__(self, dataset, indices, metadata_ff_idx=0, batch_size=32, total_epochs=100, hard_mining_start=60):
        self.dataset = dataset
        self.indices = indices
        self.batch_size = batch_size
        self.total_epochs = total_epochs
        self.hard_mining_start = hard_mining_start
        self.current_epoch = 0
        self.metadata_ff_idx = metadata_ff_idx
        self.difficulties = []
        self.indices_map = []
        import math
        if hasattr(dataset, 'dataset'): X_tensor = dataset.dataset.tensors[0]
        else: X_tensor = dataset.tensors[0]
        if hasattr(dataset, 'dataset'): y_tensor = dataset.dataset.tensors[1]
        else: y_tensor = dataset.tensors[1]
        self.pos_indices_local = []
        self.neg_indices_local = []
        for i, idx in enumerate(indices):
            ff = X_tensor[idx, metadata_ff_idx].item()
            d = 1.0 / (1.0 + math.exp(ff))
            self.difficulties.append(d)
            self.indices_map.append(idx)
            if y_tensor[idx] == 1: self.pos_indices_local.append(i)
            else: self.neg_indices_local.append(i)
        self.difficulties = np.array(self.difficulties)
        self.indices_map = np.array(self.indices_map)
        self.pos_indices_local = np.array(self.pos_indices_local)
        self.neg_indices_local = np.array(self.neg_indices_local)

    def set_epoch(self, epoch):
        self.current_epoch = epoch

    def __iter__(self):
        if self.current_epoch < 20: threshold = 0.4
        elif self.current_epoch < self.hard_mining_start:
            progress = (self.current_epoch - 20) / (self.hard_mining_start - 20)
            threshold = 0.4 + progress * 0.6
        else: threshold = 1.0
        weights = np.zeros_like(self.difficulties)
        active_mask = self.difficulties <= (threshold + 0.05)
        weights[active_mask] = 1.0
        if len(self.pos_indices_local) > 0:
             pos_weight = len(self.neg_indices_local) / len(self.pos_indices_local)
             weights[self.pos_indices_local] *= pos_weight
        if self.current_epoch >= self.hard_mining_start:
            weights += self.difficulties * 2.0
        if weights.sum() == 0: weights[:] = 1.0
        weights = weights / weights.sum()
        sampled_local = np.random.choice(len(self.difficulties), size=len(self.difficulties), replace=True, p=weights)
        return iter(self.indices_map[sampled_local].tolist())

    def __len__(self):
        return len(self.indices)


def train_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    config: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32)
    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.float32)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.float32)
    train_ds = TensorDataset(X_train_t, y_train_t)
    val_ds = TensorDataset(X_val_t, y_val_t)
    test_ds = TensorDataset(X_test_t, y_test_t)
    train_loader = DataLoader(train_ds, batch_size=config["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config["batch_size"], shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=config["batch_size"], shuffle=False)
    hidden_dims = config.get("mlp_hidden", [64, 32])
    dropout = float(config.get("mlp_dropout", 0.0))
    model = MLP(X_train.shape[1], hidden_dims, dropout)
    model.to(device)
    pos = float((y_train_t == 1).sum().item())
    neg = float((y_train_t == 0).sum().item())
    if pos > 0:
        pos_weight_val = max(1.0, neg / pos)
    else:
        pos_weight_val = 1.0
    pos_weight = torch.tensor(pos_weight_val, dtype=torch.float32, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    history = {"train_loss": [], "val_loss": [], "val_AUC": [], "val_mAP": []}
    t_train_start = torch.cuda.Event(enable_timing=True)
    t_train_end = torch.cuda.Event(enable_timing=True)
    use_cuda_timer = device.type == "cuda"
    if use_cuda_timer:
        t_train_start.record()
    else:
        import time
        t0 = time.time()
    best_threshold = 0.5
    last_val_scores = None
    last_val_labels = None
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        loss_accum = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            out = model(xb).view(-1)
            loss = F.binary_cross_entropy_with_logits(out, yb, pos_weight=pos_weight)
            loss.backward()
            optimizer.step()
            loss_accum += loss.item() * xb.size(0)
        train_loss = loss_accum / max(1, len(train_loader.dataset))
        model.eval()
        all_scores = []
        all_y = []
        val_loss_acc = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                out = model(xb).view(-1)
                loss = F.binary_cross_entropy_with_logits(out, yb, pos_weight=pos_weight)
                val_loss_acc += loss.item() * xb.size(0)
                probs = torch.sigmoid(out).cpu().numpy()
                all_scores.append(probs)
                all_y.append(yb.cpu().numpy())
        val_loss = val_loss_acc / max(1, len(val_loader.dataset))
        if len(all_scores) > 0:
            all_scores_arr = np.concatenate(all_scores).ravel()
            all_y_arr = np.concatenate(all_y).ravel()
        else:
            all_scores_arr = np.array([])
            all_y_arr = np.array([])
        last_val_scores = all_scores_arr
        last_val_labels = all_y_arr
        try:
            val_auc = float(roc_auc_score(all_y_arr, all_scores_arr)) if len(np.unique(all_y_arr)) > 1 else float("nan")
        except Exception:
            val_auc = float("nan")
        try:
            val_map = float(average_precision_score(all_y_arr, all_scores_arr)) if len(all_scores_arr) > 0 else float("nan")
        except Exception:
            val_map = float("nan")
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_AUC"].append(val_auc)
        history["val_mAP"].append(val_map)
        if epoch == 1 or epoch == config["epochs"] or epoch % max(1, config["epochs"] // 5) == 0:
            logger.info(
                f"Epoch {epoch}/{config['epochs']} train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_AUC={val_auc:.4f} val_mAP={val_map:.4f}"
            )
    if last_val_scores is not None and last_val_labels is not None and len(last_val_scores) > 0 and len(np.unique(last_val_labels)) > 1:
        thresholds = np.linspace(0.1, 0.9, 17)
        best_acc = 0.0
        for t in thresholds:
            preds_t = (last_val_scores >= t).astype(int)
            acc_t = accuracy_score(last_val_labels, preds_t)
            if acc_t > best_acc:
                best_acc = acc_t
                best_threshold = float(t)
    if use_cuda_timer:
        t_train_end.record()
        torch.cuda.synchronize()
        train_time = t_train_start.elapsed_time(t_train_end) / 1000.0
    else:
        import time
        train_time = time.time() - t0
    model.eval()
    all_scores = []
    all_y = []
    if use_cuda_timer:
        t_inf_start = torch.cuda.Event(enable_timing=True)
        t_inf_end = torch.cuda.Event(enable_timing=True)
        t_inf_start.record()
    else:
        import time
        t1 = time.time()
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device)
            out = model(xb).view(-1)
            probs = torch.sigmoid(out).cpu().numpy()
            all_scores.append(probs)
            all_y.append(yb.numpy())
    if use_cuda_timer:
        t_inf_end.record()
        torch.cuda.synchronize()
        infer_time = t_inf_start.elapsed_time(t_inf_end) / 1000.0
    else:
        import time
        infer_time = time.time() - t1
    if len(all_scores) > 0:
        all_scores_arr = np.concatenate(all_scores).ravel()
        all_y_arr = np.concatenate(all_y).ravel()
    else:
        all_scores_arr = np.array([])
        all_y_arr = np.array([])
    if len(all_y_arr) > 0:
        metrics = compute_metrics(all_y_arr, all_scores_arr, threshold=best_threshold)
    else:
        metrics = {"ACC": float("nan"), "AUC": float("nan"), "PRECISION": float("nan"), "F1": float("nan"), "mAP": float("nan")}
    metrics.update({"train_time_s": float(train_time), "infer_time_s": float(infer_time)})
    return {"model": model, "history": history, "metrics": metrics}


def train_xgb(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    if not _HAS_XGB:
        raise RuntimeError("当前环境未安装 xgboost，无法训练 XGBoost 模型")
    import time

    n_estimators = int(config.get("xgb_n_estimators", 300))
    max_depth = int(config.get("xgb_max_depth", 4))
    learning_rate = float(config.get("xgb_learning_rate", 0.05))
    subsample = float(config.get("xgb_subsample", 0.8))
    colsample_bytree = float(config.get("xgb_colsample_bytree", 0.8))
    random_state = int(config.get("seed", 42))

    xgb = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        eval_metric="logloss",
        use_label_encoder=False,
        random_state=random_state,
    )
    t0 = time.time()
    xgb.fit(X_train, y_train)
    train_time = time.time() - t0
    t1 = time.time()
    prob_test = xgb.predict_proba(X_test)[:, 1]
    infer_time = time.time() - t1
    metrics = compute_metrics(y_test, prob_test)
    metrics.update({"train_time_s": float(train_time), "infer_time_s": float(infer_time)})
    history = {"train_loss": [], "val_loss": [], "val_AUC": [], "val_mAP": []}
    return {"model": xgb, "history": history, "metrics": metrics}


def save_json(obj: Any, path: str):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    logger.info(f"保存JSON: {path}")


def run_experiment(data_path: str, out_dir: str, config: Dict[str, Any]):
    ensure_dir(out_dir)
    data_sheets = load_excel_data(data_path)
    for sheet_name, df in data_sheets.items():
        logger.info(f"处理 sheet: {sheet_name}")
        df = df.copy()
        if LABEL_COL not in df.columns:
            logger.warning(f"{sheet_name} 缺少标签列 {LABEL_COL}, 跳过")
            continue
        try:
            df[LABEL_COL] = build_binary_label(df[LABEL_COL])
        except Exception as e:
            logger.exception(f"{sheet_name} 构造标签失败: {e}")
            continue
        bmi_series = None
        if "孕妇BMI" in df.columns:
            bmi_series = pd.to_numeric(df["孕妇BMI"], errors="coerce")
        else:
            bmi_series = pd.Series(np.nan, index=df.index)
        if "检测孕周(周)" in df.columns:
            week_series = pd.to_numeric(df["检测孕周(周)"], errors="coerce")
        elif "检测孕周数值" in df.columns:
            week_series = pd.to_numeric(df["检测孕周数值"], errors="coerce")
        elif "检测孕周" in df.columns:
            week_series = df["检测孕周"].apply(parse_gest_week)
        else:
            week_series = pd.Series(np.nan, index=df.index)
        bmi_arr = bmi_series.to_numpy()
        week_arr = week_series.to_numpy()
        bmi_group, bmi_groups_info, _ = compute_bmi_groups(bmi_arr, week_arr, max_k=config["bmi_max_groups"])
        bmi_resid, bmi_pred, corr_stats = compute_bmi_week_residual(bmi_arr, week_arr, return_pred_and_stats=True)
        df["BMI_group"] = bmi_group
        df["BMI_week_residual"] = bmi_resid
        df["BMI_week_pred"] = bmi_pred
        group_feature_cols: List[str] = []
        if bmi_groups_info:
            n_groups = len(bmi_groups_info)
        else:
            n_groups = int(np.nanmax(bmi_group)) + 1 if np.isfinite(bmi_group).any() else 0
        for g in range(n_groups):
            col_name = f"BMI_group_{g}"
            df[col_name] = (df["BMI_group"] == g).astype(float)
            group_feature_cols.append(col_name)
        feature_cols_present = [c for c in FEATURE_COLS if c in df.columns]
        if len(feature_cols_present) == 0:
            logger.warning(f"{sheet_name} 中不包含任一原始五个特征列, 跳过")
            continue
        all_features = feature_cols_present + group_feature_cols + ["BMI_week_residual", "BMI_week_pred"]
        sub = df[all_features + [LABEL_COL]].copy()
        sub = sub.dropna(subset=[LABEL_COL])
        X = sub[all_features]
        y = sub[LABEL_COL].to_numpy().astype(float)
        n_samples = len(y)
        logger.info(f"{sheet_name} 样本数={n_samples}")
        if n_samples < 10:
            logger.warning(f"{sheet_name} 样本量过小, 跳过")
            continue
        use_stratify = True
        try:
            vc = pd.Series(y).value_counts()
            if vc.min() < 2:
                use_stratify = False
        except Exception:
            use_stratify = False
        if use_stratify:
            X_train, X_temp, y_train, y_temp = train_test_split(
                X, y, test_size=0.3, stratify=y, random_state=config["seed"]
            )
        else:
            X_train, X_temp, y_train, y_temp = train_test_split(
                X, y, test_size=0.3, stratify=None, random_state=config["seed"]
            )
        if len(np.unique(y_train)) < 2:
            logger.warning(f"{sheet_name} 训练集仅有单一类别, 重抽样")
            X_train, X_temp, y_train, y_temp = train_test_split(
                X, y, test_size=min(0.2, 0.5), stratify=None, random_state=config["seed"]
            )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp,
            y_temp,
            test_size=0.5,
            stratify=(y_temp if len(np.unique(y_temp)) > 1 else None),
            random_state=config["seed"],
        )
        imputer = SimpleImputer(strategy=config["impute_strategy"])
        scaler = StandardScaler()
        X_train_imputed = imputer.fit_transform(X_train)
        X_train_proc = scaler.fit_transform(X_train_imputed)
        X_val_proc = scaler.transform(imputer.transform(X_val))
        X_test_proc = scaler.transform(imputer.transform(X_test))
        preproc = {
            "imputer_strategy": config["impute_strategy"],
            "imputer_statistics": imputer.statistics_.tolist(),
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
            "feature_cols": list(X.columns),
        }
        sheet_dir = os.path.join(out_dir, sheet_name)
        ensure_dir(sheet_dir)
        save_json(preproc, os.path.join(sheet_dir, "preprocess.json"))
        if bmi_groups_info:
            save_json(bmi_groups_info, os.path.join(sheet_dir, "bmi_groups.json"))
        save_json(corr_stats, os.path.join(sheet_dir, "bmi_week_corr.json"))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model_type = str(config.get("model_type", "mlp")).lower()
        try:
            if model_type == "kan":
                result = train_mlp(X_train_proc, y_train, X_val_proc, y_val, X_test_proc, y_test, config, device)
            elif model_type == "xgb":
                result = train_xgb(X_train_proc, y_train, X_val_proc, y_val, X_test_proc, y_test, config)
            else:
                result = train_mlp(X_train_proc, y_train, X_val_proc, y_val, X_test_proc, y_test, config, device)
        except Exception as e:
            logger.exception(f"{sheet_name} 模型训练失败: {e}")
            continue
        metrics = result["metrics"]
        history = result["history"]
        logger.info(f"{sheet_name} {model_type.upper()} 指标: {metrics}")
        save_json(metrics, os.path.join(sheet_dir, f"{model_type}_metrics.json"))
        save_json(history, os.path.join(sheet_dir, f"{model_type}_history.json"))


DEFAULT_CONFIG = {
    "seed": 42,
    "impute_strategy": "median",
    "batch_size": 128,
    "epochs": 30,
    "lr": 5e-4,
    "model_type": "mlp",
    "kan_hidden": 4,
    "kan_num_grids": 4,
    "mlp_hidden": [64, 32],
    "mlp_dropout": 0.2,
    "xgb_n_estimators": 300,
    "xgb_max_depth": 4,
    "xgb_learning_rate": 0.05,
    "xgb_subsample": 0.8,
    "xgb_colsample_bytree": 0.8,
    "bmi_max_groups": 5,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default=DATA_PATH, help="附件.xlsx 路径")
    parser.add_argument("--out_dir", type=str, default=OUT_DIR, help="结果输出目录")
    parser.add_argument("--epochs", type=int, default=DEFAULT_CONFIG["epochs"], help="训练轮数")
    args = parser.parse_args()
    cfg = DEFAULT_CONFIG.copy()
    cfg["epochs"] = args.epochs
    logger.info("配置:")
    logger.info(json.dumps(cfg, ensure_ascii=False, indent=2))
    try:
        run_experiment(args.data, args.out_dir, cfg)
    except Exception as e:
        logger.exception(f"实验运行失败: {e}")

