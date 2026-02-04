import os
import json
import logging
import argparse
from typing import Dict, Any, List

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, f1_score, average_precision_score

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
logger = logging.getLogger("our_model_kan")


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_PATH = os.path.join(BASE_DIR, "dataset", "附件.xlsx")
OUT_DIR = os.path.join(BASE_DIR, "results", "our_model")
os.makedirs(OUT_DIR, exist_ok=True)


FEATURE_COLS = [
    "18号染色体的Z值",
    "X染色体浓度",
    "13号染色体的GC含量",
    "21号染色体的Z值",
    "13号染色体的Z值"
]
LABEL_COL = "染色体的非整倍体"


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
    return group_full, groups_info


def compute_bmi_week_residual(
    bmi: np.ndarray, week: np.ndarray, return_pred_and_stats: bool = False
) -> Any:
    bmi = np.asarray(bmi, dtype=float)
    week = np.asarray(week, dtype=float)
    mask = np.isfinite(bmi) & np.isfinite(week)
    resid = np.zeros_like(bmi, dtype=float)
    pred = np.zeros_like(bmi, dtype=float)
    if mask.sum() < 2:
        stats = {
            "n": int(mask.sum()),
            "slope": float("nan"),
            "intercept": float("nan"),
            "pearson_r": float("nan"),
            "bmi_mean": float("nan"),
            "week_mean": float("nan"),
        }
        return (resid, pred, stats) if return_pred_and_stats else resid
    x = week[mask]
    y = bmi[mask]
    A = np.vstack([x, np.ones_like(x)]).T
    coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    slope = float(coef[0])
    intercept = float(coef[1])
    pred = slope * week + intercept
    resid = bmi - pred
    resid[~mask] = 0.0
    pred[~mask] = 0.0
    try:
        if mask.sum() >= 2 and np.nanstd(week[mask]) > 0 and np.nanstd(bmi[mask]) > 0:
            pearson_r = float(np.corrcoef(week[mask], bmi[mask])[0, 1])
        else:
            pearson_r = float("nan")
    except Exception:
        pearson_r = float("nan")
    stats = {
        "n": int(mask.sum()),
        "slope": slope,
        "intercept": intercept,
        "pearson_r": pearson_r,
        "bmi_mean": float(np.nanmean(bmi[mask])) if mask.any() else float("nan"),
        "week_mean": float(np.nanmean(week[mask])) if mask.any() else float("nan"),
    }
    if return_pred_and_stats:
        return resid, pred, stats
    return resid


class SplineLinear(nn.Linear):
    def __init__(self, in_features: int, out_features: int, init_scale: float = 0.1, **kw) -> None:
        self.init_scale = init_scale
        super().__init__(in_features, out_features, bias=False, **kw)

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.weight)


class ReflectionalSwitchFunction(nn.Module):
    def __init__(
        self,
        grid_min: float = -2.0,
        grid_max: float = 2.0,
        num_grids: int = 8,
        exponent: int = 2,
        denominator: float = 0.33,
    ):
        super().__init__()
        grid = torch.linspace(grid_min, grid_max, num_grids)
        self.grid = torch.nn.Parameter(grid, requires_grad=False)
        self.denominator = denominator
        self.inv_denominator = 1 / self.denominator

    def forward(self, x):
        diff = x[..., None] - self.grid
        diff_mul = diff.mul(self.inv_denominator)
        diff_tanh = torch.tanh(diff_mul)
        diff_pow = -diff_tanh.mul(diff_tanh)
        diff_pow += 1
        return diff_pow


class FasterKANLayer(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        grid_min: float = -2.0,
        grid_max: float = 2.0,
        num_grids: int = 8,
        exponent: int = 2,
        denominator: float = 0.33,
        use_base_update: bool = True,
        base_activation=F.silu,
        spline_weight_init_scale: float = 0.1,
    ) -> None:
        super().__init__()
        self.layernorm = nn.LayerNorm(input_dim)
        self.rbf = ReflectionalSwitchFunction(grid_min, grid_max, num_grids, exponent, denominator)
        self.spline_linear = SplineLinear(input_dim * num_grids, output_dim, spline_weight_init_scale)

    def forward(self, x, time_benchmark: bool = False):
        if not time_benchmark:
            spline_basis = self.rbf(self.layernorm(x)).view(x.shape[0], -1)
        else:
            spline_basis = self.rbf(x).view(x.shape[0], -1)
        ret = self.spline_linear(spline_basis)
        return ret


class FasterKAN(nn.Module):
    def __init__(
        self,
        layers_hidden: List[int],
        grid_min: float = -2.0,
        grid_max: float = 2.0,
        num_grids: int = 8,
        exponent: int = 2,
        denominator: float = 0.33,
        use_base_update: bool = True,
        base_activation=F.silu,
        spline_weight_init_scale: float = 0.667,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                FasterKANLayer(
                    in_dim,
                    out_dim,
                    grid_min=grid_min,
                    grid_max=grid_max,
                    num_grids=num_grids,
                    exponent=exponent,
                    denominator=denominator,
                    use_base_update=use_base_update,
                    base_activation=base_activation,
                    spline_weight_init_scale=spline_weight_init_scale,
                )
                for in_dim, out_dim in zip(layers_hidden[:-1], layers_hidden[1:])
            ]
        )

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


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


def train_kan(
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
    layers_hidden = [X_train.shape[1], config["kan_hidden"], 1]
    kan_num_grids = int(config.get("kan_num_grids", 8))
    model = FasterKAN(layers_hidden, num_grids=kan_num_grids)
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
    random_state = config.get("seed", None)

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
        bmi_group, bmi_groups_info = compute_bmi_groups(bmi_arr, week_arr, max_k=config["bmi_max_groups"])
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
                result = train_kan(X_train_proc, y_train, X_val_proc, y_val, X_test_proc, y_test, config, device)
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
    "seed": None,  # No fixed seed for reproducibility - will use random initialization
    "impute_strategy": "median",
    "batch_size": 128,
    "epochs": 30,
    "lr": 5e-4,
    "model_type": "kan",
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
    parser = argparse.ArgumentParser(description="Train KAN/MLP/XGBoost models for NIPT aneuploidy prediction")
    parser.add_argument("--data", type=str, required=True, help="Path to Excel data file (e.g., dataset.xlsx)")
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory for results")
    parser.add_argument("--epochs", type=int, default=DEFAULT_CONFIG["epochs"], help="Number of training epochs")
    parser.add_argument("--model_type", type=str, default=DEFAULT_CONFIG["model_type"], 
                        choices=["kan", "mlp", "xgb"], help="Model type to train")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (optional, for reproducibility)")
    args = parser.parse_args()
    
    cfg = DEFAULT_CONFIG.copy()
    cfg["epochs"] = args.epochs
    cfg["model_type"] = args.model_type
    if args.seed is not None:
        cfg["seed"] = args.seed
    
    logger.info("Configuration:")
    logger.info(json.dumps(cfg, ensure_ascii=False, indent=2))
    
    try:
        run_experiment(args.data, args.out_dir, cfg)
    except Exception as e:
        logger.exception(f"Experiment failed: {e}")

