#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import time
import logging
import argparse
from typing import Tuple, Dict, Any, List, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, roc_auc_score, precision_score,
                             f1_score, average_precision_score)
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

import difflib

# xgboost may not be installed in every environment
try:
    from xgboost import XGBClassifier
    _HAS_XGB = True
except Exception:
    _HAS_XGB = False

# pytorch
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import TensorDataset, DataLoader
    _HAS_TORCH = True
except Exception:
    _HAS_TORCH = False

import matplotlib
import matplotlib.pyplot as plt

# 设置 matplotlib 中文字体为 SimHei（黑体）
matplotlib.rcParams['font.sans-serif'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

# --------------------------- Logging & Utils ---------------------------
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger('NIPT_RQ1_no_clean')

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

# --------------------------- 列名/别名定义 ---------------------------
FEATURE_COLS = [
    '18号染色体的Z值',
    'X染色体浓度',
    '13号染色体的GC含量',
    '21号染色体的Z值',
    '13号染色体的Z值'
]
LABEL_COL = '染色体的非整倍体'

ALIASES = {
    '18号染色体的Z值': ['18号染色体的Z值', '18号Z值', 'Z18', '18Z值', '18号_Z值'],
    '21号染色体的Z值': ['21号染色体的Z值', '21号Z值', 'Z21', '21Z值'],
    '13号染色体的Z值': ['13号染色体的Z值', '13号Z值', 'Z13', '13Z值'],
    '13号染色体的GC含量': ['13号染色体的GC含量', '13号GC含量', 'GC13', '13GC'],
    'X染色体浓度': ['X染色体浓度', 'X浓度', 'X染色体的浓度', 'X_conc'],
    '染色体的非整倍体': ['染色体的非整倍体', '非整倍体', '是否非整倍体', 'aneuploidy', 'Aneuploidy']
}

def canonicalize_col_name(s: str) -> str:
    return ''.join(s.split()).replace('　', '').lower()

def find_column(df: pd.DataFrame, target: str) -> Optional[str]:
    """尝试在 df.columns 中找到与 target 最匹配的列名。返回原始列名或 None。"""
    cols = list(df.columns)
    target_c = canonicalize_col_name(target)
    col_map = {canonicalize_col_name(c): c for c in cols}
    if target_c in col_map:
        return col_map[target_c]

    # 别名匹配
    for alias in ALIASES.get(target, []):
        alias_c = canonicalize_col_name(alias)
        if alias_c in col_map:
            return col_map[alias_c]

    # 近似匹配（difflib）
    choices = list(col_map.keys())
    matches = difflib.get_close_matches(target_c, choices, n=1, cutoff=0.6)
    if matches:
        return col_map[matches[0]]

    # 最后尝试包含关系
    for ckey, corig in col_map.items():
        if target_c in ckey or ckey in target_c:
            return corig
    return None

# --------------------------- Data utilities ---------------------------

def load_excel_data(path: str) -> Dict[str, pd.DataFrame]:
    logger.info(f'尝试从Excel加载数据: {path}')
    if not os.path.exists(path):
        raise FileNotFoundError(f'找不到文件: {path}')
    xls = pd.ExcelFile(path)
    sheets = xls.sheet_names
    data = {}
    for sheet in sheets:
        try:
            df = pd.read_excel(xls, sheet_name=sheet)
            data[sheet] = df
            logger.info(f'加载 sheet: {sheet}, 行: {df.shape[0]}, 列: {df.shape[1]}')
        except Exception as e:
            logger.exception(f'读取 sheet {sheet} 出错: {e}')
    return data

def prepare_dataframe_no_clean(df, out_dir, sheet_name):
    """
    NIPT 专用数据准备函数（修复版）
    - 不删除缺失标签
    - 缺失标签默认视为 0（正常）
    """

    logger = logging.getLogger(__name__)
    logger.info(f"开始准备数据（不删除缺失标签） - sheet: {sheet_name}")

    # =========================
    # 1. 列名配置
    # =========================
    feature_cols = [
        "18号染色体的Z值",
        "X染色体浓度",
        "13号染色体的GC含量",
        "21号染色体的Z值",
        "13号染色体的Z值"
    ]
    label_col = "染色体的非整倍体"

    # =========================
    # 2. 基础检查
    # =========================
    missing_features = [c for c in feature_cols if c not in df.columns]
    if missing_features:
        raise ValueError(f"缺失特征列: {missing_features}")

    if label_col not in df.columns:
        raise ValueError(f"缺失标签列: {label_col}")

    logger.info(f"原始样本数: {len(df)}")

    # =========================
    # 3. 处理标签（关键修复点）
    # =========================
    label_na_cnt = df[label_col].isna().sum()
    logger.info(f"标签缺失数量: {label_na_cnt}")

    def build_binary_label(series):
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

    df[label_col] = build_binary_label(df[label_col])

    logger.info(
        f"标签分布: {df[label_col].value_counts().to_dict()}"
    )

    # =========================
    # 4. 特征缺失情况（只记录，不删除）
    # =========================
    feature_na_cnt = df[feature_cols].isna().any(axis=1).sum()
    logger.info(f"存在任一特征缺失的样本数: {feature_na_cnt}")

    # 如你之后需要，可在此加：
    # df[feature_cols] = df[feature_cols].fillna(df[feature_cols].median())

    # =========================
    # 5. 构造最终 DataFrame
    # =========================
    sub_df = df[feature_cols + [label_col]].copy()

    if len(sub_df) == 0:
        raise ValueError("数据为空（理论上不应发生）")

    logger.info(
        f"最终可用样本数: {len(sub_df)}"
    )

    # =========================
    # 6. 保存中间结果（可选但强烈推荐）
    # =========================
    os.makedirs(out_dir, exist_ok=True)
    save_path = os.path.join(out_dir, f"{sheet_name}_prepared.csv")
    sub_df.to_csv(save_path, index=False, encoding="utf-8-sig")

    logger.info(f"已保存处理后数据: {save_path}")

    return sub_df
# --------------------------- Preprocessing ---------------------------

def preprocess(X: pd.DataFrame, strategy: str = 'median') -> Tuple[np.ndarray, Any]:
    """缺失值填充 + 标准化。返回处理后的数组和预处理器字典以便保存/复现"""
    imputer = SimpleImputer(strategy=strategy)
    scaler = StandardScaler()
    X_imputed = imputer.fit_transform(X)
    X_scaled = scaler.fit_transform(X_imputed)
    preproc = {
        'imputer_strategy': strategy,
        'imputer_statistics': imputer.statistics_.tolist(),
        'scaler_mean': scaler.mean_.tolist(),
        'scaler_scale': scaler.scale_.tolist(),
        'feature_cols': list(X.columns)
    }
    return X_scaled, preproc

# --------------------------- Metrics ---------------------------

def compute_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    try:
        y_prob = np.clip(y_score, 0., 1.)
    except Exception:
        y_prob = y_score
    y_pred = (y_prob >= threshold).astype(int)

    metrics = {}
    metrics['ACC'] = float(accuracy_score(y_true, y_pred))
    try:
        metrics['AUC'] = float(roc_auc_score(y_true, y_prob))
    except Exception:
        metrics['AUC'] = float('nan')
    metrics['PRECISION'] = float(precision_score(y_true, y_pred, zero_division=0))
    metrics['F1'] = float(f1_score(y_true, y_pred, zero_division=0))
    try:
        metrics['mAP'] = float(average_precision_score(y_true, y_prob))
    except Exception:
        metrics['mAP'] = float('nan')
    return metrics

# --------------------------- Classical models ---------------------------

def train_classical_models(X_train, y_train, X_val, y_val, X_test, y_test, config) -> Dict[str, Any]:
    results = {}
    rng = np.random.RandomState(config['seed'])

    # SVM
    logger.info('训练 SVM (带概率估计)')
    svm = SVC(probability=True, kernel='rbf', C=config['svm_C'], gamma='scale', random_state=config['seed'])
    t0 = time.time()
    svm.fit(X_train, y_train)
    train_time = time.time() - t0
    t0 = time.time()
    prob_test = svm.predict_proba(X_test)[:, 1]
    infer_time = time.time() - t0
    metrics = compute_metrics(y_test, prob_test)
    metrics.update({'train_time_s': train_time, 'infer_time_s': infer_time})
    results['SVM'] = {'model': svm, 'metrics': metrics}
    logger.info(f'SVM 完成: {metrics}')

    # Random Forest
    logger.info('训练 RandomForest')
    rf = RandomForestClassifier(n_estimators=config['rf_n_estimators'], random_state=config['seed'])
    t0 = time.time()
    rf.fit(X_train, y_train)
    train_time = time.time() - t0
    t0 = time.time()
    prob_test = rf.predict_proba(X_test)[:, 1]
    infer_time = time.time() - t0
    metrics = compute_metrics(y_test, prob_test)
    metrics.update({'train_time_s': train_time, 'infer_time_s': infer_time})
    results['RF'] = {'model': rf, 'metrics': metrics}
    logger.info(f'RandomForest 完成: {metrics}')

    # XGBoost
    if _HAS_XGB:
        logger.info('训练 XGBoost')
        xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss', n_estimators=config['xgb_n_estimators'], random_state=config['seed'])
        t0 = time.time()
        xgb.fit(X_train, y_train)
        train_time = time.time() - t0
        t0 = time.time()
        prob_test = xgb.predict_proba(X_test)[:, 1]
        infer_time = time.time() - t0
        metrics = compute_metrics(y_test, prob_test)
        metrics.update({'train_time_s': train_time, 'infer_time_s': infer_time})
        results['XGBoost'] = {'model': xgb, 'metrics': metrics}
        logger.info(f'XGBoost 完成: {metrics}')
    else:
        logger.warning('未检测到 xgboost 库，跳过 XGBoost')

    return results

# --------------------------- Deep models ---------------------------
if _HAS_TORCH:

    class MLP(nn.Module):
        def __init__(self, input_dim, hidden_dims=[64, 32], dropout=0.2):
            super().__init__()
            layers = []
            in_dim = input_dim
            for h in hidden_dims:
                layers.append(nn.Linear(in_dim, h))
                layers.append(nn.BatchNorm1d(h))
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(dropout))
                in_dim = h
            layers.append(nn.Linear(in_dim, 1))
            self.net = nn.Sequential(*layers)

        def forward(self, x):
            return self.net(x).squeeze(-1)


    class RNNClassifier(nn.Module):
        def __init__(self, input_dim, hidden_size=32, num_layers=1, dropout=0.2):
            super().__init__()
            self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_size, num_layers=num_layers, batch_first=True,
                                bidirectional=True, dropout=dropout if num_layers>1 else 0.)
            self.fc = nn.Linear(hidden_size * 2, 1)

        def forward(self, x):
            b, f = x.shape
            x_seq = x.unsqueeze(-1)
            out, _ = self.lstm(x_seq)
            pooled = out.mean(dim=1)
            return self.fc(pooled).squeeze(-1)


    class TransformerClassifier(nn.Module):
        def __init__(self, input_dim, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.2):
            super().__init__()
            self.input_proj = nn.Linear(1, d_model)
            encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                                       dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True)
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
            self.out = nn.Linear(d_model, 1)

        def forward(self, x):
            b, f = x.shape
            x_seq = x.unsqueeze(-1)
            proj = self.input_proj(x_seq)
            enc = self.transformer(proj)
            pooled = enc.mean(dim=1)
            return self.out(pooled).squeeze(-1)


    class SplineLinear(nn.Linear):
        def __init__(self, in_features: int, out_features: int, init_scale: float = 0.1, **kw) -> None:
            self.init_scale = init_scale
            super().__init__(in_features, out_features, bias=False, **kw)

        def reset_parameters(self) -> None:
            nn.init.xavier_uniform_(self.weight)


    class ReflectionalSwitchFunction(nn.Module):
        def __init__(
                self,
                grid_min: float = -2.,
                grid_max: float = 2.,
                num_grids: int = 8,
                denominator: float = 0.33,
        ):
            super().__init__()
            grid = torch.linspace(grid_min, grid_max, num_grids)
            self.grid = torch.nn.Parameter(grid, requires_grad=False)
            self.denominator = denominator
            self.inv_denominator = 1 / self.denominator

        def forward(self, x):
            diff = (x[..., None] - self.grid)
            diff_mul = diff.mul(self.inv_denominator)
            diff_tanh = torch.tanh(diff_mul)
            diff_pow = -diff_tanh.mul(diff_tanh)
            diff_pow += 1
            return diff_pow


    class FasterKANLayer(nn.Module):
        def __init__(self, input_dim: int, output_dim: int, grid_min: float = -2., grid_max: float = 2., num_grids: int = 8, denominator: float = 0.33, spline_weight_init_scale: float = 0.1) -> None:
            super().__init__()
            self.layernorm = nn.LayerNorm(input_dim)
            self.rbf = ReflectionalSwitchFunction(grid_min, grid_max, num_grids, denominator=denominator)
            self.spline_linear = SplineLinear(input_dim * num_grids, output_dim, spline_weight_init_scale)

        def forward(self, x):
            spline_basis = self.rbf(self.layernorm(x)).view(x.shape[0], -1)
            ret = self.spline_linear(spline_basis)
            return ret


    class FasterKAN(nn.Module):
        def __init__(self, layers_hidden: List[int], grid_min: float = -2., grid_max: float = 2., num_grids: int = 8, denominator: float = 0.33, spline_weight_init_scale: float = 0.667) -> None:
            super().__init__()
            self.layers = nn.ModuleList([
                FasterKANLayer(in_dim, out_dim, grid_min=grid_min, grid_max=grid_max, num_grids=num_grids, denominator=denominator, spline_weight_init_scale=spline_weight_init_scale)
                for in_dim, out_dim in zip(layers_hidden[:-1], layers_hidden[1:])
            ])

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return x


    def train_deep_models(X_train, y_train, X_val, y_val, X_test, y_test, config, device) -> Dict[str, Any]:
        results = {}
        X_train_t = torch.tensor(X_train, dtype=torch.float32)
        y_train_t = torch.tensor(y_train, dtype=torch.float32)
        X_val_t = torch.tensor(X_val, dtype=torch.float32)
        y_val_t = torch.tensor(y_val, dtype=torch.float32)
        X_test_t = torch.tensor(X_test, dtype=torch.float32)
        y_test_t = torch.tensor(y_test, dtype=torch.float32)

        train_ds = TensorDataset(X_train_t, y_train_t)
        val_ds = TensorDataset(X_val_t, y_val_t)
        test_ds = TensorDataset(X_test_t, y_test_t)

        train_loader = DataLoader(train_ds, batch_size=config['batch_size'], shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=config['batch_size'], shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=config['batch_size'], shuffle=False)

        def train_one(model, optimizer, criterion, epochs, name):
            model.to(device)
            history = {'train_loss': [], 'val_loss': [], 'val_AUC': [], 'val_mAP': []}
            t_train_start = time.time()
            for epoch in range(1, epochs + 1):
                model.train()
                loss_accum = 0.0
                for xb, yb in train_loader:
                    xb = xb.to(device)
                    yb = yb.to(device)
                    optimizer.zero_grad()
                    out = model(xb)
                    loss = criterion(out, yb)
                    loss.backward()
                    optimizer.step()
                    loss_accum += loss.item() * xb.size(0)
                train_loss = loss_accum / max(1, len(train_loader.dataset))

                # 验证
                model.eval()
                all_scores = []
                all_y = []
                val_loss_acc = 0.0
                with torch.no_grad():
                    for xb, yb in val_loader:
                        xb = xb.to(device)
                        yb = yb.to(device)
                        out = model(xb)
                        loss = criterion(out, yb)
                        val_loss_acc += loss.item() * xb.size(0)
                        probs = torch.sigmoid(out).cpu().numpy()
                        all_scores.append(probs)
                        all_y.append(yb.cpu().numpy())
                val_loss = val_loss_acc / max(1, len(val_loader.dataset))
                all_scores = np.concatenate(all_scores).ravel() if len(all_scores) > 0 else np.array([])
                all_y = np.concatenate(all_y).ravel() if len(all_y) > 0 else np.array([])
                try:
                    val_auc = float(roc_auc_score(all_y, all_scores)) if len(np.unique(all_y))>1 else float('nan')
                except Exception:
                    val_auc = float('nan')
                try:
                    val_map = float(average_precision_score(all_y, all_scores)) if len(all_scores)>0 else float('nan')
                except Exception:
                    val_map = float('nan')

                history['train_loss'].append(train_loss)
                history['val_loss'].append(val_loss)
                history['val_AUC'].append(val_auc)
                history['val_mAP'].append(val_map)

                if epoch % max(1, epochs // 10) == 0 or epoch == 1 or epoch == epochs:
                    logger.info(f"{name} Epoch {epoch}/{epochs} train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_AUC={val_auc:.4f} val_mAP={val_map:.4f}")
            t_train_end = time.time()
            train_time = t_train_end - t_train_start

            # 测试集评估
            model.eval()
            all_scores = []
            all_y = []
            t0 = time.time()
            with torch.no_grad():
                for xb, yb in test_loader:
                    xb = xb.to(device)
                    out = model(xb)
                    probs = torch.sigmoid(out).cpu().numpy()
                    all_scores.append(probs)
                    all_y.append(yb.numpy())
            infer_time = time.time() - t0
            all_scores = np.concatenate(all_scores).ravel() if len(all_scores) > 0 else np.array([])
            all_y = np.concatenate(all_y).ravel() if len(all_y) > 0 else np.array([])
            metrics = compute_metrics(all_y, all_scores) if len(all_y)>0 else {'ACC':float('nan')}
            metrics.update({'train_time_s': train_time, 'infer_time_s': infer_time})
            return model, history, metrics

        # MLP
        logger.info('训练 MLP...')
        mlp = MLP(input_dim=X_train.shape[1], hidden_dims=config['mlp_hidden'], dropout=config['dropout'])
        opt = torch.optim.Adam(mlp.parameters(), lr=config['lr'])
        crit = lambda out, y: F.binary_cross_entropy_with_logits(out.view(-1), y)
        mlp, hist_mlp, metrics_mlp = train_one(mlp, opt, crit, config['epochs'], 'MLP')
        results['MLP'] = {'model': mlp, 'history': hist_mlp, 'metrics': metrics_mlp}

        # RNN
        logger.info('训练 RNN(LSTM) ...')
        rnn = RNNClassifier(input_dim=X_train.shape[1], hidden_size=config['rnn_hidden'], num_layers=1, dropout=config['dropout'])
        opt = torch.optim.Adam(rnn.parameters(), lr=config['lr'])
        rnn, hist_rnn, metrics_rnn = train_one(rnn, opt, crit, config['epochs'], 'RNN')
        results['RNN'] = {'model': rnn, 'history': hist_rnn, 'metrics': metrics_rnn}

        # Transformer
        logger.info('训练 Transformer ...')
        trans = TransformerClassifier(input_dim=X_train.shape[1], d_model=config['trans_dmodel'], nhead=config['trans_nhead'], num_layers=config['trans_layers'])
        opt = torch.optim.Adam(trans.parameters(), lr=config['lr'])
        trans, hist_trans, metrics_trans = train_one(trans, opt, crit, config['epochs'], 'Transformer')
        results['Transformer'] = {'model': trans, 'history': hist_trans, 'metrics': metrics_trans}

        # KAN baseline
        logger.info('训练 FasterKAN (KAN baseline) ...')
        layers_hidden = [X_train.shape[1], config['kan_hidden'], 1]
        kan = FasterKAN(layers_hidden)
        opt = torch.optim.Adam(kan.parameters(), lr=config['lr'])
        kan, hist_kan, metrics_kan = train_one(kan, opt, crit, config['epochs'], 'FasterKAN')
        results['KAN'] = {'model': kan, 'history': hist_kan, 'metrics': metrics_kan}

        return results

else:
    def train_deep_models(*args, **kwargs):
        raise RuntimeError('未发现 torch，无法训练深度模型')

# --------------------------- Plotting & Saving ---------------------------

def plot_history(history: Dict[str, List[float]], out_png: str, title: str):
    ensure_dir(os.path.dirname(out_png))
    plt.figure(figsize=(8, 6))
    epochs = len(history.get('train_loss', []))
    x = list(range(1, epochs + 1))
    if 'train_loss' in history:
        plt.plot(x, history['train_loss'], label='训练损失')
    if 'val_loss' in history:
        plt.plot(x, history['val_loss'], label='验证损失')
    if 'val_AUC' in history:
        plt.plot(x, history['val_AUC'], label='验证 AUC')
    if 'val_mAP' in history:
        plt.plot(x, history['val_mAP'], label='验证 mAP')
    plt.xlabel('Epoch')
    plt.ylabel('值')
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()
    logger.info(f'保存训练曲线: {out_png}')

def save_json(obj, path):
    ensure_dir(os.path.dirname(path))
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    logger.info(f'已保存 JSON: {path}')

# --------------------------- 主流程 ---------------------------

def run_experiment(data_path: str, out_dir: str, config: Dict[str, Any]):
    ensure_dir(out_dir)
    data_sheets = load_excel_data(data_path)

    for sheet_name, df in data_sheets.items():
        logger.info(f'处理 sheet: {sheet_name}')
        try:
            sub = prepare_dataframe_no_clean(df, out_dir, sheet_name)
        except Exception as e:
            logger.exception(f'准备数据失败: {e}')
            continue

        # 注意：sub 中可能只有部分特征列（因为某些特征列在表里不存在），我们用当前存在的特征列去做训练
        feature_cols_present = [c for c in FEATURE_COLS if c in sub.columns]
        if not feature_cols_present:
            logger.error('在该 sheet 中没有找到任何特征列，跳过。')
            save_json({'reason': 'no_feature_cols_found'}, os.path.join(out_dir, sheet_name, 'skip_reason.json'))
            continue

        X = sub[feature_cols_present]
        y = sub[LABEL_COL].values
        logger.info(f'样本数: {len(y)}, 阳性数: {int(y.sum())}, 阴性数: {int((len(y)-int(y.sum())))}')

        n_samples = len(y)
        if n_samples < 2:
            logger.error('样本数不足，跳过该 sheet 的模型训练。')
            save_json({'reason': '样本数不足', 'n_samples': n_samples}, os.path.join(out_dir, sheet_name, 'skip_reason.json'))
            continue

        # 判断是否可以进行 stratify
        use_stratify = True
        try:
            vc = pd.Series(y).value_counts()
            if vc.min() < 2:
                use_stratify = False
                logger.warning('类别某一侧样本太少，分层划分可能失败，退化为不分层划分')
        except Exception:
            use_stratify = False

        if use_stratify:
            X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, stratify=y, random_state=config['seed'])
        else:
            X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, stratify=None, random_state=config['seed'])

        # 进一步确保训练集至少有 1 个正例和 1 个负例用于训练（否则某些指标不可计算）
        if len(np.unique(y_train)) < 2:
            logger.warning('训练集仅包含单一类别，尝试交换或降低 test_size')
            X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=min(0.2, 0.5), stratify=None, random_state=config['seed'])

        X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=(y_temp if len(np.unique(y_temp))>1 else None), random_state=config['seed'])

        # 预处理（这里会对缺失特征进行填充，而不是删除）
        X_train_proc, preproc = preprocess(X_train, strategy=config['impute_strategy'])
        imputer = SimpleImputer(strategy=config['impute_strategy'])
        scaler = StandardScaler()
        imputer.fit(X_train)
        scaler.fit(imputer.transform(X_train))
        X_val_proc = scaler.transform(imputer.transform(X_val))
        X_test_proc = scaler.transform(imputer.transform(X_test))

        preproc_path = os.path.join(out_dir, sheet_name, 'preprocess.json')
        save_json(preproc, preproc_path)

        # classical
        classical_results = train_classical_models(X_train_proc, y_train, X_val_proc, y_val, X_test_proc, y_test, config)

        # deep
        device = torch.device('cuda' if _HAS_TORCH and torch.cuda.is_available() else 'cpu') if _HAS_TORCH else None
        deep_results = {}
        try:
            if _HAS_TORCH:
                deep_results = train_deep_models(X_train_proc, y_train, X_val_proc, y_val, X_test_proc, y_test, config, device)
        except Exception as e:
            logger.exception(f'深度模型训练失败: {e}')

        all_results = {}
        for k, v in classical_results.items():
            all_results[k] = v['metrics']
        for k, v in deep_results.items():
            all_results[k] = v['metrics']
            hist = v.get('history')
            if hist:
                png = os.path.join(out_dir, sheet_name, f'{k}_metrics_curve.png')
                plot_history(hist, png, title=f'{sheet_name} - {k} 训练曲线')
                save_json(hist, os.path.join(out_dir, sheet_name, f'{k}_history.json'))

        save_json(all_results, os.path.join(out_dir, sheet_name, 'metrics_summary.json'))

        df_metrics = pd.DataFrame.from_dict(all_results, orient='index')
        df_metrics.to_csv(os.path.join(out_dir, sheet_name, 'metrics_table.csv'), encoding='utf-8-sig')
        logger.info(f'已生成 {sheet_name} 的指标表格，路径: {os.path.join(out_dir, sheet_name, "metrics_table.csv")}')

    logger.info('所有 sheet 处理完成')

# --------------------------- 默认配置 ---------------------------
DEFAULT_CONFIG = {
    'seed': 42,
    'impute_strategy': 'median',
    'svm_C': 1.0,
    'rf_n_estimators': 200,
    'xgb_n_estimators': 200,
    'batch_size': 64,
    'epochs': 30,
    'lr': 1e-3,
    'dropout': 0.2,
    'mlp_hidden': [64, 32],
    'rnn_hidden': 32,
    'trans_dmodel': 64,
    'trans_nhead': 4,
    'trans_layers': 2,
    'kan_hidden': 32
}

if __name__ == '__main__':
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    default_data = os.path.join(base_dir, "dataset", "附件.xlsx")
    default_out = os.path.join(base_dir, "results", "RQ1", "results")
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default=default_data, help='附件.xlsx 的路径')
    parser.add_argument('--out_dir', type=str, default=default_out, help='结果保存目录')
    parser.add_argument('--epochs', type=int, default=DEFAULT_CONFIG['epochs'], help='深度模型训练 epoch 数量')
    args = parser.parse_args()
    cfg = DEFAULT_CONFIG.copy()
    cfg['epochs'] = args.epochs

    logger.info('开始运行实验，配置:')
    logger.info(json.dumps(cfg, ensure_ascii=False, indent=2))

    try:
        run_experiment(args.data, args.out_dir, cfg)
    except Exception as e:
        logger.exception(f'实验运行失败: {e}')

    logger.info('程序执行结束')
