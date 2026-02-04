import os
import json
import logging
import argparse
from typing import Dict, Any, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score,
    f1_score, average_precision_score,
    roc_curve, precision_recall_curve
)
from sklearn.linear_model import LogisticRegression

import torch

# =========================
# Configuration - Paths should be provided via command-line
# =========================


os.makedirs(BASE_OUT, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger("RQ2_Ablation")

# =========================
# 你的核心特征
# =========================
FEATURE_COLS = [
    "18号染色体的Z值",
    "X染色体浓度",
    "13号染色体的GC含量",
    "21号染色体的Z值",
    "13号染色体的Z值"
]
LABEL_COL = "染色体的非整倍体"


# =========================
# 工具函数
# =========================
def ensure_dir(p):
    os.makedirs(p, exist_ok=True)


def build_binary_label(series):
    abnormal_tokens = ["T13", "T18", "T21", "XXX", "XXY", "XYY"]

    def f(x):
        if pd.isna(x):
            return 0
        s = str(x).upper()
        return int(any(t in s for t in abnormal_tokens))

    return series.apply(f).astype(int)


def compute_metrics(y_true, y_score, threshold=0.5):
    y_pred = (y_score >= threshold).astype(int)
    return {
        "ACC": float(accuracy_score(y_true, y_pred)),
        "AUC": float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else np.nan,
        "PRECISION": float(precision_score(y_true, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "mAP": float(average_precision_score(y_true, y_score)),
    }


def save_json(obj, path):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def save_curves(y_true, y_score, out_dir):
    ensure_dir(out_dir)

    fpr, tpr, _ = roc_curve(y_true, y_score)
    plt.figure()
    plt.plot(fpr, tpr)
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title("ROC Curve")
    plt.savefig(os.path.join(out_dir, "roc_curve.png"))
    plt.close()

    p, r, _ = precision_recall_curve(y_true, y_score)
    plt.figure()
    plt.plot(r, p)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("PR Curve")
    plt.savefig(os.path.join(out_dir, "pr_curve.png"))
    plt.close()


# =========================
# 线性分类（最终消融）
# =========================
def train_linear(X_train, y_train, X_test, y_test):
    clf = LogisticRegression(max_iter=500)
    clf.fit(X_train, y_train)
    prob = clf.predict_proba(X_test)[:, 1]
    metrics = compute_metrics(y_test, prob)
    return prob, metrics


# =========================
# RQ2 消融主流程
# =========================
def run_rq2():
    xls = pd.ExcelFile(DATA_PATH)

    for sheet in xls.sheet_names:
        logger.info(f"Processing sheet: {sheet}")
        df = pd.read_excel(xls, sheet)

        if LABEL_COL not in df.columns:
            continue

        df[LABEL_COL] = build_binary_label(df[LABEL_COL])

        # 基础特征
        feature_cols = [c for c in FEATURE_COLS if c in df.columns]
        if not feature_cols:
            continue

        # BMI & 孕周
        bmi = pd.to_numeric(df.get("孕妇BMI", np.nan), errors="coerce")
        week = pd.to_numeric(df.get("检测孕周(周)", np.nan), errors="coerce")

        df["BMI_week_residual"] = bmi - bmi.mean()
        df["BMI_group"] = pd.qcut(bmi, q=4, labels=False, duplicates="drop")

        # 实验配置
        ablations = {
            "Full": {
                "use_bmi_group": True,
                "use_corr": True,
                "linear_only": False
            },
            "w_o_bmi_group": {
                "use_bmi_group": False,
                "use_corr": True,
                "linear_only": False
            },
            "w_o_bmi_week_corr": {
                "use_bmi_group": True,
                "use_corr": False,
                "linear_only": False
            },
            "linear_only": {
                "use_bmi_group": False,
                "use_corr": False,
                "linear_only": True
            }
        }

        for name, cfg in ablations.items():
            out_dir = os.path.join(BASE_OUT, sheet, name)
            ensure_dir(out_dir)

            feats = feature_cols.copy()

            if cfg["use_bmi_group"]:
                df["BMI_group"] = df["BMI_group"].fillna(-1)
                feats.append("BMI_group")

            if cfg["use_corr"]:
                feats.append("BMI_week_residual")

            sub = df[feats + [LABEL_COL]].dropna()
            if len(sub) < 20:
                continue

            X = sub[feats].values
            y = sub[LABEL_COL].values

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.3, stratify=y
            )

            imputer = SimpleImputer(strategy="median")
            scaler = StandardScaler()

            X_train = scaler.fit_transform(imputer.fit_transform(X_train))
            X_test = scaler.transform(imputer.transform(X_test))

            # ====== 线性分类 ======
            prob, metrics = train_linear(X_train, y_train, X_test, y_test)

            save_json(metrics, os.path.join(out_dir, "metrics.json"))
            pd.DataFrame([metrics]).to_csv(
                os.path.join(out_dir, "metrics.csv"), index=False
            )
            save_curves(y_test, prob, out_dir)

            logger.info(f"{sheet}-{name}: {metrics}")


if __name__ == "__main__":
    run_rq2()
