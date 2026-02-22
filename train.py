# -*- coding: utf-8 -*-
"""
NIPT-BioKAN training script.
Pipeline: Combined (男胎+女胎) -> quintile BMI -> RF/XGB -> BioKAN Phase6 -> Triple Lock.
"""
import os
import argparse
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, f1_score, recall_score, accuracy_score

try:
    from xgboost import XGBClassifier
    _HAS_XGB = True
except Exception:
    _HAS_XGB = False

import torch

from model import (
    load_excel_data, ensure_dir, save_json, compute_metrics,
    prepare_nipt_dataframe, apply_bmi_strategy_to_splits,
    LABEL_COL, DEFAULT_CONFIG,
)
from train_engine import train_deep_models, plot_history


def train_classical(X_train, y_train, X_val, y_val, X_test, y_test, config, feature_cols=None):
    """Train RF and XGBoost baselines."""
    results = {}
    # RF
    rf = RandomForestClassifier(n_estimators=config.get("rf_n_estimators", 200), random_state=config["seed"])
    rf.fit(X_train, y_train)
    prob_test = rf.predict_proba(X_test)[:, 1]
    metrics = compute_metrics(y_test, prob_test)
    results["RF"] = {"model": rf, "metrics": metrics}
    # XGBoost
    if _HAS_XGB:
        xgb = XGBClassifier(use_label_encoder=False, eval_metric="logloss",
                            n_estimators=config.get("xgb_n_estimators", 300),
                            random_state=config["seed"])
        xgb.fit(X_train, y_train)
        prob_test = xgb.predict_proba(X_test)[:, 1]
        metrics = compute_metrics(y_test, prob_test)
        results["XGBoost"] = {"model": xgb, "metrics": metrics}
    return results


def _create_combined_sheet(data_sheets):
    """Create Combined = 男胎 + 女胎 (align with RQ1)."""
    if "男胎检测数据" in data_sheets and "女胎检测数据" in data_sheets:
        import pandas as pd
        df_male = data_sheets["男胎检测数据"].copy()
        df_female = data_sheets["女胎检测数据"].copy()
        df_male["Sex"] = 1
        df_female["Sex"] = 0
        data_sheets["Combined"] = pd.concat([df_male, df_female], ignore_index=True)
        print(f"--- Combined (男胎+女胎): {data_sheets['Combined'].shape} ---")
    return data_sheets


def optimize_triple_lock(rf_val_preds, bk_val_probs, xgb_val_probs, y_val):
    """Triple Lock: Grid search τ_bk, τ_xgb, Precision>=0.90 first, fallback 0.85."""
    best_f1, best_tb, best_tx = 0.0, 0.5, 0.5
    for t_bk in np.arange(0.1, 0.96, 0.05):
        for t_xgb in np.arange(0.5, 0.96, 0.05):
            preds = rf_val_preds.copy()
            rescue = (rf_val_preds == 0) & (bk_val_probs > t_bk) & (xgb_val_probs > t_xgb)
            preds[rescue] = 1
            p = precision_score(y_val, preds, zero_division=0)
            f1 = f1_score(y_val, preds, zero_division=0)
            if p >= 0.90 and f1 > best_f1:
                best_f1, best_tb, best_tx = f1, t_bk, t_xgb
    if best_f1 == 0:
        for t_bk in np.arange(0.1, 0.96, 0.05):
            for t_xgb in np.arange(0.5, 0.96, 0.05):
                preds = rf_val_preds.copy()
                rescue = (rf_val_preds == 0) & (bk_val_probs > t_bk) & (xgb_val_probs > t_xgb)
                preds[rescue] = 1
                p = precision_score(y_val, preds, zero_division=0)
                f1 = f1_score(y_val, preds, zero_division=0)
                if p >= 0.85 and f1 > best_f1:
                    best_f1, best_tb, best_tx = f1, t_bk, t_xgb
    return best_tb, best_tx, best_f1


def run_full_training(data_path: str, out_dir: str, sheet_name: str = "Combined", config: dict = None):
    """Full pipeline: Combined dataset, Phase6_Quintile, Triple Lock (RF+BioKAN+XGBoost)."""
    config = config or DEFAULT_CONFIG.copy()
    ensure_dir(out_dir)
    data_sheets = load_excel_data(data_path)
    data_sheets = _create_combined_sheet(data_sheets)
    if sheet_name not in data_sheets:
        sheet_name = list(data_sheets.keys())[0] if data_sheets else None
    if not sheet_name:
        raise ValueError("No sheet found in data file")
    df = data_sheets[sheet_name]
    prep_res = prepare_nipt_dataframe(df, sheet_name)
    if prep_res[0] is None:
        raise ValueError(f"Data prep failed for sheet {sheet_name}")
    sub, _ = prep_res
    y = sub[LABEL_COL].values
    X_train, X_temp, y_train, y_temp = train_test_split(
        sub, y, test_size=0.3, stratify=y if len(np.unique(y)) > 1 else None, random_state=config["seed"]
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5,
        stratify=y_temp if len(np.unique(y_temp)) > 1 else None,
        random_state=config["seed"],
    )
    X_train, y_train, X_val, y_val, X_test, y_test, feature_cols = apply_bmi_strategy_to_splits(
        X_train, X_val, X_test, "quintile", config
    )
    # Impute + scale
    nan_mask = np.isnan(X_train).all(axis=0)
    if nan_mask.any():
        keep = [i for i, f in enumerate(feature_cols) if not nan_mask[i]]
        feature_cols = [feature_cols[i] for i in keep]
        X_train, X_val, X_test = X_train[:, keep], X_val[:, keep], X_test[:, keep]
    imputer = SimpleImputer(strategy=config["impute_strategy"])
    scaler = StandardScaler()
    X_train_proc = scaler.fit_transform(imputer.fit_transform(X_train))
    X_val_proc = scaler.transform(imputer.transform(X_val))
    X_test_proc = scaler.transform(imputer.transform(X_test))
    save_json({"feature_cols": feature_cols}, os.path.join(out_dir, "preprocess.json"))

    # Classical models
    classical = train_classical(X_train_proc, y_train, X_val_proc, y_val, X_test_proc, y_test, config)
    for name, res in classical.items():
        save_json(res["metrics"], os.path.join(out_dir, f"{name}_metrics.json"))

    # RF prob injection for deep models (V13)
    X_train_deep = X_train_proc
    X_val_deep = X_val_proc
    X_test_deep = X_test_proc
    feature_cols_deep = feature_cols
    if "RF" in classical:
        rf = classical["RF"]["model"]
        X_train_deep = np.hstack([X_train_proc, rf.predict_proba(X_train_proc)[:, 1:2]])
        X_val_deep = np.hstack([X_val_proc, rf.predict_proba(X_val_proc)[:, 1:2]])
        X_test_deep = np.hstack([X_test_proc, rf.predict_proba(X_test_proc)[:, 1:2]])
        feature_cols_deep = feature_cols + ["RF_Prob_Input"]

    # Deep models (BioKAN Phase6 + MLP)
    cfg = {**config, "model_filter": "all", "epochs": config.get("epochs", 150)}
    defaults = {"dropout": 0.2, "mlp_hidden": [64, 32], "rnn_hidden": 32,
                "trans_dmodel": 64, "trans_nhead": 4, "trans_layers": 2, "patience": 20,
                "kan_hidden": 32, "lr": 1e-3, "batch_size": 64}
    for k, v in defaults.items():
        cfg.setdefault(k, v)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    deep_results = train_deep_models(
        X_train_deep, y_train, X_val_deep, y_val, X_test_deep, y_test,
        cfg, device, strategy_name="Phase6_Quintile", feature_cols=feature_cols_deep,
        ablation_mode="full", num_seeds=config.get("num_seeds"), seeds=config.get("seeds"),
    )
    if "BioKAN_Phase6" in deep_results:
        save_json(deep_results["BioKAN_Phase6"]["metrics"], os.path.join(out_dir, "BioKAN_Phase6_metrics.json"))
        if "history" in deep_results["BioKAN_Phase6"]:
            plot_history(
                deep_results["BioKAN_Phase6"]["history"],
                os.path.join(out_dir, "biokan_history.png"),
                title="BioKAN Phase6",
            )
        # --- Triple Lock (RF + BioKAN + XGBoost) ---
        if "RF" in classical and "XGBoost" in classical:
            import time
            rf = classical["RF"]["model"]
            xgb = classical["XGBoost"]["model"]
            bk = deep_results["BioKAN_Phase6"]
            rf_val_preds = rf.predict(X_val_proc).astype(int)
            rf_test_preds = rf.predict(X_test_proc).astype(int)
            xgb_val_probs = xgb.predict_proba(X_val_proc)[:, 1]
            xgb_test_probs = xgb.predict_proba(X_test_proc)[:, 1]
            bk_val_probs = bk["val_probs"].flatten()
            bk_test_probs = bk["test_probs"].flatten()
            best_tb, best_tx, _ = optimize_triple_lock(rf_val_preds, bk_val_probs, xgb_val_probs, y_val)
            t0 = time.perf_counter()
            final_preds = rf_test_preds.copy()
            rescue_mask = (rf_test_preds == 0) & (bk_test_probs > best_tb) & (xgb_test_probs > best_tx)
            final_preds[rescue_mask] = 1
            triple_time = time.perf_counter() - t0
            triple_metrics = {
                "ACC": float(accuracy_score(y_test, final_preds)),
                "AUC": classical["RF"]["metrics"]["AUC"],
                "PRECISION": float(precision_score(y_test, final_preds, zero_division=0)),
                "F1": float(f1_score(y_test, final_preds, zero_division=0)),
                "Recall": float(recall_score(y_test, final_preds, zero_division=0)),
                "Tau_BioKAN": float(best_tb),
                "Tau_XGB": float(best_tx),
                "infer_time_s": triple_time,
            }
            save_json(triple_metrics, os.path.join(out_dir, "BioKAN_TripleLock_metrics.json"))
            print(f"*** Triple Lock: F1={triple_metrics['F1']:.4f}, Prec={triple_metrics['PRECISION']:.4f}, Recall={triple_metrics['Recall']:.4f} ***")
    if "MLP" in deep_results:
        save_json(deep_results["MLP"]["metrics"], os.path.join(out_dir, "MLP_metrics.json"))
    print("Training complete. Results saved to", out_dir)


def _parse_seeds(s: str):
    """Parse --seeds '42,123,2024' -> [42,123,2024]"""
    if not s or not s.strip():
        return None
    return [int(x.strip()) for x in s.split(",") if x.strip()]


if __name__ == "__main__":
    from model import DATA_PATH, OUT_DIR

    parser = argparse.ArgumentParser(
        description="NIPT-BioKAN 训练。所有参数通过命令行传入。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data", type=str, default=DATA_PATH, help="数据文件路径 (Excel)")
    parser.add_argument("--out_dir", type=str, default=OUT_DIR, help="结果输出目录")
    parser.add_argument("--sheet", type=str, default="Combined", help="Sheet 名称")
    parser.add_argument("--epochs", type=int, default=150, help="训练轮数")
    parser.add_argument("--num_seeds", type=int, default=None,
                        help="BioKAN 随机种子数量，如 2 表示只用前 2 个种子加速；不指定则用默认 7 个")
    parser.add_argument("--seeds", type=str, default=None,
                        help="自定义种子列表，逗号分隔，如 --seeds 42,123,2024")
    args = parser.parse_args()
    cfg = DEFAULT_CONFIG.copy()
    cfg["epochs"] = args.epochs
    cfg["num_seeds"] = args.num_seeds
    cfg["seeds"] = _parse_seeds(args.seeds) if args.seeds else None
    run_full_training(args.data, args.out_dir, args.sheet, cfg)
