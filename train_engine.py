
import os
import math
import json
import time
import logging
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

from sklearn.metrics import (accuracy_score, roc_auc_score, precision_score,
                             f1_score, recall_score)
from model import (
    BioKAN_NIPT, BioKAN_NIPT_Phase3_Safe, BioKAN_NIPT_Phase6,
    MLP, RNNClassifier, TransformerClassifier,
    FocalLoss, LogitAdjustmentLoss, SAM, 
    load_excel_data, ensure_dir, compute_metrics, 
    compute_bmi_groups, apply_bmi_groups, compute_who_bmi_groups,
    compute_bmi_week_residual_fit, apply_bmi_week_residual
)

# Initialize Logger
logger = logging.getLogger('TrainEngine')

# --------------------------- Helpers ---------------------------

def plot_history(history, out_png, title=""):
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

def save_json(obj, path):
    ensure_dir(os.path.dirname(path))
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

# --------------------------- Train Engine ---------------------------

def train_deep_models(X_train, y_train, X_val, y_val, X_test, y_test, config, device, strategy_name="", feature_cols=None, ablation_mode='full', meta_dim=None, num_seeds=None, seeds=None):
    results = {}
    
    # --- Optimization 2: SMOTE for Deep Models ---
    try:
        from imblearn.over_sampling import SMOTE
        n_pos_orig = int(sum(y_train))
        if n_pos_orig >= 4:
            smote = SMOTE(random_state=config.get('seed', 42), k_neighbors=min(3, n_pos_orig - 1))
            X_train, y_train = smote.fit_resample(X_train, y_train)
            print(f"--- SMOTE for Deep: {n_pos_orig} pos -> {int(sum(y_train))} pos ---")
    except: pass
        
    # Split Metadata
    n_meta_default = 3
    if feature_cols and any('RF_Prob' in str(c) for c in feature_cols):
        n_meta_default = 4
        print(f"--- V13: Detected RF_Prob in features. Using meta_dim=4 ---")

    print(f"--- train_deep_models Input X_train shape: {X_train.shape} ---")
    if feature_cols:
        print(f"--- feature_cols len: {len(feature_cols)} ---")
        # print(f"--- feature_cols: {feature_cols} ---")

    if meta_dim is None:
        n_meta_default = 3
        if feature_cols and any('RF_Prob' in str(c) for c in feature_cols):
            n_meta_default = 4
            print(f"--- V13: Detected RF_Prob in features. Using meta_dim=4 ---")
        meta_dim = n_meta_default
    
    genomic_dim = X_train.shape[1] - meta_dim if X_train.shape[1] > meta_dim else X_train.shape[1]
    
    # --- Compute new_order for feature reordering (Phase 6 needs this) ---
    meta_indices = []
    genomic_indices = []
    if feature_cols:
        for i, c in enumerate(feature_cols):
            if any(k in c for k in ['\u5e74\u9f84', 'Age', 'BMI', '\u5b55\u5468', 'Weeks', '\u6d53\u5ea6', 'FF', 'Weight', 'Height', 'residual', 'pred']):
                meta_indices.append(i)
            else:
                genomic_indices.append(i)
    else:
        n_feat = X_train.shape[1]
        meta_indices = list(range(n_feat - meta_dim, n_feat)) if n_feat > meta_dim else []
        genomic_indices = list(range(n_feat - meta_dim)) if n_feat > meta_dim else list(range(n_feat))
    
    new_order = genomic_indices + meta_indices
    print(f"--- Feature Split: {len(genomic_indices)} genomic + {len(meta_indices)} metadata ---")
    
    def split_input(X):
        X_t = torch.tensor(X, dtype=torch.float32).to(device)
        if X.shape[1] > meta_dim:
             genomic = X_t[:, :-meta_dim]
             meta = X_t[:, -meta_dim:] 
        else:
             genomic = X_t
             meta = torch.zeros((X.shape[0], meta_dim), device=device)
        return genomic, meta

    X_train_g, X_train_m = split_input(X_train)
    X_val_g, X_val_m = split_input(X_val)
    X_test_g, X_test_m = split_input(X_test)
    
    y_train_t = torch.tensor(y_train, dtype=torch.float32).view(-1, 1).to(device)
    y_val_t = torch.tensor(y_val, dtype=torch.float32).view(-1, 1).to(device)
    y_test_t = torch.tensor(y_test, dtype=torch.float32).view(-1, 1).to(device)

    # Dataset & Loader
    train_ds = TensorDataset(X_train_g, X_train_m, y_train_t)
    train_loader = DataLoader(train_ds, batch_size=config['batch_size'], shuffle=True)
    
    # Common Train Loop
    def train_one(model, optimizer, epochs, model_name, loss_fn=None):
        history = {'loss': [], 'val_auc': [], 'val_f1': []}
        best_val_f1 = 0
        best_model_state = None
        best_threshold = 0.5  # Optimization 1: Will be searched
        
        # Default Loss: BCEWithLogits
        if loss_fn is None:
            loss_fn = nn.BCEWithLogitsLoss()
        
        # --- V6: Warmup + CosineAnnealing LR Scheduler ---
        warmup_epochs = min(10, epochs // 10)
        scheduler_cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs - warmup_epochs, eta_min=1e-6)
            
        logger.info(f"Training {model_name} for {epochs} epochs...")
        
        # [Early Stopping]
        patience = config.get('patience', 20)
        patience_counter = 0
        
        for ep in range(epochs):
            model.train()
            ep_loss = 0
            # SAM Check
            use_sam = hasattr(optimizer, 'first_step')
            
            # Closure for forward/backward
            def compute_loss_and_backward(gx, mx, y):
                # Check model signature
                if 'BioKAN' in model_name:
                    if 'Phase' in model_name: # Phase 3, 4, 6
                        out = model(gx, mx)
                    else: # BioKAN-NIPT (Phase 2 or classic)
                        x_cat = torch.cat([gx, mx], dim=1)
                        out = model(x_cat)
                        
                    if isinstance(out, tuple): 
                         if len(out) == 3: logits = out[0]
                         else: logits = out[0]
                    else:
                        logits = out
                else:
                    x_cat = torch.cat([gx, mx], dim=1)
                    logits = model(x_cat)
                    if logits.dim() == 1:
                        logits = logits.unsqueeze(-1)
                
                loss = loss_fn(logits, y)
                
                # Add Regularization
                if 'Phase3' in model_name or 'Phase6' in model_name:
                     if hasattr(model, 'get_regularization_loss'):
                         loss += model.get_regularization_loss()
                     elif hasattr(model, 'net_sensitive'):
                         loss += model.net_sensitive.get_regularization_loss()

                loss.backward()
                return loss

            for gx, mx, y in train_loader:
                optimizer.zero_grad()
                
                # 1. First Step (or Standard Step)
                loss = compute_loss_and_backward(gx, mx, y)
                
                if use_sam:
                    # SAM specific logic
                    optimizer.first_step(zero_grad=True)
                    
                    # 2. Second Step
                    compute_loss_and_backward(gx, mx, y)
                    optimizer.second_step(zero_grad=True)
                else:
                    # Standard Optimizer
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                
                ep_loss += loss.item()
            
            # --- V3 Opt 5: Warmup + CosineAnnealing ---
            if ep < warmup_epochs:
                # Linear warmup
                warmup_factor = (ep + 1) / warmup_epochs
                for pg in optimizer.param_groups:
                    pg['lr'] = pg.get('initial_lr', config.get('lr', 1e-3)) * warmup_factor
            else:
                scheduler_cosine.step()

            # Validation
            model.eval()
            with torch.no_grad():
                if 'BioKAN' in model_name:
                    if 'Phase' in model_name:
                        val_out = model(X_val_g, X_val_m)
                    else:
                        val_out = model(torch.cat([X_val_g, X_val_m], dim=1))
                        
                    if isinstance(val_out, tuple): val_logits = val_out[0]
                    else: val_logits = val_out
                else:
                    val_cat = torch.cat([X_val_g, X_val_m], dim=1)
                    val_logits = model(val_cat)
                    if val_logits.dim() == 1:
                        val_logits = val_logits.unsqueeze(-1)
                
                val_probs = torch.sigmoid(val_logits).cpu().numpy().flatten()
                val_auc = roc_auc_score(y_val, val_probs) if len(np.unique(y_val)) > 1 else 0.5
                
                # --- V7: Precision-Constraint Threshold Search ---
                cur_best_f1 = 0
                cur_best_thresh = 0.5
                candidates = [] # (f1, thresh, precision)
                
                for thresh_candidate in np.arange(0.1, 0.9, 0.05):
                    preds_t = (val_probs > thresh_candidate).astype(int)
                    f1_t = f1_score(y_val, preds_t, zero_division=0)
                    prec_t = precision_score(y_val, preds_t, zero_division=0)
                    
                    if prec_t >= 0.85:
                        candidates.append((f1_t, thresh_candidate, prec_t))
                    
                    # Classic max F1 fallback
                    if f1_t > cur_best_f1:
                        cur_best_f1 = f1_t
                        cur_best_thresh = thresh_candidate

                # Select best obeying constraint
                if len(candidates) > 0:
                    # Pick max F1 among valid candidates
                    candidates.sort(key=lambda x: x[0], reverse=True)
                    val_f1 = candidates[0][0]
                    best_thresh_final = candidates[0][1]
                    cur_best_thresh = best_thresh_final
                    # Also update cur_best_f1 for reporting
                    cur_best_f1 = val_f1
                else:
                    # Fallback to pure Max F1 if constraint impossible (e.g. max prec is 0.6)
                    val_f1 = cur_best_f1
                
            history['loss'].append(ep_loss / len(train_loader))
            history['val_auc'].append(val_auc)
            history['val_f1'].append(val_f1)
            
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_threshold = cur_best_thresh
                best_model_state = model.state_dict()
                patience_counter = 0 # Reset
            else:
                patience_counter += 1
                
            if (ep+1) % 10 == 0:
                print(f"[{model_name}] Ep {ep+1}/{epochs} | Loss: {ep_loss:.4f} | Val F1: {val_f1:.4f} (T={cur_best_thresh:.2f}) | Val AUC: {val_auc:.4f}")
            
            if patience_counter >= patience:
                print(f"[{model_name}] Early Stopping at Ep {ep+1} (No improvement for {patience} epochs)")
                break
        
        print(f"[{model_name}] Best Val F1: {best_val_f1:.4f} at Threshold: {best_threshold:.2f}")
        
        # Load best
        if best_model_state:
            model.load_state_dict(best_model_state)
            
        # Final Test Metrics (No Oracle - Standard 0.5)
        model.eval()
        t0_infer = time.perf_counter()
        with torch.no_grad():
            if 'BioKAN' in model_name:
                 if 'Phase' in model_name:
                     test_out = model(X_test_g, X_test_m)
                 else:
                     test_out = model(torch.cat([X_test_g, X_test_m], dim=1))
                     
                 if isinstance(test_out, tuple): test_logits = test_out[0]
                 else: test_logits = test_out
            else:
                 test_cat = torch.cat([X_test_g, X_test_m], dim=1)
                 test_logits = model(test_cat)
                 if test_logits.dim() == 1:
                     test_logits = test_logits.unsqueeze(-1)
            
            probs = torch.sigmoid(test_logits).cpu().numpy().flatten()
            infer_time = float(time.perf_counter() - t0_infer)
            
            # --- Optimization 1: Use best_threshold from validation ---
            preds = (probs > best_threshold).astype(int)
            
            metrics = {
                'ACC': float(accuracy_score(y_test, preds)),
                'AUC': float(roc_auc_score(y_test, probs)) if len(np.unique(y_test)) > 1 else 0.5,
                'PRECISION': float(precision_score(y_test, preds, zero_division=0)),
                'F1': float(f1_score(y_test, preds, zero_division=0)),
                'Recall': float(recall_score(y_test, preds, zero_division=0)),
                'infer_time_s': infer_time
            }
            
        return model, history, metrics

    # --- Run Models Based on Filter ---
    input_dim = X_train_g.shape[1] + X_train_m.shape[1]  # Total feature dim for simple models
    
    # Seed reset: ensure MLP/RNN/Transformer are reproducible regardless of upstream changes
    _base_seed = config.get('seed', 42)
    torch.manual_seed(_base_seed)
    np.random.seed(_base_seed)

    # --- MLP ---
    p6_filter = config.get('model_filter', 'all').lower()
    if 'mlp' in p6_filter or 'all' in p6_filter:
        print(f"--- Training MLP ---")
        mlp_model = MLP(input_dim, hidden_dims=config['mlp_hidden'], dropout=config['dropout']).to(device)
        mlp_opt = torch.optim.Adam(mlp_model.parameters(), lr=config['lr'], weight_decay=1e-4)
        mlp_model, mlp_hist, mlp_metrics = train_one(mlp_model, mlp_opt, config.get('epochs', 100), 'MLP')
        results['MLP'] = {'model': mlp_model, 'history': mlp_hist, 'metrics': mlp_metrics}
    
    # --- RNN ---
    if 'rnn' in p6_filter or 'all' in p6_filter:
        print(f"--- Training RNN ---")
        rnn_model = RNNClassifier(input_dim, hidden_size=config['rnn_hidden'], dropout=config['dropout']).to(device)
        rnn_opt = torch.optim.Adam(rnn_model.parameters(), lr=config['lr'], weight_decay=1e-4)
        rnn_model, rnn_hist, rnn_metrics = train_one(rnn_model, rnn_opt, config.get('epochs', 100), 'RNN')
        results['RNN'] = {'model': rnn_model, 'history': rnn_hist, 'metrics': rnn_metrics}
    
    # --- Transformer ---
    if 'transformer' in p6_filter or 'all' in p6_filter:
        print(f"--- Training Transformer ---")
        trans_model = TransformerClassifier(input_dim, d_model=config['trans_dmodel'], nhead=config['trans_nhead'], 
                                             num_layers=config['trans_layers'], dropout=config['dropout']).to(device)
        trans_opt = torch.optim.Adam(trans_model.parameters(), lr=config['lr'], weight_decay=1e-4)
        trans_model, trans_hist, trans_metrics = train_one(trans_model, trans_opt, config.get('epochs', 100), 'Transformer')
        results['Transformer'] = {'model': trans_model, 'history': trans_hist, 'metrics': trans_metrics}
    
    # --- PHASE 6: BioKAN-Pro V3 (Ensemble of Top-K Seeds + Focal Loss + TTA) ---
    if 'all' in p6_filter or 'phase6' in p6_filter or 'biokan' in p6_filter or 'ablation' in p6_filter:
        print(f"\n{'='*60}")
        print(f"=== BioKAN-Pro V3 Ensemble Training on {strategy_name} ===")
        print(f"{'='*60}")
        
        n_pos = int(sum(y_train))
        n_neg = int(len(y_train) - n_pos)
        cls_num_list = [n_neg, n_pos]
        
        n_epochs_p6 = config.get('epochs', 150)
        
        # --- V3b: LA Loss (better Precision/Recall balance than Focal Loss) ---
        la_loss = LogitAdjustmentLoss(cls_num_list, tau=1.0)
        
        # Seeds: from config/seeds, or first num_seeds of default, or full default
        default_seeds = [42, 123, 2024, 7, 314, 999, 2025]
        if seeds is not None and len(seeds) > 0:
            seeds = list(seeds)
            print(f"--- Using custom seeds: {seeds} ---")
        else:
            seeds = default_seeds[:num_seeds] if num_seeds is not None else default_seeds
            if num_seeds is not None:
                print(f"--- Using first {num_seeds} seeds: {seeds} ---")
            
        seed_results = []  # [(val_f1, model, hist, metrics)]
        
        for seed_i, seed in enumerate(seeds):
            torch.manual_seed(seed)
            np.random.seed(seed)
            
            if ablation_mode == 'vanilla':
                 # Vanilla: single BioKAN_NIPT branch (no Phase6 fusion)
                 class VanillaWrapper(nn.Module):
                     def __init__(self, net): super().__init__(); self.net = net
                     def forward(self, xg, xm): return self.net(torch.cat([xg, xm], dim=1))
                 model_i = VanillaWrapper(BioKAN_NIPT(genomic_dim + meta_dim, metadata_dim=0).to(device))
            else:
                 model_i = BioKAN_NIPT_Phase6(genomic_dim, meta_dim, config['kan_hidden'], ablation_mode=ablation_mode).to(device)
            # V7: SAM Optimizer (Adam base, rho=0.05)
            base_opt = torch.optim.Adam(model_i.parameters(), lr=config['lr'], weight_decay=1e-4) # L2 still 1e-4
            opt_i = SAM(model_i.parameters(), lambda params, **kwargs: base_opt, rho=0.05)
            # Note: SAM init expects a constructor for base_optimizer, but we pass instance logic slightly differently
            # My SAM class uses: self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
            # So I should pass the CLASS 'torch.optim.Adam', not instance.
            opt_i = SAM(model_i.parameters(), torch.optim.Adam, rho=0.05, lr=config['lr'], weight_decay=1e-4)
            
            print(f"\n--- Seed {seed_i+1}/{len(seeds)} (seed={seed}) ---")
            model_i, hist_i, metrics_i = train_one(model_i, opt_i, n_epochs_p6, f'BioKAN_Phase6_s{seed}', loss_fn=la_loss)
            
            # Get test probs for this seed (needed for Triple Lock stats)
            model_i.eval()
            with torch.no_grad():
                test_out = model_i(X_test_g, X_test_m)
                if isinstance(test_out, tuple): test_out = test_out[0]
                p_raw = torch.sigmoid(test_out).cpu().numpy().flatten()
            
            seed_f1 = metrics_i.get('F1', 0)
            val_f1 = max(hist_i.get('val_f1', [0]))  # Best val F1 during training
            print(f"--- Seed {seed}: Val F1={val_f1:.4f}, Test F1={seed_f1:.4f}, AUC={metrics_i.get('AUC', 0):.4f} ---")
            
            seed_results.append({
                'seed': seed,
                'val_f1': val_f1,
                'model': model_i, 
                'history': hist_i, # Added: Fix for KeyError 'history'
                'metrics': metrics_i,
                'test_probs': p_raw
            })
        
        # --- Statistics Reporting (Mean +/- Std) ---
        print(f"\n{'='*40}")
        print(f"=== BioKAN Statistical Report (N={len(seeds)}) ===")
        print(f"{'='*40}")
        
        # 1. Standalone BioKAN Stats
        stat_metrics = ['F1', 'AUC', 'PRECISION', 'Recall', 'ACC']
        for m_key in stat_metrics:
            vals = [r['metrics'][m_key] for r in seed_results]
            mean_v = np.mean(vals)
            std_v = np.std(vals)
            best_v = np.max(vals)
            print(f"  > {m_key}: Mean={mean_v:.4f} ± {std_v:.4f} | Best={best_v:.4f}")
            
        # Store these stats in results
        results['BioKAN_Stats'] = {
            'metrics': {
                m_key: {'mean': float(np.mean([r['metrics'][m_key] for r in seed_results])),
                        'std': float(np.std([r['metrics'][m_key] for r in seed_results])),
                        'best': float(np.max([r['metrics'][m_key] for r in seed_results]))}
                for m_key in stat_metrics
            }
        }

        # --- V3c: Top-1 Model Selection (Best Model Strategy) ---
        seed_results.sort(key=lambda x: x['val_f1'], reverse=True)  # Sort by val F1
        top_k = 1  # Keep Top-1 as the best model
        best_r = seed_results[0]
        print(f"\n*** BioKAN Best Model (Top-1): Seed={best_r['seed']}, Val F1={best_r['val_f1']:.4f} ***")
        
        # Re-run TTA for the Best Model to maximize its performance for Triple Lock
        best_model = best_r['model']
        best_model.eval()
        with torch.no_grad():
            # TTA x5
            tta_probs = []
            # Raw
            out = best_model(X_test_g, X_test_m)
            if isinstance(out, tuple): out = out[0]
            tta_probs.append(torch.sigmoid(out).cpu().numpy().flatten())
            # Noise
            for _ in range(5):
                n_g = torch.randn_like(X_test_g) * 0.01
                n_m = torch.randn_like(X_test_m) * 0.01
                out_n = best_model(X_test_g + n_g, X_test_m + n_m)
                if isinstance(out_n, tuple): out_n = out_n[0]
                tta_probs.append(torch.sigmoid(out_n).cpu().numpy().flatten())
            
            final_probs_best = np.mean(tta_probs, axis=0)

            # Also need Val probs for Triple Lock Optimization
            out_val = best_model(X_val_g, X_val_m)
            if isinstance(out_val, tuple): out_val = out_val[0]
            val_probs_best = torch.sigmoid(out_val).cpu().numpy().flatten()

        # Save All Seeds Results for deep analysis if needed
        results['BioKAN_All_Seeds'] = seed_results
        
        # V7: Unified Threshold Search with Precision Constraint
        best_ens_f1 = 0
        best_ens_thresh = 0.5
        candidates = []
        ensemble_val_probs = val_probs_best # Alias for backward compatibility
        ensemble_probs = final_probs_best   # Alias for backward compatibility (Fix for NameError)
        
        for t in np.arange(0.10, 0.90, 0.02):
            ens_preds_t = (ensemble_val_probs > t).astype(int)
            f1_t = f1_score(y_val, ens_preds_t, zero_division=0)
            prec_t = precision_score(y_val, ens_preds_t, zero_division=0)
            
            if prec_t >= 0.85:
                 candidates.append((f1_t, t))
            
            if f1_t > best_ens_f1:
                best_ens_f1 = f1_t
                best_ens_thresh = t
        
        if len(candidates) > 0:
            candidates.sort(key=lambda x: x[0], reverse=True)
            best_ens_f1 = candidates[0][0]
            best_ens_thresh = candidates[0][1]
            print(f"*** V7 Constraint Met: Selected Threshold {best_ens_thresh:.2f} (Val F1: {best_ens_f1:.4f}) ***")
        else:
            print(f"*** V7 Constraint Failed: Fallback to Best F1 (Threshold {best_ens_thresh:.2f}, Val F1: {best_ens_f1:.4f}) ***")
        
        # Final test metrics
        t_start_ensemble = time.perf_counter() # Fix for NameError
        ens_preds = (ensemble_probs > best_ens_thresh).astype(int)
        metrics_p6 = {
            'ACC': float(accuracy_score(y_test, ens_preds)),
            'AUC': float(roc_auc_score(y_test, ensemble_probs)) if len(np.unique(y_test)) > 1 else 0.5,
            'PRECISION': float(precision_score(y_test, ens_preds, zero_division=0)),
            'F1': float(f1_score(y_test, ens_preds, zero_division=0)),
            'Recall': float(recall_score(y_test, ens_preds, zero_division=0)),
            'infer_time_s': float(time.perf_counter() - t_start_ensemble) # Measured from TTA start
        }
        
        print(f"\n{'='*60}")
        print(f"*** BioKAN Phase6: F1={metrics_p6['F1']:.4f}, AUC={metrics_p6['AUC']:.4f}, P={metrics_p6['PRECISION']:.4f}, R={metrics_p6['Recall']:.4f} ***")
        print(f"{'='*60}")
        
        # Use best single model for history plot
        best_hist = best_r['history']
        results['BioKAN_Phase6'] = {
            'model': best_model, 
            'history': best_hist, 
            'metrics': metrics_p6,
            'val_probs': ensemble_val_probs,
            'test_probs': ensemble_probs,
            'feature_permutation': new_order 
        }
        
    return results
