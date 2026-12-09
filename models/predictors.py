from __future__ import annotations

import math

from typing import Any

import numpy as np

import pandas as pd

import torch

import xgboost as xgb

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from sklearn.preprocessing import StandardScaler

from models.reservoir import (
    HORIZONS,
    QuantumControls,
    alarm_latch,
    density_reservoir_features,
)


def summary_features(x: np.ndarray) -> np.ndarray:
    feats = []
    grid = np.arange(x.shape[-1], dtype=float)
    for sample in x:
        row = []
        for c in range(sample.shape[0]):
            v = sample[c]
            slope = np.polyfit(grid, v, 1)[0]
            row.extend([v[-1], np.mean(v), np.std(v), np.min(v), np.max(v), slope])
        feats.append(row)
    return np.asarray(feats, np.float32)


def v1_fixed_features(tokens: np.ndarray, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    state = np.zeros((len(tokens), 8))
    wy = rng.uniform(0.4, 1.2, 8)
    wz = rng.uniform(0.4, 1.2, 8)
    for token in tokens:
        pass
    out = []
    for seq in tokens:
        h = np.zeros(8)
        for z in seq:
            h = 0.75 * h + np.sin(wy * z) + 0.5 * np.cos(wz * z)
            h = np.tanh(h)
        zz = h * np.roll(h, -1)
        out.append(np.r_[h, np.sin(h), zz])
    return np.asarray(out, np.float32)


def fit_horizon_logistic(
    features: np.ndarray,
    meta: pd.DataFrame,
    indices: np.ndarray,
    seed: int = 42,
    l1: bool = False,
):
    scaler = StandardScaler().fit(features[indices])
    z = scaler.transform(features)
    models, constants = [], []
    weights = meta.experiment_weight.to_numpy(float)
    for j, h in enumerate(HORIZONS):
        known = meta[f"known_h{int(h)}"].to_numpy(bool)
        use = indices[known[indices]]
        y = meta[f"y_h{int(h)}"].to_numpy(int)[use]
        if len(np.unique(y)) < 2:
            models.append(None)
            constants.append(float(y[0]) if len(y) else 0.0)
            continue
        model = LogisticRegression(
            C=0.5 if l1 else 1.0,
            penalty="l1" if l1 else "l2",
            solver="liblinear",
            max_iter=500,
            random_state=seed,
        )
        sw = weights[use].copy()
        counts = np.bincount(y, minlength=2)
        sw *= np.where(
            y == 1, len(y) / (2 * max(counts[1], 1)), len(y) / (2 * max(counts[0], 1))
        )
        model.fit(z[use], y, sample_weight=sw)
        models.append(model)
        constants.append(None)

    def predict(which: np.ndarray) -> np.ndarray:
        p = np.zeros((len(which), len(HORIZONS)))
        for j, model in enumerate(models):
            p[:, j] = constants[j] if model is None else model.predict_proba(z[which])[:, 1]
        return np.maximum.accumulate(np.clip(p, 1e-5, 1 - 1e-5), axis=1)

    active = sum(int(np.count_nonzero(m.coef_)) for m in models if m is not None)
    return predict, {"scaler_fit_indices": indices.tolist(), "active_coefficients": active}


class CAHead(torch.nn.Module):
    def __init__(self, n_features: int):
        super().__init__()
        self.gate_logits = torch.nn.Parameter(torch.zeros(n_features))
        self.linear = torch.nn.Linear(n_features, len(HORIZONS))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gates = torch.sigmoid(self.gate_logits)
        hazards = torch.sigmoid(self.linear(x * gates))
        risks = 1 - torch.cumprod(1 - hazards.clamp(1e-6, 1 - 1e-6), dim=1)
        return hazards, risks, gates


def fit_xgb_aft(base: np.ndarray, meta: pd.DataFrame, train_idx: np.ndarray):
    scaler = StandardScaler().fit(base[train_idx])
    z = scaler.transform(base)
    lower = np.maximum(meta.time_to_event_s.fillna(meta.followup_s).to_numpy(float), 0.1)
    upper = lower.copy()
    upper[meta.time_to_event_s.isna().to_numpy()] = np.inf
    dtrain = xgb.DMatrix(z[train_idx])
    dtrain.set_float_info("label_lower_bound", lower[train_idx])
    dtrain.set_float_info("label_upper_bound", upper[train_idx])
    params = {
        "objective": "survival:aft",
        "eval_metric": "aft-nloglik",
        "aft_loss_distribution": "logistic",
        "aft_loss_distribution_scale": 1.0,
        "max_depth": 3,
        "eta": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "seed": 42,
        "nthread": 4,
    }
    booster = xgb.train(params, dtrain, num_boost_round=80, verbose_eval=False)
    pred_time = np.maximum(booster.predict(xgb.DMatrix(z)), 0.1)
    risks = 1 / (1 + np.exp(-(np.log(HORIZONS[None, :]) - np.log(pred_time[:, None]))))
    risks = np.maximum.accumulate(np.clip(risks, 1e-5, 1 - 1e-5), axis=1)
    return lambda which: risks[which], {
        "scaler_fit_indices": train_idx.tolist(),
        "trainable_parameters": len(booster.get_dump()),
    }


def ece_score(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    if not len(y):
        return float("nan")
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= edges[i + 1])
        if m.any():
            total += m.mean() * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(total)


def binary_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float | None]:
    if not len(y):
        return {k: None for k in ("AUROC", "AUPRC", "Brier", "ECE", "NLL")}
    return {
        "AUROC": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else None,
        "AUPRC": float(average_precision_score(y, p)) if np.any(y == 1) else None,
        "Brier": float(brier_score_loss(y, p)),
        "ECE": ece_score(y, p),
        "NLL": float(log_loss(y, np.c_[1 - p, p], labels=[0, 1])),
    }


def alarm_metrics(
    meta: pd.DataFrame,
    indices: np.ndarray,
    risk: np.ndarray,
    horizon_idx: int,
    threshold: float,
) -> dict[str, float]:
    sub = meta.iloc[indices].copy()
    sub["risk"] = risk[:, horizon_idx]
    h = HORIZONS[horizon_idx]
    event_ids = set(sub.loc[sub.CRT_status == "EVENT", "experiment_id"])
    detected = 0
    leads = []
    false_episodes = 0
    safe_hours = 0.0
    precision_num = 0
    precision_den = 0
    for exp, g in sub.groupby("experiment_id"):
        g = g.sort_values("endpoint_s")
        intervals = alarm_latch(
            g.endpoint_s,
            g.risk,
            threshold,
            persistence_s=0.0,
            reset_threshold=0.8 * threshold,
        )
        is_event = g.CRT_status.iloc[0] == "EVENT"
        evt = g.event_time_s.iloc[0] if is_event else None
        true_alarm = False
        for start, _ in intervals:
            precision_den += 1
            if is_event and evt is not None and 0 <= evt - start <= h:
                true_alarm = True
                precision_num += 1
                leads.append(float(evt - start))
            else:
                false_episodes += 1
        if true_alarm:
            detected += 1
        safe_hours += (
            float(np.maximum(0, np.minimum(g.followup_s.to_numpy(float), h)).sum()) / 3600
        )
    sensitivity = detected / max(len(event_ids), 1)
    return {
        "Sensitivity": sensitivity,
        "Precision": precision_num / max(precision_den, 1),
        "Miss_rate": 1 - sensitivity,
        "FAH": false_episodes / max(safe_hours, 1e-9),
        "lead_median_s": float(np.median(leads)) if leads else 0.0,
        "safe_hours": safe_hours,
        "false_alarm_episodes": false_episodes,
    }


def select_thresholds(
    meta: pd.DataFrame, val_idx: np.ndarray, val_risk: np.ndarray, latency_ms: float
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    thresholds, details = [], []
    for j, h in enumerate(HORIZONS):
        known = meta[f"known_h{int(h)}"].to_numpy(bool)[val_idx]
        y = meta[f"y_h{int(h)}"].to_numpy(int)[val_idx][known]
        p = val_risk[known, j]
        ece = ece_score(y, p)
        best = None
        for th in np.linspace(0.05, 0.95, 19):
            alarm = alarm_metrics(meta, val_idx, val_risk, j, float(th))
            margins = [
                alarm["Sensitivity"] - 0.8,
                0.1 - alarm["FAH"],
                0.1 - ece,
                100 - latency_ms,
            ]
            df = math.sqrt(
                sum((min(0, m) / s) ** 2 for m, s in zip(margins, [0.1, 0.1, 0.1, 100]))
            )
            feasible = all(m >= 0 for m in margins)
            score = (int(feasible), alarm["Sensitivity"], -df, th)
            if best is None or score > best[0]:
                best = (score, th, alarm, margins, df, ece)
        _, th, alarm, margins, df, ece = best
        thresholds.append(float(th))
        details.append(
            {
                "horizon_s": int(h),
                "threshold": float(th),
                **alarm,
                "ECE": ece,
                "constraint_margins": margins,
                "D_F": df,
                "selected_on": "validation",
            }
        )
    return np.asarray(thresholds), details


def evaluate_fold(
    model: str,
    fold: int,
    meta: pd.DataFrame,
    test_idx: np.ndarray,
    risk: np.ndarray,
    thresholds: np.ndarray,
    latency_ms: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    metric_rows, pred_rows, constraint_rows = [], [], []
    for j, h in enumerate(HORIZONS):
        known = meta[f"known_h{int(h)}"].to_numpy(bool)[test_idx]
        y = meta[f"y_h{int(h)}"].to_numpy(int)[test_idx][known]
        p = risk[known, j]
        basic = binary_metrics(y, p)
        alarm = alarm_metrics(meta, test_idx, risk, j, thresholds[j])
        margins = [
            alarm["Sensitivity"] - 0.8,
            0.1 - alarm["FAH"],
            0.1 - (basic["ECE"] or 0),
            100 - latency_ms,
        ]
        df = math.sqrt(
            sum((min(0, m) / s) ** 2 for m, s in zip(margins, [0.1, 0.1, 0.1, 100]))
        )
        metric_rows.append(
            {
                "model": model,
                "fold": fold,
                "horizon_s": int(h),
                **basic,
                **alarm,
                "threshold": thresholds[j],
                "threshold_source": "validation",
                "D_F": df,
            }
        )
        constraint_rows.append(
            {
                "model": model,
                "fold": fold,
                "horizon_s": int(h),
                "sensitivity_minus_beta": margins[0],
                "alpha_minus_FAH": margins[1],
                "gamma_minus_ECE": margins[2],
                "delta_minus_latency_ms": margins[3],
                "D_F": df,
            }
        )
        ids = test_idx[known]
        for local, idx in enumerate(ids):
            pred_rows.append(
                {
                    "model": model,
                    "fold": fold,
                    "experiment_id": meta.experiment_id.iloc[idx],
                    "window_id": int(meta.window_id.iloc[idx]),
                    "endpoint_s": meta.endpoint_s.iloc[idx],
                    "horizon_s": int(h),
                    "y": int(y[local]),
                    "risk": float(p[local]),
                    "threshold": float(thresholds[j]),
                    "alarm": bool(p[local] >= thresholds[j]),
                    "threshold_source": "validation",
                }
            )
    return metric_rows, pred_rows, constraint_rows


def quantum_features(
    tokens: np.ndarray, eta: float, n_qubits: int = 8, batch: int = 32
) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    controls = QuantumControls(monitoring_strength_eta=eta)
    out = []
    with torch.no_grad():
        for i in range(0, len(tokens), batch):
            x = torch.tensor(tokens[i : i + batch], dtype=torch.float32, device=device)
            out.append(
                density_reservoir_features(x, n_qubits=n_qubits, depth=3, controls=controls)
                .cpu()
                .numpy()
            )
    return np.vstack(out).astype(np.float32)
