from __future__ import annotations

from typing import Any

import numpy as np

import pandas as pd

import torch

from sklearn.preprocessing import StandardScaler

from models.predictors import (
    CAHead,
    HORIZONS,
    evaluate_fold,
    fit_horizon_logistic,
    fit_xgb_aft,
    quantum_features,
    select_thresholds,
    summary_features,
    v1_fixed_features,
)

from models.reservoir import (
    FixedCausalTemporalEncoder,
    QuantumControls,
    density_reservoir_features,
    discrete_survival_nll,
)

LOSS_FULL = {
    "fp": 1.0,
    "brier": 0.25,
    "safe": 0.25,
    "rank": 0.05,
    "smooth": 0.02,
    "resource": 0.001,
}


def fit_composite_head(
    features: np.ndarray,
    meta: pd.DataFrame,
    train_idx: np.ndarray,
    seed: int,
    weights: dict[str, float] = LOSS_FULL,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    scaler = StandardScaler().fit(features[train_idx])
    z = scaler.transform(features).astype(np.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CAHead(z.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.03, weight_decay=1e-4)
    x = torch.tensor(z[train_idx], device=device)
    eb = torch.tensor(meta.event_bin.to_numpy(int)[train_idx], device=device)
    ob = torch.tensor(meta.observed_bins.to_numpy(int)[train_idx], device=device)
    sw = torch.tensor(meta.experiment_weight.to_numpy(np.float32)[train_idx], device=device)
    y = torch.tensor(
        meta[[f"y_h{int(h)}" for h in HORIZONS]].to_numpy(np.float32)[train_idx],
        device=device,
    )
    known = torch.tensor(
        meta[[f"known_h{int(h)}" for h in HORIZONS]].to_numpy(bool)[train_idx], device=device
    )
    exp = meta.experiment_id.to_numpy(str)[train_idx]
    endpoint = meta.endpoint_s.to_numpy(float)[train_idx]
    pairs = []
    for eid in np.unique(exp):
        ids = np.flatnonzero(exp == eid)
        ids = ids[np.argsort(endpoint[ids])]
        pairs.extend(zip(ids[:-1], ids[1:]))
    pa = torch.tensor([p[0] for p in pairs], device=device) if pairs else None
    pb = torch.tensor([p[1] for p in pairs], device=device) if pairs else None
    for _ in range(120):
        opt.zero_grad()
        hazards, risks, gates = model(x)
        fp = discrete_survival_nll(torch.logit(hazards.clamp(1e-6, 1 - 1e-6)), eb, ob, sw)
        brier = (((risks - y) ** 2) * known * sw[:, None]).sum() / (
            known * sw[:, None]
        ).sum().clamp_min(1)
        safe_mask = known & (y == 0)
        safe = (torch.relu(risks - 0.05).square() * safe_mask * sw[:, None]).sum() / (
            safe_mask * sw[:, None]
        ).sum().clamp_min(1)
        smooth = (risks[:, 1:] - risks[:, :-1]).square().mean()
        rank = (
            torch.relu(risks[pa, -1] - risks[pb, -1]).mean()
            if pairs
            else torch.tensor(0.0, device=device)
        )
        resource = gates.sum()
        loss = (
            weights["fp"] * fp
            + weights["brier"] * brier
            + weights["safe"] * safe
            + weights["rank"] * rank
            + weights["smooth"] * smooth
            + weights["resource"] * resource
        )
        loss.backward()
        opt.step()
    state = {
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "gate_logits": model.gate_logits.detach().cpu().numpy().tolist(),
        "linear_weight": model.linear.weight.detach().cpu().numpy().tolist(),
        "linear_bias": model.linear.bias.detach().cpu().numpy().tolist(),
    }

    def predict(
        which: np.ndarray | list[int], supplied: np.ndarray | None = None
    ) -> np.ndarray:
        f = features if supplied is None else supplied
        zz = ((f[np.asarray(which)] - scaler.mean_) / scaler.scale_).astype(np.float32)
        with torch.no_grad():
            _, risk, _ = model(torch.tensor(zz, device=device))
        return risk.cpu().numpy()

    info = {
        "scaler_fit_indices": train_idx.tolist(),
        "trainable_parameters": sum(p.numel() for p in model.parameters()),
        "active_observables": int((torch.sigmoid(model.gate_logits) >= 0.5).sum()),
        "loss_weights": weights,
    }
    return predict, info, state
