"""Fit CA-MQRC, the V1 proxy and XGBoost-AFT on archived windows and grouped splits."""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np

H = Path(__file__).absolute().parent
I = H / "inputs"
from models import survival as b

p = argparse.ArgumentParser()
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
a.output.mkdir(parents=True, exist_ok=True)
meta = pd.read_parquet(I / "causal_window_manifest.parquet")
x = np.load(I / "causal_windows_60s_256.npy")
tok = (
    pd.read_parquet(I / "encoder_latent_cache.parquet")
    .drop(columns="window_id")
    .to_numpy(np.float32)
    .reshape(len(x), 8, 8)
)
q = b.quantum_features(tok, 0.20, 8, 32)
ref = np.load(I / "qfeatures_eta020.npy")
print("feature max delta", np.abs(q - ref).max(), flush=True)
np.testing.assert_allclose(q, ref, rtol=2e-5, atol=2e-5)
features = b.summary_features(x)
records = []
for m in ("CA-MQRC-FP", "V1-Fixed-CPQR-CRT", "XGBoost-AFT"):
    for seed in [42] if m == "XGBoost-AFT" else [42, 123, 2026]:
        proxy = b.v1_fixed_features(tok, seed) if m.startswith("V1") else None
        for fold in range(5):
            splits = pd.read_csv(I / f"fold_{fold}.csv").set_index("experiment_id").split
            roles = meta.experiment_id.map(splits)
            tr, va, te = [
                np.flatnonzero(roles == role) for role in ("train", "validation", "test")
            ]
            if m == "CA-MQRC-FP":
                pred, _, _ = b.fit_composite_head(q, meta, tr, seed)
                lat = 93.800265
            elif m.startswith("V1"):
                pred, _ = b.fit_horizon_logistic(proxy, meta, tr, seed=seed)
                lat = 93.800265 * 0.25
            else:
                pred, _ = b.fit_xgb_aft(features, meta, tr)
                lat = 1.0
            threshold, _ = b.select_thresholds(meta, va, pred(va), lat)
            _, rr, _ = b.evaluate_fold(m, fold, meta, te, pred(te), threshold, lat)
            for row in rr:
                row["seed"] = seed
            records.extend(rr)
        print(m, seed, flush=True)
keys = ["model", "fold", "seed", "experiment_id", "window_id", "horizon_s"]
got = pd.DataFrame(records)
src = pd.read_parquet(I / "all_predictions.parquet")
src = src[src.model.isin(got.model.unique())]
compare = got.merge(src, on=keys, validate="one_to_one", suffixes=("_now", "_old"))
assert len(compare) == len(got) == len(src)
compare["abs_risk_difference"] = (compare.risk_now - compare.risk_old).abs()
compare["threshold_difference"] = (compare.threshold_now - compare.threshold_old).abs()
compare["alarm_disagreement"] = compare.alarm_now != compare.alarm_old
summary = (
    compare.groupby("model")
    .agg(
        rows=("risk_now", "size"),
        max_abs_risk_difference=("abs_risk_difference", "max"),
        max_threshold_difference=("threshold_difference", "max"),
        alarm_disagreements=("alarm_disagreement", "sum"),
    )
    .reset_index()
)
summary.to_csv(a.output / "refit_comparison.csv", index=False)
print(summary)
