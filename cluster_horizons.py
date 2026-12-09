"""Conditional, experiment-clustered interval diagnostic for trained CA, seed 42."""

import argparse, json
from pathlib import Path
import numpy as np, pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--output", required=True, type=Path)
out = p.parse_args().output
out.mkdir(parents=True, exist_ok=True)
i = Path(__file__).resolve().parent / "inputs"
read = lambda f: pd.read_parquet(i / f, engine="fastparquet")
m = read("causal_window_manifest.parquet")
q = np.load(i / "qfeatures_eta020.npy")
pr = read("all_predictions.parquet").query("model=='CA-MQRC-FP' and seed==42")
g = pd.read_csv(i / "fold_metrics.csv").query("model=='CA-MQRC-FP' and seed==42")
states = json.loads((i / "CA_seed42_folds.json").read_text())
rng = np.random.default_rng(20261209)
boot = []
point = []
H = [5, 10, 20, 30, 60, 90, 120]
for fold in range(5):
    st = states[str(fold)]
    t = pd.read_csv(i / f"fold_{fold}.csv").query("split=='test'").experiment_id
    sub = m[m.experiment_id.isin(t)].copy()
    ids = sorted(sub.experiment_id.unique())
    z = (q[sub.index] - st["mean"]) / st["scale"]
    gate = 1 / (1 + np.exp(-np.array(st["gate_logits"])))
    logits = (z * gate) @ np.array(st["linear_weight"]).T + st["linear_bias"]
    risks = 1 - np.cumprod(1 - 1 / (1 + np.exp(-logits)), axis=1)
    weights = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=2000)
    fold_b = []
    fold_p = []
    for j, h in enumerate(H):
        ref = g[(g.fold == fold) & (g.horizon_s == h)].iloc[0]
        a = pr[(pr.fold == fold) & (pr.horizon_s == h)].set_index("window_id")
        sub["risk"] = risks[:, j]
        known = sub.window_id.isin(a.index)
        sub.loc[known, "risk"] = sub.loc[known, "window_id"].map(a.risk)
        feats = []
        for exp in ids:
            x = sub[sub.experiment_id == exp].sort_values("endpoint_s")
            ev = x.CRT_status.iloc[0] == "EVENT"
            starts = []
            on = False
            for tm, score in zip(x.endpoint_s, x.risk):
                if not on and score >= ref.threshold:
                    starts.append(tm)
                    on = True
                elif on and score < 0.8 * ref.threshold:
                    on = False
            true = sum(bool(ev and 0 <= x.event_time_s.iloc[0] - v <= h) for v in starts)
            k = x[x[f"known_h{h}"].astype(bool)]
            bins = np.clip(
                np.searchsorted(np.linspace(0, 1, 11), k.risk, side="right") - 1, 0, 9
            )
            residual = np.bincount(bins, weights=k[f"y_h{h}"] - k.risk, minlength=10)
            feats.append(
                [
                    int(ev),
                    int(true > 0),
                    len(starts) - true,
                    np.clip(x.followup_s, 0, h).sum() / 3600,
                    len(k),
                    *residual,
                ]
            )

        def metrics(t):
            return np.column_stack(
                [t[:, 1] / t[:, 0], t[:, 2] / t[:, 3], np.abs(t[:, 5:]).sum(axis=1) / t[:, 4]]
            )

        arr = np.array(feats)
        pt = metrics(arr.sum(axis=0, keepdims=True))[0]
        np.testing.assert_allclose(pt, [ref.Sensitivity, ref.FAH, ref.ECE], atol=2e-6)
        fold_p.append(pt)
        fold_b.append(metrics(weights @ arr))
    point.append(fold_p)
    boot.append(fold_b)
pt = np.mean(point, axis=0)
bs = np.mean(boot, axis=0)
rows = []
for j, h in enumerate(H):
    vals = bs[j]
    bounds = [
        np.quantile(vals[:, 0], 0.05),
        np.quantile(vals[:, 1], 0.95),
        np.quantile(vals[:, 2], 0.95),
    ]
    rows.append([h, *pt[j], *bounds])
pd.DataFrame(
    rows,
    columns=[
        "horizon_s",
        "sensitivity",
        "FAH",
        "ECE",
        "sensitivity_L95",
        "FAH_U95",
        "ECE_U95",
    ],
).to_csv(out / "T1_conditional_bounds.csv", index=False)
timing_ms = json.loads((i.parent / "expected/T1_trained_latency.json").read_text())["p95_ms"]
feas = (timing_ms <= 100) & (bs[:, :, 0] >= 0.8) & (bs[:, :, 1] <= 0.1) & (bs[:, :, 2] <= 0.1)
distribution = (feas * np.array(H)[:, None]).max(axis=0)
pd.Series(distribution, name="point_horizon_s").value_counts().rename_axis("seconds").rename(
    "replicates"
).to_csv(out / "T1_resampled_horizons.csv")
print(rows)
print(np.unique(distribution, return_counts=True))
