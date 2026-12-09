"""Batch-one timing from a resident, prepared development window to seven host risks."""

from pathlib import Path
import time, json, platform, argparse
from dataclasses import replace
import numpy as np, pandas as pd, torch

root = Path(__file__).resolve().parent
from models.survival import (
    FixedCausalTemporalEncoder,
    CAHead,
    QuantumControls,
    density_reservoir_features,
)

p = argparse.ArgumentParser()
p.add_argument("--output", required=True, type=Path)
out = p.parse_args().output
out.mkdir(parents=True, exist_ok=True)
i = root / "inputs"
state = json.loads((i / "trained_CA_fold0_seed42.json").read_text())["state"]
torch.set_num_threads(8)
device = torch.device("cuda")
enc = FixedCausalTemporalEncoder(6, seed=42).to(device).eval()
head = CAHead(24).to(device).eval()
head.load_state_dict(
    {
        k: torch.tensor(state[v])
        for k, v in [
            ("gate_logits", "gate_logits"),
            ("linear.weight", "linear_weight"),
            ("linear.bias", "linear_bias"),
        ]
    }
)
mean = np.array(state["mean"])
scale = np.array(state["scale"])
meta = pd.read_parquet(i / "causal_window_manifest.parquet")
test = pd.read_csv(i / "fold_0.csv").query("split=='test'").experiment_id
idx = np.flatnonzero(meta.experiment_id.isin(test))[0]
wid = meta.iloc[idx].window_id
x = torch.tensor(
    np.load(i / "causal_windows_60s_256.npy")[idx : idx + 1],
    device=device,
    dtype=torch.float32,
)
controls = replace(QuantumControls(), monitoring_strength_eta=0.2)


@torch.no_grad()
def predict():
    q = density_reservoir_features(enc(x), 8, 3, controls).cpu().numpy()
    z = ((q - mean) / scale).astype(np.float32)
    return head(torch.tensor(z, device=device))[1].cpu().numpy()


risk = predict()[0]
ref = (
    pd.read_parquet(i / "all_predictions.parquet")
    .query("model=='CA-MQRC-FP' and seed==42 and fold==0 and window_id==@wid")
    .sort_values("horizon_s")
)
h = [5, 10, 20, 30, 60, 90, 120]
err = float(max(abs(risk[h.index(int(r.horizon_s))] - r.risk) for r in ref.itertuples()))
assert len(ref) > 0
cached = np.load(i / "qfeatures_eta020.npy")[idx : idx + 1]
with torch.no_grad():
    replay = (
        head(torch.tensor(((cached - mean) / scale).astype(np.float32), device=device))[1]
        .cpu()
        .numpy()[0]
    )
cache_error = float(
    max(abs(replay[h.index(int(r.horizon_s))] - r.risk) for r in ref.itertuples())
)
assert cache_error < 1e-6
alarm_changes = sum(
    int((risk[h.index(int(r.horizon_s))] >= r.threshold) != r.alarm) for r in ref.itertuples()
)
for _ in range(50):
    predict()
ts = []
for _ in range(200):
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    predict()
    torch.cuda.synchronize()
    ts.append((time.perf_counter_ns() - start) / 1e6)
pd.DataFrame({"run": range(1, 201), "latency_ms": ts}).to_csv(
    out / "T1_trained_latency.csv", index=False
)
record = dict(
    gpu=torch.cuda.get_device_name(0),
    cpu=platform.processor(),
    torch=torch.__version__,
    cuda=torch.version.cuda,
    threads=torch.get_num_threads(),
    batch=1,
    warmup=50,
    repeats=200,
    window_id=int(wid),
    fold=0,
    seed=42,
    checked_horizons=len(ref),
    batch1_vs_archived_risk_delta=err,
    cached_head_risk_delta=cache_error,
    batch1_alarm_changes=alarm_changes,
    p50_ms=np.median(ts),
    p95_ms=np.quantile(ts, 0.95),
    p99_ms=np.quantile(ts, 0.99),
)
(out / "T1_trained_latency.json").write_text(json.dumps(record, indent=2))
print(record)
