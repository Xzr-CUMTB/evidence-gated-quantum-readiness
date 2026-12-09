"""Repeat the two controller calibrations on the original cross-fitted score streams."""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np

H = Path(__file__).absolute().parent
I = H / "inputs"
from models import controllers as r

p = argparse.ArgumentParser()
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
a.output.mkdir(parents=True, exist_ok=True)
r.ROOT = I / "T2"
r.CONTROL = a.output
folds, _ = r.create_nested_splits(
    pd.read_csv(I / "CRT_COHORT_ASSIGNMENT.csv"),
    pd.read_csv(I / "MENDELEY_V2_DEVELOPMENT_MANIFEST.csv"),
)
streams, traces = r.load_frozen_score_streams()
_, u, _, _ = r.run_ucb_controller(folds, streams, traces)
_, v, _ = r.run_conformal_controller(folds, streams, traces)
keys = ["outer_fold", "family", "seed", "controller", "block_s", "experiment_id"]
new = pd.DataFrame(u + v)
old = pd.read_parquet(I / "experiment_level_oof_outcomes.parquet")
z = new.merge(old, on=keys, suffixes=("_new", "_old"), validate="one_to_one")
assert len(new) == len(old) == len(z)
for field in ["detected", "false_alarm_episodes", "safe_monitoring_h", "lead_s"]:
    assert np.allclose(z[field + "_new"], z[field + "_old"], equal_nan=True)
pd.DataFrame(
    r.pooled_summaries(u, "POOLED_SAFE_UCB_CUSUM")
    + r.pooled_summaries(v, "BLOCK_CONFORMAL_MARTINGALE")
).to_csv(a.output / "controller_replay_summary.csv", index=False)
print("Matched", len(z), "experiment/controller outcomes")
