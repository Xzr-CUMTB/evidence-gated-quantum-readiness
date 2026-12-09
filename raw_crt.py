"""Replay the critical-rise endpoint from the original development workbooks.
The diagnostic path is restricted to temperature terms used by frozen rule C1.
"""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

H = Path(__file__).resolve().parent
from models.workbooks import parse_workbook, _interp
from models.endpoint import selected_rule_times

p = argparse.ArgumentParser()
p.add_argument("--excel-dir", required=True, type=Path)
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
co = pd.read_csv(H / "inputs/CRT_COHORT_ASSIGNMENT.csv")
m = pd.read_csv(H / "inputs/MENDELEY_V2_DEVELOPMENT_MANIFEST.csv").set_index("experiment_id")
rows = []
for row in co.itertuples():
    name = Path(m.loc[row.experiment_id, "source_file"].replace("\\", "/")).name
    frame, _ = parse_workbook(a.excel_dir / name)
    t = frame.time_s.to_numpy(float)
    temp = frame.temperature_c.to_numpy(float)
    status = "UNOBSERVABLE"
    et = None
    if np.isfinite(temp).sum() >= 7:
        temp = _interp(temp)
        dt = np.median(np.diff(t))
        w = min(
            max(5, int(round(1 / max(dt, 1e-9))) | 1),
            501,
            len(t) if len(t) % 2 else len(t) - 1,
        )
        smooth = (
            savgol_filter(temp, w, min(3, w - 2), mode="interp") if w >= 5 else temp.copy()
        )
        slope = np.gradient(smooth, t)
        observable = (
            np.all(np.diff(t) > 0)
            and np.isfinite(smooth).mean() >= 0.8
            and t[-1] - t[0] >= 5
            and np.isfinite(slope[: min(len(t), max(5, round(0.2 * len(t))))]).sum() >= 5
        )
        if observable:
            et = selected_rule_times(t, smooth, slope)["C1_DERIVATIVE_FUTURE_RISE"]
            status = "EVENT" if et is not None else "CENSORED"
    rows.append(
        [
            row.experiment_id,
            status,
            et,
            status == row.CRT_status
            and (
                pd.isna(row.CRT_event_time_s)
                if et is None
                else np.isclose(et, row.CRT_event_time_s)
            ),
        ]
    )
    if len(rows) % 25 == 0:
        print(len(rows), flush=True)
result = pd.DataFrame(
    rows, columns=["experiment_id", "raw_CRT_status", "raw_CRT_event_time_s", "agrees"]
)
result.to_csv(a.output, index=False)
print(result.groupby(["raw_CRT_status", "agrees"]).size())
assert result.agrees.all()
