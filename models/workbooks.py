from __future__ import annotations

import re

from pathlib import Path

from typing import Any

import numpy as np

import pandas as pd


def norm(value: Any) -> str:
    text = "" if value is None else str(value)
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def preceding_time(headers: list[str], sensor_idx: int) -> int | None:
    times = [i for i, h in enumerate(headers) if "time" in norm(h)]
    before = [i for i in times if i <= sensor_idx]
    return max(before) if before else (times[0] if times else None)


def numeric(series: pd.Series) -> np.ndarray:
    return pd.to_numeric(series, errors="coerce").to_numpy(float)


def aligned_sensor(
    raw: pd.DataFrame,
    headers: list[str],
    indices: list[int],
    target_t: np.ndarray,
    prefer: str | None = None,
    combine_max: bool = False,
) -> tuple[np.ndarray, str]:
    usable: list[tuple[float, np.ndarray, str]] = []
    for idx in indices:
        ti = preceding_time(headers, idx)
        if ti is None:
            continue
        t, y = numeric(raw.iloc[1:, ti]), numeric(raw.iloc[1:, idx])
        keep = np.isfinite(t) & np.isfinite(y)
        if keep.sum() < 3:
            continue
        t, y = t[keep], y[keep]
        order = np.argsort(t, kind="stable")
        t, y = t[order], y[order]
        unique = np.r_[True, np.diff(t) > 0]
        t, y = t[unique], y[unique]
        interp = np.interp(target_t, t, y, left=np.nan, right=np.nan)
        score = float(np.nanpercentile(y, 95) - np.nanpercentile(y, 5))
        if prefer and prefer in norm(headers[idx]):
            score += 1e9
        usable.append((score, interp, headers[idx]))
    if not usable:
        return np.full_like(target_t, np.nan), ""
    if combine_max:
        stack = np.vstack([x[1] for x in usable])
        with np.errstate(all="ignore"):
            return np.nanmax(stack, axis=0), ";".join(x[2] for x in usable)
    chosen = max(usable, key=lambda x: x[0])
    return chosen[1], chosen[2]


def parse_workbook(path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    raw = pd.read_excel(path, header=None, engine="openpyxl")
    if raw.empty or len(raw) < 3:
        raise ValueError("empty workbook")
    headers = [str(x) if pd.notna(x) else f"unnamed_{i}" for i, x in enumerate(raw.iloc[0])]
    norms = [norm(x) for x in headers]
    inferred_generic = False
    if len(headers) >= 3 and all(norms[i].startswith("column") for i in range(3)):
        headers[:3] = ["Time (s) [inferred]", "Force [inferred]", "Voltage [inferred]"]
        inferred_generic = True
    norms = [norm(x) for x in headers]
    time_idx = [i for i, h in enumerate(norms) if "time" in h]
    temp_idx = [
        i
        for i, h in enumerate(norms)
        if h.startswith("tc") or "temperature" in h or h.startswith("temp")
    ]
    volt_idx = [i for i, h in enumerate(norms) if "volt" in h]
    force_idx = [i for i, h in enumerate(norms) if "force" in h or "load" in h]
    stroke_idx = [i for i, h in enumerate(norms) if "stroke" in h or "displacement" in h]
    if not time_idx:
        raise KeyError("no time column")
    if not temp_idx and not (volt_idx or force_idx or stroke_idx):
        raise KeyError("no usable signal")
    anchor_sensor = temp_idx[0] if temp_idx else (volt_idx or force_idx or stroke_idx)[0]
    anchor_time = preceding_time(headers, anchor_sensor)
    if anchor_time is None:
        raise KeyError("no anchor time")
    target_t = numeric(raw.iloc[1:, anchor_time])
    target_y = numeric(raw.iloc[1:, anchor_sensor])
    keep = np.isfinite(target_t) & np.isfinite(target_y)
    target_t = np.unique(np.sort(target_t[keep]))
    if len(target_t) < 3:
        raise KeyError("no valid time")
    temperature, temp_source = aligned_sensor(
        raw, headers, temp_idx, target_t, combine_max=True
    )
    voltage, volt_source = aligned_sensor(
        raw, headers, volt_idx, target_t, prefer="cellvoltage"
    )
    force, force_source = aligned_sensor(raw, headers, force_idx, target_t, prefer="forcen")
    stroke, stroke_source = aligned_sensor(raw, headers, stroke_idx, target_t)
    frame = (
        pd.DataFrame(
            {
                "time_s": target_t,
                "temperature_c": temperature,
                "voltage_v": voltage,
                "force": force,
                "stroke": stroke,
            }
        )
        .sort_values("time_s")
        .drop_duplicates("time_s", keep="last")
    )
    dt = float(np.nanmedian(np.diff(frame.time_s)))
    details = {
        "headers": " | ".join(headers),
        "inferred_generic": inferred_generic,
        "time_source": headers[anchor_time],
        "temperature_source": temp_source,
        "voltage_source": volt_source,
        "force_source": force_source,
        "stroke_source": stroke_source,
        "rows": len(frame),
        "duration": float(frame.time_s.iloc[-1] - frame.time_s.iloc[0]),
        "sampling_interval": dt,
        "time_available": True,
        "temperature_available": int(np.isfinite(temperature).sum()) >= 7,
        "voltage_available": int(np.isfinite(voltage).sum()) >= 7,
        "force_available": int(np.isfinite(force).sum()) >= 7,
        "stroke_available": int(np.isfinite(stroke).sum()) >= 7,
    }
    return frame, details


def _interp(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    good = np.isfinite(values)
    if good.sum() < 2:
        return np.full_like(values, np.nan)
    x = np.arange(len(values))
    return np.interp(x, x[good], values[good])
