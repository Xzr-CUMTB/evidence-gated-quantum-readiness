from __future__ import annotations

import numpy as np


def selected_rule_times(
    t: np.ndarray,
    temp: np.ndarray,
    dtemp: np.ndarray,
    threshold_scale: float = 1.0,
    persistence_scale: float = 1.0,
    future_window_s: float = 5.0,
) -> dict[str, float | None]:
    """Recompute only P1_K6 and C1 from immutable cached diagnostics."""
    n = min(len(t), max(5, int(round(0.2 * len(t)))))
    base = dtemp[:n]
    med = float(np.nanmedian(base))
    mad = float(np.nanmedian(np.abs(base - med)))
    mad = max(mad, 1e-9)

    def sustained(mask: np.ndarray) -> int | None:
        starts = np.flatnonzero(mask & np.r_[True, ~mask[:-1]])
        ends = np.flatnonzero(mask & np.r_[~mask[1:], True])
        for start, end in zip(starts, ends):
            if t[end] - t[start] >= persistence_scale:
                return int(start)
        return None

    ip = sustained(dtemp > med + 6 * threshold_scale * mad)
    p = float(t[ip]) if ip is not None else None
    c = None
    mask = dtemp > max(0.5 * threshold_scale, med + 8 * threshold_scale * mad)
    starts = np.flatnonzero(mask & np.r_[True, ~mask[:-1]])
    ends = np.flatnonzero(mask & np.r_[~mask[1:], True])
    for start, end in zip(starts, ends):
        if t[end] - t[start] < persistence_scale:
            continue
        j = int(np.searchsorted(t, t[start] + future_window_s, side="left"))
        if j < len(t) and temp[j] - temp[start] >= 10:
            c = float(t[start])
            break
    return {"P1_K6": p, "C1_DERIVATIVE_FUTURE_RISE": c}
