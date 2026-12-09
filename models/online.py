from __future__ import annotations

import math

from dataclasses import dataclass

from pathlib import Path

from typing import Any

import numpy as np

import pandas as pd

import torch

ROOT = Path(__file__).resolve().parent

RESULTS = ROOT / "results" / "step5a"

HORIZONS = (5, 10, 20, 30, 60, 120)

SAMPLE_HZ = 2.0

PERSISTENCE_S = 2.0

RESET_S = 2.0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EPS = 1e-9


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


@dataclass
class Trace:
    experiment_id: str
    status: str
    event_time_s: float | None
    trace_end_s: float
    chemistry: str
    soc: float
    severity: float
    grid_s: np.ndarray
    states: np.ndarray
    source_index: np.ndarray


Q1_SCALES = ((math.pi / 2, math.pi / 3), (math.pi / 4, 2 * math.pi / 3))

Q2_SCALES = ((math.pi / 3, math.pi / 5, 0.65), (math.pi / 5, math.pi / 2, 0.35))

Q3_SCALES = (
    (math.pi / 2, math.pi / 4),
    (math.pi / 3, math.pi / 5),
    (math.pi / 6, math.pi / 2),
)

RING_EDGES = tuple((i, (i + 1) % 8) for i in range(8))

LONG_EDGES = ((0, 4), (1, 5), (2, 6), (3, 7))


def wire_bit(wire: int) -> int:
    # PennyLane default.qubit uses wire 0 as the most-significant computational bit.
    return 7 - wire


_PAIR_CACHE: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}


def index_pairs(wire: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    key = (wire, str(device))
    if key not in _PAIR_CACHE:
        idx = torch.arange(256, device=device)
        mask = 1 << wire_bit(wire)
        i0 = idx[(idx & mask) == 0]
        _PAIR_CACHE[key] = (i0, i0 | mask)
    return _PAIR_CACHE[key]


def apply_ry(state: torch.Tensor, theta: torch.Tensor, wire: int) -> None:
    i0, i1 = index_pairs(wire, state.device)
    a0, a1 = state[:, i0].clone(), state[:, i1].clone()
    c, s = torch.cos(theta / 2)[:, None], torch.sin(theta / 2)[:, None]
    state[:, i0] = c * a0 - s * a1
    state[:, i1] = s * a0 + c * a1


def apply_rz(state: torch.Tensor, theta: torch.Tensor, wire: int) -> None:
    i0, i1 = index_pairs(wire, state.device)
    state[:, i0] *= torch.exp(torch.complex(torch.zeros_like(theta), -theta / 2))[:, None]
    state[:, i1] *= torch.exp(torch.complex(torch.zeros_like(theta), theta / 2))[:, None]


def apply_cz(state: torch.Tensor, a: int, b: int) -> None:
    idx = torch.arange(256, device=state.device)
    mask = ((idx & (1 << wire_bit(a))) != 0) & ((idx & (1 << wire_bit(b))) != 0)
    state[:, mask] *= -1


def apply_zz(state: torch.Tensor, theta: torch.Tensor, a: int, b: int) -> None:
    idx = torch.arange(256, device=state.device)
    ba = (idx & (1 << wire_bit(a))) != 0
    bb = (idx & (1 << wire_bit(b))) != 0
    same = ba == bb
    minus = torch.exp(torch.complex(torch.zeros_like(theta), -theta / 2))[:, None]
    plus = torch.exp(torch.complex(torch.zeros_like(theta), theta / 2))[:, None]
    state[:, same] *= minus
    state[:, ~same] *= plus


def quantum_observables(state: torch.Tensor) -> torch.Tensor:
    probs = state.real.square() + state.imag.square()
    z_features, x_features = [], []
    idx = torch.arange(256, device=state.device)
    for q in range(8):
        bit = (idx & (1 << wire_bit(q))) != 0
        sign = torch.where(
            bit,
            -torch.ones_like(idx, dtype=probs.dtype),
            torch.ones_like(idx, dtype=probs.dtype),
        )
        z_features.append((probs * sign).sum(dim=1))
        i0, i1 = index_pairs(q, state.device)
        x_features.append(2 * (state[:, i0].conj() * state[:, i1]).real.sum(dim=1))
    zz_features = []
    for a, b in RING_EDGES:
        ba = (idx & (1 << wire_bit(a))) != 0
        bb = (idx & (1 << wire_bit(b))) != 0
        sign = torch.where(
            ba == bb,
            torch.ones_like(idx, dtype=probs.dtype),
            -torch.ones_like(idx, dtype=probs.dtype),
        )
        zz_features.append((probs * sign).sum(dim=1))
    return torch.stack(z_features + x_features + zz_features, dim=1)


@torch.inference_mode()
def quantum_project(
    x: np.ndarray, family: str, batch_size: int = 4096, device: torch.device = DEVICE
) -> np.ndarray:
    outputs = []
    for start in range(0, len(x), batch_size):
        xb = torch.as_tensor(
            x[start : start + batch_size], dtype=torch.float32, device=device
        )
        state = torch.zeros((len(xb), 256), dtype=torch.complex64, device=device)
        state[:, 0] = 1
        if family == "Q1_HE_PQF":
            for layer, (ay, az) in enumerate(Q1_SCALES):
                for q in range(8):
                    apply_ry(state, ay * xb[:, q], q)
                    apply_rz(state, az * xb[:, q], q)
                for a, b in RING_EDGES if layer == 0 else LONG_EDGES:
                    apply_cz(state, a, b)
        elif family == "Q2_ZZ_PQF":
            for layer, (ay, az, gamma) in enumerate(Q2_SCALES):
                for q in range(8):
                    apply_ry(state, ay * xb[:, q], q)
                    apply_rz(state, az * xb[:, q], q)
                for a, b in RING_EDGES if layer == 0 else LONG_EDGES:
                    theta = gamma * torch.tanh(xb[:, a]) * torch.tanh(xb[:, b])
                    apply_zz(state, theta, a, b)
        elif family == "Q3_REUPLOAD_PQF":
            for layer, (ay, az) in enumerate(Q3_SCALES):
                for q in range(8):
                    apply_ry(state, ay * xb[:, q], q)
                    apply_rz(state, az * xb[:, q], q)
                for a, b in RING_EDGES if layer in (0, 2) else LONG_EDGES:
                    apply_cz(state, a, b)
        else:
            raise KeyError(family)
        outputs.append(quantum_observables(state).cpu().numpy().astype(np.float32))
    return np.concatenate(outputs)


def pennylane_reference(x: np.ndarray, family: str) -> np.ndarray:
    import pennylane as qml

    dev = qml.device("default.qubit", wires=8, shots=None)

    @qml.qnode(dev)
    def circuit(v: np.ndarray):
        if family == "Q1_HE_PQF":
            for layer, (ay, az) in enumerate(Q1_SCALES):
                for q in range(8):
                    qml.RY(ay * v[q], wires=q)
                    qml.RZ(az * v[q], wires=q)
                for a, b in RING_EDGES if layer == 0 else LONG_EDGES:
                    qml.CZ(wires=[a, b])
        elif family == "Q2_ZZ_PQF":
            for layer, (ay, az, gamma) in enumerate(Q2_SCALES):
                for q in range(8):
                    qml.RY(ay * v[q], wires=q)
                    qml.RZ(az * v[q], wires=q)
                for a, b in RING_EDGES if layer == 0 else LONG_EDGES:
                    qml.IsingZZ(gamma * np.tanh(v[a]) * np.tanh(v[b]), wires=[a, b])
        elif family == "Q3_REUPLOAD_PQF":
            for layer, (ay, az) in enumerate(Q3_SCALES):
                for q in range(8):
                    qml.RY(ay * v[q], wires=q)
                    qml.RZ(az * v[q], wires=q)
                for a, b in RING_EDGES if layer in (0, 2) else LONG_EDGES:
                    qml.CZ(wires=[a, b])
        obs = [qml.PauliZ(q) for q in range(8)] + [qml.PauliX(q) for q in range(8)]
        obs += [qml.PauliZ(a) @ qml.PauliZ(b) for a, b in RING_EDGES]
        return [qml.expval(o) for o in obs]

    return np.asarray([circuit(v) for v in x], dtype=np.float64)


def validate_quantum_backend() -> list[dict[str, Any]]:
    rng = np.random.default_rng(20260817)
    x = rng.normal(size=(100, 8)).clip(-4, 4).astype(np.float32)
    rows = []
    for family in ("Q1_HE_PQF", "Q2_ZZ_PQF", "Q3_REUPLOAD_PQF"):
        custom = quantum_project(x, family, batch_size=100).astype(float)
        reference = pennylane_reference(x, family)
        errors = np.abs(custom - reference)
        rows.append(
            {
                "family": family,
                "n_states": 100,
                "n_observables": 24,
                "max_abs_error": float(errors.max()),
                "mean_abs_error": float(errors.mean()),
                "max_requirement": 1e-5,
                "mean_requirement": 1e-6,
                "passed": bool(errors.max() < 1e-5 and errors.mean() < 1e-6),
                "custom_backend": f"PyTorch batched statevector {DEVICE}",
                "reference_backend": "PennyLane default.qubit",
            }
        )
    write_csv(RESULTS / "quantum_backend_validation.csv", rows)
    if not all(r["passed"] for r in rows):
        raise RuntimeError(f"quantum backend validation failed: {rows}")
    return rows


def alarm_episodes(
    score: np.ndarray, threshold: float, hz: float = SAMPLE_HZ
) -> list[tuple[int, int]]:
    persistence_n = max(1, int(round(PERSISTENCE_S * hz)))
    reset_n = max(1, int(round(RESET_S * hz)))
    reset_threshold = 0.5 * threshold
    on = False
    above = 0
    below = 0
    start = -1
    episodes: list[tuple[int, int]] = []
    for i, value in enumerate(score):
        if not np.isfinite(value):
            continue
        if not on:
            above = above + 1 if value >= threshold else 0
            if above >= persistence_n:
                start = i - persistence_n + 1
                on = True
                below = 0
                above = 0
        else:
            below = below + 1 if value <= reset_threshold else 0
            if below >= reset_n:
                end = i - reset_n + 1
                episodes.append((start, end))
                on = False
                above = 0
                below = 0
    if on:
        episodes.append((start, len(score) - 1))
    return episodes


def evaluate_threshold(
    scores: dict[str, np.ndarray],
    traces: dict[str, Trace],
    ids: set[str],
    threshold: float,
    hz: float = SAMPLE_HZ,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    false_episodes = 0
    exposure_s = 0.0
    event_rows = []
    for exp in sorted(ids):
        tr = traces[exp]
        finite = np.flatnonzero(np.isfinite(scores[exp]))
        if len(finite) == 0:
            if tr.status == "EVENT":
                event_rows.append(
                    {
                        "experiment_id": exp,
                        "detected": False,
                        "lead_s": np.nan,
                        "late": False,
                        "alarm_time_s": np.nan,
                    }
                )
            continue
        first_score_t = float(tr.grid_s[finite[0]])
        eps = alarm_episodes(scores[exp], threshold, hz)
        starts = [float(tr.grid_s[a]) for a, _ in eps]
        if tr.status == "CENSORED":
            exposure_s += max(0.0, float(tr.grid_s[-1]) - first_score_t)
            false_episodes += len(starts)
        else:
            crt = float(tr.event_time_s)
            safe_end = crt - 120.0
            exposure_s += max(0.0, min(safe_end, float(tr.grid_s[-1])) - first_score_t)
            false_episodes += sum(t < safe_end for t in starts)
            valid = [t for t in starts if safe_end <= t <= crt]
            late_times = [t for t in starts if t > crt]
            if valid:
                alarm_t = valid[0]
                detected = True
                lead = crt - alarm_t
                late = False
            elif late_times:
                alarm_t = late_times[0]
                detected = False
                lead = crt - alarm_t
                late = True
            else:
                alarm_t = np.nan
                detected = False
                lead = np.nan
                late = False
            event_rows.append(
                {
                    "experiment_id": exp,
                    "detected": detected,
                    "lead_s": lead,
                    "late": late,
                    "alarm_time_s": alarm_t,
                }
            )
    n_event = len(event_rows)
    detected_rows = [r for r in event_rows if r["detected"]]
    leads = np.asarray([r["lead_s"] for r in detected_rows], float)
    metrics = {
        "n_experiments": len(ids),
        "n_event": n_event,
        "n_detected": len(detected_rows),
        "event_sensitivity": len(detected_rows) / max(n_event, 1),
        "median_lead_s": float(np.median(leads)) if len(leads) else np.nan,
        "p25_lead_s": float(np.quantile(leads, 0.25)) if len(leads) else np.nan,
        "late_detection_fraction": sum(r["late"] for r in event_rows) / max(n_event, 1),
        "false_alarm_episodes": false_episodes,
        "false_alarm_exposure_h": exposure_s / 3600.0,
        "fah": false_episodes / max(exposure_s / 3600.0, EPS),
    }
    for h in HORIZONS:
        metrics[f"success_ge_{h}s"] = sum(
            r["detected"] and r["lead_s"] >= h for r in event_rows
        ) / max(n_event, 1)
    return metrics, event_rows
