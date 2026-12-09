from __future__ import annotations

import math

from dataclasses import dataclass

from typing import Any

import numpy as np

import pandas as pd

from scipy.stats import chi2

from sklearn.model_selection import StratifiedGroupKFold

import models.online as s

ROOT = s.ROOT

CONTROL = ROOT / "control" / "step5r"

TARGET_FAH = 0.10

ALPHA = 0.05

PRIMARY_FAMILIES = (("Q3_REUPLOAD_PQF", 0), ("Nystrom_RBF", 42), ("RFF", 42))

SECONDARY_VARIANTS = (("RFF", 123),)

HORIZONS = s.HORIZONS

BLOCK_THRESHOLDS = (
    20.0,
    50.0,
    100.0,
    200.0,
    1000.0,
    1_000_000.0,
    1_000_000_000.0,
    1_000_000_000_000.0,
    1_000_000_000_000_000.0,
)

BETTING_EPSILONS = (0.5, 0.8)


def poisson_upper_95(count: int | float, hours: float, alpha: float = ALPHA) -> float:
    """Exact one-sided Poisson rate upper confidence limit."""
    if hours <= 0:
        return math.inf
    if count < 0 or abs(count - round(count)) > 1e-9:
        raise ValueError("Poisson count must be a non-negative integer")
    return float(0.5 * chi2.ppf(1 - alpha, 2 * (int(count) + 1)) / hours)


def zero_event_resolution(hours: float) -> float:
    return -math.log(ALPHA) / hours if hours > 0 else math.inf


def create_nested_splits(
    cohort: pd.DataFrame, manifest: pd.DataFrame
) -> tuple[list[dict[str, set[str]]], list[dict[str, Any]]]:
    frame = cohort.merge(
        manifest[["experiment_id", "chemistry", "SOC", "severity"]],
        on="experiment_id",
        validate="one_to_one",
    )
    frame = frame[frame.CRT_status.isin(["EVENT", "CENSORED"])].copy().reset_index(drop=True)
    soc_bin = (
        pd.cut(
            pd.to_numeric(frame.SOC, errors="coerce"),
            [-np.inf, 20, 60, 100, np.inf],
            labels=False,
        )
        .fillna(-1)
        .astype(int)
    )
    sev_bin = (
        pd.cut(
            pd.to_numeric(frame.severity, errors="coerce"),
            [-np.inf, 2, 4, np.inf],
            labels=False,
        )
        .fillna(-1)
        .astype(int)
    )
    chem = frame.chemistry.fillna("UNKNOWN").astype(str)
    common = chem.where(chem.map(chem.value_counts()) >= 10, "OTHER")
    strata = (
        frame.CRT_status.astype(str)
        + "|"
        + common
        + "|"
        + soc_bin.astype(str)
        + "|"
        + sev_bin.astype(str)
    )
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=5007)
    folds: list[dict[str, set[str]]] = []
    rows: list[dict[str, Any]] = []
    for fold, (train_idx, test_idx) in enumerate(
        outer.split(np.zeros((len(frame), 1)), strata, frame.experiment_id)
    ):
        train, test = frame.iloc[train_idx].copy(), frame.iloc[test_idx].copy()
        inner_strata = (
            train.CRT_status.astype(str) + "|" + train.chemistry.fillna("UNKNOWN").astype(str)
        )
        inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=5100 + fold)
        inner_assignment: dict[str, int] = {}
        for inner_fold, (_, inner_val) in enumerate(
            inner.split(np.zeros((len(train), 1)), inner_strata, train.experiment_id)
        ):
            for exp in train.iloc[inner_val].experiment_id.astype(str):
                inner_assignment[exp] = inner_fold
        train_ids, test_ids = set(train.experiment_id.astype(str)), set(
            test.experiment_id.astype(str)
        )
        assert (
            not train_ids & test_ids
            and len(train_ids | test_ids) == 165
            and len(inner_assignment) == len(train_ids)
        )
        folds.append(
            {"train": train_ids, "test": test_ids, "inner_assignment": inner_assignment}
        )
        for _, r in frame.iterrows():
            exp = str(r.experiment_id)
            split = "outer_test" if exp in test_ids else "outer_train"
            rows.append(
                {
                    "outer_fold": fold,
                    "split": split,
                    "inner_fold": "" if split == "outer_test" else inner_assignment[exp],
                    "experiment_id": exp,
                    "CRT_status": r.CRT_status,
                    "chemistry": r.chemistry,
                    "SOC": r.SOC,
                    "severity": r.severity,
                }
            )
    pd.DataFrame(rows).to_csv(
        CONTROL / "NESTED_GROUPED_SPLITS.csv", index=False, encoding="utf-8-sig"
    )
    return folds, rows


def load_frozen_score_streams() -> (
    tuple[dict[tuple[str, int], dict[str, np.ndarray]], dict[str, s.Trace]]
):
    path = ROOT / "results" / "step5a" / "all_online_scores.parquet"
    cols = [
        "fold",
        "family",
        "seed",
        "experiment_id",
        "CRT_status",
        "time_s",
        "event_time_s",
        "online_change_score",
        "reference_s",
        "recent_s",
    ]
    frame = pd.read_parquet(path, columns=cols)
    wanted = set(PRIMARY_FAMILIES + SECONDARY_VARIANTS)
    frame = frame[
        [
            tuple(x) in wanted
            for x in frame[["family", "seed"]].itertuples(index=False, name=None)
        ]
    ].copy()
    if not ((frame.reference_s == 10).all() and (frame.recent_s == 5).all()):
        raise RuntimeError("STEP5A frozen score reference/window mismatch")
    streams: dict[tuple[str, int], dict[str, np.ndarray]] = {v: {} for v in wanted}
    traces: dict[str, s.Trace] = {}
    for (family, seed, exp), d in frame.groupby(
        ["family", "seed", "experiment_id"], sort=False
    ):
        d = d.sort_values("time_s")
        streams[(family, int(seed))][str(exp)] = d.online_change_score.to_numpy(np.float32)
        if str(exp) not in traces:
            status = str(d.CRT_status.iloc[0])
            event_raw = float(d.event_time_s.iloc[0])
            event = event_raw if np.isfinite(event_raw) else None
            grid = d.time_s.to_numpy(np.float32)
            traces[str(exp)] = s.Trace(
                str(exp),
                status,
                event,
                float(grid[-1]),
                "FROZEN",
                -1,
                -1,
                grid,
                np.empty((len(grid), 0), np.float32),
                np.arange(len(grid), dtype=np.int32),
            )
    for variant, mapping in streams.items():
        if len(mapping) != 165:
            raise RuntimeError(
                f"frozen held-out streams incomplete: {variant} {len(mapping)}"
            )
    if len(traces) != 165:
        raise RuntimeError("trace metadata incomplete")
    return streams, traces


def threshold_candidates(scores: dict[str, np.ndarray], ids: set[str]) -> np.ndarray:
    pooled = np.concatenate([scores[e][np.isfinite(scores[e])] for e in sorted(ids)])
    if len(pooled) > 300_000:
        pooled = pooled[
            np.random.default_rng(5001).choice(len(pooled), 300_000, replace=False)
        ]
    q = np.unique(
        np.r_[
            np.linspace(0.50, 0.99, 80), 0.9925, 0.995, 0.9975, 0.999, 0.9995, 0.9999, 0.99995
        ]
    )
    maximum = float(np.max(pooled))
    return np.unique(np.r_[np.quantile(pooled, q), maximum + max(1e-7, abs(maximum) * 1e-7)])


@dataclass
class ControlSelection:
    threshold: float
    metrics: dict[str, Any]
    poisson_ucb95: float
    certification_status: str
    resolution_status: str
    candidates_evaluated: int


def select_control_limit(
    scores: dict[str, np.ndarray],
    traces: dict[str, s.Trace],
    ids: set[str],
    candidates: np.ndarray | tuple[float, ...],
    hz: float = 2.0,
) -> ControlSelection:
    evaluated = []
    for threshold in candidates:
        metrics, _ = s.evaluate_threshold(scores, traces, ids, float(threshold), hz=hz)
        ucb = poisson_upper_95(
            int(metrics["false_alarm_episodes"]), float(metrics["false_alarm_exposure_h"])
        )
        evaluated.append((float(threshold), metrics, ucb))
    point = [x for x in evaluated if x[1]["fah"] <= TARGET_FAH + 1e-12]
    if not point:
        raise RuntimeError("candidate set lacks a point-controlled threshold")
    certified = [x for x in point if x[2] <= TARGET_FAH + 1e-12]

    def lead(m: dict[str, Any]) -> float:
        return float(m["median_lead_s"]) if np.isfinite(m["median_lead_s"]) else -1e12

    if certified:
        selected = max(
            certified, key=lambda x: (x[1]["event_sensitivity"], lead(x[1]), -x[0])
        )
        cert = "UCB95_CERTIFIED"
    else:
        minimum_ucb = min(x[2] for x in point)
        closest = [x for x in point if abs(x[2] - minimum_ucb) <= 1e-12]
        selected = max(closest, key=lambda x: (x[1]["event_sensitivity"], lead(x[1]), -x[0]))
        cert = "UCB_CERTIFICATION_NOT_RESOLVABLE"
    hours = float(selected[1]["false_alarm_exposure_h"])
    resolution = (
        "FAH_RESOLUTION_LIMITED"
        if zero_event_resolution(hours) > TARGET_FAH
        else "FAH_RESOLUTION_SUFFICIENT"
    )
    return ControlSelection(
        selected[0], selected[1], selected[2], cert, resolution, len(evaluated)
    )


def event_outcomes(
    fold: int,
    family: str,
    seed: int,
    controller: str,
    threshold: float,
    scores: dict[str, np.ndarray],
    traces: dict[str, s.Trace],
    ids: set[str],
    block_s: int | None = None,
) -> list[dict[str, Any]]:
    rows = []
    for exp in sorted(ids):
        tr = traces[exp]
        finite = np.flatnonzero(np.isfinite(scores[exp]))
        if not len(finite):
            continue
        episodes = s.alarm_episodes(scores[exp], threshold, hz=2.0)
        starts = [float(tr.grid_s[a]) for a, _ in episodes]
        first_score_t = float(tr.grid_s[finite[0]])
        false_n = 0
        safe_s = 0.0
        detected = False
        lead = np.nan
        late = False
        if tr.status == "CENSORED":
            false_n = len(starts)
            safe_s = max(0.0, float(tr.grid_s[-1]) - first_score_t)
        else:
            crt = float(tr.event_time_s)
            safe_end = crt - 120.0
            false_n = sum(t < safe_end for t in starts)
            safe_s = max(0.0, min(safe_end, float(tr.grid_s[-1])) - first_score_t)
            valid = [t for t in starts if safe_end <= t <= crt]
            after = [t for t in starts if t > crt]
            if valid:
                detected = True
                lead = crt - valid[0]
            elif after:
                late = True
                lead = crt - after[0]
        row = {
            "outer_fold": fold,
            "family": family,
            "seed": seed,
            "controller": controller,
            "block_s": block_s,
            "experiment_id": exp,
            "CRT_status": tr.status,
            "detected": detected,
            "lead_s": lead,
            "late": late,
            "false_alarm_episodes": false_n,
            "safe_monitoring_h": safe_s / 3600.0,
        }
        for h in HORIZONS:
            row[f"success_ge_{h}s"] = bool(tr.status == "EVENT" and detected and lead >= h)
        rows.append(row)
    return rows


def metrics_from_outcomes(rows: list[dict[str, Any]]) -> dict[str, Any]:
    d = pd.DataFrame(rows)
    events = d[d.CRT_status == "EVENT"]
    detected = events[events.detected]
    false_n = int(d.false_alarm_episodes.sum())
    hours = float(d.safe_monitoring_h.sum())
    out = {
        "n_experiments": len(d),
        "n_event": len(events),
        "n_censored": int((d.CRT_status == "CENSORED").sum()),
        "n_detected": int(events.detected.sum()),
        "sensitivity": float(events.detected.mean()) if len(events) else np.nan,
        "false_alarm_episodes": false_n,
        "safe_monitoring_h": hours,
        "FAH_point": false_n / max(hours, 1e-12),
        "FAH_Poisson_UCB95": poisson_upper_95(false_n, hours),
        "median_lead_s": float(detected.lead_s.median()) if len(detected) else np.nan,
        "p25_lead_s": float(detected.lead_s.quantile(0.25)) if len(detected) else np.nan,
        "late_detection_fraction": float(events.late.mean()) if len(events) else np.nan,
    }
    for h in HORIZONS:
        out[f"success_ge_{h}s"] = (
            float(events[f"success_ge_{h}s"].mean()) if len(events) else np.nan
        )
    return out


def block_records(
    score: np.ndarray, trace: s.Trace, block_s: int, safe_only: bool
) -> list[tuple[int, int, float]]:
    n = int(round(block_s * 2.0))
    finite = np.flatnonzero(np.isfinite(score))
    if not len(finite):
        return []
    start, stop = int(finite[0]), int(finite[-1]) + 1
    rows = []
    for a in range(start, stop, n):
        b = min(a + n, stop)
        if b - a < n:
            continue
        values = score[a:b]
        if not np.isfinite(values).all():
            continue
        if safe_only:
            if trace.status == "EVENT" and not np.all(
                trace.grid_s[a:b] < float(trace.event_time_s) - 120.0
            ):
                continue
        rows.append((a, b, float(np.max(values))))
    return rows


def safe_calibration_by_experiment(
    frozen_scores: dict[str, np.ndarray],
    traces: dict[str, s.Trace],
    train_ids: set[str],
    block_s: int,
) -> dict[str, np.ndarray]:
    return {
        exp: np.asarray(
            [r[2] for r in block_records(frozen_scores[exp], traces[exp], block_s, True)],
            dtype=np.float64,
        )
        for exp in sorted(train_ids)
    }


def conformal_e_stream(
    score: np.ndarray, trace: s.Trace, calibration: np.ndarray, block_s: int
) -> np.ndarray:
    out = np.full(len(score), np.nan, dtype=np.float32)
    records = block_records(score, trace, block_s, False)
    if not len(records) or not len(calibration):
        return out
    cal = np.sort(calibration)
    ncal = len(cal)
    log_e = 0.0
    first = records[0][0]
    out[first:] = 1.0
    for a, b, value in records:
        ge = ncal - int(np.searchsorted(cal, value, side="left"))
        p = (1.0 + ge) / (ncal + 1.0)
        bet = float(np.mean([eps * p ** (eps - 1.0) for eps in BETTING_EPSILONS]))
        log_e = max(0.0, min(30.0, log_e + math.log(max(bet, 1e-12))))
        out[a:b] = math.exp(log_e)
    return out


def inner_grouped_conformal_streams(
    frozen_scores: dict[str, np.ndarray],
    traces: dict[str, s.Trace],
    train_ids: set[str],
    block_s: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    by_exp = safe_calibration_by_experiment(frozen_scores, traces, train_ids, block_s)
    streams = {}
    for exp in sorted(train_ids):
        # Leave the entire current experiment out: calibration units remain experiment-grouped.
        arrays = [v for other, v in by_exp.items() if other != exp and len(v)]
        calibration = np.concatenate(arrays) if arrays else np.asarray([], float)
        streams[exp] = conformal_e_stream(
            frozen_scores[exp], traces[exp], calibration, block_s
        )
    return streams, by_exp


def outer_conformal_streams(
    frozen_scores: dict[str, np.ndarray],
    traces: dict[str, s.Trace],
    train_ids: set[str],
    test_ids: set[str],
    block_s: int,
) -> dict[str, np.ndarray]:
    by_exp = safe_calibration_by_experiment(frozen_scores, traces, train_ids, block_s)
    calibration = np.concatenate([v for v in by_exp.values() if len(v)])
    return {
        exp: conformal_e_stream(frozen_scores[exp], traces[exp], calibration, block_s)
        for exp in sorted(test_ids)
    }


def run_ucb_controller(
    folds: list[dict[str, Any]],
    streams: dict[tuple[str, int], dict[str, np.ndarray]],
    traces: dict[str, s.Trace],
) -> tuple[
    list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]
]:
    fold_rows, outcomes, resolution_rows, calibration_rows = [], [], [], []
    for fold, split in enumerate(folds):
        train_ids, test_ids = split["train"], split["test"]
        for family, seed in PRIMARY_FAMILIES + SECONDARY_VARIANTS:
            frozen = streams[(family, seed)]
            train_scores = {e: frozen[e] for e in train_ids}
            selection = select_control_limit(
                train_scores, traces, train_ids, threshold_candidates(train_scores, train_ids)
            )
            test_scores = {e: frozen[e] for e in test_ids}
            rows = event_outcomes(
                fold,
                family,
                seed,
                "POOLED_SAFE_UCB_CUSUM",
                selection.threshold,
                test_scores,
                traces,
                test_ids,
            )
            outcomes.extend(rows)
            outer = metrics_from_outcomes(rows)
            fold_rows.append(
                {
                    "outer_fold": fold,
                    "family": family,
                    "seed": seed,
                    "controller": "POOLED_SAFE_UCB_CUSUM",
                    "reference_s": 10,
                    "recent_s": 5,
                    "threshold": selection.threshold,
                    "inner_safe_monitoring_hours": selection.metrics[
                        "false_alarm_exposure_h"
                    ],
                    "inner_false_alarm_episodes": selection.metrics["false_alarm_episodes"],
                    "inner_FAH_point": selection.metrics["fah"],
                    "inner_FAH_Poisson_UCB95": selection.poisson_ucb95,
                    "certification_status": selection.certification_status,
                    "resolution_status": selection.resolution_status,
                    "threshold_candidates_evaluated": selection.candidates_evaluated,
                    "outer_threshold_blind": True,
                    **outer,
                }
            )
            zero_ucb = zero_event_resolution(
                float(selection.metrics["false_alarm_exposure_h"])
            )
            resolution_rows.append(
                {
                    "outer_fold": fold,
                    "family": family,
                    "seed": seed,
                    "inner_safe_monitoring_hours": selection.metrics[
                        "false_alarm_exposure_h"
                    ],
                    "zero_false_alarm_Poisson_UCB95_per_h": zero_ucb,
                    "target_FAH_per_h": TARGET_FAH,
                    "resolution_status": selection.resolution_status,
                    "certification_status": selection.certification_status,
                }
            )
            for exp in sorted(train_ids):
                calibration_rows.append(
                    {
                        "outer_fold": fold,
                        "inner_fold": split["inner_assignment"][exp],
                        "family": family,
                        "seed": seed,
                        "experiment_id": exp,
                        "role": "POOLED_INNER_OOF_CALIBRATION",
                        "outer_test": False,
                    }
                )
    return fold_rows, outcomes, resolution_rows, calibration_rows


def run_conformal_controller(
    folds: list[dict[str, Any]],
    streams: dict[tuple[str, int], dict[str, np.ndarray]],
    traces: dict[str, s.Trace],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    fold_rows, outcomes, calibration_audit = [], [], []
    for block_s in (5, 10):
        for fold, split in enumerate(folds):
            train_ids, test_ids = split["train"], split["test"]
            for family, seed in PRIMARY_FAMILIES + SECONDARY_VARIANTS:
                frozen = streams[(family, seed)]
                inner_streams, by_exp = inner_grouped_conformal_streams(
                    frozen, traces, train_ids, block_s
                )
                selection = select_control_limit(
                    inner_streams, traces, train_ids, BLOCK_THRESHOLDS
                )
                outer_streams = outer_conformal_streams(
                    frozen, traces, train_ids, test_ids, block_s
                )
                rows = event_outcomes(
                    fold,
                    family,
                    seed,
                    "BLOCK_CONFORMAL_MARTINGALE",
                    selection.threshold,
                    outer_streams,
                    traces,
                    test_ids,
                    block_s=block_s,
                )
                outcomes.extend(rows)
                outer = metrics_from_outcomes(rows)
                fold_rows.append(
                    {
                        "outer_fold": fold,
                        "family": family,
                        "seed": seed,
                        "controller": "BLOCK_CONFORMAL_MARTINGALE",
                        "block_s": block_s,
                        "betting_epsilons": ";".join(map(str, BETTING_EPSILONS)),
                        "threshold": selection.threshold,
                        "inner_safe_monitoring_hours": selection.metrics[
                            "false_alarm_exposure_h"
                        ],
                        "inner_false_alarm_episodes": selection.metrics[
                            "false_alarm_episodes"
                        ],
                        "inner_FAH_point": selection.metrics["fah"],
                        "inner_FAH_Poisson_UCB95": selection.poisson_ucb95,
                        "certification_status": selection.certification_status,
                        "resolution_status": selection.resolution_status,
                        "standard_exchangeability_assumed": False,
                        "exact_distribution_free_FAH_claimed": False,
                        "outer_threshold_blind": True,
                        **outer,
                    }
                )
                for exp, values in by_exp.items():
                    calibration_audit.append(
                        {
                            "outer_fold": fold,
                            "block_s": block_s,
                            "family": family,
                            "seed": seed,
                            "experiment_id": exp,
                            "n_safe_calibration_blocks": len(values),
                            "grouped_leave_one_experiment_out_for_inner_scoring": True,
                            "outer_test": False,
                        }
                    )
    return fold_rows, outcomes, calibration_audit


def primary_outcomes(frame: pd.DataFrame, controller: str) -> pd.DataFrame:
    d = frame[frame.controller == controller].copy()
    if controller == "BLOCK_CONFORMAL_MARTINGALE":
        d = d[d.block_s == 5]
    return d[((d.family != "RFF") | (d.seed == 42))]


def pooled_summaries(outcomes: list[dict[str, Any]], controller: str) -> list[dict[str, Any]]:
    d = primary_outcomes(pd.DataFrame(outcomes), controller)
    rows = []
    for family, group in d.groupby("family"):
        m = metrics_from_outcomes(group.to_dict("records"))
        rows.append(
            {
                "family": family,
                "controller": controller,
                "block_s": 5 if controller == "BLOCK_CONFORMAL_MARTINGALE" else None,
                "statistical_unit": "experiment",
                "development_evidence_only": True,
                **m,
            }
        )
    return rows
