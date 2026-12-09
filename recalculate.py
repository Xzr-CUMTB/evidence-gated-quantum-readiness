"""Recalculate the revision tables from development-only intermediate data."""

from pathlib import Path
import argparse, itertools, time, json, platform
import pandas as pd
import numpy as np
from scipy.stats import kendalltau, chi2
from sklearn.metrics import average_precision_score, log_loss

I = Path(__file__).resolve().parent / "inputs"
p = argparse.ArgumentParser()
p.add_argument("--output", type=Path, required=True)
O = p.parse_args().output
O.mkdir(parents=True, exist_ok=True)


def read(name):
    return pd.read_csv(I / name)


def par(name):
    return pd.read_parquet(I / name, engine="fastparquet")


def save(name, df):
    df.to_csv(O / (name + ".csv"), index=False)


def foldmap(glob):
    frames = pd.concat([pd.read_csv(path) for path in I.glob(glob)])
    test = frames[frames.split == "test"].set_index("experiment_id")
    assert test.index.is_unique
    return test.fold


man = read("MENDELEY_V2_DEVELOPMENT_MANIFEST.csv")
old = read("mendeley_event_labels.csv")
crt = read("CRT_COHORT_ASSIGNMENT.csv")
eligible = read("LABEL_ELIGIBILITY_TABLE.csv")
df = (
    man[
        [
            "experiment_id",
            "source_file",
            "development_analysis_included",
            "parse_status",
            "parse_reason",
            "sampling_interval",
        ]
    ]
    .merge(
        old[["experiment_id", "rule", "event_observed", "event_time_s", "censor_time_s"]],
        how="left",
        validate="one_to_one",
    )
    .merge(crt.iloc[:, :5], how="left", validate="one_to_one")
    .merge(
        eligible[["experiment_id", "reason_not_eligible", "temperature_duration_s"]],
        how="left",
        validate="one_to_one",
    )
    .merge(read("observed_intervals.csv"), how="left", validate="one_to_one")
)
df.source_file = df.source_file.map(lambda v: Path(str(v).replace("\\", "/")).name)
df["T1_v1_outer_fold"] = df.experiment_id.map(foldmap("mendeley_fold_*.csv"))
df["T1_CRT_outer_fold"] = df.experiment_id.map(foldmap("fold_*.csv"))
nested = read("NESTED_GROUPED_SPLITS.csv")
test = nested[nested.split == "outer_test"].set_index("experiment_id")
assert test.index.is_unique
df["T2_controller_outer_fold"] = df.experiment_id.map(test.outer_fold)
assert df.source_file.is_unique and df.experiment_id.is_unique
co = df[df.development_analysis_included]
assert len(co) == 225 and set(co.experiment_id) == set(
    df.loc[df.T1_v1_outer_fold.notna(), "experiment_id"]
)
assert (
    (co.CRT_status != "UNOBSERVABLE") == co.T1_CRT_outer_fold.notna()
).all() and co.T1_CRT_outer_fold.notna().equals(co.T2_controller_outer_fold.notna())
x = read("post_parse_exclusions.csv").set_index("experiment_id")
df["v1_exclusion_reason"] = df.experiment_id.map(x.reason_for_model_exclusion).fillna(
    df.parse_reason
)
a = read("STEP5A_EXPERIMENT_SPLITS.csv").query("split=='test'").set_index("experiment_id")
assert a.index.is_unique
df["T2_feature_outer_fold"] = df.experiment_id.map(a.fold)
df["analysis_disposition"] = np.select(
    [~df.development_analysis_included, df.CRT_status.eq("UNOBSERVABLE")],
    ["outside original model cohort", "v1 only; no observable CRT"],
    "v1 and observable CRT analyses",
)
save("S1_experiment_crosswalk", df)
save("S1_endpoint_counts", pd.crosstab(co.event_observed, co.CRT_status).reset_index())
pr = par("all_predictions.parquet")
assert (pr.experiment_id.map(foldmap("fold_*.csv")) == pr.fold).all()
rows = []
for key, a in pr.groupby(["model", "seed", "horizon_s"]):
    rows.append(
        [
            *key,
            average_precision_score(a.y, a.risk),
            log_loss(a.y, np.c_[1 - a.risk, a.risk], labels=[0, 1]),
        ]
    )
metrics = pd.DataFrame(rows, columns=["model", "seed", "horizon_s", "AUPRC", "NLL"])
ref = read("pooled_oof_metrics.csv")
chk = metrics.merge(ref, on=["model", "seed", "horizon_s"], validate="one_to_one")
assert np.allclose(chk[["AUPRC_x", "NLL_x"]], chk[["AUPRC_y", "NLL_y"]], atol=1e-6)
save("S2_T1_metrics", metrics)
save(
    "S2_T1_model_means",
    metrics.groupby(["model", "seed"])[["AUPRC", "NLL"]]
    .mean()
    .groupby("model")
    .mean()
    .reset_index(),
)
folds = read("fold_metrics.csv")
limits = read("caph_crt_by_model_seed.csv")
rows = []
for (m, s), a in folds.groupby(["model", "seed"]):
    b = a.groupby("horizon_s")[["Sensitivity", "FAH", "ECE"]].mean()
    r = limits[(limits.model == m) & (limits.seed == s)].iloc[0]
    latency_ms = (
        json.loads((I.parent / "expected/T1_trained_latency.json").read_text())["p95_ms"]
        if m == "CA-MQRC-FP"
        else r.batch1_p95_latency_ms
    )

    def caph(se, fa, ece):
        return max(
            b.index[
                (b.Sensitivity >= se) & (b.FAH <= fa) & (b.ECE <= ece) & (latency_ms <= 100)
            ],
            default=0,
        )

    rows.append([m, s, caph(0.8, 0.1, 0.1), caph(0.9, 0.05, 0.05)])
    assert rows[-1][2] == r.CAPH_CRT_point_s and rows[-1][3] == r.CAPH_CRT_strict_s
save("S2_T1_CAPH", pd.DataFrame(rows, columns=["model", "seed", "point_s", "strict_s"]))
out = par("experiment_level_oof_outcomes.parquet")
assert (out.experiment_id.map(test.outer_fold) == out.outer_fold).all()
rows = []
for key, a in out.groupby(["controller", "family", "seed", "block_s"], dropna=False):
    assert len(a) == a.experiment_id.nunique() == 165
    ev = a[a.CRT_status.eq("EVENT")]
    n = a.false_alarm_episodes.sum()
    h = a.safe_monitoring_h.sum()
    rows.append(
        [
            *key,
            len(ev),
            int(ev.detected.sum()),
            ev.detected.mean(),
            n,
            h,
            n / h,
            chi2.ppf(0.95, 2 * (n + 1)) / (2 * h),
        ]
    )
save(
    "S2_T2_controllers",
    pd.DataFrame(
        rows,
        columns=[
            "controller",
            "family",
            "seed",
            "block_s",
            "events",
            "detected",
            "sensitivity",
            "false_episodes",
            "safe_hours",
            "FAH",
            "UCB95",
        ],
    ),
)
mat = par("INTERVENTION_MCS_MATRIX.parquet").set_index("intervention_id")
assert mat.shape == (12, 139) and mat.isin([0, 1]).all().all()
t = time.perf_counter()
r = []
for k in range(13):
    scores = [
        int(mat.to_numpy()[list(sub), :].any(axis=0).sum()) if sub else 0
        for sub in itertools.combinations(range(12), k)
    ]
    r.append([k, len(scores), max(scores), scores.count(max(scores))])
elapsed = time.perf_counter() - t
res = pd.DataFrame(
    r, columns=["K", "subsets", "maximum_blocked_MCS", "number_of_optimal_sets"]
)
ref = read("SINGLE_PACK_K_FRONTIER.csv")
assert res.iloc[:, 2:].equals(ref[res.columns[2:]]) and res.subsets.sum() == 4096
save("S3_T5_exact", res)
snap = read("SNAPSHOT_DESCRIPTIVE_FEATURES.csv")
rows = []
for feature in [
    "elapsed_minutes",
    "horizontal_rms",
    "horizontal_rms_change_ratio",
    "horizontal_last",
    "horizontal_kurtosis_pearson",
    "horizontal_max_abs",
    "horizontal_spectral_energy_parseval",
]:
    groups = list(snap.groupby("bearing_id"))
    taus = np.array(
        [
            kendalltau(x[feature], x.elapsed_minutes, nan_policy="omit").statistic
            for _, x in groups
        ]
    )
    for j, (bearing, x) in enumerate(groups):
        sign = 1 if np.nanmedian(np.delete(taus, j)) >= 0 else -1
        rows.append(
            [
                bearing,
                len(x),
                len(x) * (len(x) - 1) // 2,
                feature,
                sign,
                (1 + sign * taus[j]) / 2,
            ]
        )
save(
    "S4_T7_within_bearing",
    pd.DataFrame(
        rows,
        columns=[
            "bearing",
            "snapshots",
            "unordered_pairs",
            "feature",
            "training_direction",
            "within_bearing_score",
        ],
    ),
)
# A common-age comparison at first acquisition; risk scores are raw ages, in minutes.
ages = snap.groupby("bearing_id").elapsed_minutes.agg(["min", "max"])
assert ages["min"].nunique() == 1
pairs = [
    (a, b, int(ages.loc[a, "max"] - ages.loc[b, "max"]))
    for a, b in itertools.combinations(ages.index, 2)
]
save(
    "S4_T7_common_age",
    pd.DataFrame(
        [[a, b, d, 0.5 if d else np.nan] for a, b, d in pairs],
        columns=[
            "bearing_A",
            "bearing_B",
            "remaining_duration_difference_min",
            "age_score_concordance",
        ],
    ),
)
orig = read("FINAL_READINESS_GATE_MATRIX.csv")
gates = [f"G{i}" for i in range(7)]
paths = []
changes = {
    "T3": (
        3,
        "NOT_ESTIMABLE",
        "No validated experimental graph for a source-faithful encoding",
    ),
    "T5": (2, "FAIL", "Exact solution of nominal instance"),
    "T7": (
        1,
        "NOT_ESTIMABLE",
        "Within-bearing ordering does not estimate held-out survival discrimination",
    ),
}
for r in orig.itertuples():
    states = [getattr(r, g) for g in gates]
    if r.task_id in changes:
        i, s, why = changes[r.task_id]
        states[i:] = [s] + ["NOT_REACHED"] * (6 - i)
    else:
        why = r.failure_reason
    stop = next(i for i, v in enumerate(states) if v != "PASS")
    assert states[stop] in ["FAIL", "NOT_ESTIMABLE"] and states[stop + 1 :] == [
        "NOT_REACHED"
    ] * (6 - stop)
    paths.append([r.task_id, *states, stop - 1, gates[stop], why])
g = pd.DataFrame(paths, columns=["task_id", *gates, "QRD", "first_stop", "basis"])
save("S5_gate_paths", g)
save(
    "S5_gate_counts",
    pd.DataFrame({col: g[col].value_counts() for col in gates})
    .fillna(0)
    .astype(int)
    .rename_axis("state")
    .reset_index(),
)
bench = read("CLASSICAL_OTS_BENCHMARK.csv")
enc = read("S3_MONOLITHIC_QUBO_AUDIT.csv")
primary = enc[enc.instance_role == "CLASSICALLY_CHALLENGING_PRIMARY"].copy()
ratio = primary.total_logical_qubits / primary.native_binary_decisions
assert np.allclose(ratio, primary.logical_native_ratio)
save(
    "S6_R1_breakpoints",
    primary[
        [
            "instance_id",
            "precision_bits",
            "total_logical_qubits",
            "native_binary_decisions",
            "logical_native_ratio",
            "R1_fidelity_status",
        ]
    ],
)
save(
    "S6_R2_recourse",
    read("S3_HYBRID_ORACLE_AUDIT.csv").query(
        "instance_role=='CLASSICALLY_CHALLENGING_PRIMARY'"
    )[
        [
            "instance_id",
            "decision_qubits",
            "fixed_topology_subproblem_samples",
            "median_classical_subproblem_runtime_seconds",
            "p90_classical_subproblem_runtime_seconds",
            "classical_recourse_variables",
            "classical_recourse_constraints",
        ]
    ],
)
t1_caph = pd.read_csv(O / "S2_T1_CAPH.csv").query("model=='CA-MQRC-FP'").strict_s.max()
t2 = pd.read_csv(O / "S2_T2_controllers.csv").query("family=='Q3_REUPLOAD_PQF'")
assert len(t2) > 0
s4_protocol = json.loads(
    (I.parent / "configs/readiness_gates/threshold_sensitivity_protocol.json").read_text(
        "utf-8-sig"
    )
)
rts = s4_protocol["structural_no_continuous_grid"]["T8_G1_RTS"]
rows = []
for r in read("THRESHOLD_SENSITIVITY.csv").itertuples():
    task = r.task_id
    value = r.observed_value
    th = r.counterfactual_threshold
    scope = "primary numeric grid"
    state = "FAIL"
    stat = ""
    if task in ("T3", "T5", "T7"):
        scope = "diagnostic only"
        state = "NOT_APPLICABLE"
    elif task == "T8":
        scope = "structural check only"
        supported = (
            rts["observed_discrete_action_cases"] >= rts["required_discrete_action_cases"]
            and rts["observed_multi_action_cases"] >= rts["required_multi_action_cases"]
        )
        state = "PASS" if supported else "FAIL"
    elif task == "T9" and r.gate == "G2":
        hit = bench[
            (bench.median_warm_end_to_end_seconds >= float(th))
            | ((bench.timeout_repeats > 0) & (bench.relative_mip_gap_max > 0.005))
            | (bench.unresolved_repeats > 0)
        ]
        state = (
            "PASS"
            if len(hit) >= 2
            and hit.case_family.nunique() >= 2
            and hit.size_class.isin(["MEDIUM", "LARGE"]).any()
            else "FAIL"
        )
        stat = f"{len(hit)} instances / {hit.case_family.nunique()} families"
    elif task == "T9":
        state = "FAIL" if (ratio > float(th)).all() else "REQUIRES_FIDELITY"
    elif task in ("T4", "T6"):
        state = "FAIL" if float(value) < float(th) else "PASS"
    elif task == "T1":
        state = "PASS" if t1_caph > 0 and t1_caph >= float(th) else "FAIL"
    elif task == "T2":
        min_sensitivity = float(th) if r.metric == "minimum_sensitivity" else 0.20
        max_fah = float(th) if r.metric == "maximum_FAH_UCB95" else 0.10
        feasible = (t2.sensitivity >= min_sensitivity) & (t2.UCB95 <= max_fah)
        state = "PASS" if feasible.any() else "FAIL"
    rows.append([task, r.gate, r.metric, value, th, scope, state, stat])
grid = pd.DataFrame(
    rows,
    columns=[
        "task_id",
        "gate",
        "metric",
        "archived_observation",
        "threshold",
        "scope",
        "recomputed_gate_state",
        "count",
    ],
)
save("S7_grid", grid)
primary_tasks = grid.query("scope=='primary numeric grid'").task_id.unique().tolist()
assert len(primary_tasks) == 5
assert all(
    g.set_index("task_id").loc[r.task_id, r.gate] == r.recomputed_gate_state
    for r in grid.query("scope=='primary numeric grid'").itertuples()
)
(O / "run.json").write_text(
    json.dumps(
        dict(
            python=platform.python_version(),
            platform=platform.platform(),
            processor=platform.processor(),
            T5_enumeration_seconds=elapsed,
            common_age_comparable=sum(d != 0 for _, _, d in pairs),
            primary_grid_tasks=primary_tasks,
        ),
        indent=2,
    )
)
