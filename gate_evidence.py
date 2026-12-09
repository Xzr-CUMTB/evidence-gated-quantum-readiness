"""Build the per-cell evidence ledger using the original gate records and R1 adjudications."""

from pathlib import Path
import argparse
import pandas as pd

h = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument("--tables", type=Path, required=True)
d = p.parse_args().tables
base = pd.read_csv(h / "inputs/FINAL_READINESS_GATE_MATRIX.csv").set_index("task_id")
new = pd.read_csv(d / "S5_gate_paths.csv").set_index("task_id")
bat = pd.read_csv(h / "inputs/QUANTUM_READINESS_GATE_MATRIX.csv").fillna("")
ext = pd.read_csv(h / "inputs/S1_EXTERNAL_DOMAIN_GATE_MATRIX.csv").fillna("")
observations = {
    "T1": [
        (
            "Observable CRT and source-defined outcome",
            "105 events and 60 observable censored tests",
        ),
        (
            "Joint timing, detection, false alarm and calibration trade-off",
            "Seven horizons and four constraints",
        ),
        (
            "Strong classical controls have no actionable positive horizon",
            "Best pooled classical CAPH 0 s",
        ),
        (
            "Instantiate the selected observable map",
            "8-qubit CA-MQRC, estimated uncompiled depth 72, 24 features",
        ),
        (
            "Batch-1 simulator p95 <100 ms",
            "98.05502 ms; trained CA readout, prepared resident input to seven host risks; 200 synchronized repeats",
        ),
        (
            "Positive feasible warning horizon under all constraints",
            "CA, proxy and best classical CAPH 0 s",
        ),
    ],
    "T2": [
        (
            "Observable CRT and measurable safe exposure",
            "165 source tests, 30.5455 safe hours",
        ),
        (
            "Competing detection and false-alarm constraints",
            "Thresholds for pooled-UCB and block controllers",
        ),
        (
            "Matched classical features fall short of sensitivity 0.20 at upper FAH ≤0.10/h",
            "Nyström and RFF detected 0/105 events",
        ),
        (
            "Instantiate circuit and verify observable map",
            "All three circuits 8 wires and 24 features; maximum reference error 1.51e-6",
        ),
        ("Batch-1 simulator p95 <100 ms", "Q3 pipeline 17.420305 ms"),
        (
            "Sensitivity ≥0.20 with upper FAH ≤0.10/h",
            "0/105 events for both controllers; UCB rates 0.15531/h and 0.09807/h",
        ),
    ],
    "T3": [
        (
            "Observable propagation endpoint and run identity",
            "10 experimental runs and 38 simulations",
        ),
        (
            "Multiple nontrivial propagation orders and times",
            "Nine experimental runs with a native graph",
        ),
        (
            "Strong classical propagation model misses ordering criterion 0.75",
            "Fitted graph 0.613; empirical delay 0.646",
        ),
        (
            "Source-faithful encoding based on validated graph/intervention effects",
            "Experimental graph unvalidated; zero estimable intervention magnitudes",
        ),
    ],
    "T4": [
        (
            "Documented sensors, topology and observable trigger",
            "7 evaluable experimental runs and 38 simulations",
        ),
        (
            "Placement has supported, nontrivial warning coverage under sensor loss",
            "Best at trigger in 7/7, 36/36 and 2/2; robust target unattainable",
        ),
    ],
    "T5": [
        (
            "Supported cut-set structure and available interventions",
            "28 basic events, 12 interventions, 139 minimal cut sets",
        ),
        (
            "Intervention choice changes coverage",
            "K=1..5 optima span 68..139; complementary pairs present",
        ),
        (
            "Nominal decision requires more than exact classical methods within the tested budget",
            "4,096 subsets exhaust the task; greedy, CP-SAT and MILP give 122/139 at K=3. Historical larger-family flag is inapplicable.",
        ),
    ],
    "T6": [
        (
            "At least three admissible structures or a source-supported structural conflict",
            "One admissible structure and zero supported conflicts",
        )
    ],
    "T7": [
        (
            "Independent bearing IDs with supported recording endpoints",
            "15 run-to-failure recordings in three conditions",
        ),
        (
            "Held-out predictive discrimination from trivial elapsed time/file index below 0.95, with nontrivial signal variation",
            "1.000 is within-bearing ordering against time; at first common age all scores tie across 104 informative bearing pairs. Registered survival criterion unmeasured.",
        ),
    ],
    "T8": [
        (
            "Identifiable outage, network, action definition and limits",
            "Source network and 213 contingencies",
        ),
        (
            "At least five feasible discrete and three multi-action cases",
            "56 violations; 50 continuous recoveries and 6 infeasible; zero feasible discrete or multi-action cases",
        ),
    ],
    "T9": [
        (
            "≥8 valid cases spanning three sizes with ≥3 API_STRESS cases",
            "12 valid cases, six network families × two variants",
        ),
        (
            "≥3 cases with ≥2 beneficial singles and pair synergy ≥0.10 pp, including medium/large and stress",
            "6 signal cases",
        ),
        (
            "≥2 challenge cases from ≥2 families including medium/large; median ≥1 s, timeout gap >0.5%, or unresolved",
            "7 challenge cases in four families",
        ),
        (
            "Faithful primary encodings in ≥2 challenge families; logical/native ≤2, auxiliary ≤native, no opaque solver or exponential table",
            "R1 ratios 47.3–95.7×; R2 classical recourse; restricted R3/R4 have no qualifying full-problem demonstration.",
        ),
    ],
}
sources = [
    "refit_t1.py; time_trained_ca.py; expected/T1_trained_latency.json",
    "replay_controllers.py; check_quantum_maps.py",
    "inputs/evidence/BASELINE_COMPARISON.csv; inputs/evidence/EXPERIMENTAL_GRAPH_VALIDATION.csv",
    "inputs/QUANTUM_READINESS_GATE_MATRIX.csv",
    "inputs/INTERVENTION_MCS_MATRIX.parquet; inputs/evidence/BENCHMARK_DIFFICULTY.csv",
    "inputs/QUANTUM_READINESS_GATE_MATRIX.csv",
    "inputs/SNAPSHOT_DESCRIPTIVE_FEATURES.csv; recalculate.py",
    "rerun_rts.py; inputs/RTS",
    "inputs/CLASSICAL_OTS_BENCHMARK.csv; pglib_counts.py",
]
rows = []
for j, (task, rec) in enumerate(new.iterrows()):
    for i in range(7):
        gate = f"G{i}"
        old = base.loc[task, gate]
        new_state = rec[gate]
        criterion, observed = (
            observations[task][i]
            if i < len(observations[task])
            else ("Sequential eligibility", "Assessment stops at " + rec.first_stop)
        )
        if j < 6:
            a = bat[
                (bat.problem.str.startswith(chr(65 + j) + "_")) & (bat.gate_index == i)
            ].iloc[0]
            history = a.source_result + " | " + a.numeric_evidence
        elif j < 8 and i <= 2:
            history = (
                ext[
                    (ext.dataset.str.contains("XJTU" if j == 6 else "RTS"))
                    & (ext.gate_index == i)
                ]
                .iloc[0]
                .reason
            )
        elif j < 8:
            history = "Beyond S1 evaluation; S4 final matrix records NOT_REACHED"
        else:
            history = "S2/S3 gate matrices and S4 final state"
        rows.append(
            [
                task,
                gate,
                old,
                new_state,
                int(base.loc[task, "QRD"]),
                int(rec.QRD),
                criterion,
                observed,
                history,
                sources[j],
                ("Re-adjudicated primary path" if old != new_state else "Retained"),
            ]
        )
pd.DataFrame(
    rows,
    columns=[
        "task",
        "gate",
        "submitted_state",
        "revised_state",
        "submitted_QRD",
        "revised_QRD",
        "criterion",
        "revision_evidence",
        "historical_record",
        "support",
        "change",
    ],
).to_csv(d / "S5_gate_evidence.csv", index=False)
