from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, linprog, milp


import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, required=True)
ROOT = parser.parse_args().output.resolve()
ROOT.mkdir(parents=True, exist_ok=True)
SRC = Path(__file__).resolve().parent / "inputs" / "RTS" / "raw" / "RTS_Data" / "SourceData"
OUT = ROOT / "analysis"
OUT.mkdir(parents=True, exist_ok=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


bus = pd.read_csv(SRC / "bus.csv")
branch = pd.read_csv(SRC / "branch.csv")
dc_branch = pd.read_csv(SRC / "dc_branch.csv")
gen = pd.read_csv(SRC / "gen.csv")
storage = pd.read_csv(SRC / "storage.csv")
reserves = pd.read_csv(SRC / "reserves.csv")
pointers = pd.read_csv(SRC / "timeseries_pointers.csv")

bus_ids = bus["Bus ID"].astype(int).tolist()
bus_index = {b: i for i, b in enumerate(bus_ids)}
n_bus = len(bus)
n_branch = len(branch)

f_idx = branch["From Bus"].astype(int).map(bus_index).to_numpy()
t_idx = branch["To Bus"].astype(int).map(bus_index).to_numpy()
x = branch["X"].astype(float).to_numpy()
tap_raw = branch["Tr Ratio"].astype(float).to_numpy()
tap = np.where(np.abs(tap_raw) > 1e-12, tap_raw, 1.0)
sus = 1.0 / (x * tap)
rating = branch["Cont Rating"].astype(float).to_numpy()

pdemand = bus["MW Load"].astype(float).to_numpy()
for _, row in gen.iterrows():
    pump = float(row["Pump Load MW"])
    if pump > 0:
        pdemand[bus_index[int(row["Bus ID"])]] += pump

dc_injection = np.zeros(n_bus)
for _, row in dc_branch.iterrows():
    mw = float(row["MW Load"])
    dc_injection[bus_index[int(row["From Bus"])]] -= mw
    dc_injection[bus_index[int(row["To Bus"])]] += mw

g_bus = gen["Bus ID"].astype(int).map(bus_index).to_numpy()
p0_original = gen["MW Inj"].astype(float).to_numpy()
pmin = gen["PMin MW"].astype(float).to_numpy()
pmax = gen["PMax MW"].astype(float).to_numpy()
categories = gen["Category"].astype(str).to_numpy()
uids = gen["GEN UID"].astype(str).to_numpy()

# The source dispatch is an AC operating point and includes real-power losses.
# For a lossless DC audit, remove the aggregate surplus proportionally from
# online units with downward capability. This is deterministic and recorded.
target_generation = float(pdemand.sum() - dc_injection.sum())
p0 = p0_original.copy()
surplus = float(p0.sum() - target_generation)
down = np.maximum(p0 - np.maximum(pmin, 0.0), 0.0)
if surplus < -1e-8 or down.sum() + 1e-8 < surplus:
    raise RuntimeError("Cannot construct the preregistered lossless DC base point.")
if surplus > 0:
    p0 -= surplus * down / down.sum()

variable_categories = {"Solar PV", "Solar RTPV", "Wind"}
online = p0_original > 1e-9
eligible_online = online & (pmax > 1e-9) & (categories != "Sync_Cond")
offline_commit_categories = {
    "Coal",
    "CSP",
    "Gas CC",
    "Gas CT",
    "Hydro",
    "Nuclear",
    "Oil CT",
    "Oil ST",
    "Storage",
}
offline_commit = (
    (~online) & (pmax > 1e-9) & np.isin(categories, list(offline_commit_categories))
)


def components(active: np.ndarray) -> list[list[int]]:
    adj = [[] for _ in range(n_bus)]
    for k in np.flatnonzero(active):
        a, b = int(f_idx[k]), int(t_idx[k])
        adj[a].append(b)
        adj[b].append(a)
    seen = np.zeros(n_bus, dtype=bool)
    result: list[list[int]] = []
    for start in range(n_bus):
        if seen[start]:
            continue
        stack = [start]
        seen[start] = True
        comp: list[int] = []
        while stack:
            node = stack.pop()
            comp.append(node)
            for nxt in adj[node]:
                if not seen[nxt]:
                    seen[nxt] = True
                    stack.append(nxt)
        result.append(comp)
    return result


def b_matrix(active: np.ndarray) -> np.ndarray:
    B = np.zeros((n_bus, n_bus))
    for k in np.flatnonzero(active):
        a, b, val = int(f_idx[k]), int(t_idx[k]), float(sus[k])
        B[a, a] += val
        B[b, b] += val
        B[a, b] -= val
        B[b, a] -= val
    return B


def rebalance_after_generator_outage(
    dispatch: np.ndarray, outage: int
) -> tuple[np.ndarray, bool]:
    trial = dispatch.copy()
    lost = float(trial[outage])
    trial[outage] = 0.0
    candidates = eligible_online.copy()
    candidates[outage] = False
    headroom = np.maximum(pmax - trial, 0.0)
    headroom[~candidates] = 0.0
    # Variable renewable output cannot increase above the observed source point.
    for i, cat in enumerate(categories):
        if cat in variable_categories:
            headroom[i] = 0.0
    if headroom.sum() + 1e-8 < lost:
        return trial, False
    if lost > 0:
        trial += lost * headroom / headroom.sum()
    return trial, True


def fixed_dc_screen(dispatch: np.ndarray, active: np.ndarray) -> dict:
    injections = np.zeros(n_bus)
    np.add.at(injections, g_bus, dispatch)
    injections -= pdemand
    injections += dc_injection
    comps = components(active)
    theta = np.zeros(n_bus)
    component_imbalances = []
    B = b_matrix(active)
    for comp in comps:
        idx = np.array(comp, dtype=int)
        imbalance = float(injections[idx].sum())
        component_imbalances.append(imbalance)
        if abs(imbalance) > 1e-5:
            continue
        if len(idx) == 1:
            continue
        keep = idx[1:]
        theta[keep] = np.linalg.solve(B[np.ix_(keep, keep)], injections[keep])
    flows = sus * (theta[f_idx] - theta[t_idx])
    overload = np.abs(flows) - rating
    balanced = all(abs(v) <= 1e-5 for v in component_imbalances)
    return {
        "balanced": balanced,
        "n_components": len(comps),
        "max_overload_mw": float(max(0.0, overload[active].max(initial=0.0))),
        "n_overloaded": int(np.count_nonzero(active & (overload > 1e-7))),
        "violating": (not balanced) or bool(np.any(active & (overload > 1e-7))),
    }


def continuous_feasible(active: np.ndarray, gen_outage: int | None) -> tuple[bool, float]:
    start = time.perf_counter()
    usable = eligible_online.copy()
    if gen_outage is not None:
        usable[gen_outage] = False
    gi = np.flatnonzero(usable)
    ng = len(gi)
    B = b_matrix(active)
    C = np.zeros((n_bus, ng))
    C[g_bus[gi], np.arange(ng)] = 1.0
    Aeq = np.hstack([B, -C])
    beq = -(pdemand - dc_injection)
    for comp in components(active):
        ref = comp[0]
        row = np.zeros(n_bus + ng)
        row[ref] = 1.0
        Aeq = np.vstack([Aeq, row])
        beq = np.append(beq, 0.0)
    Aline = np.zeros((n_branch, n_bus + ng))
    for k in np.flatnonzero(active):
        Aline[k, f_idx[k]] = sus[k]
        Aline[k, t_idx[k]] = -sus[k]
    Aub = np.vstack([Aline[active], -Aline[active]])
    bub = np.concatenate([rating[active], rating[active]])
    lower = pmin[gi].copy()
    upper = pmax[gi].copy()
    for j, source_i in enumerate(gi):
        if categories[source_i] in variable_categories:
            upper[j] = min(upper[j], p0[source_i])
    result = linprog(
        c=np.zeros(n_bus + ng),
        A_ub=Aub,
        b_ub=bub,
        A_eq=Aeq,
        b_eq=beq,
        bounds=[(None, None)] * n_bus + list(zip(lower, upper)),
        method="highs",
    )
    return bool(result.success), (time.perf_counter() - start) * 1000.0


def minimum_offline_starts(
    active: np.ndarray, gen_outage: int | None
) -> tuple[int | None, float]:
    start = time.perf_counter()
    usable_online = eligible_online.copy()
    if gen_outage is not None:
        usable_online[gen_outage] = False
    on_idx = np.flatnonzero(usable_online)
    off_idx = np.flatnonzero(
        offline_commit & (np.arange(len(gen)) != (-1 if gen_outage is None else gen_outage))
    )
    all_idx = np.concatenate([on_idx, off_idx])
    ng, noff = len(all_idx), len(off_idx)
    nvar = n_bus + ng + noff
    B = b_matrix(active)
    C = np.zeros((n_bus, ng))
    C[g_bus[all_idx], np.arange(ng)] = 1.0
    Aeq = np.hstack([B, -C, np.zeros((n_bus, noff))])
    beq = -(pdemand - dc_injection)
    for comp in components(active):
        row = np.zeros(nvar)
        row[comp[0]] = 1.0
        Aeq = np.vstack([Aeq, row])
        beq = np.append(beq, 0.0)
    rows, lo, hi = [], [], []
    for k in np.flatnonzero(active):
        row = np.zeros(nvar)
        row[f_idx[k]] = sus[k]
        row[t_idx[k]] = -sus[k]
        rows.append(row)
        lo.append(-rating[k])
        hi.append(rating[k])
    # Offline generator linking: Pmin*y <= pg <= Pmax*y.
    off_start = len(on_idx)
    for q, source_i in enumerate(off_idx):
        pg_col = n_bus + off_start + q
        y_col = n_bus + ng + q
        row_up = np.zeros(nvar)
        row_up[pg_col] = 1.0
        row_up[y_col] = -pmax[source_i]
        rows.append(row_up)
        lo.append(-np.inf)
        hi.append(0.0)
        row_lo = np.zeros(nvar)
        row_lo[pg_col] = -1.0
        row_lo[y_col] = pmin[source_i]
        rows.append(row_lo)
        lo.append(-np.inf)
        hi.append(0.0)
    c = np.zeros(nvar)
    c[n_bus + ng :] = 1.0
    lb = np.full(nvar, -np.inf)
    ub = np.full(nvar, np.inf)
    lb[n_bus : n_bus + len(on_idx)] = pmin[on_idx]
    ub[n_bus : n_bus + len(on_idx)] = pmax[on_idx]
    for j, source_i in enumerate(on_idx):
        if categories[source_i] in variable_categories:
            ub[n_bus + j] = min(ub[n_bus + j], p0[source_i])
    lb[n_bus + len(on_idx) : n_bus + ng] = 0.0
    ub[n_bus + len(on_idx) : n_bus + ng] = pmax[off_idx]
    lb[n_bus + ng :] = 0.0
    ub[n_bus + ng :] = 1.0
    integrality = np.zeros(nvar, dtype=int)
    integrality[n_bus + ng :] = 1
    constraints = [LinearConstraint(Aeq, beq, beq)]
    if rows:
        constraints.append(LinearConstraint(np.vstack(rows), np.array(lo), np.array(hi)))
    result = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=constraints,
        options={"time_limit": 30.0},
    )
    starts = None if not result.success else int(round(float(result.fun)))
    return starts, (time.perf_counter() - start) * 1000.0


all_active = np.ones(n_branch, dtype=bool)
base_screen = fixed_dc_screen(p0, all_active)
if base_screen["violating"]:
    raise RuntimeError(f"Lossless DC base point is not secure: {base_screen}")

records = []

for k, row in branch.iterrows():
    active = all_active.copy()
    active[k] = False
    screen = fixed_dc_screen(p0, active)
    cont_ok, lp_ms = continuous_feasible(active, None) if screen["violating"] else (True, 0.0)
    starts, milp_ms = (None, 0.0)
    if screen["violating"] and not cont_ok:
        starts, milp_ms = minimum_offline_starts(active, None)
    records.append(
        {
            "contingency_id": f"BRANCH_OUTAGE::{row['UID']}",
            "contingency_type": "N-1_BRANCH_OUTAGE",
            "source_rule": "CONTINGENCY_STANDARD_ENGINEERING_RULE",
            "source_object": str(row["UID"]),
            **screen,
            "continuous_redispatch_feasible": cont_ok,
            "minimum_discrete_starts": starts,
            "lp_runtime_ms": lp_ms,
            "milp_runtime_ms": milp_ms,
        }
    )

for gidx in np.flatnonzero(online & (p0_original > 1e-9) & (categories != "Sync_Cond")):
    dispatch, rebalance_ok = rebalance_after_generator_outage(p0, int(gidx))
    screen = (
        fixed_dc_screen(dispatch, all_active)
        if rebalance_ok
        else {
            "balanced": False,
            "n_components": 1,
            "max_overload_mw": 0.0,
            "n_overloaded": 0,
            "violating": True,
        }
    )
    cont_ok, lp_ms = (
        continuous_feasible(all_active, int(gidx)) if screen["violating"] else (True, 0.0)
    )
    starts, milp_ms = (None, 0.0)
    if screen["violating"] and not cont_ok:
        starts, milp_ms = minimum_offline_starts(all_active, int(gidx))
    records.append(
        {
            "contingency_id": f"GENERATOR_OUTAGE::{uids[gidx]}",
            "contingency_type": "N-1_GENERATOR_OUTAGE",
            "source_rule": "CONTINGENCY_STANDARD_ENGINEERING_RULE",
            "source_object": uids[gidx],
            **screen,
            "continuous_redispatch_feasible": cont_ok,
            "minimum_discrete_starts": starts,
            "lp_runtime_ms": lp_ms,
            "milp_runtime_ms": milp_ms,
        }
    )

cont = pd.DataFrame(records)
cont.to_csv(OUT / "N_MINUS_1_CONTINGENCY_AUDIT.csv", index=False)

violating = cont[cont["violating"]]
requiring_discrete = violating[~violating["continuous_redispatch_feasible"]]
solved_discrete = requiring_discrete[requiring_discrete["minimum_discrete_starts"].notna()]

raw_files = []
for path in sorted(SRC.glob("*.csv")):
    if path.is_file():
        raw_files.append(
            {
                "path": path.relative_to(SRC.parent.parent.parent).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
pd.DataFrame(raw_files).to_csv(ROOT / "RAW_FILE_MANIFEST.csv", index=False)

inventory = {
    "repository": "GridMod/RTS-GMLC",
    "data_basis": "actual official repository files materialized locally",
    "buses": int(len(bus)),
    "load_buses": int((bus["MW Load"].astype(float) > 0).sum()),
    "total_bus_load_mw": float(bus["MW Load"].astype(float).sum()),
    "generator_records": int(len(gen)),
    "generators_positive_initial_injection": int((p0_original > 0).sum()),
    "ac_branches": int(len(branch)),
    "dc_branches": int(len(dc_branch)),
    "storage_records": int(len(storage)),
    "storage_assets": int(storage["GEN UID"].nunique()),
    "reserve_products": int(len(reserves)),
    "timeseries_pointer_rows": int(len(pointers)),
    "timeseries_unique_data_files": int(pointers["Data File"].nunique()),
    "timeseries_categories": sorted(
        pointers["Category"].dropna().astype(str).unique().tolist()
    ),
    "geographic_metadata": bool(bus[["lat", "lng"]].notna().all().all()),
    "lossless_dc_rebalance_mw": surplus,
    "base_dc_secure": not base_screen["violating"],
}

summary = {
    "data_type": "ENGINEERING_BENCHMARK_MODEL",
    "inventory": inventory,
    "contingency_provenance": "mechanically generated N-1 branch and online-generator outages",
    "N_contingencies": int(len(cont)),
    "N_branch_contingencies": int((cont["contingency_type"] == "N-1_BRANCH_OUTAGE").sum()),
    "N_generator_contingencies": int(
        (cont["contingency_type"] == "N-1_GENERATOR_OUTAGE").sum()
    ),
    "N_violating_contingencies": int(len(violating)),
    "N_requiring_corrective_action": int(len(violating)),
    "N_continuous_redispatch_infeasible": int(len(requiring_discrete)),
    "N_requiring_discrete_action": int(len(solved_discrete)),
    "N_requiring_more_than_one_discrete_action": int(
        (solved_discrete["minimum_discrete_starts"] > 1).sum()
    ),
    "continuous_redispatch_solves_all_violations": bool(
        len(violating) > 0 and violating["continuous_redispatch_feasible"].all()
    ),
    "lp_runtime_ms_median_violating": (
        None if len(violating) == 0 else float(violating["lp_runtime_ms"].median())
    ),
    "milp_runtime_ms_median_attempted": (
        None
        if len(requiring_discrete) == 0
        else float(requiring_discrete["milp_runtime_ms"].median())
    ),
    "artificial_system_replication": False,
}

(OUT / "RTS_ANALYSIS_SUMMARY.json").write_text(
    json.dumps(summary, indent=2), encoding="utf-8"
)
(OUT / "RTS_INVENTORY.json").write_text(json.dumps(inventory, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
