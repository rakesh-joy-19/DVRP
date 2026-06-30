#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import glob
import time
import contextlib

import pandas as pd

from data import get_customers_from_file, csv_generation
from problem_plotter import plot_problem
from column_generation import greedy_initial_solution
from branch_and_price_labeling import branch_and_price as branch_and_price_labeling

from demand_levels import generate_demand_levels


BASE_CASE = {
    "instance_file": None,

    "num_customers": 20,
    "absms_num":     8,
    "max_drones":    6,
    "Q":             12,
    "T_full":        90,
    "T_max":         300,
    "time_limit":    3600,

    "total_demand":  None,

    "total_demand_by_family": {"F1": 50, "F2": 55, "F3": 60},

    "carrier_fractions": [0.9, 0.8, 0.7, 0.4, 0.3],
}

INPUT_FOLDER        = "Dataset/cus 20_sensitivity"
OUTPUT_DIR          = "sens_outputs_demand"
START_CUSTOMER      = 1
FIXED_ABSM_START_ID = 1001
SPEED               = 60
T_SWAP              = 2
# =========================================================================


def _family_of(instance_short):
    m = re.search(r"F\d+", instance_short)
    return m.group(0) if m else None


def _subroutes_by_drone(bp_result):
    drone_routes = {}
    for col_id, drone_k, _ in bp_result["solution"]:
        drone_routes.setdefault(drone_k, []).append(bp_result["routes"][col_id])
    return drone_routes


def _depot_absm_times(bp_result, t_ij, G):
    depot_revisit_time = 0.0
    absm_visit_time = 0.0
    if bp_result.get("solution") and bp_result.get("routes"):
        for drone_k, subroutes in _subroutes_by_drone(bp_result).items():
            if len(subroutes) > 1:
                for idx in range(len(subroutes) - 1):
                    last_cust = subroutes[idx][-2]
                    first_cust = subroutes[idx + 1][1]
                    depot_revisit_time += t_ij[last_cust, 0]
                    depot_revisit_time += t_ij[0, first_cust]
            for seq in subroutes:
                for a, b in zip(seq[:-1], seq[1:]):
                    if a in G or b in G:
                        absm_visit_time += t_ij[a, b]
    return depot_revisit_time, absm_visit_time


def _solve_one_instance(instance_file, bc, data_dir, log_dir):
    n          = bc["num_customers"]
    Q          = bc["Q"]
    T_full     = bc["T_full"]
    T_max      = bc["T_max"]
    absms_num  = bc["absms_num"]
    max_drones = bc["max_drones"]
    time_limit = bc["time_limit"]

    instance_short = os.path.splitext(os.path.basename(instance_file))[0]
    print(f"\n>>> Instance: {instance_file}")

    all_customers = get_customers_from_file(instance_file, START_CUSTOMER, None)
    if len(all_customers) < n:
        raise ValueError(f"Instance {instance_short} has {len(all_customers)} "
                         f"customers, need {n}.")

    reference_csv = os.path.join(data_dir, f"{instance_short}_REFERENCE_FULL.csv")
    csv_generation(all_customers, reference_csv)

    customers  = all_customers[:n]
    active_csv = os.path.join(data_dir, f"{instance_short}_active.csv")
    csv_generation(customers, active_csv)

    df = pd.read_csv(active_csv)
    C  = set(df["customer_id"])
    DC = {0}
    G  = set(range(FIXED_ABSM_START_ID, FIXED_ABSM_START_ID + absms_num))
    V  = C | G | DC
    V_prime = V - DC
    D  = set(range(1, max_drones + 1))

    positions, distances, t_ij = plot_problem(
        csv_path=active_csv,
        reference_csv_path=reference_csv,
        DC=DC, C=C, G=G, V=V,
        speed=SPEED, absms_num=absms_num,
        t_ij_file=os.path.join(data_dir, f"t_ij_{instance_short}.csv"),
        dist_file=os.path.join(data_dir, f"dist_{instance_short}.csv"),
        show_plot=False, plot_file=None,
    )

    fam = _family_of(instance_short)
    fam_map = bc.get("total_demand_by_family") or {}
    if fam in fam_map:
        W = fam_map[fam]
    elif bc["total_demand"] is not None:
        W = bc["total_demand"]
    else:
        W = int(df["demand"].sum())
    print(f"    family={fam}  n={n}  total_demand W={W} (fixed)  Q={Q}  mu={W / n:.2f}")

    levels, bd_max = generate_demand_levels(n, W, Q, bc["carrier_fractions"])
    print(f"    {len(levels)} demand levels  (sigma2_max={bd_max})")

    customer_ids = sorted(C)
    rows = []

    for lvl in levels:
        weights = lvl["weights"]
        w = {j: 0 for j in V}
        for cid, wt in zip(customer_ids, weights):
            w[cid] = wt

        tag = f"L{lvl['level']}_sigma{lvl['sigma']}"
        log_path = os.path.join(log_dir, f"{instance_short}_{tag}.txt")

        with open(log_path, "w", encoding="utf-8") as lf, contextlib.redirect_stdout(lf):
            print(f"=== {instance_short}  Demand level {lvl['level']} ===")
            print(f"sigma2={lvl['sigma2']}  sigma={lvl['sigma']}  cv={lvl['cv']}  "
                  f"min={lvl['min_w']}  max={lvl['max_w']}  total={lvl['total_w']}  "
                  f"carriers={lvl['n_carriers']}")
            print(f"weights (customer ids {customer_ids}): {weights}")

            try:
                greedy_route, greedy_T_r, greedy_a_ir = greedy_initial_solution(
                    DC, C, G, V, D, t_ij, w, Q, T_max, T_SWAP, T_full
                )

                start = time.time()
                bp = branch_and_price_labeling(
                    DC=DC, C=C, G=G, V=V, D=D, V_prime=V_prime,
                    t_ij=t_ij, w=w, Q=Q, T_full=T_full, T_max=T_max,
                    t_swap=T_SWAP, positions=positions,
                    instance_name=f"{instance_short}_demandL{lvl['level']}",
                    route=greedy_route, T_r_init=greedy_T_r, a_ir_init=greedy_a_ir,
                    time_limit=time_limit, output_dir=OUTPUT_DIR,
                )
                runtime = time.time() - start
                drt, avt = _depot_absm_times(bp, t_ij, G)

                print(f"[REPORT] columns={bp.get('total_columns')} | "
                      f"nodes={bp['nodes']} | UB={bp['objective']} | "
                      f"LB={bp['lower_bound']} | gap={bp['gap']}")

                rows.append({
                    "instance": instance_short, "level": lvl["level"],
                    "sigma": lvl["sigma"], "sigma2": lvl["sigma2"], "cv": lvl["cv"],
                    "min_w": lvl["min_w"], "max_w": lvl["max_w"],
                    "total_w": lvl["total_w"], "n_carriers": lvl["n_carriers"],
                    "objective": bp["objective"], "UB": bp["objective"],
                    "LB": bp["lower_bound"], "gap": bp["gap"],
                    "nodes": bp["nodes"], "columns": bp.get("total_columns"),
                    "runtime": runtime,
                    "depot_revisit_time": drt, "absm_visit_time": avt,
                    "status": bp["status"],
                })
            except Exception as e:
                print(f"[ERROR] level {lvl['level']} failed: {e}")
                rows.append({
                    "instance": instance_short, "level": lvl["level"],
                    "sigma": lvl["sigma"], "sigma2": lvl["sigma2"], "cv": lvl["cv"],
                    "min_w": lvl["min_w"], "max_w": lvl["max_w"],
                    "total_w": lvl["total_w"], "n_carriers": lvl["n_carriers"],
                    "objective": None, "UB": None, "LB": None, "gap": None,
                    "nodes": None, "columns": None, "runtime": None,
                    "depot_revisit_time": None, "absm_visit_time": None,
                    "status": "error",
                })

        r = rows[-1]
        print(f"    {instance_short}  L{lvl['level']}  sigma2={lvl['sigma2']:>7}  ->  "
              f"obj={r['objective']}  cols={r['columns']}  nodes={r['nodes']}  "
              f"status={r['status']}")

    return rows


def main():
    bc = BASE_CASE
    n = bc["num_customers"]

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    data_dir = os.path.join(OUTPUT_DIR, "data")
    log_dir  = os.path.join(OUTPUT_DIR, "logs")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    if bc["instance_file"] is not None:
        instance_files = [bc["instance_file"]]
    else:
        instance_files = sorted(
            glob.glob(os.path.join(INPUT_FOLDER, f"cus {n}", "*.txt"))
        )

    fam_map = bc.get("total_demand_by_family") or {}
    if fam_map and bc["instance_file"] is None:
        instance_files = [
            f for f in instance_files
            if _family_of(os.path.splitext(os.path.basename(f))[0]) in fam_map
        ]

    if not instance_files:
        raise FileNotFoundError(f"No matching .txt found in {INPUT_FOLDER}/cus {n}")
    print(f"Averaging over {len(instance_files)} instance(s) in "
          f"{INPUT_FOLDER}/cus {n}: "
          f"{[os.path.basename(f) for f in instance_files]}")

    all_rows = []
    for inst in instance_files:
        all_rows.extend(_solve_one_instance(inst, bc, data_dir, log_dir))

    raw = pd.DataFrame(all_rows)

    raw_path = os.path.join(OUTPUT_DIR, "sens_demand_raw.csv")
    raw.sort_values(["instance", "sigma2"]).to_csv(raw_path, index=False)
    print(f"\nSaved per-instance raw table: {raw_path}")

    avg = raw.groupby("level", as_index=False).agg(
        num_instances=("instance", "nunique"),
        avg_sigma2=("sigma2", "mean"),
        avg_sigma=("sigma", "mean"),
        avg_cv=("cv", "mean"),
        avg_objective=("objective", "mean"),
        avg_UB=("UB", "mean"),
        avg_LB=("LB", "mean"),
        avg_gap=("gap", "mean"),
        avg_nodes=("nodes", "mean"),
        avg_columns=("columns", "mean"),
        avg_runtime=("runtime", "mean"),
        avg_depot_revisit_time=("depot_revisit_time", "mean"),
        avg_absm_visit_time=("absm_visit_time", "mean"),
    ).sort_values("avg_sigma2").reset_index(drop=True)

    avg = avg.round({
        "avg_sigma2": 4, "avg_sigma": 4, "avg_cv": 4,
        "avg_objective": 2, "avg_UB": 2, "avg_LB": 2, "avg_gap": 4,
        "avg_nodes": 2, "avg_columns": 2, "avg_runtime": 2,
        "avg_depot_revisit_time": 2, "avg_absm_visit_time": 2,
    })

    csv_path = os.path.join(OUTPUT_DIR, "sens_demand.csv")
    avg.to_csv(csv_path, index=False)
    print(f"\nSaved averaged summary: {csv_path}")
    print(avg.to_string(index=False))

    try:
        from plot_overlay_bars import plot_from_csv
        plot_from_csv(csv_path,
                      out_png=os.path.join(OUTPUT_DIR, "overlay_bars.png"),
                      show=True)
    except Exception as e:
        print(f"[WARN] overlay plot skipped: {e}")


if __name__ == "__main__":
    main()
