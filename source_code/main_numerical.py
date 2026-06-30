import numpy as np
import glob
import os
import pandas as pd
import math
import time
import contextlib

from data import get_customers_from_file, csv_generation
from problem_plotter import plot_problem
from model import model_run
from column_generation import column_generation_loop_MILP, column_generation_loop_labeling, greedy_initial_solution
from branch_and_price_labeling import branch_and_price as branch_and_price_labeling

input_folder = 'Dataset'
base_output_dir = 'model_outputs_methods'

data_output_dir = os.path.join(base_output_dir, 'data_outputs_instance')
log_output_dir = os.path.join(base_output_dir, 'log_outputs_instance')

os.makedirs(data_output_dir, exist_ok=True)
os.makedirs(log_output_dir, exist_ok=True)

START_CUSTOMER = 1
FIXED_ABSM_START_ID = 1001

SHOW_DATA_PLOTS = False
SAVE_DATA_PLOTS = False

configurations = [
    # (num_customers, absms_num, max_drones, Q, T_full, T_max, models_to_run, time_limit)

    # (5, 6, 8, 15, 120, 300, ['MILP', 'BP_Labeling'], 600),
    # (5, 8, 6, 15, 120, 300, ['MILP', 'BP_Labeling'], 600),
    # (5, 6, 6, 15, 120, 300, ['MILP', 'BP_Labeling'], 600),
    # (5, 8, 8, 15, 120, 300, ['MILP', 'BP_Labeling'], 600),
    # (5, 10, 6, 15, 120, 300, ['MILP', 'BP_Labeling'], 600),
    # (5, 10, 8, 15, 120, 300, ['MILP', 'BP_Labeling'], 600),

    
]

results = []

for num_customers, absms_num, max_drones, Q, T_full, T_max, models_to_run, time_limit in configurations:
    print(f"=== Config: Cust={num_customers} ABSMs={absms_num} Drones={max_drones} Q={Q} T_full={T_full} T_max={T_max} TimeLimit={time_limit}s")

    # ---------- Per-case folders ----------
    config_input_folder = os.path.join(input_folder, f"cus {num_customers}")
    case_data_dir = os.path.join(data_output_dir, f"cus_{num_customers}")
    case_log_dir = os.path.join(log_output_dir, f"cus_{num_customers}")

    os.makedirs(case_data_dir, exist_ok=True)
    os.makedirs(case_log_dir, exist_ok=True)

    txt_files = glob.glob(os.path.join(config_input_folder, "*.txt"))
    all_txt_files = txt_files

    if not all_txt_files:
        print(f"[WARNING] No .txt files found in {config_input_folder}")
        continue

    for txt_file in all_txt_files:
        instance_shortname = os.path.splitext(os.path.basename(txt_file))[0]
        instance_name = f"{instance_shortname}_{num_customers}_ABSM_{absms_num}_Drones_{max_drones}_Cap_{Q}_T_full_{T_full}"
        log_path = os.path.join(case_log_dir, f"{instance_name}_log.txt")

        try:
            with open(log_path, "w", encoding="utf-8") as log_file, contextlib.redirect_stdout(log_file):
                print(
                    f"CASE CONFIGURATION: Customers = {num_customers}, ABSMs = {absms_num}, "
                    f"Drones = {max_drones}, Capacity = {Q} pounds, "
                    f"Flight time with full energy = {T_full} minutes, Planning Horizon = {T_max}"
                )

                # ---------- Build full/reference geography ----------
                all_customers = get_customers_from_file(txt_file, START_CUSTOMER, None)

                if len(all_customers) < num_customers:
                    raise ValueError(
                        f"Instance has only {len(all_customers)} customers, but requested {num_customers}."
                    )
                if len(all_customers) < absms_num:
                    raise ValueError(
                        f"Instance has only {len(all_customers)} customers in the reference set, "
                        f"but absms_num={absms_num}."
                    )

                reference_csvpath = os.path.join(
                    case_data_dir, f"{instance_shortname}_REFERENCE_FULL.csv"
                )
                if not os.path.exists(reference_csvpath):
                    csv_generation(all_customers, reference_csvpath)

                # ---------- Active subset for this case ----------
                customers = all_customers[:num_customers]
                output_csvpath = os.path.join(case_data_dir, f"{instance_name}.csv")
                csv_generation(customers, output_csvpath)

                df = pd.read_csv(output_csvpath)

                C = set(df['customer_id'])
                DC = {0}

                # Fixed ABSM IDs across all C
                G = set(range(FIXED_ABSM_START_ID, FIXED_ABSM_START_ID + absms_num))

                V = C | G | DC
                V_prime = V - DC
                D = set(range(1, max_drones + 1))

                w = {j: df[df['customer_id'] == j]['demand'].iloc[0] if j in C else 0 for j in V}
                t_swap = 2
                M = 1000

                positions, distances, t_ij = plot_problem(
                    csv_path=output_csvpath,
                    reference_csv_path=reference_csvpath,
                    DC=DC,
                    C=C,
                    G=G,
                    V=V,
                    speed=60,
                    absms_num=absms_num,
                    t_ij_file=os.path.join(case_data_dir, f"t_ij_{instance_name}.csv"),
                    dist_file=os.path.join(case_data_dir, f"distances_{instance_name}.csv"),
                    show_plot=SHOW_DATA_PLOTS,
                    plot_file=os.path.join(case_data_dir, f"{instance_name}_network.png") if SAVE_DATA_PLOTS else None
                )

                LB = math.ceil(Q / min(w[j] for j in C))
                N = max(math.floor(T_full / max(t_ij[i, j] for i in V for j in V if i != j)), 1)
                UB = math.ceil(LB + (LB / N))
                M_set = set(range(UB + 1))

                greedy_route, greedy_T_r_init, greedy_a_ir_init = greedy_initial_solution(
                    DC, C, G, V, D, t_ij, w, Q, T_max, t_swap, T_full
                )

                if greedy_route is None:
                    print("Initial greedy solution failed. Skipping CG models.")
                    skip_cg = True
                else:
                    skip_cg = False

        except Exception as e:
            print(f"[ERROR] Failed during data preparation for {instance_name}: {str(e)}")
            continue


        # ---------- Run selected models ----------
        for model_name in models_to_run:
            try:
                with open(log_path, "a", encoding="utf-8") as log_file, contextlib.redirect_stdout(log_file):
                    if model_name == 'MILP':
                        start = time.time()
                        print("\n" + "=" * 100)
                        print("Solution Method: MILP")
                        print("=" * 100)

                        m, y_ijk, b_ik, u_ijk, milp_routes = model_run(
                            DC, C, G, V, D, V_prime, Q, T_max, w, t_swap, T_full, M_set, t_ij,
                            time_limit=time_limit
                        )
                        obj_val = m.objVal if m is not None and hasattr(m, 'objVal') else None
                        mip_gap = m.MIPGap if m is not None and hasattr(m, 'MIPGap') else None
                        runtime = time.time() - start

                        milp_nodes = int(m.NodeCount) if m is not None and hasattr(m, 'NodeCount') else None
                        milp_lb = m.ObjBound if m is not None and hasattr(m, 'ObjBound') else None
                        milp_ub = obj_val  # = m.ObjVal
                        milp_num_cols = int(m.NumVars) if m is not None else None  # MILP: no CG columns; var count only

                        # --- Compute depot revisit time and ABSM visit time for MILP ---
                        milp_depot_revisit_time = 0.0
                        milp_absm_visit_time = 0.0

                        if milp_routes:
                            for drone_k, full_route in milp_routes.items():
                                if not full_route or len(full_route) < 2:
                                    continue
                                # Split full route into sub-routes at depot (0)
                                subroutes = []
                                current_sub = [0]
                                for node in full_route[1:]:
                                    current_sub.append(node)
                                    if node == 0:
                                        if len(current_sub) > 2:
                                            subroutes.append(current_sub)
                                        current_sub = [0]
                                # Handle route not ending with 0
                                if len(current_sub) > 1 and current_sub[-1] != 0:
                                    current_sub.append(0)
                                    if len(current_sub) > 2:
                                        subroutes.append(current_sub)

                                # Depot revisit time
                                if len(subroutes) > 1:
                                    for idx in range(len(subroutes) - 1):
                                        last_node = subroutes[idx][-2]
                                        first_node = subroutes[idx + 1][1]
                                        milp_depot_revisit_time += t_ij[last_node, 0]
                                        milp_depot_revisit_time += t_ij[0, first_node]

                                # ABSM visit time
                                for seq in subroutes:
                                    for a, b in zip(seq[:-1], seq[1:]):
                                        if a in G or b in G:
                                            milp_absm_visit_time += t_ij[a, b]

                        results.append({
                            'model': 'MILP',
                            'config': (num_customers, absms_num, max_drones, Q, T_full, T_max),
                            'instance': instance_shortname,
                            'runtime': runtime,
                            'objective': obj_val,
                            'gap': mip_gap,
                            'nodes': milp_nodes,
                            'columns': None,            # MILP has no CG columns
                            'num_vars': milp_num_cols,
                            'UB': milp_ub,
                            'LB': milp_lb,
                            'depot_revisit_time': milp_depot_revisit_time,
                            'absm_visit_time': milp_absm_visit_time,
                            'log_file': log_path
                        })

                        print(f"[REPORT][MILP] columns(N/A; vars={milp_num_cols}) | "
                              f"nodes={milp_nodes} | UB={milp_ub} | LB={milp_lb} | "
                              f"gap={mip_gap}")
                        print(f"MILP runtime: {runtime:.2f}s, objective: {obj_val}, gap: {mip_gap}, "
                              f"depot_revisit_time: {milp_depot_revisit_time:.2f}, "
                              f"absm_visit_time: {milp_absm_visit_time:.2f}")

                    elif model_name == 'BP_Labeling':
                        if skip_cg:
                            print("Skipping BP_Labeling due to failed greedy solution.")
                            continue

                        start = time.time()
                        print("\n" + "=" * 100)
                        print("Solution Method: Branch and Price (Labeling)")
                        print("=" * 100)

                        bp_result = branch_and_price_labeling(
                            DC=DC, C=C, G=G, V=V, D=D, V_prime=V_prime,
                            t_ij=t_ij, w=w, Q=Q, T_full=T_full, T_max=T_max,
                            t_swap=t_swap,
                            positions=positions,
                            instance_name=instance_name,
                            route=greedy_route, T_r_init=greedy_T_r_init,
                            a_ir_init=greedy_a_ir_init,
                            time_limit=time_limit,
                            output_dir=base_output_dir
                        )

                        runtime = time.time() - start

                        # --- Compute depot revisit time and ABSM visit time ---
                        depot_revisit_time = 0.0
                        absm_visit_time = 0.0

                        if bp_result['solution'] and bp_result['routes']:
                            # Group sub-routes by drone
                            drone_routes = {}
                            for col_id, drone_k, _ in bp_result['solution']:
                                drone_routes.setdefault(drone_k, []).append(
                                    bp_result['routes'][col_id]
                                )

                            for drone_k, subroutes in drone_routes.items():
                                # Depot revisit time: for N sub-routes, the
                                # "internal" depot legs are the return of r_i
                                # and departure of r_{i+1} for i=1..N-1.
                                # First departure and last return are excluded.
                                if len(subroutes) > 1:
                                    for idx in range(len(subroutes) - 1):
                                        last_cust = subroutes[idx][-2]   # node before final 0
                                        first_cust = subroutes[idx + 1][1]  # node after initial 0
                                        depot_revisit_time += t_ij[last_cust, 0]
                                        depot_revisit_time += t_ij[0, first_cust]

                                # ABSM visit time: all legs into/out of ABSM nodes
                                for seq in subroutes:
                                    for a, b in zip(seq[:-1], seq[1:]):
                                        if a in G or b in G:
                                            absm_visit_time += t_ij[a, b]

                        results.append({
                            'model': 'BP_Labeling',
                            'config': (num_customers, absms_num, max_drones, Q, T_full, T_max),
                            'instance': instance_shortname,
                            'runtime': runtime,
                            'objective': bp_result['objective'],
                            'gap': bp_result['gap'],
                            'nodes': bp_result['nodes'],
                            'columns': bp_result.get('total_columns'),
                            'num_vars': None,
                            'UB': bp_result['objective'],
                            'LB': bp_result['lower_bound'],
                            'depot_revisit_time': depot_revisit_time,
                            'absm_visit_time': absm_visit_time,
                            'log_file': log_path
                        })

                        print(f"[REPORT][BP_Labeling] columns={bp_result.get('total_columns')} | "
                              f"nodes={bp_result['nodes']} | "
                              f"UB={bp_result['objective']} | "
                              f"LB={bp_result['lower_bound']} | "
                              f"gap={bp_result['gap']}")
                        print(f"BP_Labeling runtime: {runtime:.2f}s, "
                              f"objective: {bp_result['objective']}, "
                              f"LB: {bp_result['lower_bound']}, "
                              f"gap: {bp_result['gap']}, "
                              f"status: {bp_result['status']}, "
                              f"nodes: {bp_result['nodes']}, "
                              f"depot_revisit_time: {depot_revisit_time:.2f}, "
                              f"absm_visit_time: {absm_visit_time:.2f}")

            except Exception as e:
                print(f"[ERROR] Failed to solve {instance_name} ({model_name}): {str(e)}")
                continue
            
            
# ---------- Results ----------
df_results = pd.DataFrame(results)
print("\n=== Instance Results ===")
print(df_results)

# ---------- Case Summary CSV ----------
if not df_results.empty:
    config_cols = pd.DataFrame(
        df_results['config'].tolist(),
        columns=['C', 'G', 'D', 'Q', 'T_full', 'T_max']
    )

    df_results_expanded = pd.concat(
        [df_results.drop(columns=['config']).reset_index(drop=True), config_cols],
        axis=1
    )

    # Ensure new metric columns exist even if a model never ran
    for col in ['nodes', 'columns', 'UB', 'LB']:
        if col not in df_results_expanded.columns:
            df_results_expanded[col] = None

    summary_long = df_results_expanded.groupby(
        ['C', 'G', 'D', 'Q', 'T_full', 'T_max', 'model'],
        as_index=False
    ).agg(
        avg_obj=('objective', 'mean'),
        avg_runtime=('runtime', 'mean'),
        avg_gap=('gap', 'mean'),
        avg_nodes=('nodes', 'mean'),
        avg_columns=('columns', 'mean'),
        avg_UB=('UB', 'mean'),
        avg_LB=('LB', 'mean'),
        num_solved=('instance', 'count')
    )

    summary_wide = summary_long.pivot_table(
        index=['C', 'G', 'D', 'Q', 'T_full', 'T_max'],
        columns='model',
        values=['avg_obj', 'avg_runtime', 'avg_gap', 'avg_nodes',
                'avg_columns', 'avg_UB', 'avg_LB', 'num_solved'],
        aggfunc='first'
    )

    summary_wide.columns = [
        f"{metric}_{model}" for metric, model in summary_wide.columns
    ]
    summary_wide = summary_wide.reset_index()

    summary_wide = summary_wide.rename(columns={
        # MILP
        'avg_obj_MILP': 'Avg. MILP_obj',
        'avg_UB_MILP': 'Avg. MILP_UB',
        'avg_LB_MILP': 'Avg. MILP_LB',
        'avg_gap_MILP': 'Avg. MILP_gap',
        'avg_nodes_MILP': 'Avg. MILP_nodes',
        'avg_columns_MILP': 'Avg. MILP_columns',
        'avg_runtime_MILP': 'Avg. MILP_runtime',
        'num_solved_MILP': 'MILP_num_solved',
        # B&P Labeling
        'avg_obj_BP_Labeling': 'Avg. BP_Labeling_obj',
        'avg_UB_BP_Labeling': 'Avg. BP_Labeling_UB',
        'avg_LB_BP_Labeling': 'Avg. BP_Labeling_LB',
        'avg_gap_BP_Labeling': 'Avg. BP_Labeling_gap',
        'avg_nodes_BP_Labeling': 'Avg. BP_Labeling_nodes',
        'avg_columns_BP_Labeling': 'Avg. BP_Labeling_columns',
        'avg_runtime_BP_Labeling': 'Avg. BP_Labeling_runtime',
        'num_solved_BP_Labeling': 'BP_Labeling_num_solved',
    })

    desired_columns = [
        'C', 'G', 'D', 'Q', 'T_full', 'T_max',
        # MILP
        'Avg. MILP_obj', 'Avg. MILP_UB', 'Avg. MILP_LB',
        'Avg. MILP_gap', 'Avg. MILP_nodes', 'Avg. MILP_columns',
        'Avg. MILP_runtime', 'MILP_num_solved',
        # B&P
        'Avg. BP_Labeling_obj', 'Avg. BP_Labeling_UB', 'Avg. BP_Labeling_LB',
        'Avg. BP_Labeling_gap', 'Avg. BP_Labeling_nodes', 'Avg. BP_Labeling_columns',
        'Avg. BP_Labeling_runtime', 'BP_Labeling_num_solved',
    ]
    for col in desired_columns:
        if col not in summary_wide.columns:
            summary_wide[col] = None
    summary_wide = summary_wide[desired_columns]

    summary_wide = summary_wide.round({
        'Avg. MILP_obj': 2, 'Avg. MILP_UB': 2, 'Avg. MILP_LB': 2,
        'Avg. MILP_gap': 4, 'Avg. MILP_nodes': 1, 'Avg. MILP_columns': 1,
        'Avg. MILP_runtime': 2,
        'Avg. BP_Labeling_obj': 2, 'Avg. BP_Labeling_UB': 2, 'Avg. BP_Labeling_LB': 2,
        'Avg. BP_Labeling_gap': 4, 'Avg. BP_Labeling_nodes': 1, 'Avg. BP_Labeling_columns': 1,
        'Avg. BP_Labeling_runtime': 2,
    })

    summary_csv_path = os.path.join(base_output_dir, 'case_summary.csv')
    summary_wide.to_csv(summary_csv_path, index=False)

    print("\n=== Case Summary ===")
    print(summary_wide.to_string(index=False))
    print(f"\nCase summary CSV saved to: {summary_csv_path}")
else:
    print("\nNo results available to create case summary CSV.")

print(f"\nLog outputs are saved under: {log_output_dir}")

# ---------- Sensitivity Analysis CSV ----------
if not df_results.empty:
    df_sens = pd.DataFrame(results)
    config_cols_sens = pd.DataFrame(
        df_sens['config'].tolist(),
        columns=['C', 'G', 'D', 'Q', 'T_full', 'T_max']
    )
    df_sens = pd.concat(
        [df_sens.drop(columns=['config']).reset_index(drop=True), config_cols_sens],
        axis=1
    )

    # Fill missing columns
    for col in ['depot_revisit_time', 'absm_visit_time']:
        if col not in df_sens.columns:
            df_sens[col] = None

    # Filter to MILP and BP_Labeling only
    df_sens = df_sens[df_sens['model'].isin(['MILP', 'BP_Labeling'])].copy()

    if not df_sens.empty:
        sens_long = df_sens.groupby(
            ['C', 'G', 'D', 'Q', 'T_full', 'T_max', 'model'],
            as_index=False
        ).agg(
            avg_obj=('objective', 'mean'),
            avg_depot_revisit=('depot_revisit_time', 'mean'),
            avg_absm_visit=('absm_visit_time', 'mean'),
        )

        sens_wide = sens_long.pivot_table(
            index=['C', 'G', 'D', 'Q', 'T_full', 'T_max'],
            columns='model',
            values=['avg_obj', 'avg_depot_revisit', 'avg_absm_visit'],
            aggfunc='first'
        )
        sens_wide.columns = [
            f"{metric}_{model}" for metric, model in sens_wide.columns
        ]
        sens_wide = sens_wide.reset_index()

        sens_wide = sens_wide.rename(columns={
            'avg_obj_MILP': 'MILP_obj',
            'avg_depot_revisit_MILP': 'MILP_depot_revisit_time',
            'avg_absm_visit_MILP': 'MILP_absm_visit_time',
            'avg_obj_BP_Labeling': 'BP_obj',
            'avg_depot_revisit_BP_Labeling': 'BP_depot_revisit_time',
            'avg_absm_visit_BP_Labeling': 'BP_absm_visit_time',
        })

        sens_desired = [
            'C', 'G', 'D', 'Q', 'T_full', 'T_max',
            'MILP_obj', 'MILP_depot_revisit_time', 'MILP_absm_visit_time',
            'BP_obj', 'BP_depot_revisit_time', 'BP_absm_visit_time',
        ]
        for col in sens_desired:
            if col not in sens_wide.columns:
                sens_wide[col] = None
        sens_wide = sens_wide[sens_desired]

        sens_wide = sens_wide.round({
            'MILP_obj': 2,
            'MILP_depot_revisit_time': 2,
            'MILP_absm_visit_time': 2,
            'BP_obj': 2,
            'BP_depot_revisit_time': 2,
            'BP_absm_visit_time': 2,
        })

        sens_csv_path = os.path.join(base_output_dir, 'sensitivity_analysis.csv')
        sens_wide.to_csv(sens_csv_path, index=False)

        print("\n=== Sensitivity Analysis ===")
        print(sens_wide.to_string(index=False))
        print(f"\nSensitivity analysis CSV saved to: {sens_csv_path}")