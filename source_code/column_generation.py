#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon May  5 15:29:56 2025

@author: rakesh
"""

from gurobipy import Model, GRB
import gurobipy as gp
# from model import model_run
import matplotlib.pyplot as plt
from collections import defaultdict, namedtuple
import heapq
import os
import time
import heapq
import gc
from heapq import heappush, heappop


def master_problem(R, D, T_r, a_ir, C, T_max, relax=False):
    try:
        print("Solving RMP")
        m = gp.Model("Master_problem")
        m.setParam('OutputFlag', 0)
        m.setParam('Threads', 8)   # set this to your CPU core count

        if relax:
            m.setParam('Method', 2)   # Dual Simplex, or try 3 for Barrier
        else:
            m.setParam('MIPFocus', 3)  # Focus on best bound, or try 2 for feasible
            m.setParam('Cuts', 1)
            m.setParam('Heuristics', 0.5)
            m.setParam('Presolve', 1)
    
        customer_constrs = {}
        drone_time_constrs = {}
        
        vtype = GRB.CONTINUOUS if relax else GRB.BINARY
        x_rk = m.addVars(sorted(R), D, vtype=vtype, name="x")
        
        m.setObjective(
            gp.quicksum(T_r[r] * x_rk[r,k] for r in R for k in D), GRB.MINIMIZE)
        
        for i in C:
            customer_routes = [r for r in R if a_ir.get((i, r), 0) == 1]
            customer_constrs[i] = m.addConstr(
                gp.quicksum(x_rk[r, k] for k in D for r in customer_routes) == 1,
                name=f"customer_served_once_{i}"
            )

        for k in D:
            drone_time_constrs[k] = m.addConstr(
                gp.quicksum(T_r[r] * x_rk[r,k] for r in R) <= T_max, 
                                    name=f"total_route_under_limit_{k}"
                )
        
        m.update()
        m.optimize()
        
        if m.Status == GRB.OPTIMAL:
            print("Total Time:", round(m.ObjVal,2))
            # print(f"Solution Gap: {m.MIPGap:.4f} ({m.MIPGap * 100:.2f}%)")
            for var in m.getVars():
                if var.X != 0:
                    print(f"{var.varName}: {var.X:.4f}")
    
            if relax:
                pi_i = {i: customer_constrs[i].Pi for i in C}
                pi_k = {k: drone_time_constrs[k].Pi for k in D}
                selected_routes = []
                for r in R:
                    for k in D:
                        var_val = x_rk[r, k].X
                        if var_val != 0:
                            selected_routes.append((r, k, var_val))
                return pi_i, pi_k, selected_routes, m.ObjVal
            else:
                selected_routes = []
                for r in R:
                    for k in D:
                        var_val = x_rk[r, k].X
                        if var_val != 0:
                            selected_routes.append((r, k, var_val))
                return None, None, selected_routes, m.ObjVal
        print("Warning: RMP not solved to optimality.")
        return None, None, [], None
    except Exception as e:
        print("[MASTER_PROBLEM ERROR]", e)
        return None, None, [], None

def subproblem(pi_i, pi_k, DC, C, G, V, V_prime, t_ij, w, Q, T_full, T_max, t_swap, M, UB, k):
    print("Solving Pricing Problem")
    m = gp.Model("Subproblem")
    m.setParam('OutputFlag', 0)

    z_im = m.addVars(V, M, vtype=GRB.BINARY, name="z")
    b_m = m.addVars(M, vtype=GRB.CONTINUOUS, name="b")
    T_m = m.addVars(M, vtype=GRB.CONTINUOUS, name="T")

    m.setObjective(
        gp.quicksum(T_m[m_idx] for m_idx in M)
        - gp.quicksum(pi_i[i] * z_im[i, m_idx] for i in C for m_idx in M)
        - pi_k[k],
        GRB.MINIMIZE
    )
    
    m.addConstr(z_im[0,0] == 1, name="route_starts_at_depot")

    for i in V - DC:    
        m.addConstr(z_im[i,0] == 0, name=f"not_going_anywhere_{i}")
        
    m.addConstr(gp.quicksum(z_im[0,m_idx] for m_idx in range(1, UB+1)) == 1, name="returning_to_depot")
    
    for i in C:
        m.addConstr(gp.quicksum(z_im[i,m_idx] for m_idx in range(1, UB+1)) <= 1, name=f"customer_visit_once_{i}")
        
    for m_idx in range(0, UB):
        m.addConstr(
            gp.quicksum(z_im[i, m_idx] for i in V) >= gp.quicksum(z_im[i, m_idx + 1] for i in V),
            name=f"flow_consistency_{m_idx}"
        )        
        
    for i in V:
        for m_idx in range(0, UB):  
            m.addConstr(z_im[i, m_idx] + z_im[i, m_idx + 1] <= 1, name=f"no_consecutive_visits_{i}_{m_idx}")

    for m_idx in range(1, UB):
        m.addConstr(
            gp.quicksum(z_im[i, m_idx + 1] for i in V) <= 1 - z_im[0, m_idx],
            name=f"stop_after_return_to_depot_{m_idx}"
        )
                
    m.addConstr(
        gp.quicksum(w[i] * gp.quicksum(z_im[i, m_idx] for m_idx in range(1, UB + 1)) for i in V) <= Q,
        name="capacity_constraint"
    )    

    m.addConstr(b_m[0] == T_full, name="starting_battery_at_depot")
    
    
    for i in C | DC:
        for j in V:
            for m_idx in range(1, UB + 1):
                if i!=j:
                    m.addConstr(
                        b_m[m_idx] <= b_m[m_idx - 1] - t_ij[i, j] +
                        (T_full * (2 - z_im[i, m_idx - 1] - z_im[j, m_idx])),
                        name=f"battery_update_{i}_{j}_{m_idx}"
                    )
                    m.addConstr(
                        b_m[m_idx] >= b_m[m_idx - 1] - t_ij[i, j] -
                        (T_full * (2 - z_im[i, m_idx - 1] - z_im[j, m_idx])),
                        name=f"battery_update_{i}_{j}_{m_idx}"
                    )
                    
    for i in G:
        for j in V:
            for m_idx in range(1, UB+1):
                if i != j:
                    m.addConstr(
                        b_m[m_idx] <= T_full - t_ij[i, j] +
                        (T_full * (2 - z_im[i, m_idx - 1] - z_im[j, m_idx])),
                        name=f"battery_update_ABSM_{i}_{j}_{m_idx}"
                    ) 
                    m.addConstr(
                        b_m[m_idx] >= T_full - t_ij[i, j] -
                        (T_full * (2 - z_im[i, m_idx - 1] - z_im[j, m_idx])),
                        name=f"battery_update_ABSM_{i}_{j}_{m_idx}"
                    ) 
                        
    for i in V:
        for j in C | DC:
            for m_idx in range(1, UB + 1):
                if i != j:
                    m.addConstr(
                        T_m[m_idx] >= t_ij[i, j] - (T_full * (2 - z_im[i, m_idx - 1] - z_im[j, m_idx])),
                        name=f"arrival_time_{i}_{j}_{m_idx}"
                    )
                    
    for i in V:
        for j in G:
            for m_idx in range(1, UB + 1):
                if i != j:
                    m.addConstr(
                        T_m[m_idx] >= t_ij[i, j] + t_swap - (T_full * (2 - z_im[i, m_idx - 1] - z_im[j, m_idx])),
                        name=f"arrival_time_ABSM_{i}_{j}_{m_idx}"
                    )
    
    m.update()
    
    m.optimize()

    if m.status == GRB.OPTIMAL:
        reduced_cost = round(m.ObjVal, 2)
        print("Objective Function Reduced Cost:", reduced_cost)
        for v in m.getVars():
            if v.X != 0:
                print(f"{v.VarName}: {v.X:.2f}")
        step_to_node = {}
        for m_idx in M:
            for i in V:
                if z_im[i, m_idx].X != 0:
                    step_to_node[m_idx] = i
    
        a_ir_r = {i: 1 if i in step_to_node.values() else 0 for i in C}
    
        ordered_steps = sorted(step_to_node.keys())
        raw_route = [step_to_node[m_idx] for m_idx in ordered_steps]
        
        route_sequence = []
        has_started = False
        for idx, node in enumerate(raw_route):
            if not has_started:
                if node == 0:
                    route_sequence = [0] 
                    has_started = True
                continue  
            else:
                if node == 0:
                    if route_sequence[-1] != 0:
                        route_sequence.append(0)
                        break  
                    else:
                        continue  
                else:
                    if route_sequence[-1] != node: 
                        route_sequence.append(node)
        
        true_cost = sum(T_m[m_idx].X for m_idx in M)
        
        return a_ir_r, true_cost, reduced_cost, route_sequence



def subproblem_labeling(pi_i, pi_k, DC, C, G, V, V_prime, t_ij, w, Q, T_full, T_max, t_swap, k, TIME_LIMIT=None, forbidden_transitions=None):
    if forbidden_transitions is None:
        forbidden_transitions = set()

    # Label L_i = (remaining load, current node, reduced cost, remaining battery, partial route, elapsed sub-route time)
    Label = namedtuple("Label", ["q", "j", "cost", "battery", "route", "elapsed_time"])

    # F(j): nondominated labels ending at node j
    F = defaultdict(list)
    heap = []

    reduced_cost = {(i, j): t_ij[i, j] - pi_i.get(j, 0) for i in V for j in V if i != j}

    def nearest_recovery_node(node):
        recovery_nodes = [h for h in list(G) + [0] if h != node]
        if not recovery_nodes:
            return None
        return min(recovery_nodes, key=lambda h: t_ij[node, h])

    def absm_arcs_in_route(route):
        arcs = []
        for u, v in zip(route[:-1], route[1:]):
            if u in G and v in G:
                arcs.append((u, v))
        return arcs

    def violates_immediate_oscillation(route, nxt):
        # prohibit ... -> i -> j -> i with i,j in G
        return len(route) >= 2 and route[-1] in G and route[-2] in G and nxt == route[-2]

    def violates_prop1(route, i, j):
        # Proposition 1: if arc (i,j), i,j in G, already used, do not use again
        return (i, j) in absm_arcs_in_route(route)

    def violates_prop2(route, i, j):
        # Proposition 2: if route already contains i -> C' -> j, do not use arc (i,j) again
        positions_i = [idx for idx, node in enumerate(route) if node == i]
        positions_j = [idx for idx, node in enumerate(route) if node == j]

        for p in positions_i:
            for q in positions_j:
                if q > p + 1:
                    middle = route[p + 1:q]
                    if middle and all(node in C for node in middle):
                        return True
        return False

    def violates_prop3(route, i, l):
        # Proposition 3: if route already contains (i,j), prune (i,l) when t_jl <= T_full and t_il >= t_jl
        for u, v in zip(route[:-1], route[1:]):
            if u == i and v in G and v != l:
                j = v
                if t_ij[j, l] <= T_full and t_ij[i, l] >= t_ij[j, l]:
                    return True
        return False

    def dominates(L1, L2):
        # same ending node, at least as much load and battery, no worse reduced cost
        return L1.j == L2.j and L1.q >= L2.q and L1.battery >= L2.battery and L1.cost <= L2.cost

    def add_label(new_label):
        node = new_label.j

        # discard if dominated
        for old_label in F[node]:
            if dominates(old_label, new_label):
                return False

        # remove labels dominated by new_label
        F[node] = [old_label for old_label in F[node] if not dominates(new_label, old_label)]

        # insert and keep at most two labels with smallest reduced costs
        F[node].append(new_label)
        F[node] = sorted(F[node], key=lambda lab: lab.cost)[:2]

        if new_label in F[node]:
            heapq.heappush(heap, (new_label.cost, new_label))
            return True
        return False

    start_label = Label(
        q=Q,
        j=0,
        cost=-pi_k[k],
        battery=T_full,
        route=[0],
        elapsed_time=0.0
    )

    F[0].append(start_label)
    heapq.heappush(heap, (start_label.cost, start_label))

    best_label_at_end = None
    best_reduced_cost = float("inf")

    while heap:
        _, label = heapq.heappop(heap)

        # skip stale labels
        if label not in F[label.j]:
            continue

        # if depot has already been revisited after departure, the sub-route is closed
        if label.j == 0 and len(label.route) > 1:
            continue

        # route-ending return to depot
        if label.j != 0 and (label.j, 0) not in forbidden_transitions:
            return_time = t_ij[label.j, 0]
            if label.battery >= return_time:
                total_cost = label.cost + reduced_cost[label.j, 0]
                end_label = Label(
                    q=label.q,
                    j=0,
                    cost=total_cost,
                    battery=label.battery - return_time,
                    route=label.route + [0],
                    elapsed_time=label.elapsed_time + return_time
                )
                if total_cost < best_reduced_cost and len(label.route) > 1:
                    best_reduced_cost = total_cost
                    best_label_at_end = end_label

        visited_customers = set(label.route) & set(C)

        # 1) Extend to customer j in C
        for cust in set(C) - visited_customers:
            if (label.j, cust) in forbidden_transitions:
                continue

            demand = w[cust]
            travel_to_cust = t_ij[label.j, cust]

            if demand <= label.q:
                l = nearest_recovery_node(cust)
                if l is not None and travel_to_cust + t_ij[cust, l] <= label.battery:
                    new_label = Label(
                        q=label.q - demand,
                        j=cust,
                        cost=label.cost + reduced_cost[label.j, cust],
                        battery=label.battery - travel_to_cust,
                        route=label.route + [cust],
                        elapsed_time=label.elapsed_time + travel_to_cust
                    )
                    add_label(new_label)

        # 2) Extend to ABSM j in G
        for g in G:
            if g == label.j:
                continue
            if (label.j, g) in forbidden_transitions:
                continue

            travel_to_g = t_ij[label.j, g]
            l = nearest_recovery_node(g)

            if l is None:
                continue

            if travel_to_g <= label.battery and t_ij[g, l] <= T_full:
                if violates_immediate_oscillation(label.route, g):
                    continue

                if label.j in G:
                    if violates_prop1(label.route, label.j, g):
                        continue
                    # if violates_prop2(label.route, label.j, g):
                    #     continue
                    if violates_prop3(label.route, label.j, g):
                        continue

                new_label = Label(
                    q=label.q,
                    j=g,
                    cost=label.cost + reduced_cost[label.j, g] + t_swap,
                    battery=T_full,
                    route=label.route + [g],
                    elapsed_time=label.elapsed_time + travel_to_g + t_swap
                )
                add_label(new_label)

    if best_label_at_end:
        visited_customers = set(best_label_at_end.route) & set(C)
        a_ir_r = {i: int(i in visited_customers) for i in C}
        total_arc_time = best_label_at_end.elapsed_time
        return a_ir_r, total_arc_time, best_label_at_end.cost, best_label_at_end.route

    print("No feasible route found.")
    return {}, None, float("inf"), []



def precompute_neighbors(V, t_ij):
    neighbors = defaultdict(list)
    for i in V:
        for j in V:
            if i != j:
                neighbors[i].append((t_ij.get((i, j), float('inf')), j))
        neighbors[i].sort()  # Sort neighbors by travel time
    return neighbors

def find_feasible_absm(current_node, unvisited, G, t_ij_local, w, load, total_time, total_greedy_time, T_max_total, T_full, t_swap):
    for g in G:
        if g == current_node:
            continue
        t_abs = t_ij_local((current_node, g), float('inf'))
        if total_greedy_time + total_time + t_abs + t_swap > T_max_total:
            continue
        for j in unvisited:
            t_from_abs = t_ij_local((g, j), float('inf'))
            t_back = t_ij_local((j, 0), float('inf'))
            if (
                load - w[j] >= 0 and
                t_from_abs + t_back <= T_full and
                total_greedy_time + total_time + t_abs + t_swap + t_from_abs + t_back <= T_max_total
            ):
                return g
    return None

def greedy_initial_solution(DC, C, G, V, D, t_ij, w, Q, T_max, t_swap, T_full):
    unvisited = set(C)
    route = {}
    T_r = {}
    a_ir = {}
    r_id = 1
    D = list(D)
    drone_num = len(D)
    drone_index = 0
    total_greedy_time = 0
    T_max_total = T_max * drone_num
    t_ij_local = t_ij.get
    neighbors = precompute_neighbors(V, t_ij)

    while unvisited:
        current_node = 0
        route_sequence = [0]
        total_time = 0
        load = Q
        battery_used = 0
        battery = T_full

        a_ir[r_id] = {i: 0 for i in C}

        while True:
            for t_to, j in neighbors[current_node]:
                if j not in unvisited:
                    continue
                t_back = t_ij_local((j, 0), float('inf'))
                if (
                    load - w[j] >= 0 and
                    battery_used + t_to + t_back <= T_full and
                    total_greedy_time + total_time + t_to + t_back <= T_max_total
                ):
                    # Go to customer j
                    route_sequence.append(j)
                    total_time += t_to
                    battery_used += t_to
                    battery -= t_to
                    load -= w[j]
                    a_ir[r_id][j] = 1
                    current_node = j
                    unvisited.remove(j)
                    break
            else:
                # No feasible customer; check ABSM
                absm = find_feasible_absm(current_node, unvisited, G, t_ij_local, w, load, total_time, total_greedy_time, T_max_total, T_full, t_swap)
                if absm is not None:
                    t_abs = t_ij_local((current_node, absm), float('inf'))
                    route_sequence.append(absm)
                    total_time += t_abs + t_swap
                    battery_used = 0
                    battery = T_full
                    current_node = absm
                    continue

                # End route
                t_back = t_ij_local((current_node, 0), float('inf'))
                if battery_used + t_back <= T_full and total_greedy_time + total_time + t_back <= T_max_total:
                    route_sequence.append(0)
                    total_time += t_back
                break

        # Skip route if no customers were served
        if not any(i in C for i in route_sequence):
            continue

        route[r_id] = route_sequence
        T_r[r_id] = total_time
        total_greedy_time += total_time
        print(f"Greedy route {r_id}:", route_sequence)
        print(f"Total time: {total_time:.2f}")
        r_id += 1
        drone_index = (drone_index + 1) % drone_num

    print(f"Total greedy solution time: {total_greedy_time:.2f}")
    return route, T_r, a_ir




def column_generation_loop_MILP(DC, C, G, V, D, V_prime, t_ij, w, Q, T_full, T_max, t_swap, M, UB, positions,
    instance_name=None,
    route=None, T_r_init=None, a_ir_init=None):
    
    iteration = 1
    RMP_objectives = []
    reduced_costs = []
    
    if route is None or T_r_init is None or a_ir_init is None:
        raise ValueError("Initial solution must be provided!")

    R = set(route.keys())
    T_r = {}
    a_ir = {}
    for r_id in R:
        T_r[r_id] = T_r_init[r_id]
        for i in C:
            a_ir[(i, r_id)] = a_ir_init[r_id].get(i, 0)

    route_sequences = {}
    for r_id in R:
        raw_route = route[r_id]
        cleaned_route = []
        has_left_depot = False
        for node in raw_route:
            if node == 0:
                if not has_left_depot:
                    cleaned_route.append(0)
                else:
                    break
            else:
                cleaned_route.append(node)
                has_left_depot = True
        if has_left_depot and cleaned_route[-1] != 0:
            cleaned_route.append(0)
        route_sequences[r_id] = cleaned_route
    while True:
        print(f"\n--- Iteration {iteration} ---")
        pi_i, pi_k, selected_routes, rmp_obj_val = master_problem(sorted(R), D, T_r, a_ir, C, T_max, relax=True)        
      
        RMP_objectives.append(rmp_obj_val)
        
        best_reduced_cost = 0
        best_a_ir_r = None
        best_true_cost = None
        
        # for k in [1]:
        for k in D:
            a_ir_r, true_cost, reduced_cost, route_sequence = subproblem(
                pi_i, pi_k, DC, C, G, V, V_prime, t_ij, w, Q, T_full, T_max, t_swap, M, UB, k
            )

            print(f"Reduced cost = {reduced_cost}")
            if reduced_cost <= best_reduced_cost:
                best_reduced_cost = reduced_cost
                # best_k = k
                best_a_ir_r = a_ir_r
                best_true_cost = true_cost
        reduced_costs.append(best_reduced_cost)
        
        if best_reduced_cost >= -1e-5 or best_a_ir_r is None:
            print("No improving column found or all reduced costs are positive.")
            break
        
        r_id = max(R) + 1
        R.add(r_id)
        T_r[r_id] = best_true_cost
        for i in C:
            a_ir[(i, r_id)] = best_a_ir_r.get(i, 0)
        route_sequences[r_id] = route_sequence
        print(f"Final Route {r_id}: {route_sequence}")
        iteration += 1
    
    # === Final Master Problem as Integer ===
    print("\n--- Final Integer Master Problem ---")
    _, _, selected_routes, final_total_cost = master_problem(sorted(R), D, T_r, a_ir, C, T_max, relax=False)

    if final_total_cost is not None:
        print(f"\nFinal total time (Integer RMP Objective Value): {final_total_cost:.2f}")
    else:
        print("\nFinal total time (Integer RMP Objective Value): None (model not solved or infeasible)")

    for r, k, _ in selected_routes:
        print(f"\nFinal Route {r}: {route_sequences[r]}")
        print(f"Route Time (T_r[{r}]): {T_r[r]:.2f}")
        
    # === Visualizations and Saving Results ===
    iterations = list(range(len(RMP_objectives)))
    plt.figure(figsize=(10, 6))

    plt.subplot(2, 1, 1)
    plt.plot(iterations, RMP_objectives, 'bo-', label='RMP Objective')
    plt.ylabel('RMP Objective')
    plt.grid(True)

    plt.subplot(2, 1, 2)
    plt.plot(iterations, reduced_costs, 'r^-', label='PP Reduced Cost')
    plt.xlabel('Iteration')
    plt.ylabel('PP Reduced Cost')
    plt.grid(True)
    plt.suptitle('VRPD - Column Generation (Pricing Problem with MILP)', fontsize=14)
    plt.tight_layout()
    plt.show()

    # Dynamic Path Handling - Syncs with run.py
    case_dir = os.path.join('model_outputs_LATEST_with_BP', instance_name)
    os.makedirs(case_dir, exist_ok=True) 
    
    # We define the method here so 'title' logic isn't needed
    plot_filename = f"{instance_name}_CG_MILP.png"
    plot_path = os.path.join(case_dir, plot_filename)

    plot_final_routes(route_sequences, positions, selected_routes, G,
                      title="Final Optimized Routes (CG-MILP)",
                      save_path=plot_path)

    return R, T_r, a_ir, final_total_cost

def column_generation_loop_labeling(
    DC, C, G, V, D, V_prime, t_ij, w, Q, T_full, T_max, t_swap, M, UB, positions,
    instance_name=None,
    route=None, T_r_init=None, a_ir_init=None):
    
    iteration = 1
    RMP_objectives = []
    reduced_costs = []
    
    if route is None or T_r_init is None or a_ir_init is None:
        raise ValueError("Initial solution must be provided!")

    R = set(route.keys())
    T_r = {}
    a_ir = {}
    for r_id in R:
        T_r[r_id] = T_r_init[r_id]
        for i in C:
            a_ir[(i, r_id)] = a_ir_init[r_id].get(i, 0)
        print(f"Initial Route {r_id}: {route[r_id]}")

    route_sequences = {}
    for r_id in R:
        raw_route = route[r_id]
        cleaned_route = []
        has_left_depot = False
        for node in raw_route:
            if node == 0:
                if not has_left_depot:
                    cleaned_route.append(0)
                else:
                    break
            else:
                cleaned_route.append(node)
                has_left_depot = True
        if has_left_depot and cleaned_route[-1] != 0:
            cleaned_route.append(0)
        route_sequences[r_id] = cleaned_route
    while True:
        print(f"\n--- Iteration {iteration} ---")
        start_RMP = time.time()
        pi_i, pi_k, selected_routes, rmp_obj_val = master_problem(sorted(R), D, T_r, a_ir, C, T_max, relax=True)        
        end_RMP = time.time()
        elapsed_RMP = end_RMP - start_RMP
        print("elapsed_RMP:", elapsed_RMP)
        if rmp_obj_val is None:
            print("RMP failed or did not return a valid objective. Skipping iteration.")
            break

        RMP_objectives.append(rmp_obj_val)
        
        best_reduced_cost = 0
        best_a_ir_r = None
        best_true_cost = None
        
        # for k in [1]:
        for k in D:
            start_labeling = time.time()
            a_ir_r, true_cost, reduced_cost, route_sequence = subproblem_labeling(
                pi_i, pi_k, DC, C, G, V, V_prime, t_ij, w, Q, T_full, T_max, t_swap, k
            )
            end_labeling = time.time()
            elapsed_labeling = end_labeling - start_labeling
            print("elapsed_labeling:", elapsed_labeling)
            print(f"Reduced cost = {reduced_cost}")
            if reduced_cost <= best_reduced_cost:
                best_reduced_cost = reduced_cost
                best_a_ir_r = a_ir_r
                best_true_cost = true_cost
        reduced_costs.append(round(best_reduced_cost, 2))
        
        # stopping if RC becomes positive 
        if best_reduced_cost >= -1e-5 or best_a_ir_r is None:
            print("No improving column found or all reduced costs are positive.")
            break

        r_id = max(R) + 1
        R.add(r_id)
        T_r[r_id] = best_true_cost
        for i in C:
            a_ir[(i, r_id)] = best_a_ir_r.get(i, 0)
        route_sequences[r_id] = route_sequence
        print(f"Final Route {r_id}: {route_sequence}")
        iteration += 1

    print("Column generation complete.")
    # === Final Master Problem as Integer ===
    print("\n--- Final Integer Master Problem ---")
    _, _, selected_routes, final_total_cost = master_problem(sorted(R), D, T_r, a_ir, C, T_max, relax=False)
    if final_total_cost is not None:
        print(f"\nFinal total time (Integer RMP Objective Value): {final_total_cost:.2f}")
    else:
        print("\nFinal total time (Integer RMP Objective Value): None (model not solved or infeasible)")

    for r, k, _ in selected_routes:
        print(f"\nFinal Route {r}: {route_sequences[r]}")
        print(f"Route Time (T_r[{r}]): {T_r[r]:.2f}")

    # === Visualizations and Saving Results ===
    iterations = list(range(len(RMP_objectives)))
    plt.figure(figsize=(10, 6))

    plt.subplot(2, 1, 1)
    plt.plot(iterations, RMP_objectives, 'bo-', label='RMP Objective')
    plt.ylabel('RMP Objective')
    plt.grid(True)

    plt.subplot(2, 1, 2)
    plt.plot(iterations, reduced_costs, 'r^-', label='PP Reduced Cost')
    plt.xlabel('Iteration')
    plt.ylabel('PP Reduced Cost')
    plt.grid(True)
    plt.suptitle('VRPD - Column Generation (Pricing Problem with Labeling Algorithm)', fontsize=14)
    plt.tight_layout()
    plt.show()

    # Dynamic Path Handling - Syncs with run.py
    case_dir = os.path.join('model_outputs_LATEST_with_BP', instance_name)
    os.makedirs(case_dir, exist_ok=True)

    plot_filename = f"{instance_name}_CG_Labeling.png"
    plot_path = os.path.join(case_dir, plot_filename)

    plot_final_routes(route_sequences, positions, selected_routes, G,
                      title="Final Optimized Routes (CG-Labeling)",
                      save_path=plot_path)

    return R, T_r, a_ir, final_total_cost


def plot_final_routes(route_sequences, positions, selected_routes, G, title="Final Optimized Routes", save_path=None):
    plt.figure(figsize=(12, 10))
    color_map = plt.get_cmap('tab10')  # You can also try 'Set1', 'tab20', etc.

    # Plot all nodes
    for node, (x, y) in positions.items():
        if node == 0:
            plt.scatter(x, y, color='green', s=100)
            plt.annotate("DC", (x, y), fontsize=10, fontweight='bold')
        elif node in G:
            plt.scatter(x, y, color='blue', s=60)
            plt.annotate(f"A{node}", (x, y), fontsize=9)
        else:
            plt.scatter(x, y, color='orange', s=50, alpha=0.5)
            plt.annotate(str(node), (x, y), fontsize=8)

    # Plot directional arrows for each selected route with a different color
    for idx, (r, k, val) in enumerate(selected_routes):
        route = route_sequences[r]
        color = color_map(idx % 10)  # Cycle through up to 10 distinct colors

        for i in range(len(route) - 1):
            x_start, y_start = positions[route[i]]
            x_end, y_end = positions[route[i+1]]
            plt.annotate("",
                         xy=(x_end, y_end),
                         xytext=(x_start, y_start),
                         arrowprops=dict(arrowstyle="->", color=color, lw=1),
                         label=f"Route {r} (Drone {k})" if i == 0 else None)

    plt.title(title)
    plt.xlabel("X Coordinate")
    plt.ylabel("Y Coordinate")
    plt.grid(True)
    if save_path is not None:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.show()
