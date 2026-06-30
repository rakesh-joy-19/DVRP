#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Branch-and-Price for the Drone VRP column-generation framework.
(Single-column variant with labeling algorithm pricing.)

Branching rule : arc (transition) branching on (i, j) pairs.
  Left child  – transition (i, j) forbidden in every column.
  Right child – at least one selected column must contain (i, j)
                (enforced at integer-feasibility check, NOT per-column).

Pricing oracle: labeling algorithm (subproblem_labeling from column_generation.py).

Node selection: best-bound (min-heap on LP lower bound).

Time budget: a single wall-clock limit (default 3600 s) is propagated as
  Gurobi TimeLimit to every RMP solve and checked between pricing calls.
"""

import copy
import heapq
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import gurobipy as gp
from gurobipy import GRB

from column_generation import subproblem_labeling, plot_final_routes

EPS = 1e-6


# =========================================================================
# Data classes
# =========================================================================

@dataclass
class Column:
    column_id: int
    drone_id: int
    node_sequence: List[int]
    customer_set: Set[int]
    transition_set: Set[Tuple[int, int]]
    total_time: float
    incidence: Dict[int, int]

    def contains_transition(self, i: int, j: int) -> bool:
        return (i, j) in self.transition_set

    def serves_customer(self, c: int) -> bool:
        return c in self.customer_set


@dataclass
class BBNode:
    node_id: int
    parent_id: Optional[int]
    depth: int
    forbidden_transitions: Set[Tuple[int, int]]
    required_transitions: Set[Tuple[int, int]]
    columns: List[Column]
    # Customer-drone assignment branching (fallback when arc branching fails)
    forced_customer_drone: Set[Tuple[int, int]] = field(default_factory=set)
    #   (i, k) in forced  => drone k MUST serve customer i
    blocked_customer_drone: Set[Tuple[int, int]] = field(default_factory=set)
    #   (i, k) in blocked => drone k must NOT serve customer i
    lp_obj: Optional[float] = None
    status: str = "pending"


@dataclass
class PricingResult:
    column: Optional[Column]
    reduced_cost: float
    feasible: bool


# =========================================================================
# Helpers
# =========================================================================

def _remaining(wall_start: float, time_limit: float) -> float:
    return max(0.0, time_limit - (time.time() - wall_start))


def _time_is_up(wall_start: float, time_limit: float) -> bool:
    return time.time() - wall_start >= time_limit


def _transitions_from_sequence(seq: List[int]) -> Set[Tuple[int, int]]:
    return {(seq[i], seq[i + 1]) for i in range(len(seq) - 1)}


def _column_violates_forbidden(col: Column,
                               forbidden: Set[Tuple[int, int]]) -> bool:
    return bool(col.transition_set & forbidden)


def _build_column(col_id: int, drone_id: int, node_sequence: List[int],
                  total_time: float, C: Set[int]) -> Column:
    cust = {n for n in node_sequence if n in C}
    inc = {i: (1 if i in cust else 0) for i in C}
    trans = _transitions_from_sequence(node_sequence)
    return Column(
        column_id=col_id,
        drone_id=drone_id,
        node_sequence=list(node_sequence),
        customer_set=cust,
        transition_set=trans,
        total_time=total_time,
        incidence=inc,
    )


# =========================================================================
# Restricted Master Problem
# =========================================================================

def master_problem_bp(columns: List[Column], D: Set[int], C: Set[int],
                      T_max: float,
                      required_transitions: Set[Tuple[int, int]] = None,
                      forced_customer_drone: Set[Tuple[int, int]] = None,
                      blocked_customer_drone: Set[Tuple[int, int]] = None,
                      relax: bool = True,
                      wall_start: float = None,
                      time_limit: float = None):
    """
    Build and solve the RMP over the given column pool.

    Required transitions are enforced as LP constraints:
      for each required arc (i,j), at least one selected column
      must contain that arc.

    Customer-drone assignment branching constraints:
      forced  (i,k): Σ_{r: a_ir=1} x_{r,k} >= 1  (drone k must serve i)
      blocked (i,k): Σ_{r: a_ir=1} x_{r,k} = 0    (drone k must NOT serve i)

    Returns (pi_i, pi_k, lp_x, obj_val)
      pi_i : dict[int, float]              – customer duals (relax only)
      pi_k : dict[int, float]              – drone duals   (relax only)
      lp_x : dict[(col_id, drone_id), float] – primal values
      obj  : float | None
    """
    if required_transitions is None:
        required_transitions = set()
    if forced_customer_drone is None:
        forced_customer_drone = set()
    if blocked_customer_drone is None:
        blocked_customer_drone = set()

    try:
        R = sorted(col.column_id for col in columns)
        T_r = {col.column_id: col.total_time for col in columns}
        a_ir = {}
        for col in columns:
            for i in C:
                a_ir[(i, col.column_id)] = col.incidence.get(i, 0)

        col_map = {col.column_id: col for col in columns}

        m = gp.Model("RMP_BP")
        m.setParam('OutputFlag', 0)
        m.setParam('Threads', 8)

        if wall_start is not None and time_limit is not None:
            rem = _remaining(wall_start, time_limit)
            if rem <= 0:
                return None, None, {}, None
            m.setParam('TimeLimit', rem)

        if relax:
            m.setParam('Method', 2)
        else:
            m.setParam('MIPFocus', 3)
            m.setParam('Cuts', 1)
            m.setParam('Heuristics', 0.5)
            m.setParam('Presolve', 1)

        customer_constrs = {}
        drone_constrs = {}

        vtype = GRB.CONTINUOUS if relax else GRB.BINARY
        x_rk = m.addVars(R, D, vtype=vtype, name="x")

        m.setObjective(
            gp.quicksum(T_r[r] * x_rk[r, k] for r in R for k in D), GRB.MINIMIZE)

        for i in C:
            customer_routes = [r for r in R if a_ir.get((i, r), 0) == 1]
            customer_constrs[i] = m.addConstr(
                gp.quicksum(x_rk[r, k] for k in D for r in customer_routes) == 1,
                name=f"customer_served_once_{i}"
            )

        for k in D:
            drone_constrs[k] = m.addConstr(
                gp.quicksum(T_r[r] * x_rk[r, k] for r in R) <= T_max,
                name=f"total_route_under_limit_{k}"
            )

        for arc in required_transitions:
            arc_routes = [r for r in R if arc in col_map[r].transition_set]
            if arc_routes:
                m.addConstr(
                    gp.quicksum(x_rk[r, k] for k in D for r in arc_routes) >= 1,
                    name=f"required_arc_{arc[0]}_{arc[1]}"
                )

        # Customer-drone forced: drone k MUST serve customer i
        for (cust, drone) in forced_customer_drone:
            cust_routes = [r for r in R if a_ir.get((cust, r), 0) == 1]
            if cust_routes:
                m.addConstr(
                    gp.quicksum(x_rk[r, drone] for r in cust_routes) >= 1,
                    name=f"forced_cust_{cust}_drone_{drone}"
                )

        # Customer-drone blocked: drone k must NOT serve customer i
        for (cust, drone) in blocked_customer_drone:
            cust_routes = [r for r in R if a_ir.get((cust, r), 0) == 1]
            if cust_routes:
                m.addConstr(
                    gp.quicksum(x_rk[r, drone] for r in cust_routes) == 0,
                    name=f"blocked_cust_{cust}_drone_{drone}"
                )

        m.update()
        m.optimize()

        if m.Status == GRB.OPTIMAL:
            if relax:
                pi_i = {i: customer_constrs[i].Pi for i in C}
                pi_k = {k: drone_constrs[k].Pi for k in D}
                lp_x = {}
                for r in R:
                    for k in D:
                        val = x_rk[r, k].X
                        if val > EPS:
                            lp_x[(r, k)] = val
                return pi_i, pi_k, lp_x, m.ObjVal
            else:
                lp_x = {}
                for r in R:
                    for k in D:
                        val = x_rk[r, k].X
                        if val > EPS:
                            lp_x[(r, k)] = val
                return None, None, lp_x, m.ObjVal

        if m.Status == GRB.INFEASIBLE:
            return None, None, {}, float("inf")

        return None, None, {}, None

    except Exception as e:
        print(f"  [RMP_BP ERROR] {e}")
        return None, None, {}, None


# =========================================================================
# Pricing (wraps the labeling algorithm)
# =========================================================================

def solve_pricing(pi_i: Dict[int, float], pi_k: Dict[int, float],
                  drone_id: int, forbidden: Set[Tuple[int, int]],
                  DC, C, G, V, V_prime,
                  t_ij, w, Q, T_full, T_max, t_swap,
                  next_col_id: int) -> PricingResult:
    """
    Call the labeling algorithm for *drone_id* with forbidden arcs
    enforced inside the labeling (arcs in *forbidden* are never extended).
    """
    a_ir_r, true_cost, rc, route_seq = subproblem_labeling(
        pi_i, pi_k, DC, C, G, V, V_prime,
        t_ij, w, Q, T_full, T_max, t_swap, drone_id,
        forbidden_transitions=forbidden,
    )

    if a_ir_r is None or not a_ir_r or rc is None or rc == float("inf"):
        return PricingResult(column=None, reduced_cost=0.0, feasible=False)

    col = _build_column(next_col_id, drone_id, route_seq, true_cost, C)

    return PricingResult(column=col, reduced_cost=rc, feasible=True)


# =========================================================================
# Column generation at a single B&B node
# =========================================================================

def cg_at_node(node: BBNode, D, C, G, V, V_prime, DC,
               t_ij, w, Q, T_full, T_max, t_swap,
               next_col_id: List[int],
               wall_start: float, time_limit: float,
               max_cg_iter: int = 500):
    """
    Run column generation to LP optimality at *node*.

    Adds only the single best negative-reduced-cost column per CG
    iteration (across all drones). Pricing via labeling algorithm.

    Mutates node.columns (appends new columns) and sets node.lp_obj.
    Returns (lp_x, obj) or None if infeasible.
    """
    columns = node.columns
    forbidden = node.forbidden_transitions
    required = node.required_transitions
    forced_cd = node.forced_customer_drone
    blocked_cd = node.blocked_customer_drone

    # Build per-drone set of blocked customers for pricing
    blocked_custs_for_drone: Dict[int, Set[int]] = {}
    for (cust, drone) in blocked_cd:
        blocked_custs_for_drone.setdefault(drone, set()).add(cust)

    lp_x: Dict = {}
    obj: Optional[float] = None

    for it in range(max_cg_iter):
        if _time_is_up(wall_start, time_limit):
            print(f"    [CG] Time limit at iteration {it}.")
            break

        pi_i, pi_k, lp_x, obj = master_problem_bp(
            columns, D, C, T_max,
            required_transitions=required,
            forced_customer_drone=forced_cd,
            blocked_customer_drone=blocked_cd,
            relax=True,
            wall_start=wall_start, time_limit=time_limit,
        )

        if pi_i is None:
            if obj == float("inf"):
                node.status = "infeasible"
                return None
            node.status = "infeasible"
            return None

        best_pr: Optional[PricingResult] = None
        best_rc = -EPS

        for k in D:
            if _time_is_up(wall_start, time_limit):
                break

            # Combine arc-forbidden with customer-blocked for this drone:
            # any arc leading TO a blocked customer is forbidden for this drone
            drone_forbidden = set(forbidden)
            for blocked_cust in blocked_custs_for_drone.get(k, set()):
                for node_i in V:
                    if node_i != blocked_cust:
                        drone_forbidden.add((node_i, blocked_cust))

            pr = solve_pricing(
                pi_i, pi_k, k, drone_forbidden,
                DC, C, G, V, V_prime,
                t_ij, w, Q, T_full, T_max, t_swap,
                next_col_id=next_col_id[0],
            )

            if pr.feasible and pr.reduced_cost < best_rc:
                best_rc = pr.reduced_cost
                pr.column.column_id = next_col_id[0]
                pr.column.drone_id = k
                best_pr = pr

        if best_pr is None or best_pr.column is None:
            break

        next_col_id[0] += 1
        columns.append(best_pr.column)
        col = best_pr.column
        print(f"    [CG iter {it}] Added column {col.column_id} "
              f"drone={col.drone_id}  RC={best_pr.reduced_cost:.4f}  "
              f"time={col.total_time:.2f}  route={col.node_sequence}")

    node.lp_obj = obj
    if obj is None:
        return None
    return lp_x, obj


# =========================================================================
# Branching: transition-based
# =========================================================================

def compute_transition_usage(columns: List[Column],
                             lp_x: Dict[Tuple[int, int], float],
                             D: Set[int]) -> Dict[Tuple[int, int], float]:
    phi: Dict[Tuple[int, int], float] = {}

    col_map = {col.column_id: col for col in columns}

    for (col_id, k), val in lp_x.items():
        col = col_map.get(col_id)
        if col is None:
            continue
        for arc in col.transition_set:
            phi[arc] = phi.get(arc, 0.0) + val
    return phi


def choose_branching_transition(
    phi: Dict[Tuple[int, int], float],
) -> Optional[Tuple[int, int]]:
    best_arc = None
    best_frac = 1.0

    for arc, val in phi.items():
        if val < EPS or val > 1.0 - EPS:
            continue
        frac = abs(val - 0.5)
        if frac < best_frac:
            best_frac = frac
            best_arc = arc
    return best_arc


# =========================================================================
# Fallback branching: customer-to-drone assignment
# =========================================================================

def choose_branching_customer_drone(
    columns: List[Column],
    lp_x: Dict[Tuple[int, int], float],
    C: Set[int],
    D: Set[int],
) -> Optional[Tuple[int, int]]:
    """
    Fallback when arc branching finds no fractional transition.

    Compute for each (customer, drone) pair the fractional assignment:
        y(i, k) = Σ_{r: a_ir=1} x_{r,k}
    Pick the (i, k) with y closest to 0.5.

    Returns (customer_i, drone_k) or None.
    """
    col_map = {col.column_id: col for col in columns}
    y: Dict[Tuple[int, int], float] = {}

    for (col_id, k), val in lp_x.items():
        col = col_map.get(col_id)
        if col is None:
            continue
        for cust in col.customer_set:
            y[(cust, k)] = y.get((cust, k), 0.0) + val

    best_pair = None
    best_frac = 1.0

    for (cust, k), val in y.items():
        if val < EPS or val > 1.0 - EPS:
            continue
        frac = abs(val - 0.5)
        if frac < best_frac:
            best_frac = frac
            best_pair = (cust, k)

    return best_pair


# =========================================================================
# Integer-feasibility check
# =========================================================================

def _is_integer_feasible(lp_x: Dict[Tuple[int, int], float],
                         columns: List[Column],
                         required_transitions: Set[Tuple[int, int]],
                         D: Set[int]) -> bool:
    for val in lp_x.values():
        if val > EPS and val < 1.0 - EPS:
            return False

    if not required_transitions:
        return True

    col_map = {col.column_id: col for col in columns}
    covered: Set[Tuple[int, int]] = set()
    for (col_id, k), val in lp_x.items():
        if val > 1.0 - EPS:
            col = col_map.get(col_id)
            if col is not None:
                covered |= col.transition_set
    return required_transitions.issubset(covered)


# =========================================================================
# Branch-and-Price main loop
# =========================================================================

def branch_and_price(
    DC, C, G, V, D, V_prime,
    t_ij, w, Q, T_full, T_max, t_swap,
    positions, instance_name,
    route, T_r_init, a_ir_init,
    time_limit: float = 3600.0,
    output_dir: str = "model_outputs_LATEST",
):
    """
    Branch-and-Price solver with labeling algorithm pricing.

    Returns dict with keys:
      objective, lower_bound, gap, solution, routes, T_r,
      nodes, time, status
    """
    wall_start = time.time()
    next_col_id = [1]

    initial_cols = _build_initial_columns(route, T_r_init, a_ir_init,
                                          C, next_col_id)

    node_counter = [0]

    def new_node(parent_id, depth, forbidden, required, cols,
                 forced_cd=None, blocked_cd=None):
        node_counter[0] += 1
        return BBNode(
            node_id=node_counter[0],
            parent_id=parent_id,
            depth=depth,
            forbidden_transitions=set(forbidden),
            required_transitions=set(required),
            columns=list(cols),
            forced_customer_drone=set(forced_cd) if forced_cd else set(),
            blocked_customer_drone=set(blocked_cd) if blocked_cd else set(),
        )

    root = new_node(None, 0, set(), set(), initial_cols)
    heap: List[Tuple[float, int, BBNode]] = [(0.0, root.node_id, root)]

    global_ub = float("inf")
    global_lb = -float("inf")
    best_lp_x: Optional[Dict] = None
    best_columns: Optional[List[Column]] = None
    best_T_r: Optional[Dict[int, float]] = None
    nodes_explored = 0
    status = "infeasible"

    print(f"\n{'='*65}")
    print(f"  BRANCH AND PRICE (LABELING)  |  {instance_name}")
    print(f"  time_limit: {time_limit}s")
    print(f"{'='*65}")

    while heap:
        if _time_is_up(wall_start, time_limit):
            status = "time_limit"
            print(f"\n[B&P] Time limit ({time_limit}s) reached "
                  f"after {nodes_explored} nodes.")
            break

        lb_est, _, cur = heapq.heappop(heap)
        nodes_explored += 1

        if lb_est >= global_ub - EPS:
            print(f"  Node {cur.node_id}: pruned by bound "
                  f"(lb={lb_est:.4f} >= ub={global_ub:.4f})")
            continue

        print(f"\n[Node {cur.node_id}] depth={cur.depth}  "
              f"forbidden={len(cur.forbidden_transitions)}  "
              f"required={len(cur.required_transitions)}  "
              f"forced_cd={len(cur.forced_customer_drone)}  "
              f"blocked_cd={len(cur.blocked_customer_drone)}  "
              f"pool={len(cur.columns)}  ub={global_ub:.4f}  "
              f"t={time.time()-wall_start:.1f}s")

        result = cg_at_node(
            cur, D, C, G, V, V_prime, DC,
            t_ij, w, Q, T_full, T_max, t_swap,
            next_col_id, wall_start, time_limit,
        )

        if result is None:
            print(f"  Node {cur.node_id}: INFEASIBLE")
            continue

        lp_x, lp_obj = result
        print(f"  LP obj: {lp_obj:.4f}  |  pool: {len(cur.columns)}")

        if lp_obj >= global_ub - EPS:
            print(f"  Node {cur.node_id}: pruned after CG")
            continue

        if _is_integer_feasible(lp_x, cur.columns, cur.required_transitions, D):
            print(f"  Node {cur.node_id}: INTEGER  obj={lp_obj:.4f}")
            if lp_obj < global_ub:
                global_ub = lp_obj
                best_lp_x = dict(lp_x)
                best_columns = list(cur.columns)
                best_T_r = {col.column_id: col.total_time
                            for col in cur.columns}
                status = "feasible"
                print(f"  *** New incumbent: {global_ub:.4f} ***")
            continue

        phi = compute_transition_usage(cur.columns, lp_x, D)
        arc = choose_branching_transition(phi)

        if arc is not None:
            # --- Primary branching: arc (transition) branching ---
            i_b, j_b = arc
            print(f"  Branching on transition ({i_b}, {j_b})  "
                  f"phi={phi[arc]:.4f}")

            left_cols = [c for c in cur.columns
                         if not c.contains_transition(i_b, j_b)]
            left = new_node(
                cur.node_id, cur.depth + 1,
                cur.forbidden_transitions | {(i_b, j_b)},
                cur.required_transitions,
                left_cols,
                forced_cd=cur.forced_customer_drone,
                blocked_cd=cur.blocked_customer_drone,
            )
            left.lp_obj = lp_obj

            right_cols = [c for c in cur.columns
                          if not _column_violates_forbidden(
                              c, cur.forbidden_transitions)]
            right = new_node(
                cur.node_id, cur.depth + 1,
                cur.forbidden_transitions,
                cur.required_transitions | {(i_b, j_b)},
                right_cols,
                forced_cd=cur.forced_customer_drone,
                blocked_cd=cur.blocked_customer_drone,
            )
            right.lp_obj = lp_obj

            heapq.heappush(heap, (lp_obj, left.node_id, left))
            heapq.heappush(heap, (lp_obj, right.node_id, right))

        else:
            # --- Fallback branching: customer-to-drone assignment ---
            cd_pair = choose_branching_customer_drone(
                cur.columns, lp_x, C, D)

            if cd_pair is None:
                print(f"  Node {cur.node_id}: no fractional variable found "
                      f"(degenerate)")
                continue

            cust_b, drone_b = cd_pair
            print(f"  Fallback branching: customer {cust_b} on drone {drone_b}")

            # Left child: drone_b must NOT serve cust_b
            # Remove columns where drone_b serves cust_b from pool
            left_cols = [c for c in cur.columns
                         if not (c.drone_id == drone_b
                                 and c.serves_customer(cust_b))]
            left = new_node(
                cur.node_id, cur.depth + 1,
                cur.forbidden_transitions,
                cur.required_transitions,
                left_cols,
                forced_cd=cur.forced_customer_drone,
                blocked_cd=cur.blocked_customer_drone | {(cust_b, drone_b)},
            )
            left.lp_obj = lp_obj

            # Right child: drone_b MUST serve cust_b
            right = new_node(
                cur.node_id, cur.depth + 1,
                cur.forbidden_transitions,
                cur.required_transitions,
                list(cur.columns),
                forced_cd=cur.forced_customer_drone | {(cust_b, drone_b)},
                blocked_cd=cur.blocked_customer_drone,
            )
            right.lp_obj = lp_obj

            heapq.heappush(heap, (lp_obj, left.node_id, left))
            heapq.heappush(heap, (lp_obj, right.node_id, right))

    if heap:
        global_lb = min(entry[0] for entry in heap)
        global_lb = min(global_lb, global_ub)
    else:
        global_lb = global_ub
        if global_ub < float("inf"):
            status = "optimal"

    if global_ub < float("inf") and global_ub > EPS:
        gap = (global_ub - global_lb) / global_ub
    elif global_ub < float("inf"):
        gap = 0.0
    else:
        gap = None

    elapsed = time.time() - wall_start

    print(f"\n{'='*65}")
    print(f"  B&P (LABELING) COMPLETE  |  status: {status}")
    print(f"  Nodes explored : {nodes_explored}")
    print(f"  Wall time      : {elapsed:.2f}s")
    if global_ub < float("inf"):
        print(f"  Best UB (obj)  : {global_ub:.4f}")
        print(f"  Best LB        : {global_lb:.4f}")
        print(f"  Optimality gap : {gap:.4f} ({gap*100:.2f}%)")
    else:
        print("  No integer solution found.")
    print(f"{'='*65}\n")

    best_solution = None
    best_route_seqs = None
    best_T_r_out = None

    if best_lp_x and best_columns:
        col_map = {col.column_id: col for col in best_columns}
        best_solution = []
        best_route_seqs = {}
        best_T_r_out = {}
        for (col_id, k), val in best_lp_x.items():
            if val > 1.0 - EPS:
                col = col_map[col_id]
                best_solution.append((col_id, k, val))
                best_route_seqs[col_id] = col.node_sequence
                best_T_r_out[col_id] = col.total_time

        case_dir = os.path.join(output_dir, instance_name)
        os.makedirs(case_dir, exist_ok=True)
        plot_path = os.path.join(case_dir, f"{instance_name}_BP_Labeling.png")
        plot_final_routes(
            best_route_seqs, positions, best_solution, G,
            title="Branch & Price (Labeling)",
            save_path=plot_path,
        )

        for r, k, _ in best_solution:
            print(f"  Drone {k}: Route {r} -> {best_route_seqs[r]}  "
                  f"time={best_T_r_out.get(r, 0):.2f}")

    return {
        "objective": global_ub if global_ub < float("inf") else None,
        "lower_bound": global_lb if global_lb > -float("inf") else None,
        "gap": gap,
        "solution": best_solution,
        "routes": best_route_seqs,
        "T_r": best_T_r_out,
        "total_columns": next_col_id[0] - 1,
        "nodes": nodes_explored,
        "time": elapsed,
        "status": status,
    }


# =========================================================================
# Initial column builder (from greedy solution)
# =========================================================================

def _build_initial_columns(route, T_r_init, a_ir_init, C,
                           next_col_id: List[int]) -> List[Column]:
    columns: List[Column] = []
    for r_id, raw_seq in route.items():
        cleaned = _clean_sequence(raw_seq)
        col = _build_column(next_col_id[0], drone_id=0,
                            node_sequence=cleaned,
                            total_time=T_r_init[r_id], C=C)
        columns.append(col)
        next_col_id[0] += 1
    return columns


def _clean_sequence(raw: List[int]) -> List[int]:
    cleaned = []
    left = False
    for nid in raw:
        if nid == 0:
            if not left:
                cleaned.append(0)
            else:
                break
        else:
            cleaned.append(nid)
            left = True
    if left and cleaned[-1] != 0:
        cleaned.append(0)
    return cleaned
