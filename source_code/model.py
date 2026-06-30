#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Mar  3 15:56:36 2025

@author: rakesh
"""
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Mar  3 15:56:36 2025

@author: rakesh
"""
from itertools import combinations
from gurobipy import Model, GRB
from problem_plotter import plot_problem
import gurobipy as gp

def model_run(DC, C, G, V, D, V_prime, Q, T_max, w, t_swap, T_full, M, t_ij, time_limit=3600):
    m = Model("Drone_VRP_Model")
    # m.setParam('OutputFlag', 0)
    m.setParam('TimeLimit', time_limit)
    m.setParam('MIPFocus', 3)
    y_ijk = m.addVars([(i, j, k) for i in V for j in V for k in D], vtype=GRB.BINARY, name="y_ijk")
    b_ik = m.addVars([(i, k) for i in V for k in D], name="b_ik")
    u_ijk = m.addVars([(i,j,k) for i in V for j in V for k in D], name="u_ijk")
    theta_ik = m.addVars([(i, k) for i in V for k in D], vtype=GRB.BINARY, name="theta_ik")
    T_ijk = m.addVars([(i,j,k) for i in V for j in V for k in D], vtype=GRB.CONTINUOUS, name="T_ijk")
    
    m.setObjective(
        gp.quicksum(T_ijk[i,j,k] for i in V for j in V for k in D if i!=j), GRB.MINIMIZE
    )
    
    #constraints
    for k in D:
        m.addConstr(gp.quicksum(y_ijk[0, j, k] for j in C|G) <= 1, name=f"Drone_leave_from_Depot_{k}")
        m.addConstr(gp.quicksum(y_ijk[i, 0, k] for i in C|G) <= 1, name=f"Drone_returns_at_Depot_{k}")
    
    for k in D:
        for j in V:
            m.addConstr(
                gp.quicksum(y_ijk[i, j, k] for i in V if i != j) == 
                gp.quicksum(y_ijk[j, i, k] for i in V if i != j), 
                name=f"Flow_balance_constraint_{j}_{k}"
            )

    for j in C:
        m.addConstr(gp.quicksum(y_ijk[i, j, k] for i in V for k in D if i != j) == 1, name=f"Each_customer_visited_once_{j}")
    
    for i in V - DC:            
        for k in D:
            m.addConstr(
                u_ijk[i,0,k] == Q, name=f"Load_at_Depot_{j}_{k}"
            )  
    
    
    for i in V:
        for i_prime in V:
            for j in C|G:
                if i!=j:
                    if j!=i_prime:
                        if i!=i_prime:
                            for k in D:
                                m.addConstr(
                                    u_ijk[i,j,k] <= u_ijk[i_prime,i,k] - w[j] + (Q * (2 - y_ijk[i,j,k] - y_ijk[i_prime,i,k] + theta_ik[i,k])), name=f"load_continuity_{i}_{i_prime}_{j}_{k}"
                                )
                                m.addConstr(
                                    u_ijk[i,j,k] >= u_ijk[i_prime,i,k] - w[j] - (Q * (2 - y_ijk[i,j,k] - y_ijk[i_prime,i,k] + theta_ik[i,k])), name=f"load_continuity_{i}_{i_prime}_{j}_{k}"
                                )
        
    for i in V:
        for j in V:
            if i!=j:
                for k in D:
                    m.addConstr(
                        u_ijk[i,j,k] <= Q - w[j] + (Q * (2 - y_ijk[i,j,k] - theta_ik[i,k])), name=f"max_load_{i}_{j}_{k}"
                    )
                    m.addConstr(
                        u_ijk[i,j,k] >= Q - w[j] - (Q * (2 - y_ijk[i,j,k] - theta_ik[i,k])), name=f"max_load_{i}_{j}_{k}"
                    )

    
    for k in D:
        m.addConstr(theta_ik[0,k] == 0)
    
    for i in C:
        for j in V:
            for k in D:
                if i!=j:
                    m.addConstr(b_ik[j,k] <= b_ik[i,k] - t_ij[i,j] + (T_full * (1 - y_ijk[i,j,k] + theta_ik[i,k])))
                    m.addConstr(b_ik[j,k] >= b_ik[i,k] - t_ij[i,j] - (T_full * (1 - y_ijk[i,j,k] + theta_ik[i,k])))

    for i in V:
        for j in V:
            for k in D:
                if i!=j:
                    m.addConstr(b_ik[j,k] <= T_full - t_ij[0,j] + (T_full * (2 - y_ijk[i,j,k] - theta_ik[i,k])))
                    m.addConstr(b_ik[j,k] >= T_full - t_ij[0,j] - (T_full * (2 - y_ijk[i,j,k] - theta_ik[i,k])))
    
    for i in G|DC:
        for j in V:
            for k in D:
                if i!=j:
                    m.addConstr(b_ik[j,k] <= T_full - t_ij[i,j] + (T_full * (1 - y_ijk[i,j,k] + theta_ik[i,k])))
                    m.addConstr(b_ik[j,k] >= T_full - t_ij[i,j] - (T_full * (1 - y_ijk[i,j,k] + theta_ik[i,k])))

        
    for i in C|DC:
        for j in V:
            if i!=j:
                for k in D:
                    m.addConstr(
                        T_ijk[i,j,k] >= t_ij[i,j] - (T_full * (1 - y_ijk[i,j,k] + theta_ik[i,k])), name=f"travel_time_direct_customer_{i}_{j}_{k}" 
                    )
    
    for i in C:
        for j in V:
            if i!=j:
                for k in D:
                    m.addConstr(
                        T_ijk[i,j,k] >= t_ij[i,0] + t_ij[0,j] - (T_full * (2 - y_ijk[i,j,k] - theta_ik[i,k])), name=f"travel_time_via_depot_customer_{i}_{j}_{k}"
                    )
    
    for i in G:
        for j in V:
            if i!=j:
                for k in D:
                    m.addConstr(
                        T_ijk[i,j,k] >= t_ij[i,j] + t_swap - (T_full * (1 - y_ijk[i,j,k] + theta_ik[i,k])), name=f"travel_time_direct_ABSM_{i}_{j}_{k}"
                    )

    for i in G:
        for j in V:
            if i!=j:
                for k in D:
                    m.addConstr(
                        T_ijk[i,j,k] >= t_ij[i,0] + t_ij[0,j] + t_swap - (T_full * (2 - y_ijk[i,j,k] - theta_ik[i,k])), name=f"travel_time_via_depot_ABSM_{i}_{j}_{k}"
                    )
    

    for k in D:
        m.addConstr(
            gp.quicksum(T_ijk[i,j,k] for i in V for j in V if i!=j) <= T_max, name=f"max_planning_horizon_{k}"
        )

    for s in range(2, len(V_prime)):
        for S in combinations(V_prime, s):
            S = set(S)
            if not S.issubset(G):
                S_complement = V - S
                m.addConstr(gp.quicksum(y_ijk[i, j, k] for i in S for j in S_complement for k in D ) >= 1, 
                            name=f"subtour_elimination_{s}")
    
    for i in V - DC:
        for k in D:
            m.addConstr(
                theta_ik[i,k] <= gp.quicksum(y_ijk[i,j,k] for j in V - DC if i!=j), name=f"max_depot_visit_{i}_{k}")
            
    # --- Valid Inequality: Travel Time Lower Bound ---
    # Every customer j must be entered and exited. 
    # The total time must be at least the sum of the 
    # shortest possible incoming and outgoing arcs for each customer.
    # time_floor = 0
    # for j in C:
    #     # Find the shortest travel time to customer j from any other node
    #     min_in = min(t_ij[i, j] for i in V if i != j)
    #     # Find the shortest travel time from customer j to any other node
    #     min_out = min(t_ij[j, i] for i in V if i != j)
    #     time_floor += (min_in + min_out)
    
    # m.addConstr(
    #     gp.quicksum(T_ijk[i, j, k] for i in V for j in V for k in D if i != j) >= time_floor,
    #     name="ValidInequality_TimeFloor"
    # )
    
    print(f"DC:", DC)
    print(f"Customers:", C)
    print(f"ABSM:", G)
    print(f"Drones:", D)
    
    m.update()
    
    m.optimize()
    # m.write("model.lp")
    if m.status == GRB.OPTIMAL:
        print("Model solved to optimality.")
        print(f"Total time: {m.objVal}")
        print(f"MIP Gap: {m.MIPGap:.4f} ({m.MIPGap * 100:.2f}%)")
        for var in m.getVars():
            if var.X != 0:  
                print(f"{var.varName}: {var.X}")
    
        y_vals = {(i, j, k): y_ijk[i, j, k].X for (i, j, k) in y_ijk.keys() if y_ijk[i, j, k].X > 0.5}
        theta_vals = {(i, k): theta_ik[i, k].X for (i, k) in theta_ik.keys() if theta_ik[i, k].X > 0.5}
        
        routes = {}
        
        for k in D:
            # Build arc dictionary for this drone
            arc_dict = {i: j for (i, j, kk), val in y_vals.items() if kk == k}
        
            route = [0]  # Start from depot
            current = 0
            visited = set()
        
            while current in arc_dict:
                next_node = arc_dict[current]
        
                if current != 0 and theta_vals.get((current, k), 0) > 0.5 and next_node != 0:
                    route.append(0)
        
                if next_node in visited:
                    break
                visited.add(next_node)
        
                route.append(next_node)
                current = next_node
        
            routes[k] = route
        
        for k, route in routes.items():
            route_str = " → ".join(str(n) for n in route)
            print(f"\nDrone {k} Complete Route: {route_str}")
   
    elif m.status == GRB.TIME_LIMIT:
        print("Time limit reached, best solution found so far.")
        print(f"Total time: {m.objVal}")
        print(f"MIP Gap: {m.MIPGap:.4f} ({m.MIPGap * 100:.2f}%)")
        
        # Optionally, you could print out variables if needed, even if it's suboptimal
        print("Solution may be suboptimal due to time limit.")
        for var in m.getVars():
            if var.X != 0:
                print(f"{var.varName}: {var.X}")
        
        y_vals = {(i, j, k): y_ijk[i, j, k].X for (i, j, k) in y_ijk.keys() if y_ijk[i, j, k].X > 0.5}
        theta_vals = {(i, k): theta_ik[i, k].X for (i, k) in theta_ik.keys() if theta_ik[i, k].X > 0.5}
        
        routes = {}
        
        for k in D:
            # Build arc dictionary for this drone
            arc_dict = {i: j for (i, j, kk), val in y_vals.items() if kk == k}
        
            route = [0]  # Start from depot
            current = 0
            visited = set()
        
            while current in arc_dict:
                next_node = arc_dict[current]
        
                if current != 0 and theta_vals.get((current, k), 0) > 0.5 and next_node != 0:
                    route.append(0)
        
                if next_node in visited:
                    break
                visited.add(next_node)
        
                route.append(next_node)
                current = next_node
        
            routes[k] = route
        
        for k, route in routes.items():
            route_str = " → ".join(str(n) for n in route)
            print(f"\nDrone {k} Complete Route: {route_str}")
                
                
    elif m.status == GRB.INFEASIBLE:
        print("The model is infeasible.")
        print("No feasible solution exists for the current model formulation.")
        # Optionally, check for IIS (Irreducible Inconsistent Subsystem) to diagnose infeasibility
        try:
            m.computeIIS()
            print("Infeasible constraint set:")
            for c in m.getConstrs():
                if c.IISConstr:
                    print(c.constrName)
        except:
            print("Unable to compute IIS.")
        
    elif m.status == GRB.UNBOUNDED:
        print("The model is unbounded.")
        print("This means the objective can be improved indefinitely without violating any constraints.")
        # You may want to check the model for missing constraints or improper bound settings
        
    elif m.status == GRB.ITERATION_LIMIT:
        print("Iteration limit reached.")
        print(f"Total iterations: {m.IterationCount}")
        print("The model has reached the maximum number of iterations.")
        # You could also check for model sensitivity and explore relaxing some constraints or increasing iteration limits
        
    elif m.status == GRB.NUMERIC_ERROR:
        print("Numerical error occurred.")
        print("This could be due to numerical instability in the solver or the problem formulation.")
        # Check for large coefficients, scaling issues, or try using different solvers or parameter tuning
        
    else:
        print(f"Model status: {m.status}")
        print("This is an unexpected model status, consider reviewing the problem formulation or Gurobi documentation.")
                
    if m.status in (GRB.OPTIMAL, GRB.TIME_LIMIT) and m.SolCount > 0:
        return m, y_ijk, b_ik, u_ijk, routes
    return m, y_ijk, b_ik, u_ijk, {}
