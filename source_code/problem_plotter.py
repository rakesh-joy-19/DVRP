
# problem_plotter.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans


def calculate_distance(p1, p2):
    return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)


def plot_problem(
    csv_path,
    reference_csv_path,
    DC,
    C,
    G,
    V,
    speed,
    absms_num,
    t_ij_file,
    dist_file,
    show_plot=False,
    plot_file=None
):
    # Active customers for current experiment
    active_df = pd.read_csv(csv_path)

    # Full/reference customer geography for fixed ABSM placement
    ref_df = pd.read_csv(reference_csv_path)

    if len(ref_df) < absms_num:
        raise ValueError(
            f"Reference customer set has only {len(ref_df)} points, "
            f"but absms_num={absms_num}."
        )

    alpha = 0

    # ------------------------------------------------------------------
    # Depot: OLD LOGIC
    # Depot is computed from the ACTIVE customer subset, so it changes with C
    # ------------------------------------------------------------------
    dc_x = active_df['x_coord'].mean()
    dc_y = active_df['y_coord'].mean()

    # ------------------------------------------------------------------
    # Reference depot: used only to keep ABSM positions fixed across all C
    # ------------------------------------------------------------------
    ref_dc_x = ref_df['x_coord'].mean()
    ref_dc_y = ref_df['y_coord'].mean()

    # ------------------------------------------------------------------
    # ABSMs: clustered from FULL reference geography, not active subset
    # ------------------------------------------------------------------
    reference_coords = ref_df[['x_coord', 'y_coord']].values
    kmeans = KMeans(n_clusters=absms_num, random_state=42, n_init=10).fit(reference_coords)
    cluster_centers = kmeans.cluster_centers_

    # ------------------------------------------------------------------
    # Build node positions
    # ------------------------------------------------------------------
    positions = {list(DC)[0]: (dc_x, dc_y)}

    # Active customers only
    for _, row in active_df.iterrows():
        positions[int(row['customer_id'])] = (row['x_coord'], row['y_coord'])

    # ABSMs fixed across all C by shifting cluster centers toward REFERENCE depot
    for absm_id, center in zip(sorted(G), cluster_centers):
        x, y = center
        new_x = (1 - alpha) * x + alpha * ref_dc_x
        new_y = (1 - alpha) * y + alpha * ref_dc_y
        positions[absm_id] = (new_x, new_y)

    # ------------------------------------------------------------------
    # Distances and travel times
    # ------------------------------------------------------------------
    distances, t_ij = {}, {}

    for i in V:
        for j in V:
            if i != j:
                d = round(calculate_distance(positions[i], positions[j]), 2)
                distances[(i, j)] = d
                t_ij[(i, j)] = round((d / speed) * 60, 2)
            else:
                distances[(i, j)] = 0
                t_ij[(i, j)] = 0

    # ------------------------------------------------------------------
    # Save outputs
    # ------------------------------------------------------------------
    pd.DataFrame(
        [(i, j, t) for (i, j), t in t_ij.items()],
        columns=["i", "j", "travel_time"]
    ).to_csv(t_ij_file, index=False)

    pd.DataFrame(
        [(i, j, d) for (i, j), d in distances.items()],
        columns=["i", "j", "distance"]
    ).to_csv(dist_file, index=False)

    # ------------------------------------------------------------------
    # Plot (optional)
    # ------------------------------------------------------------------
    if show_plot or plot_file is not None:
        fig, ax = plt.subplots(figsize=(15, 12))
        num_customers = len(C)
        num_absm = len(G)

        # Active customers
        ax.scatter(
            active_df['x_coord'],
            active_df['y_coord'],
            c='red',
            label=f'Customer ({num_customers})',
            alpha=0.5,
            edgecolors='w'
        )
        for i, txt in enumerate(active_df['customer_id']):
            ax.annotate(txt, (active_df['x_coord'].iat[i], active_df['y_coord'].iat[i]))

        # Active depot
        ax.scatter(dc_x, dc_y, c='green', label='DC (1)', marker='o', s=100, edgecolors='w')
        ax.annotate("DC", (dc_x, dc_y), fontsize=10, fontweight='bold', color='black', ha='right')

        # Fixed ABSMs
        for idx, absm_id in enumerate(sorted(G), start=1):
            x, y = positions[absm_id]
            ax.scatter(
                x, y,
                c='lightblue',
                label=f'ABSM ({num_absm})' if idx == 1 else "",
                marker='o',
                s=50,
                edgecolors='w'
            )
            ax.annotate(f"A{idx}", (x, y), fontsize=10, fontweight='bold', color='black', ha='right')

        # Keep plotting frame fixed across all C using reference geography
        ax.set_xlim(ref_df['x_coord'].min() - 10, ref_df['x_coord'].max() + 10)
        ax.set_ylim(ref_df['y_coord'].min() - 10, ref_df['y_coord'].max() + 10)

        ax.grid(True)
        ax.legend(loc='upper right')
        ax.set_xlabel('X Coordinate')
        ax.set_ylabel('Y Coordinate')
        ax.set_title('Problem Network with Active Depot and Fixed ABSMs')

        if plot_file is not None:
            plt.savefig(plot_file, bbox_inches='tight', dpi=300)

        if show_plot:
            plt.show()
        else:
            plt.close(fig)

    return positions, distances, t_ij