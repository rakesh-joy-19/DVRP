#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Mar 10 21:33:15 2026

@author: rakesh
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generate solver-friendly drone VRP datasets in the exact stripped-down .txt format:

<INSTANCE_NAME>

CUSTOMER
CUST NO.  XCOORD.    YCOORD.    DEMAND

    1      66.00      64.00          3
    2     116.00      49.00          5
    ...

Design logic:
- 5 dataset families
- For each family: 5, 10, 15, 20, 25, 50, 100 customer cases
- Each family is built from one 100-customer reference geography
- Smaller cases are structured subsets of that same family
- Integer coordinates
- Demand is random integer 1 to 5
- Geometry is scattered and sober, with conservative spread to stay friendly
  for your moving-depot / fixed-ABSM workflow

Output:
- Creates one folder with 35 .txt files
"""

from pathlib import Path
import random
import math

# ============================================================
# User-facing configuration
# ============================================================

OUTPUT_DIR = "drone_vrp_datasets_txt"
FAMILY_COUNT = 5
CASE_SIZES = [100]
BASE_SEED = 20260310

# Coordinate box. Conservative spread for battery-friendly geometry.
# Keeping points roughly in [10, 90] x [10, 90] gives a max diagonal ~113,
# which is comfortably below the effective direct-leg reach in your setup.
X_MIN, X_MAX = 10, 70
Y_MIN, Y_MAX = 10, 70

# Min pairwise spacing to avoid crowding / duplicate-like points
MIN_DIST = 4

# Grid cell balancing to keep scatter sober and not overconcentrated
GRID_ROWS = 5
GRID_COLS = 5
MAX_PER_CELL = 5

# ============================================================
# Helpers
# ============================================================

def euclid(p, q):
    return math.hypot(p[0] - q[0], p[1] - q[1])

def grid_cell(x, y):
    cell_w = (X_MAX - X_MIN + 1) / GRID_COLS
    cell_h = (Y_MAX - Y_MIN + 1) / GRID_ROWS
    c = min(GRID_COLS - 1, int((x - X_MIN) / cell_w))
    r = min(GRID_ROWS - 1, int((y - Y_MIN) / cell_h))
    return (r, c)

def format_dataset_text(instance_name, records):
    lines = []
    lines.append(instance_name)
    lines.append("")
    lines.append("CUSTOMER")
    lines.append("CUST NO.  XCOORD.    YCOORD.    DEMAND")
    lines.append("")
    for cust_no, x, y, demand in records:
        lines.append(f"{cust_no:5d}  {x:9.2f}  {y:9.2f}  {demand:10d}")
    lines.append("")
    return "\n".join(lines)

# ============================================================
# Geometry generation
# ============================================================

def generate_reference_points(rng, n=100):
    """
    Generate 100 integer points with:
    - good scatter
    - no weird ring
    - no heavy overclustering
    - conservative spread
    """
    points = []
    cell_counts = {}

    attempts = 0
    max_attempts = 50000

    while len(points) < n and attempts < max_attempts:
        attempts += 1

        x = rng.randint(X_MIN, X_MAX)
        y = rng.randint(Y_MIN, Y_MAX)

        # Avoid overloading one small region
        cell = grid_cell(x, y)
        if cell_counts.get(cell, 0) >= MAX_PER_CELL:
            continue

        # Enforce minimum separation
        ok = True
        for px, py in points:
            if euclid((x, y), (px, py)) < MIN_DIST:
                ok = False
                break
        if not ok:
            continue

        points.append((x, y))
        cell_counts[cell] = cell_counts.get(cell, 0) + 1

    if len(points) < n:
        raise RuntimeError(
            f"Could not generate {n} points with current spacing rules. "
            f"Generated only {len(points)}."
        )

    return points

def point_score_for_subset(point, centroid):
    """
    Score points for choosing structured subsets.
    Lower is better.
    Prefers moderate radius and angular diversity indirectly.
    """
    d = euclid(point, centroid)
    return d

def choose_structured_subset(points, target_size):
    """
    Pick a structured subset from the 100-customer reference geography.

    Strategy:
    - sort by angle around centroid
    - interleave near/mid/far points
    - then take evenly spaced picks
    This helps keep smaller cases spatially representative so the depot
    and KMeans-based ABSM logic stay well behaved.
    """
    if target_size >= len(points):
        return list(points)

    cx = sum(x for x, _ in points) / len(points)
    cy = sum(y for _, y in points) / len(points)
    centroid = (cx, cy)

    enriched = []
    for p in points:
        angle = math.atan2(p[1] - cy, p[0] - cx)
        radius = euclid(p, centroid)
        enriched.append((p, angle, radius))

    # Bucket by radius: near / mid / far
    enriched.sort(key=lambda t: t[2])
    n = len(enriched)
    near = enriched[: n // 3]
    mid = enriched[n // 3 : 2 * n // 3]
    far = enriched[2 * n // 3 :]

    near.sort(key=lambda t: t[1])
    mid.sort(key=lambda t: t[1])
    far.sort(key=lambda t: t[1])

    interleaved = []
    max_len = max(len(near), len(mid), len(far))
    for i in range(max_len):
        if i < len(mid):
            interleaved.append(mid[i][0])
        if i < len(far):
            interleaved.append(far[i][0])
        if i < len(near):
            interleaved.append(near[i][0])

    # Evenly spaced pick from interleaved list
    selected = []
    used = set()
    step = len(interleaved) / target_size
    idx = 0.0
    while len(selected) < target_size:
        j = int(idx)
        while j < len(interleaved) and interleaved[j] in used:
            j += 1
        if j >= len(interleaved):
            # fallback: fill from remaining
            for p in interleaved:
                if p not in used:
                    selected.append(p)
                    used.add(p)
                    if len(selected) == target_size:
                        break
            break
        selected.append(interleaved[j])
        used.add(interleaved[j])
        idx += step

    return selected

# ============================================================
# Demand generation
# ============================================================

def assign_demands(rng, n):
    """
    Demand values are integers 1..5.
    Slightly balanced distribution so not all cases look too lopsided.
    """
    demands = [rng.randint(1, 5) for _ in range(n)]
    return demands

# ============================================================
# Family generation
# ============================================================

def generate_family(family_id, output_dir):
    rng = random.Random(BASE_SEED + family_id * 1000)

    # Generate one 100-customer reference geography for this family
    reference_points = generate_reference_points(rng, 100)

    # Small family-specific perturbation of ordering for variety
    rng.shuffle(reference_points)

    files_written = []

    for size in CASE_SIZES:
        subset_points = choose_structured_subset(reference_points, size)

        # Stable customer numbering 1..size within each file
        demands = assign_demands(rng, size)

        records = []
        for i, ((x, y), demand) in enumerate(zip(subset_points, demands), start=1):
            records.append((i, x, y, demand))

        instance_name = f"DRONEVRP_F{family_id}_{size:03d}"
        text = format_dataset_text(instance_name, records)

        out_path = output_dir / f"{instance_name}.txt"
        out_path.write_text(text, encoding="utf-8")
        files_written.append(out_path.name)

    return files_written

# ============================================================
# Main
# ============================================================

def main():
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_files = []
    for family_id in range(1, FAMILY_COUNT + 1):
        files = generate_family(family_id, output_dir)
        all_files.extend(files)

    print(f"Done. Wrote {len(all_files)} files to: {output_dir.resolve()}")
    for name in all_files:
        print(name)

if __name__ == "__main__":
    main()