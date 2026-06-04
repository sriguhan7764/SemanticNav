#!/usr/bin/env python3
"""CLI script to visualize a navigation trajectory on a topological map.

Usage:
    python scripts/visualize_trajectory.py \\
        --map-path outputs/maps/sample_map.json \\
        --trajectory-path outputs/navigation/last_result.json \\
        --save-path outputs/figures/trajectory.png
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    parser = argparse.ArgumentParser(description="Visualize SemanticNav trajectory")
    parser.add_argument(
        "--map-path",
        type=str,
        default=None,
        help="Path to topological map JSON file",
    )
    parser.add_argument(
        "--trajectory-path",
        type=str,
        default=None,
        help="Path to navigation result JSON file (from run_navigation.py)",
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default="outputs/figures/trajectory.png",
        help="Output path for the visualization figure",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the figure interactively",
    )
    args = parser.parse_args()

    from semanticnav.mapping.topological_map import TopologicalMap
    from semanticnav.utils.visualization import Visualizer

    # Load or build map
    if args.map_path and os.path.exists(args.map_path):
        print(f"[Visualize] Loading map from: {args.map_path}")
        topo_map = TopologicalMap.from_json(args.map_path)
    else:
        print("[Visualize] No map provided, building demo map...")
        from semanticnav.mapping.semantic_node import SemanticNode

        topo_map = TopologicalMap()
        demo_nodes = [
            SemanticNode("n0", np.array([0, 0, 0]), semantic_label="entrance"),
            SemanticNode("n1", np.array([2, 0, 0]), semantic_label="hallway"),
            SemanticNode("n2", np.array([4, 0, 0]), semantic_label="kitchen"),
            SemanticNode("n3", np.array([6, 0, 0]), semantic_label="bedroom"),
            SemanticNode("n4", np.array([4, 0, 2]), semantic_label="living room"),
        ]
        for node in demo_nodes:
            topo_map.add_node(node)
        for a, b in [("n0", "n1"), ("n1", "n2"), ("n2", "n3"), ("n2", "n4")]:
            topo_map.add_edge(a, b)

    # Load trajectory if available
    trajectory_node_ids = None
    if args.trajectory_path and os.path.exists(args.trajectory_path):
        print(f"[Visualize] Loading trajectory from: {args.trajectory_path}")
        with open(args.trajectory_path, "r") as f:
            result_data = json.load(f)

        # Try to get node trajectory first, else find closest nodes from positions
        if "node_trajectory" in result_data:
            trajectory_node_ids = result_data["node_trajectory"]
        elif "trajectory" in result_data:
            # Map positions to nearest nodes
            trajectory_node_ids = []
            for pos in result_data["trajectory"]:
                pos_arr = np.asarray(pos, dtype=float)
                if len(pos_arr) == 2:
                    pos_arr = np.append(pos_arr, 0.0)
                nearest = topo_map.find_nearest_node(pos_arr)
                if nearest and (not trajectory_node_ids or trajectory_node_ids[-1] != nearest):
                    trajectory_node_ids.append(nearest)

        print(f"[Visualize] Trajectory nodes: {trajectory_node_ids}")

    # Visualize
    viz = Visualizer(figsize=(14, 10))
    save_path = args.save_path if args.save_path else None

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)

    print(f"[Visualize] Drawing map with {topo_map.num_nodes} nodes...")
    viz.draw_topological_map(topo_map, trajectory=trajectory_node_ids, save_path=save_path)

    if save_path:
        print(f"[Visualize] Saved to: {save_path}")
    else:
        print("[Visualize] Figure displayed (no save path specified).")


if __name__ == "__main__":
    main()
