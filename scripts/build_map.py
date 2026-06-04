#!/usr/bin/env python3
"""CLI script to build a topological map from trajectory data or simulation scan.

Usage:
    python scripts/build_map.py \\
        --trajectory-data data/trajectories/sample.json \\
        --output-path outputs/maps/sample_map.json

    python scripts/build_map.py \\
        --generate-demo \\
        --output-path outputs/maps/demo_map.json
"""

import argparse
import json
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def generate_demo_trajectory(n_nodes: int = 20) -> list:
    """Generate a synthetic spiral trajectory for demo purposes."""
    rng = np.random.default_rng(0)
    rooms = [
        ("entrance", [0, 0, 0]),
        ("hallway", [2, 0, 0]),
        ("hallway", [4, 0, 0]),
        ("kitchen", [6, 0, 0]),
        ("dining room", [6, 0, 2]),
        ("living room", [4, 0, 2]),
        ("hallway", [2, 0, 2]),
        ("bathroom", [0, 0, 2]),
        ("bedroom 1", [8, 0, 0]),
        ("bedroom 2", [8, 0, 2]),
        ("office", [10, 0, 0]),
        ("storage", [10, 0, 2]),
    ]

    trajectory = []
    for i, (label, base_pos) in enumerate(rooms[:n_nodes]):
        pos = [base_pos[0] + rng.uniform(-0.1, 0.1),
               0.0,
               base_pos[2] + rng.uniform(-0.1, 0.1)]
        trajectory.append({
            "node_id": f"node_{i:03d}",
            "position": pos,
            "orientation": [0.0, 0.0, 0.0, 1.0],
            "semantic_label": label,
            "description": f"A {label} area with typical indoor furnishings.",
            "timestamp": float(i * 2.0),
        })
    return trajectory


def main():
    parser = argparse.ArgumentParser(description="Build SemanticNav topological map")
    parser.add_argument(
        "--trajectory-data",
        type=str,
        default=None,
        help="Path to JSON trajectory data file",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default="outputs/maps/map.json",
        help="Output path for the topological map JSON",
    )
    parser.add_argument(
        "--map-config",
        type=str,
        default=os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "map.yaml"
        ),
        help="Path to map configuration YAML",
    )
    parser.add_argument(
        "--generate-demo",
        action="store_true",
        help="Generate and build a demo map instead of loading trajectory data",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Visualize the built map after construction",
    )
    args = parser.parse_args()

    map_config = load_config(args.map_config)

    from semanticnav.mapping.map_builder import MapBuilder

    builder = MapBuilder(map_config)

    if args.generate_demo:
        print("[BuildMap] Generating demo trajectory data...")
        trajectory = generate_demo_trajectory(n_nodes=12)
    elif args.trajectory_data and os.path.exists(args.trajectory_data):
        print(f"[BuildMap] Loading trajectory from: {args.trajectory_data}")
        with open(args.trajectory_data, "r") as f:
            trajectory = json.load(f)
    else:
        print("[BuildMap] No trajectory data provided or found. Generating demo...")
        trajectory = generate_demo_trajectory(n_nodes=12)

    print(f"[BuildMap] Building map from {len(trajectory)} observations...")
    topo_map = builder.build_from_trajectory(trajectory)

    print(f"[BuildMap] Map built: {topo_map}")

    # Save the map
    os.makedirs(os.path.dirname(os.path.abspath(args.output_path)), exist_ok=True)
    topo_map.to_json(args.output_path)
    print(f"[BuildMap] Map saved to: {args.output_path}")

    # Print map summary
    print(f"\n[BuildMap] Map Summary:")
    print(f"  Nodes: {topo_map.num_nodes}")
    print(f"  Edges: {topo_map.num_edges}")
    for node_id in list(topo_map.graph.nodes())[:5]:
        node = topo_map.get_node(node_id)
        if node:
            print(f"  - {node}")

    if args.visualize:
        from semanticnav.utils.visualization import Visualizer
        viz = Visualizer()
        fig_path = args.output_path.replace(".json", "_viz.png")
        viz.draw_topological_map(topo_map, save_path=fig_path)
        print(f"[BuildMap] Visualization saved to: {fig_path}")


if __name__ == "__main__":
    main()
