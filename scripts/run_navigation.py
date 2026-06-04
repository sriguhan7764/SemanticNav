#!/usr/bin/env python3
"""CLI script to run a SemanticNav navigation episode.

Usage:
    python scripts/run_navigation.py \\
        --instruction "go to the kitchen and turn right" \\
        --map-path outputs/maps/sample_map.json \\
        --visualize \\
        --mode simulation
"""

import argparse
import json
import os
import sys

import numpy as np
import yaml

# Ensure the project root is on the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def build_demo_map():
    """Build a small demo topological map for simulation."""
    from semanticnav.mapping.semantic_node import SemanticNode
    from semanticnav.mapping.topological_map import TopologicalMap

    topo_map = TopologicalMap()
    nodes = [
        SemanticNode("start", np.array([0.0, 0.0, 0.0]), semantic_label="entrance",
                     description="The starting point near the entrance door."),
        SemanticNode("hallway_1", np.array([2.0, 0.0, 0.0]), semantic_label="hallway",
                     description="A long hallway with doors on both sides."),
        SemanticNode("hallway_2", np.array([4.0, 0.0, 0.0]), semantic_label="hallway",
                     description="Continuation of the hallway, leading to the kitchen."),
        SemanticNode("kitchen", np.array([6.0, 0.0, 0.0]), semantic_label="kitchen",
                     description="A kitchen with a refrigerator and dining table."),
        SemanticNode("living_room", np.array([6.0, 0.0, 2.0]), semantic_label="living room",
                     description="A living room with a sofa and TV."),
        SemanticNode("bedroom", np.array([8.0, 0.0, 0.0]), semantic_label="bedroom",
                     description="A bedroom with a bed and desk."),
    ]
    for node in nodes:
        topo_map.add_node(node)

    # Connect sequential nodes
    edges = [
        ("start", "hallway_1"),
        ("hallway_1", "hallway_2"),
        ("hallway_2", "kitchen"),
        ("kitchen", "living_room"),
        ("kitchen", "bedroom"),
    ]
    for u, v in edges:
        topo_map.add_edge(u, v)

    return topo_map


def main():
    parser = argparse.ArgumentParser(description="Run SemanticNav navigation episode")
    parser.add_argument(
        "--instruction",
        type=str,
        default="Walk through the hallway and turn right at the kitchen",
        help="Natural language navigation instruction",
    )
    parser.add_argument("--map-path", type=str, default=None, help="Path to topological map JSON")
    parser.add_argument("--visualize", action="store_true", help="Visualize the trajectory")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["simulation", "ros2"],
        default="simulation",
        help="Navigation mode",
    )
    parser.add_argument(
        "--llm-config",
        type=str,
        default=os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "llm.yaml"
        ),
        help="Path to LLM config YAML",
    )
    parser.add_argument(
        "--nav-config",
        type=str,
        default=os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "configs",
            "navigation.yaml",
        ),
        help="Path to navigation config YAML",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/navigation",
        help="Directory to save results",
    )
    args = parser.parse_args()

    # Load configs
    llm_config = load_config(args.llm_config)
    nav_config = load_config(args.nav_config)

    print(f"[SemanticNav] Mode: {args.mode}")
    print(f"[SemanticNav] Instruction: {args.instruction!r}")

    # Load or build topological map
    if args.map_path and os.path.exists(args.map_path):
        from semanticnav.mapping.topological_map import TopologicalMap
        topo_map = TopologicalMap.from_json(args.map_path)
        print(f"[SemanticNav] Loaded map: {topo_map}")
    else:
        topo_map = build_demo_map()
        print(f"[SemanticNav] Using demo map: {topo_map}")

    if args.mode == "simulation":
        from semanticnav.llm.waypoint_planner import WaypointPlanner
        from semanticnav.navigation.local_planner import LocalPlanner
        from semanticnav.navigation.navigator import SemanticNavigator
        from semanticnav.evaluation.r2r_evaluator import _R2REpisodeEnv

        # Initialize planner
        local_planner = LocalPlanner(nav_config)
        llm_planner = WaypointPlanner(llm_config, topo_map)

        # Navigator
        navigator = SemanticNavigator(nav_config, llm_planner, topo_map, local_planner)

        # Start / goal
        start_node = topo_map.get_node("start")
        goal_node = topo_map.get_node("kitchen")
        if start_node is None:
            # Use first/last node
            all_nodes = list(topo_map.graph.nodes())
            start_node = topo_map.get_node(all_nodes[0])
            goal_node = topo_map.get_node(all_nodes[-1])

        goal_pos = goal_node.position if goal_node else np.array([6.0, 0.0, 0.0])
        env = _R2REpisodeEnv(goal_position=goal_pos)

        start_state = {
            "position": start_node.position.tolist() if start_node else [0.0, 0.0, 0.0],
            "heading": 0.0,
        }

        print(f"[SemanticNav] Navigating from {start_state['position']} to {goal_pos.tolist()}")
        result = navigator.navigate(args.instruction, start_state, env)

        print(f"\n[SemanticNav] Navigation Result:")
        print(f"  Success:         {result.success}")
        print(f"  Path length:     {result.path_length:.2f} m")
        print(f"  Steps taken:     {result.steps}")
        print(f"  Goal distance:   {result.goal_distance:.2f} m")
        print(f"  SPL:             {result.spl:.4f}")
        print(f"  Elapsed time:    {result.elapsed_time:.2f} s")

        # Save result
        os.makedirs(args.output_dir, exist_ok=True)
        result_data = {
            "instruction": args.instruction,
            "success": result.success,
            "path_length": result.path_length,
            "steps": result.steps,
            "goal_distance": result.goal_distance,
            "spl": result.spl,
            "trajectory": [pos.tolist() for pos in result.trajectory],
        }
        result_path = os.path.join(args.output_dir, "last_result.json")
        with open(result_path, "w") as f:
            json.dump(result_data, f, indent=2)
        print(f"[SemanticNav] Result saved to: {result_path}")

        # Visualize
        if args.visualize:
            from semanticnav.utils.visualization import Visualizer
            viz = Visualizer()
            save_path = os.path.join(args.output_dir, "trajectory_map.png")
            viz.draw_topological_map(
                topo_map,
                trajectory=result.node_trajectory,
                save_path=save_path,
            )
            print(f"[SemanticNav] Visualization saved to: {save_path}")

    elif args.mode == "ros2":
        print("[SemanticNav] ROS2 mode: please launch ros2/semanticnav_node.py via the launch file.")
        print("  ros2 launch ros2/launch/semanticnav.launch.py")
        sys.exit(0)


if __name__ == "__main__":
    main()
