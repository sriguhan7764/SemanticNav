#!/usr/bin/env python3
"""CLI script to evaluate SemanticNav on the R2R benchmark.

Usage:
    python scripts/eval_r2r.py \\
        --data-path data/R2R \\
        --split val_unseen \\
        --output-dir outputs/eval_results \\
        --max-episodes 100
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


def main():
    parser = argparse.ArgumentParser(description="Evaluate SemanticNav on R2R benchmark")
    parser.add_argument(
        "--data-path",
        type=str,
        default="data/R2R",
        help="Path to R2R dataset directory",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="val_unseen",
        choices=["train", "val_seen", "val_unseen", "test"],
        help="Evaluation split",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/eval_results",
        help="Directory to save evaluation results",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="Maximum number of episodes to evaluate",
    )
    parser.add_argument(
        "--llm-config",
        type=str,
        default=os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "llm.yaml"
        ),
        help="Path to LLM configuration YAML",
    )
    parser.add_argument(
        "--nav-config",
        type=str,
        default=os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "configs",
            "navigation.yaml",
        ),
        help="Path to navigation configuration YAML",
    )
    parser.add_argument(
        "--eval-config",
        type=str,
        default=os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "configs",
            "evaluation.yaml",
        ),
        help="Path to evaluation configuration YAML",
    )
    parser.add_argument(
        "--map-path",
        type=str,
        default=None,
        help="Optional path to pre-built topological map JSON",
    )
    args = parser.parse_args()

    # Load configs
    llm_config = load_config(args.llm_config)
    nav_config = load_config(args.nav_config)
    eval_config = load_config(args.eval_config)

    # Override eval config with CLI args
    if args.max_episodes is not None:
        eval_config["max_episodes"] = args.max_episodes
    eval_config["r2r_data_path"] = args.data_path

    print(f"[R2R Eval] Split: {args.split}")
    print(f"[R2R Eval] Max episodes: {eval_config.get('max_episodes', 'all')}")
    print(f"[R2R Eval] Data path: {args.data_path}")

    # Build a simple demo map for evaluation
    from semanticnav.mapping.semantic_node import SemanticNode
    from semanticnav.mapping.topological_map import TopologicalMap

    if args.map_path and os.path.exists(args.map_path):
        topo_map = TopologicalMap.from_json(args.map_path)
    else:
        # Build a generic grid map for simulation
        topo_map = TopologicalMap()
        labels = ["entrance", "hallway", "kitchen", "living room", "bedroom", "bathroom"]
        positions = [
            [0, 0, 0], [2, 0, 0], [4, 0, 0],
            [4, 0, 2], [6, 0, 0], [6, 0, 2],
        ]
        for i, (label, pos) in enumerate(zip(labels, positions)):
            node = SemanticNode(
                node_id=f"node_{i}",
                position=np.array(pos, dtype=float),
                semantic_label=label,
                description=f"A {label} area.",
            )
            topo_map.add_node(node)
        for i in range(len(labels) - 1):
            topo_map.add_edge(f"node_{i}", f"node_{i + 1}")
        topo_map.add_edge("node_2", "node_3")
        print(f"[R2R Eval] Using demo map: {topo_map}")

    # Initialize navigator
    from semanticnav.llm.waypoint_planner import WaypointPlanner
    from semanticnav.navigation.local_planner import LocalPlanner
    from semanticnav.navigation.navigator import SemanticNavigator

    local_planner = LocalPlanner(nav_config)
    llm_planner = WaypointPlanner(llm_config, topo_map)
    navigator = SemanticNavigator(nav_config, llm_planner, topo_map, local_planner)

    # Run evaluation
    from semanticnav.evaluation.r2r_evaluator import R2REvaluator

    evaluator = R2REvaluator(eval_config, args.data_path)
    metrics = evaluator.evaluate(
        navigator=navigator,
        split=args.split,
        max_episodes=eval_config.get("max_episodes"),
        output_dir=args.output_dir,
    )

    # Print final metrics
    print("\n[R2R Eval] Final Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    # Save metrics summary
    os.makedirs(args.output_dir, exist_ok=True)
    summary_path = os.path.join(args.output_dir, f"metrics_{args.split}.json")
    with open(summary_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[R2R Eval] Metrics saved to: {summary_path}")


if __name__ == "__main__":
    main()
