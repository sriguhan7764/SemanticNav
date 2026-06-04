"""R2R benchmark evaluator for SemanticNav."""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional

import numpy as np

from semanticnav.evaluation.metrics import compute_all_metrics
from semanticnav.utils.geometry import compute_path_length, euclidean_distance


class R2REvaluator:
    """Full R2R evaluation pipeline for SemanticNav.

    Loads R2R episodes from JSON, runs the navigator on each episode, and
    computes standard metrics (SR, SPL, NE, Oracle SR).

    Args:
        config: Evaluation configuration dict. Expected keys:
            - ``success_distance`` (float): Goal threshold in meters, default 3.0.
            - ``timeout_steps`` (int): Max steps per episode, default 500.
            - ``save_per_episode`` (bool): Whether to save per-episode results.
        data_path: Path to the R2R data directory containing ``R2R_{split}.json``.
    """

    def __init__(self, config: Dict[str, Any], data_path: str) -> None:
        self.config = config
        self.data_path = data_path
        self.success_distance: float = float(config.get("success_distance", 3.0))
        self.timeout_steps: int = int(config.get("timeout_steps", 500))
        self.save_per_episode: bool = bool(config.get("save_per_episode", True))

    def evaluate(
        self,
        navigator: Any,
        split: str = "val_unseen",
        max_episodes: Optional[int] = None,
        output_dir: Optional[str] = None,
    ) -> Dict[str, float]:
        """Run full evaluation of a navigator on the specified R2R split.

        Args:
            navigator: A SemanticNavigator (or compatible) instance with a
                       ``navigate(instruction, start_state, env)`` method.
            split: Data split name (``train``, ``val_seen``, ``val_unseen``, ``test``).
            max_episodes: If provided, only evaluate on this many episodes.
            output_dir: Directory to save detailed JSON results.

        Returns:
            Dictionary of aggregate metrics (SR, SPL, NE, Oracle SR).
        """
        episodes = self._load_data(split)
        if max_episodes is not None:
            episodes = episodes[:max_episodes]

        print(f"[R2REvaluator] Evaluating {len(episodes)} episodes on '{split}' split...")
        results: List[Dict[str, Any]] = []

        for i, episode in enumerate(episodes):
            print(f"  Episode {i + 1}/{len(episodes)}: {episode.get('instruction', '')[:60]}...")
            episode_result = self._run_episode(navigator, episode)
            results.append(episode_result)

        metrics = compute_all_metrics(results)

        print("\n" + "=" * 50)
        print("R2R Evaluation Results")
        print("=" * 50)
        print(f"  Success Rate:        {metrics['success_rate'] * 100:.1f}%")
        print(f"  SPL:                 {metrics['spl']:.4f}")
        print(f"  Navigation Error:    {metrics['ne']:.2f} m")
        print(f"  Oracle Success Rate: {metrics['oracle_sr'] * 100:.1f}%")
        print(f"  Episodes evaluated:  {len(results)}")
        print("=" * 50)

        if output_dir is not None:
            self._save_results(results, metrics, output_dir, split)

        return metrics

    def _load_data(self, split: str) -> List[Dict[str, Any]]:
        """Load R2R episodes from JSON.

        Args:
            split: Dataset split name.

        Returns:
            List of episode dictionaries.
        """
        json_path = os.path.join(self.data_path, f"R2R_{split}.json")
        if not os.path.exists(json_path):
            # Return synthetic episodes for testing / demo
            return self._generate_synthetic_episodes(split=split, n=10)

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        return data

    def _run_episode(
        self, navigator: Any, episode: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Run one navigation episode and return the result dict.

        Args:
            navigator: Navigator instance.
            episode: Episode dict with keys:
                - ``path_id`` (int or str)
                - ``instruction`` (str) or ``instructions`` (list)
                - ``path`` (list of [lng, lat] or [x, z]): ground-truth path
                - ``scan`` (str): environment scan ID

        Returns:
            Result dict with success, SPL, NE, oracle_success, etc.
        """
        instruction = episode.get("instruction", "")
        if not instruction and episode.get("instructions"):
            instruction = episode["instructions"][0]

        # Build start state from first position in path
        gt_path = episode.get("path", [[0, 0, 0]])
        start_pos = np.asarray(gt_path[0], dtype=float)
        if len(start_pos) == 2:
            start_pos = np.append(start_pos, 0.0)
        goal_pos = np.asarray(gt_path[-1], dtype=float)
        if len(goal_pos) == 2:
            goal_pos = np.append(goal_pos, 0.0)

        # Shortest path length (sum of ground-truth path segments)
        gt_positions = [np.asarray(p, dtype=float) for p in gt_path]
        for p in gt_positions:
            if len(p) == 2:
                p = np.append(p, 0.0)
        shortest_path_len = compute_path_length(gt_positions)

        start_state = {
            "position": start_pos.tolist(),
            "heading": 0.0,
        }

        # Create a mock environment wrapping the episode data
        env = _R2REpisodeEnv(
            goal_position=goal_pos,
            success_distance=self.success_distance,
            max_steps=self.timeout_steps,
        )

        t0 = time.time()
        try:
            nav_result = navigator.navigate(instruction, start_state, env)
            success = nav_result.success
            path_length = nav_result.path_length
            goal_dist = nav_result.goal_distance
            trajectory = nav_result.trajectory
        except Exception as exc:
            # Episode failed due to error; record as failure
            success = False
            path_length = 0.0
            goal_dist = float(euclidean_distance(start_pos, goal_pos))
            trajectory = [start_pos]
            print(f"    [WARNING] Episode error: {exc}")

        elapsed = time.time() - t0

        # Oracle success: was the agent ever within success_distance?
        oracle_success = False
        for pos in trajectory:
            if euclidean_distance(np.asarray(pos, dtype=float), goal_pos) <= self.success_distance:
                oracle_success = True
                break

        # Episode-level SPL
        if success and max(path_length, shortest_path_len) > 0:
            episode_spl = shortest_path_len / max(path_length, shortest_path_len)
        else:
            episode_spl = 0.0

        return {
            "path_id": episode.get("path_id", "unknown"),
            "instruction": instruction,
            "success": success,
            "spl": episode_spl,
            "goal_distance": goal_dist,
            "path_length": path_length,
            "shortest_path_length": shortest_path_len,
            "oracle_success": oracle_success,
            "elapsed_time": elapsed,
            "trajectory_length": len(trajectory),
        }

    def _compute_metrics(self, results: List[Dict[str, Any]]) -> Dict[str, float]:
        """Compute aggregate metrics from per-episode results.

        Args:
            results: List of episode result dicts.

        Returns:
            Aggregate metrics dictionary.
        """
        return compute_all_metrics(results)

    def _save_results(
        self,
        results: List[Dict[str, Any]],
        metrics: Dict[str, float],
        output_dir: str,
        split: str,
    ) -> None:
        """Save detailed results to disk.

        Args:
            results: Per-episode result list.
            metrics: Aggregate metrics dict.
            output_dir: Output directory path.
            split: Split name for file naming.
        """
        os.makedirs(output_dir, exist_ok=True)
        output = {
            "split": split,
            "num_episodes": len(results),
            "metrics": metrics,
            "episodes": results if self.save_per_episode else [],
        }
        out_path = os.path.join(output_dir, f"results_{split}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        print(f"[R2REvaluator] Results saved to: {out_path}")

    def _generate_synthetic_episodes(
        self, split: str, n: int = 10
    ) -> List[Dict[str, Any]]:
        """Generate synthetic R2R-format episodes for testing when data is absent.

        Args:
            split: Split name (used only for labeling).
            n: Number of synthetic episodes.

        Returns:
            List of synthetic episode dicts.
        """
        rng = np.random.default_rng(42)
        episodes = []
        instructions = [
            "Walk down the hallway and turn right at the kitchen.",
            "Go through the door and stop at the sofa in the living room.",
            "Head toward the staircase and turn left at the top.",
            "Walk past the dining table and stop at the window.",
            "Enter the bedroom through the door on the left.",
            "Go straight through the corridor and stop at the elevator.",
            "Turn right at the junction and walk into the office.",
            "Navigate to the bathroom at the end of the hall.",
            "Walk through the kitchen and stop at the refrigerator.",
            "Go upstairs and turn right into the master bedroom.",
        ]
        for i in range(n):
            start = rng.uniform(-5, 5, size=3).tolist()
            goal = rng.uniform(-5, 5, size=3).tolist()
            # Simple 3-point path
            mid = [(s + g) / 2 for s, g in zip(start, goal)]
            episodes.append(
                {
                    "path_id": f"synthetic_{split}_{i:04d}",
                    "instruction": instructions[i % len(instructions)],
                    "path": [start, mid, goal],
                    "scan": "synthetic",
                }
            )
        return episodes


class _R2REpisodeEnv:
    """Minimal environment wrapper for R2R episode evaluation.

    Provides the interface expected by SemanticNavigator:
    - ``step(action)`` → observation dict
    - ``get_observation()`` → current observation
    - ``goal_position`` property
    """

    def __init__(
        self,
        goal_position: np.ndarray,
        success_distance: float = 3.0,
        max_steps: int = 500,
    ) -> None:
        self._goal_position = np.asarray(goal_position, dtype=float)
        self.success_distance = success_distance
        self.max_steps = max_steps
        self._current_pos = np.zeros(3, dtype=float)
        self._current_heading = 0.0
        self._step_count = 0

    @property
    def goal_position(self) -> np.ndarray:
        return self._goal_position

    def reset(self, start_position: np.ndarray, start_heading: float = 0.0) -> Dict[str, Any]:
        self._current_pos = np.asarray(start_position, dtype=float).copy()
        self._current_heading = start_heading
        self._step_count = 0
        return self.get_observation()

    def step(self, action: Any) -> Dict[str, Any]:
        """Execute a low-level action and return the new observation."""
        import math
        from semanticnav.navigation.local_planner import LowLevelAction

        step_m = 0.25
        turn_rad = math.radians(15.0)

        if action == LowLevelAction.MOVE_FORWARD:
            dx = step_m * math.cos(self._current_heading)
            dz = step_m * math.sin(self._current_heading)
            self._current_pos += np.array([dx, 0.0, dz])
        elif action == LowLevelAction.TURN_LEFT:
            self._current_heading += turn_rad
        elif action == LowLevelAction.TURN_RIGHT:
            self._current_heading -= turn_rad

        self._step_count += 1
        return self.get_observation()

    def get_observation(self) -> Dict[str, Any]:
        """Return current observation dict."""
        return {
            "position": self._current_pos.tolist(),
            "heading": self._current_heading,
            "step": self._step_count,
        }
