"""High-level SemanticNavigator combining LLM planning and topological map."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from semanticnav.llm.waypoint_planner import ActionType, NavigationAction, WaypointPlanner
from semanticnav.mapping.topological_map import TopologicalMap
from semanticnav.navigation.local_planner import LocalPlanner, LowLevelAction
from semanticnav.utils.geometry import compute_path_length, euclidean_distance


@dataclass
class NavigationResult:
    """Result of a complete navigation episode.

    Attributes:
        success: Whether the robot reached within success_distance of the goal.
        trajectory: Ordered list of positions visited during navigation.
        node_trajectory: Ordered list of topological node IDs visited.
        steps: Total number of low-level steps taken.
        path_length: Total distance traveled (meters).
        goal_distance: Final distance to the goal position.
        spl: Success weighted by (normalized inverse) Path Length for this episode.
        elapsed_time: Wall-clock seconds the episode took.
    """

    success: bool
    trajectory: List[np.ndarray] = field(default_factory=list)
    node_trajectory: List[str] = field(default_factory=list)
    steps: int = 0
    path_length: float = 0.0
    goal_distance: float = float("inf")
    spl: float = 0.0
    elapsed_time: float = 0.0


class SemanticNavigator:
    """End-to-end semantic navigator using LLM-based planning + topological map.

    Integrates:
    - ``WaypointPlanner``: produces high-level node-level actions from instruction.
    - ``TopologicalMap``: provides graph structure and path finding.
    - ``LocalPlanner``: converts waypoints to discrete low-level actions.

    The environment ``env`` must implement:
    - ``step(action: LowLevelAction) -> observation_dict`` with keys:
        - ``position`` (list[float]): current robot position [x, y, z]
        - ``heading`` (float): current heading in radians
    - ``get_observation() -> dict``
    - ``goal_position`` (property/attribute): [x, y, z] goal position

    Args:
        config: Navigation configuration dictionary.
        llm_planner: WaypointPlanner instance.
        topological_map: Environment's topological map.
        local_planner: LocalPlanner instance.
    """

    def __init__(
        self,
        config: Dict[str, Any],
        llm_planner: WaypointPlanner,
        topological_map: TopologicalMap,
        local_planner: LocalPlanner,
    ) -> None:
        self.config = config
        self.llm_planner = llm_planner
        self.topological_map = topological_map
        self.local_planner = local_planner

        self.success_distance: float = float(config.get("success_distance", 3.0))
        self.max_waypoints: int = int(config.get("max_waypoints", 20))
        self.backtrack_threshold: int = int(config.get("backtrack_threshold", 3))
        self.max_backtracks: int = int(config.get("max_backtracks", 3))

    def navigate(
        self,
        instruction: str,
        start_state: Dict[str, Any],
        env: Any,
    ) -> NavigationResult:
        """Execute a complete language-guided navigation episode.

        Args:
            instruction: Natural language navigation instruction.
            start_state: Initial state dict with ``position`` and ``heading`` keys.
            env: Environment object with ``step()``, ``get_observation()``,
                 and ``goal_position`` interface.

        Returns:
            NavigationResult summarizing the episode.
        """
        start_time = time.time()
        self.llm_planner.reset_memory()

        current_pos = np.asarray(start_state["position"], dtype=float)
        current_heading = float(start_state.get("heading", 0.0))
        trajectory: List[np.ndarray] = [current_pos.copy()]
        node_trajectory: List[str] = []
        total_steps = 0
        backtracks = 0
        position_history: List[np.ndarray] = [current_pos.copy()]
        goal_pos = np.asarray(env.goal_position, dtype=float)

        # Find starting node
        current_node_id = self.topological_map.find_nearest_node(current_pos)
        if current_node_id is not None:
            node_trajectory.append(current_node_id)

        # Plan the high-level trajectory
        if current_node_id is not None:
            planned_node_path = self.llm_planner.plan_full_trajectory(
                current_node_id, instruction
            )
        else:
            planned_node_path = []

        # Execute waypoints
        waypoint_index = 0
        while waypoint_index < len(planned_node_path) and total_steps < self.max_waypoints * 50:
            target_node_id = planned_node_path[waypoint_index]
            target_node = self.topological_map.get_node(target_node_id)
            if target_node is None:
                waypoint_index += 1
                continue

            target_pos = target_node.position

            # Execute one navigation step toward the target node
            new_pos, new_heading, step_count = self._execute_step(
                current_pos=current_pos,
                current_heading=current_heading,
                target_pos=target_pos,
                env=env,
            )
            total_steps += step_count
            current_pos = new_pos
            current_heading = new_heading
            trajectory.append(current_pos.copy())
            position_history.append(current_pos.copy())

            # Update current node estimate
            nearest_id = self.topological_map.find_nearest_node(current_pos)
            if nearest_id is not None and nearest_id not in node_trajectory:
                node_trajectory.append(nearest_id)
            current_node_id = nearest_id

            # Check if goal reached
            if self._is_at_goal(current_pos, goal_pos):
                break

            # Check if reached this waypoint
            if euclidean_distance(current_pos, target_pos) <= self.local_planner.reach_threshold:
                waypoint_index += 1
                continue

            # Stuck detection
            if self._handle_stuck(position_history) and backtracks < self.max_backtracks:
                backtracks += 1
                # Backtrack: find the last successfully visited node
                if len(node_trajectory) >= 2:
                    backtrack_node = node_trajectory[-2]
                    backtrack_node_obj = self.topological_map.get_node(backtrack_node)
                    if backtrack_node_obj is not None:
                        backtrack_pos = backtrack_node_obj.position
                        bt_pos, bt_heading, bt_steps = self._execute_step(
                            current_pos, current_heading, backtrack_pos, env
                        )
                        total_steps += bt_steps
                        current_pos = bt_pos
                        current_heading = bt_heading
                        trajectory.append(current_pos.copy())
                        position_history.append(current_pos.copy())
            elif self._handle_stuck(position_history):
                # Too many backtracks or truly stuck — stop
                break

        path_length = compute_path_length(trajectory)
        goal_distance = euclidean_distance(current_pos, goal_pos)
        success = goal_distance <= self.success_distance

        # Compute SPL
        optimal_dist = euclidean_distance(
            np.asarray(start_state["position"], dtype=float), goal_pos
        )
        if success and path_length > 0 and optimal_dist > 0:
            spl = float(optimal_dist / max(path_length, optimal_dist))
        else:
            spl = 0.0

        return NavigationResult(
            success=success,
            trajectory=trajectory,
            node_trajectory=node_trajectory,
            steps=total_steps,
            path_length=path_length,
            goal_distance=goal_distance,
            spl=spl,
            elapsed_time=time.time() - start_time,
        )

    def _execute_step(
        self,
        current_pos: np.ndarray,
        current_heading: float,
        target_pos: np.ndarray,
        env: Any,
    ) -> Tuple[np.ndarray, float, int]:
        """Execute local planner actions toward a target position.

        Calls the local planner to get an action sequence, then steps the environment.

        Args:
            current_pos: Robot's current position.
            current_heading: Robot's current heading (radians).
            target_pos: Target position to navigate toward.
            env: Environment to step.

        Returns:
            Tuple of (new_position, new_heading, steps_taken).
        """
        actions = self.local_planner.plan_to_waypoint(
            current_pose=(current_pos, current_heading),
            target_pos=target_pos,
        )

        pos = current_pos.copy()
        heading = current_heading
        steps = 0

        for action in actions:
            if action == LowLevelAction.STOP:
                break
            try:
                obs = env.step(action)
                pos = np.asarray(obs["position"], dtype=float)
                heading = float(obs.get("heading", heading))
            except (AttributeError, TypeError, KeyError):
                # Fallback kinematic simulation if env doesn't implement step correctly
                from semanticnav.navigation.waypoint_follower import WaypointFollower

                # Use a temporary follower for kinematic sim
                import math

                step_m = self.local_planner.forward_step_m
                turn_rad = self.local_planner.turn_angle_rad
                if action == LowLevelAction.MOVE_FORWARD:
                    dx = step_m * math.cos(heading)
                    dz = step_m * math.sin(heading)
                    if len(pos) >= 3:
                        pos = pos + np.array([dx, 0.0, dz])
                    else:
                        pos = pos + np.array([dx, dz])
                elif action == LowLevelAction.TURN_LEFT:
                    heading += turn_rad
                elif action == LowLevelAction.TURN_RIGHT:
                    heading -= turn_rad
            steps += 1

        return pos, heading, steps

    def _is_at_goal(self, current_pos: np.ndarray, goal_pos: np.ndarray) -> bool:
        """Check if the robot is within success distance of the goal.

        Args:
            current_pos: Robot's current position.
            goal_pos: Goal position.

        Returns:
            True if within success_distance.
        """
        return euclidean_distance(current_pos, goal_pos) <= self.success_distance

    def _handle_stuck(self, position_history: List[np.ndarray]) -> bool:
        """Detect if the robot is stuck based on recent position history.

        Args:
            position_history: List of all recent positions.

        Returns:
            True if the robot appears to be stuck.
        """
        window = self.backtrack_threshold * 10  # look back proportionally
        if len(position_history) < window:
            return False
        recent = position_history[-window:]
        total_movement = sum(
            euclidean_distance(recent[i], recent[i + 1])
            for i in range(len(recent) - 1)
        )
        return total_movement < 0.3  # less than 30cm in the window → stuck
