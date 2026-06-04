"""Waypoint follower: executes a waypoint sequence using the local planner."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from semanticnav.navigation.local_planner import LocalPlanner, LowLevelAction
from semanticnav.utils.geometry import euclidean_distance


@dataclass
class WaypointResult:
    """Result of attempting to reach one waypoint.

    Attributes:
        waypoint_index: Index of the waypoint in the sequence.
        target_position: The target position attempted.
        success: Whether the waypoint was reached.
        steps_taken: Number of actions executed.
        final_position: Position at completion.
        actions_taken: Full action sequence executed.
    """

    waypoint_index: int
    target_position: np.ndarray
    success: bool
    steps_taken: int
    final_position: np.ndarray
    actions_taken: List[LowLevelAction] = field(default_factory=list)


class WaypointFollower:
    """Executes a sequence of waypoints using the LocalPlanner.

    For each waypoint, obtains an action sequence from the local planner and
    simulates or sends those actions to the environment. Detects stuck situations
    and marks waypoints as failed if the robot cannot make progress.

    Args:
        config: Navigation configuration dict.
        local_planner: LocalPlanner instance for generating action sequences.
    """

    def __init__(self, config: Dict[str, Any], local_planner: LocalPlanner) -> None:
        self.config = config
        self.local_planner = local_planner
        self.reach_threshold: float = float(config.get("waypoint_reach_threshold", 0.5))
        self.stuck_window: int = int(config.get("stuck_window", 10))
        self.stuck_distance_threshold: float = float(config.get("stuck_distance_threshold", 0.3))
        self.max_steps_per_waypoint: int = int(config.get("max_steps_per_waypoint", 100))

    def follow_waypoints(
        self,
        waypoint_positions: List[np.ndarray],
        initial_pose: Tuple[np.ndarray, float],
        step_fn: Optional[Callable[[LowLevelAction], Tuple[np.ndarray, float]]] = None,
    ) -> List[WaypointResult]:
        """Attempt to visit each waypoint in order.

        Args:
            waypoint_positions: Ordered list of 3D (or 2D) target positions.
            initial_pose: Starting (position, heading_radians) tuple.
            step_fn: Optional callable that takes a LowLevelAction and returns the
                     new (position, heading) after executing it. If None, a kinematic
                     simulator is used.

        Returns:
            List of WaypointResult (one per waypoint).
        """
        current_pos, current_heading = initial_pose
        current_pos = np.asarray(current_pos, dtype=float)
        results: List[WaypointResult] = []

        for idx, target_pos in enumerate(waypoint_positions):
            target_pos = np.asarray(target_pos, dtype=float)
            result = self._follow_single_waypoint(
                waypoint_index=idx,
                target_pos=target_pos,
                current_pos=current_pos,
                current_heading=current_heading,
                step_fn=step_fn,
            )
            results.append(result)
            # Update current pose for next waypoint
            current_pos = result.final_position.copy()

        return results

    def _follow_single_waypoint(
        self,
        waypoint_index: int,
        target_pos: np.ndarray,
        current_pos: np.ndarray,
        current_heading: float,
        step_fn: Optional[Callable[[LowLevelAction], Tuple[np.ndarray, float]]],
    ) -> WaypointResult:
        """Execute actions to reach one waypoint.

        Args:
            waypoint_index: Index for labeling the result.
            target_pos: Target position.
            current_pos: Robot's current position.
            current_heading: Robot's current heading (radians).
            step_fn: Environment step callback, or None for kinematic simulation.

        Returns:
            WaypointResult for this waypoint.
        """
        import math

        actions = self.local_planner.plan_to_waypoint(
            current_pose=(current_pos, current_heading),
            target_pos=target_pos,
        )

        pos = current_pos.copy()
        heading = current_heading
        position_history: List[np.ndarray] = [pos.copy()]
        executed_actions: List[LowLevelAction] = []
        steps = 0

        for action in actions:
            if steps >= self.max_steps_per_waypoint:
                break
            executed_actions.append(action)

            if step_fn is not None:
                pos_new, heading_new = step_fn(action)
                pos = np.asarray(pos_new, dtype=float)
                heading = float(heading_new)
            else:
                pos, heading = self._kinematic_step(pos, heading, action)

            position_history.append(pos.copy())
            steps += 1

            if action == LowLevelAction.STOP:
                break

            # Stuck check
            if self._is_stuck(position_history):
                break

        dist_to_target = euclidean_distance(pos, target_pos)
        success = dist_to_target <= self.reach_threshold

        return WaypointResult(
            waypoint_index=waypoint_index,
            target_position=target_pos,
            success=success,
            steps_taken=steps,
            final_position=pos,
            actions_taken=executed_actions,
        )

    def _kinematic_step(
        self,
        pos: np.ndarray,
        heading: float,
        action: LowLevelAction,
    ) -> Tuple[np.ndarray, float]:
        """Simulate the effect of one low-level action kinematically.

        Args:
            pos: Current position.
            heading: Current heading in radians.
            action: Action to execute.

        Returns:
            Updated (position, heading).
        """
        import math

        step = self.local_planner.forward_step_m
        turn = self.local_planner.turn_angle_rad

        if action == LowLevelAction.MOVE_FORWARD:
            dx = step * math.cos(heading)
            dy = step * math.sin(heading)
            if len(pos) >= 3:
                new_pos = pos + np.array([dx, 0.0, dy])
            else:
                new_pos = pos + np.array([dx, dy])
            return new_pos, heading
        elif action == LowLevelAction.TURN_LEFT:
            return pos.copy(), heading + turn
        elif action == LowLevelAction.TURN_RIGHT:
            return pos.copy(), heading - turn
        else:  # STOP
            return pos.copy(), heading

    def _is_stuck(self, position_history: List[np.ndarray]) -> bool:
        """Check whether the robot is stuck based on recent position history.

        Args:
            position_history: List of recent positions.

        Returns:
            True if the robot has not moved enough in the last ``stuck_window`` steps.
        """
        if len(position_history) < self.stuck_window:
            return False
        recent = position_history[-self.stuck_window:]
        total_movement = sum(
            euclidean_distance(recent[i], recent[i + 1])
            for i in range(len(recent) - 1)
        )
        return total_movement < self.stuck_distance_threshold
