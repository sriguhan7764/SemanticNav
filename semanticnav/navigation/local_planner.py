"""Local planner: converts waypoints to low-level robot actions for SemanticNav."""

from __future__ import annotations

import math
from enum import Enum
from typing import Any, Dict, List, Tuple

import numpy as np

from semanticnav.utils.geometry import euclidean_distance, wrap_angle


class LowLevelAction(str, Enum):
    """Low-level discrete actions for the robot."""

    MOVE_FORWARD = "MOVE_FORWARD"
    TURN_LEFT = "TURN_LEFT"
    TURN_RIGHT = "TURN_RIGHT"
    STOP = "STOP"


class LocalPlanner:
    """Converts a target waypoint position into a sequence of low-level robot actions.

    Uses a simple reactive controller:
    1. Compute heading error to target.
    2. Turn in-place to face the target.
    3. Move forward until target is reached.

    Args:
        config: Navigation configuration dictionary. Expected keys:
            - ``turn_angle_deg`` (float): Degrees per TURN action, default 15.
            - ``forward_step_m`` (float): Meters per MOVE_FORWARD, default 0.25.
            - ``heading_tolerance_deg`` (float): Acceptable heading error, default 10.
            - ``waypoint_reach_threshold`` (float): Distance to consider arrived, default 0.5.
            - ``max_steps_per_waypoint`` (int): Safety limit on actions, default 100.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.turn_angle_rad: float = math.radians(
            float(config.get("turn_angle_deg", 15.0))
        )
        self.forward_step_m: float = float(config.get("forward_step_m", 0.25))
        self.heading_tolerance_rad: float = math.radians(
            float(config.get("heading_tolerance_deg", 10.0))
        )
        self.reach_threshold: float = float(config.get("waypoint_reach_threshold", 0.5))
        self.max_steps: int = int(config.get("max_steps_per_waypoint", 100))

    def plan_to_waypoint(
        self,
        current_pose: Tuple[np.ndarray, float],
        target_pos: np.ndarray,
    ) -> List[LowLevelAction]:
        """Generate a sequence of low-level actions to reach a target position.

        Args:
            current_pose: Tuple of (position: np.ndarray, heading: float in radians).
                          Position is 2D [x, y] or 3D [x, y, z]; heading is the yaw.
            target_pos: Target position (same dimensionality as current position).

        Returns:
            Ordered list of LowLevelAction values. The sequence ends with STOP
            or at the step limit.
        """
        current_pos, current_heading = current_pose
        current_pos = np.asarray(current_pos, dtype=float)
        target_pos = np.asarray(target_pos, dtype=float)

        actions: List[LowLevelAction] = []
        pos = current_pos.copy()
        heading = current_heading

        for _ in range(self.max_steps):
            dist = euclidean_distance(pos, target_pos)
            if dist <= self.reach_threshold:
                actions.append(LowLevelAction.STOP)
                break

            heading_error = self._compute_heading_error(pos, heading, target_pos)
            turn_actions, new_heading = self._actions_from_heading_and_distance(
                heading_error, dist
            )

            if turn_actions:
                actions.extend(turn_actions)
                heading = new_heading
            else:
                # Move forward one step
                actions.append(LowLevelAction.MOVE_FORWARD)
                pos = pos + self.forward_step_m * np.array(
                    [math.cos(heading), math.sin(heading), 0.0][: len(pos)]
                )
        else:
            # Reached step limit without arriving
            actions.append(LowLevelAction.STOP)

        return actions

    def _compute_heading_error(
        self,
        current_pos: np.ndarray,
        current_heading: float,
        target_pos: np.ndarray,
    ) -> float:
        """Compute the signed heading error from current heading to the target.

        Args:
            current_pos: Current position.
            current_heading: Current yaw angle in radians.
            target_pos: Target position.

        Returns:
            Signed heading error in radians in [-pi, pi].
            Positive = need to turn left (CCW), negative = turn right (CW).
        """
        dx = target_pos[0] - current_pos[0]
        # Use Z component for 3D, Y for 2D
        if len(current_pos) >= 3:
            dy = target_pos[2] - current_pos[2]
        else:
            dy = target_pos[1] - current_pos[1]

        desired_heading = math.atan2(dy, dx)
        error = wrap_angle(desired_heading - current_heading)
        return error

    def _actions_from_heading_and_distance(
        self,
        heading_error: float,
        distance: float,
    ) -> Tuple[List[LowLevelAction], float]:
        """Determine whether to turn or move forward.

        If heading error is within tolerance, emit a MOVE_FORWARD action.
        Otherwise, emit one turn action to reduce the heading error.

        Args:
            heading_error: Signed heading error in radians.
            distance: Distance to target in meters.

        Returns:
            Tuple of (list of actions to execute now, updated heading after actions).
        """
        if abs(heading_error) <= self.heading_tolerance_rad:
            # Heading is acceptable — move forward
            return [], heading_error  # caller handles forward move

        # Choose turn direction
        if heading_error > 0:
            # Turn left (CCW)
            actions = [LowLevelAction.TURN_LEFT]
            new_heading_error = heading_error - self.turn_angle_rad
        else:
            # Turn right (CW)
            actions = [LowLevelAction.TURN_RIGHT]
            new_heading_error = heading_error + self.turn_angle_rad

        return actions, new_heading_error
