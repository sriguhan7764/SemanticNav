"""Tests for SemanticNavigator, LocalPlanner, and WaypointFollower."""

import math
import unittest
from unittest.mock import MagicMock

import numpy as np

from semanticnav.navigation.local_planner import LocalPlanner, LowLevelAction
from semanticnav.navigation.navigator import NavigationResult, SemanticNavigator
from semanticnav.navigation.waypoint_follower import WaypointFollower, WaypointResult
from semanticnav.mapping.semantic_node import SemanticNode
from semanticnav.mapping.topological_map import TopologicalMap
from semanticnav.utils.geometry import compute_path_length, euclidean_distance


# ---------------------------------------------------------------------------
# Shared configuration
# ---------------------------------------------------------------------------

NAV_CONFIG = {
    "max_waypoints": 10,
    "waypoint_reach_threshold": 0.5,
    "step_size": 0.25,
    "forward_step_m": 0.25,
    "turn_angle_deg": 15.0,
    "heading_tolerance_deg": 10.0,
    "max_steps_per_waypoint": 50,
    "backtrack_threshold": 3,
    "success_distance": 3.0,
    "stuck_window": 10,
    "stuck_distance_threshold": 0.3,
    "max_backtracks": 2,
}


def _make_test_map() -> TopologicalMap:
    topo_map = TopologicalMap()
    nodes = [
        SemanticNode("start", np.array([0.0, 0.0, 0.0]), semantic_label="entrance"),
        SemanticNode("mid", np.array([3.0, 0.0, 0.0]), semantic_label="hallway"),
        SemanticNode("goal", np.array([6.0, 0.0, 0.0]), semantic_label="kitchen"),
    ]
    for node in nodes:
        topo_map.add_node(node)
    topo_map.add_edge("start", "mid")
    topo_map.add_edge("mid", "goal")
    return topo_map


# ---------------------------------------------------------------------------
# LocalPlanner tests
# ---------------------------------------------------------------------------


class TestLocalPlanner(unittest.TestCase):
    """Tests for the LocalPlanner action generation."""

    def setUp(self):
        self.planner = LocalPlanner(NAV_CONFIG)

    def test_plan_to_waypoint_nearby_stops(self):
        """If target is within reach threshold, first action should be STOP."""
        current_pose = (np.array([0.0, 0.0, 0.0]), 0.0)
        target = np.array([0.1, 0.0, 0.0])  # within 0.5m threshold
        actions = self.planner.plan_to_waypoint(current_pose, target)
        self.assertEqual(actions[0], LowLevelAction.STOP)

    def test_plan_to_waypoint_forward_only(self):
        """Target directly ahead should produce MOVE_FORWARD actions."""
        current_pose = (np.array([0.0, 0.0, 0.0]), 0.0)
        target = np.array([2.0, 0.0, 0.0])  # directly ahead (heading=0 → X direction)
        actions = self.planner.plan_to_waypoint(current_pose, target)
        # Should have some MOVE_FORWARD and end with STOP
        self.assertIn(LowLevelAction.MOVE_FORWARD, actions)
        self.assertIn(LowLevelAction.STOP, actions)

    def test_plan_to_waypoint_turn_then_move(self):
        """Target to the left should produce TURN_LEFT then MOVE_FORWARD."""
        # Heading 0 = east (X+). Target to the north (Z+).
        current_pose = (np.array([0.0, 0.0, 0.0]), 0.0)
        target = np.array([0.0, 0.0, 3.0])  # 3m north in XZ plane
        actions = self.planner.plan_to_waypoint(current_pose, target)
        # Should start with turns
        turn_actions = {LowLevelAction.TURN_LEFT, LowLevelAction.TURN_RIGHT}
        self.assertTrue(any(a in turn_actions for a in actions[:5]))

    def test_compute_heading_error_forward(self):
        """Target directly ahead should have near-zero heading error."""
        pos = np.array([0.0, 0.0, 0.0])
        target = np.array([1.0, 0.0, 0.0])
        error = self.planner._compute_heading_error(pos, 0.0, target)
        self.assertAlmostEqual(error, 0.0, places=5)

    def test_compute_heading_error_left(self):
        """Target to the left (Z+) should produce positive heading error."""
        pos = np.array([0.0, 0.0, 0.0])
        target = np.array([0.0, 0.0, 1.0])  # north in XZ plane
        # heading = 0 → facing X+, target is Z+ → need to turn CCW
        error = self.planner._compute_heading_error(pos, 0.0, target)
        self.assertGreater(error, 0.0)  # positive = turn left

    def test_actions_from_heading_no_turn_needed(self):
        """Within tolerance, should return no turn actions."""
        actions, _ = self.planner._actions_from_heading_and_distance(0.05, 1.0)
        # 0.05 rad ≈ 2.9 deg < 10 deg tolerance → no turns
        self.assertEqual(actions, [])

    def test_actions_from_heading_turn_left(self):
        """Positive heading error should produce TURN_LEFT."""
        actions, _ = self.planner._actions_from_heading_and_distance(0.5, 1.0)
        # 0.5 rad ≈ 28.6 deg > 10 deg → turn left
        self.assertIn(LowLevelAction.TURN_LEFT, actions)

    def test_actions_from_heading_turn_right(self):
        """Negative heading error should produce TURN_RIGHT."""
        actions, _ = self.planner._actions_from_heading_and_distance(-0.5, 1.0)
        self.assertIn(LowLevelAction.TURN_RIGHT, actions)

    def test_plan_does_not_exceed_max_steps(self):
        """Action sequence must not exceed max_steps_per_waypoint."""
        current_pose = (np.array([0.0, 0.0, 0.0]), 0.0)
        target = np.array([100.0, 0.0, 0.0])  # very far
        actions = self.planner.plan_to_waypoint(current_pose, target)
        self.assertLessEqual(len(actions), NAV_CONFIG["max_steps_per_waypoint"] + 1)

    def test_plan_ends_with_stop(self):
        """Every action sequence should end with STOP."""
        current_pose = (np.array([0.0, 0.0, 0.0]), 0.0)
        target = np.array([3.0, 0.0, 0.0])
        actions = self.planner.plan_to_waypoint(current_pose, target)
        self.assertEqual(actions[-1], LowLevelAction.STOP)


# ---------------------------------------------------------------------------
# WaypointFollower tests
# ---------------------------------------------------------------------------


class TestWaypointFollower(unittest.TestCase):
    """Tests for WaypointFollower waypoint execution."""

    def setUp(self):
        self.local_planner = LocalPlanner(NAV_CONFIG)
        self.follower = WaypointFollower(NAV_CONFIG, self.local_planner)

    def test_follow_single_waypoint_success(self):
        """Following a nearby waypoint should succeed."""
        initial_pose = (np.array([0.0, 0.0, 0.0]), 0.0)
        waypoints = [np.array([2.0, 0.0, 0.0])]
        results = self.follower.follow_waypoints(waypoints, initial_pose)
        self.assertEqual(len(results), 1)
        result = results[0]
        self.assertIsInstance(result, WaypointResult)
        # After following, should be reasonably close
        self.assertLessEqual(
            euclidean_distance(result.final_position, np.array([2.0, 0.0, 0.0])),
            NAV_CONFIG["waypoint_reach_threshold"] + 0.5,  # slight margin
        )

    def test_follow_multiple_waypoints(self):
        """Should return one result per waypoint."""
        initial_pose = (np.array([0.0, 0.0, 0.0]), 0.0)
        waypoints = [
            np.array([1.0, 0.0, 0.0]),
            np.array([2.0, 0.0, 0.0]),
            np.array([3.0, 0.0, 0.0]),
        ]
        results = self.follower.follow_waypoints(waypoints, initial_pose)
        self.assertEqual(len(results), 3)
        for i, result in enumerate(results):
            self.assertEqual(result.waypoint_index, i)

    def test_stuck_detection(self):
        """_is_stuck should detect when robot doesn't move."""
        # Fill history with the same position
        position_history = [np.array([0.0, 0.0, 0.0])] * 15
        self.assertTrue(self.follower._is_stuck(position_history))

    def test_not_stuck_with_movement(self):
        """_is_stuck should return False when robot moves adequately."""
        position_history = [np.array([float(i) * 0.1, 0.0, 0.0]) for i in range(15)]
        self.assertFalse(self.follower._is_stuck(position_history))

    def test_follow_with_custom_step_fn(self):
        """Should use the provided step function for environment integration."""
        call_count = [0]
        positions = [np.array([float(i) * 0.25, 0.0, 0.0]) for i in range(50)]

        def mock_step_fn(action):
            call_count[0] += 1
            idx = min(call_count[0], len(positions) - 1)
            return positions[idx], 0.0

        initial_pose = (np.array([0.0, 0.0, 0.0]), 0.0)
        waypoints = [np.array([2.0, 0.0, 0.0])]
        results = self.follower.follow_waypoints(waypoints, initial_pose, step_fn=mock_step_fn)
        self.assertEqual(len(results), 1)
        # step_fn was called
        self.assertGreater(call_count[0], 0)


# ---------------------------------------------------------------------------
# SemanticNavigator tests
# ---------------------------------------------------------------------------


class TestSemanticNavigator(unittest.TestCase):
    """Tests for the SemanticNavigator end-to-end navigation."""

    def setUp(self):
        self.topo_map = _make_test_map()
        self.local_planner = LocalPlanner(NAV_CONFIG)

        # Mock the WaypointPlanner (no real LLM calls)
        self.mock_planner = MagicMock()
        self.mock_planner.reset_memory.return_value = None
        self.mock_planner.plan_full_trajectory.return_value = ["start", "mid", "goal"]

        self.navigator = SemanticNavigator(
            NAV_CONFIG, self.mock_planner, self.topo_map, self.local_planner
        )

    def _make_mock_env(self, goal_position: np.ndarray):
        """Create a minimal mock environment."""
        from semanticnav.evaluation.r2r_evaluator import _R2REpisodeEnv

        env = _R2REpisodeEnv(
            goal_position=goal_position,
            success_distance=NAV_CONFIG["success_distance"],
            max_steps=200,
        )
        env.reset(np.array([0.0, 0.0, 0.0]))
        return env

    def test_navigate_returns_navigation_result(self):
        """navigate() should return a NavigationResult instance."""
        goal_pos = np.array([6.0, 0.0, 0.0])
        env = self._make_mock_env(goal_pos)
        start_state = {"position": [0.0, 0.0, 0.0], "heading": 0.0}

        result = self.navigator.navigate(
            "Go to the kitchen.", start_state, env
        )
        self.assertIsInstance(result, NavigationResult)

    def test_navigate_success_when_start_equals_goal(self):
        """When start is within success_distance of goal, should succeed."""
        # Place goal at start position → trivially successful
        goal_pos = np.array([0.0, 0.0, 0.0])  # same as start
        env = self._make_mock_env(goal_pos)
        start_state = {"position": [0.0, 0.0, 0.0], "heading": 0.0}

        # Set planned path to just the start node (no movement needed)
        self.mock_planner.plan_full_trajectory.return_value = ["start"]

        result = self.navigator.navigate(
            "Stop here.", start_state, env
        )
        self.assertIsInstance(result, NavigationResult)
        # goal_distance should be near 0
        self.assertAlmostEqual(result.goal_distance, 0.0, places=5)

    def test_navigate_trajectory_is_nonempty(self):
        """navigate() should produce a non-empty trajectory."""
        goal_pos = np.array([6.0, 0.0, 0.0])
        env = self._make_mock_env(goal_pos)
        start_state = {"position": [0.0, 0.0, 0.0], "heading": 0.0}

        result = self.navigator.navigate(
            "Go to the kitchen.", start_state, env
        )
        self.assertGreater(len(result.trajectory), 0)

    def test_is_at_goal_true(self):
        """_is_at_goal should return True when within success_distance."""
        pos = np.array([5.8, 0.0, 0.0])
        goal = np.array([6.0, 0.0, 0.0])
        # distance = 0.2 < 3.0
        self.assertTrue(self.navigator._is_at_goal(pos, goal))

    def test_is_at_goal_false(self):
        """_is_at_goal should return False when beyond success_distance."""
        pos = np.array([0.0, 0.0, 0.0])
        goal = np.array([10.0, 0.0, 0.0])
        self.assertFalse(self.navigator._is_at_goal(pos, goal))

    def test_handle_stuck_with_static_history(self):
        """_handle_stuck should return True for static position history."""
        static_history = [np.array([1.0, 0.0, 0.0])] * 35  # well beyond stuck_window
        self.assertTrue(self.navigator._handle_stuck(static_history))

    def test_handle_stuck_with_moving_history(self):
        """_handle_stuck should return False for sufficiently moving robot."""
        moving_history = [np.array([float(i) * 0.2, 0.0, 0.0]) for i in range(35)]
        self.assertFalse(self.navigator._handle_stuck(moving_history))

    def test_spl_is_at_most_one(self):
        """SPL should never exceed 1."""
        goal_pos = np.array([2.0, 0.0, 0.0])
        env = self._make_mock_env(goal_pos)
        start_state = {"position": [0.0, 0.0, 0.0], "heading": 0.0}

        self.mock_planner.plan_full_trajectory.return_value = ["start", "mid"]

        result = self.navigator.navigate("Go forward.", start_state, env)
        self.assertLessEqual(result.spl, 1.0)
        self.assertGreaterEqual(result.spl, 0.0)


# ---------------------------------------------------------------------------
# Geometry integration tests
# ---------------------------------------------------------------------------


class TestGeometryIntegration(unittest.TestCase):
    """Integration tests for geometry utilities used in navigation."""

    def test_compute_path_length_empty(self):
        self.assertEqual(compute_path_length([]), 0.0)

    def test_compute_path_length_single(self):
        self.assertEqual(compute_path_length([np.array([0.0, 0.0, 0.0])]), 0.0)

    def test_compute_path_length_linear(self):
        waypoints = [np.array([0.0, 0.0, 0.0]), np.array([3.0, 0.0, 0.0])]
        self.assertAlmostEqual(compute_path_length(waypoints), 3.0)

    def test_compute_path_length_multi_segment(self):
        waypoints = [
            np.array([0.0, 0.0, 0.0]),
            np.array([3.0, 0.0, 0.0]),
            np.array([3.0, 0.0, 4.0]),
        ]
        # 3 + 4 = 7
        self.assertAlmostEqual(compute_path_length(waypoints), 7.0)


if __name__ == "__main__":
    unittest.main()
