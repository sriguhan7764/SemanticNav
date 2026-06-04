"""Tests for LLM instruction parsing and waypoint planning."""

import json
import os
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from semanticnav.llm.instruction_parser import InstructionParser, NavigationPlan, ParsedInstruction
from semanticnav.llm.waypoint_planner import ActionType, NavigationAction, WaypointPlanner
from semanticnav.mapping.semantic_node import SemanticNode
from semanticnav.mapping.topological_map import TopologicalMap


# ---------------------------------------------------------------------------
# Test configuration
# ---------------------------------------------------------------------------

LLM_CONFIG = {
    "model": "gpt-4o",
    "temperature": 0.0,
    "max_tokens": 512,
    "api_timeout": 30,
    "retry_attempts": 1,
    "cache_responses": True,
    "cache_path": "/tmp/test_llm_cache.json",
}


def _make_demo_map() -> TopologicalMap:
    """Build a small demo topological map for tests."""
    topo_map = TopologicalMap()
    nodes = [
        SemanticNode("n0", np.array([0.0, 0.0, 0.0]), semantic_label="entrance"),
        SemanticNode("n1", np.array([2.0, 0.0, 0.0]), semantic_label="hallway"),
        SemanticNode("n2", np.array([4.0, 0.0, 0.0]), semantic_label="kitchen"),
        SemanticNode("n3", np.array([6.0, 0.0, 0.0]), semantic_label="bedroom"),
    ]
    for node in nodes:
        topo_map.add_node(node)
    for a, b in [("n0", "n1"), ("n1", "n2"), ("n2", "n3")]:
        topo_map.add_edge(a, b)
    return topo_map


# ---------------------------------------------------------------------------
# InstructionParser tests
# ---------------------------------------------------------------------------


class TestInstructionParser(unittest.TestCase):
    """Tests for the InstructionParser class."""

    def setUp(self):
        """Set up a mock InstructionParser that doesn't call the real API."""
        # Clean up any leftover cache
        if os.path.exists(LLM_CONFIG["cache_path"]):
            os.remove(LLM_CONFIG["cache_path"])

    def tearDown(self):
        if os.path.exists(LLM_CONFIG["cache_path"]):
            os.remove(LLM_CONFIG["cache_path"])

    @patch("semanticnav.llm.instruction_parser.INSTRUCTION_PARSING_PROMPT")
    @patch("semanticnav.llm.instruction_parser.ChatOpenAI")
    def test_parse_returns_parsed_instruction(self, mock_chat_openai, mock_prompt):
        """parse() should return a ParsedInstruction with correct fields."""
        # Build a mock LLM chain that returns a NavigationPlan directly
        mock_plan = NavigationPlan(
            landmarks=["hallway", "kitchen"],
            actions=["walk", "turn right"],
            waypoints=["hallway", "kitchen entrance"],
            spatial_relations=["down the hallway", "at the kitchen"],
        )

        # Patch the chain's invoke method
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = mock_plan
        mock_prompt.__or__ = MagicMock(return_value=mock_chain)

        with patch.object(InstructionParser, "_build_chain", return_value=mock_chain):
            parser = InstructionParser(LLM_CONFIG)
            result = parser.parse(
                "Walk down the hallway and turn right at the kitchen.",
                context={"current_location": "entrance"},
            )

        self.assertIsInstance(result, ParsedInstruction)
        self.assertIn("hallway", result.landmarks)
        self.assertIn("kitchen", result.landmarks)
        self.assertIn("walk", result.actions)
        self.assertGreater(len(result.waypoints), 0)

    @patch("semanticnav.llm.instruction_parser.ChatOpenAI")
    def test_parse_uses_cache(self, mock_chat_openai):
        """Second call with same instruction should use cache and not call LLM again."""
        mock_plan = NavigationPlan(
            landmarks=["kitchen"],
            actions=["go"],
            waypoints=["kitchen"],
            spatial_relations=[],
        )
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = mock_plan

        with patch.object(InstructionParser, "_build_chain", return_value=mock_chain):
            parser = InstructionParser(LLM_CONFIG)
            instruction = "Go to the kitchen."
            parser.parse(instruction)
            parser.parse(instruction)  # second call should be cached

        # Chain.invoke should only have been called once
        self.assertEqual(mock_chain.invoke.call_count, 1)

    @patch("semanticnav.llm.instruction_parser.ChatOpenAI")
    def test_parse_fallback_on_exception(self, mock_chat_openai):
        """parse() should return a graceful fallback on LLM error."""
        mock_chain = MagicMock()
        mock_chain.invoke.side_effect = RuntimeError("API failure")

        with patch.object(InstructionParser, "_build_chain", return_value=mock_chain):
            parser = InstructionParser(LLM_CONFIG)
            result = parser.parse("Go to the bedroom.")

        self.assertIsInstance(result, ParsedInstruction)
        # Should at least have the instruction as a waypoint
        self.assertGreater(len(result.waypoints), 0)

    def test_parse_output_json_extraction(self):
        """_parse_output should correctly extract JSON from raw LLM text."""
        mock_chain = MagicMock()
        with patch.object(InstructionParser, "_build_chain", return_value=mock_chain):
            parser = InstructionParser(LLM_CONFIG)

        raw = (
            'Here is the result:\n'
            '{\n'
            '  "landmarks": ["door", "kitchen"],\n'
            '  "actions": ["walk", "enter"],\n'
            '  "waypoints": ["door", "kitchen"],\n'
            '  "spatial_relations": ["through the door"]\n'
            '}'
        )
        plan = parser._parse_output(raw)
        self.assertIsInstance(plan, NavigationPlan)
        self.assertIn("door", plan.landmarks)
        self.assertIn("walk", plan.actions)

    def test_navigation_plan_pydantic_validation(self):
        """NavigationPlan should validate correctly with Pydantic."""
        plan = NavigationPlan(
            landmarks=["sofa", "TV"],
            actions=["walk", "stop"],
            waypoints=["living room"],
            spatial_relations=["near the sofa"],
        )
        self.assertEqual(plan.landmarks, ["sofa", "TV"])
        self.assertEqual(len(plan.waypoints), 1)


# ---------------------------------------------------------------------------
# WaypointPlanner tests
# ---------------------------------------------------------------------------


class TestWaypointPlanner(unittest.TestCase):
    """Tests for the WaypointPlanner class."""

    def setUp(self):
        self.topo_map = _make_demo_map()

    @patch("semanticnav.llm.waypoint_planner.ChatOpenAI")
    def test_plan_full_trajectory_returns_path(self, mock_chat_openai):
        """plan_full_trajectory should return a list of node IDs."""
        mock_llm = MagicMock()
        mock_chat_openai.return_value = mock_llm

        planner = WaypointPlanner(LLM_CONFIG, self.topo_map)
        path = planner.plan_full_trajectory("n0", "Go to the kitchen.")

        self.assertIsInstance(path, list)
        self.assertGreater(len(path), 0)
        # The path should start at n0
        self.assertEqual(path[0], "n0")

    @patch("semanticnav.llm.waypoint_planner.ChatOpenAI")
    def test_plan_full_trajectory_finds_kitchen(self, mock_chat_openai):
        """plan_full_trajectory should route toward 'kitchen' node."""
        mock_llm = MagicMock()
        mock_chat_openai.return_value = mock_llm

        planner = WaypointPlanner(LLM_CONFIG, self.topo_map)
        path = planner.plan_full_trajectory("n0", "Walk to the kitchen.")

        # Since n2 is labeled 'kitchen', it should appear in the path
        self.assertIn("n2", path)

    @patch("semanticnav.llm.waypoint_planner.ChatOpenAI")
    def test_plan_next_action_calls_llm(self, mock_chat_openai):
        """plan_next_action should call the LLM and parse a NavigationAction."""
        mock_response = MagicMock()
        mock_response.content = (
            "ACTION: MOVE_TO\nTARGET: n1\nREASON: Moving toward the hallway."
        )
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = mock_response
        mock_chat_openai.return_value = mock_llm

        planner = WaypointPlanner(LLM_CONFIG, self.topo_map)
        action = planner.plan_next_action("n0", "Walk to the kitchen.")

        self.assertIsInstance(action, NavigationAction)
        self.assertEqual(action.action_type, ActionType.MOVE_TO)
        self.assertEqual(action.target, "n1")

    @patch("semanticnav.llm.waypoint_planner.ChatOpenAI")
    def test_parse_action_response_stop(self, mock_chat_openai):
        """_parse_action_response should correctly parse STOP actions."""
        mock_llm = MagicMock()
        mock_chat_openai.return_value = mock_llm

        planner = WaypointPlanner(LLM_CONFIG, self.topo_map)
        raw = "ACTION: STOP\nTARGET: goal\nREASON: Reached the destination."
        action = planner._parse_action_response(raw)

        self.assertEqual(action.action_type, ActionType.STOP)
        self.assertEqual(action.target, "goal")

    @patch("semanticnav.llm.waypoint_planner.ChatOpenAI")
    def test_reset_memory(self, mock_chat_openai):
        """reset_memory should clear the conversation history."""
        mock_llm = MagicMock()
        mock_chat_openai.return_value = mock_llm

        planner = WaypointPlanner(LLM_CONFIG, self.topo_map)
        planner._memory_store = [{"role": "assistant", "content": "test"}]
        planner.reset_memory()
        self.assertEqual(len(planner._memory_store), 0)

    @patch("semanticnav.llm.waypoint_planner.ChatOpenAI")
    def test_get_local_map_description(self, mock_chat_openai):
        """_get_local_map_description should return non-empty string."""
        mock_llm = MagicMock()
        mock_chat_openai.return_value = mock_llm

        planner = WaypointPlanner(LLM_CONFIG, self.topo_map)
        desc = planner._get_local_map_description("n1", radius=2)

        self.assertIsInstance(desc, str)
        self.assertGreater(len(desc), 0)
        self.assertIn("n1", desc)


if __name__ == "__main__":
    unittest.main()
