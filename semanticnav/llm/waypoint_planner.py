"""Waypoint planner using LangChain and topological map for SemanticNav."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional

from semanticnav.llm.prompts import WAYPOINT_PLANNING_PROMPT
from semanticnav.mapping.topological_map import TopologicalMap


# ---------------------------------------------------------------------------
# Action types
# ---------------------------------------------------------------------------


class ActionType(str, Enum):
    """High-level navigation actions produced by the WaypointPlanner."""

    MOVE_TO = "MOVE_TO"
    TURN = "TURN"
    STOP = "STOP"
    BACKTRACK = "BACKTRACK"


@dataclass
class NavigationAction:
    """A single navigation action from the LLM planner.

    Attributes:
        action_type: The type of action to execute.
        target: Node ID (MOVE_TO/BACKTRACK), turn degrees as str (TURN), or "goal" (STOP).
        reason: Explanation from the LLM.
    """

    action_type: ActionType
    target: str = ""
    reason: str = ""

    def __repr__(self) -> str:
        return f"NavigationAction({self.action_type.value}, target={self.target!r})"


# ---------------------------------------------------------------------------
# Progress tracker helper
# ---------------------------------------------------------------------------


class _ProgressTracker:
    """Tracks completed waypoints and steps for one navigation episode."""

    def __init__(self, waypoints: List[str]) -> None:
        self.waypoints = list(waypoints)
        self.completed: List[bool] = [False] * len(waypoints)
        self.current_index: int = 0
        self.steps: int = 0

    def mark_completed(self, index: int) -> None:
        if 0 <= index < len(self.completed):
            self.completed[index] = True
            self.current_index = min(index + 1, len(self.waypoints))

    def description(self) -> str:
        total = len(self.waypoints)
        done = sum(self.completed)
        if total == 0:
            return "No waypoints."
        parts = [f"{done}/{total} waypoints completed. "]
        if self.current_index < total:
            remaining = self.waypoints[self.current_index:]
            parts.append(f"Remaining: {remaining}")
        else:
            parts.append("All waypoints completed.")
        return "".join(parts)


# ---------------------------------------------------------------------------
# WaypointPlanner
# ---------------------------------------------------------------------------


class WaypointPlanner:
    """LLM-based planner that maps navigation instructions to topological map actions.

    Uses a GPT-4o chain with conversation memory to track navigation context across
    multiple steps.

    Args:
        config: LLM configuration dictionary.
        topological_map: The environment's topological map.
    """

    def __init__(self, config: Dict[str, Any], topological_map: TopologicalMap) -> None:
        self.config = config
        self.topological_map = topological_map
        self._llm = self._build_llm()
        self._memory_store: List[Dict[str, str]] = []  # conversation history

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def plan_next_action(
        self,
        current_node_id: str,
        instruction: str,
        progress_tracker: Optional[_ProgressTracker] = None,
    ) -> NavigationAction:
        """Plan the next navigation action given the current position and instruction.

        Args:
            current_node_id: The node ID where the robot currently is.
            instruction: Full navigation instruction.
            progress_tracker: Optional progress tracker for the current episode.

        Returns:
            NavigationAction with action type, target, and reason.
        """
        current_desc = self.topological_map.describe_node(current_node_id)
        local_map_desc = self._get_local_map_description(current_node_id, radius=2)
        progress_desc = (
            progress_tracker.description()
            if progress_tracker is not None
            else "No progress tracked."
        )

        # Build prompt input
        prompt_input = {
            "instruction": instruction,
            "current_node_description": current_desc,
            "local_map_description": local_map_desc,
            "progress_description": progress_desc,
        }

        # Run the chain
        try:
            messages = WAYPOINT_PLANNING_PROMPT.format_messages(**prompt_input)
            response = self._llm.invoke(messages)
            raw_text = response.content if hasattr(response, "content") else str(response)
        except Exception as exc:
            return NavigationAction(
                action_type=ActionType.STOP,
                target="goal",
                reason=f"LLM error: {exc}",
            )

        # Store in memory
        self._memory_store.append({"role": "assistant", "content": raw_text})

        return self._parse_action_response(raw_text)

    def plan_full_trajectory(
        self,
        start_node_id: str,
        instruction: str,
    ) -> List[str]:
        """Plan a complete trajectory from start to goal using the topological map.

        First parses the instruction for target landmarks, then finds relevant nodes
        in the map, then uses A* to construct a path.

        Args:
            start_node_id: Starting node ID.
            instruction: Full navigation instruction.

        Returns:
            Ordered list of node IDs forming the planned trajectory. Returns
            ``[start_node_id]`` if no goal can be identified.
        """
        # Find the best matching destination node from the instruction text
        instruction_lower = instruction.lower()

        # Score each node by semantic relevance to instruction words
        scored_nodes = []
        for node_id, data in self.topological_map.graph.nodes(data=True):
            node = data.get("node")
            if node is None or node_id == start_node_id:
                continue
            score = 0
            label_lower = node.semantic_label.lower()
            desc_lower = node.description.lower()
            for word in instruction_lower.split():
                if len(word) >= 4:
                    if word in label_lower:
                        score += 2
                    elif word in desc_lower:
                        score += 1
            scored_nodes.append((node_id, score))

        if not scored_nodes:
            return [start_node_id]

        scored_nodes.sort(key=lambda x: x[1], reverse=True)
        goal_node_id = scored_nodes[0][0]

        if scored_nodes[0][1] == 0:
            # No semantic match; return direct path to furthest node
            positions = self.topological_map._node_positions
            start_pos = positions.get(start_node_id)
            if start_pos is None:
                return [start_node_id]
            furthest = max(
                [(nid, pos) for nid, pos in positions.items() if nid != start_node_id],
                key=lambda x: float(sum((x[1] - start_pos) ** 2) ** 0.5),
                default=None,
            )
            if furthest:
                goal_node_id = furthest[0]
            else:
                return [start_node_id]

        path = self.topological_map.find_path(start_node_id, goal_node_id)
        return path if path else [start_node_id]

    def reset_memory(self) -> None:
        """Clear the conversation memory for a new navigation episode."""
        self._memory_store.clear()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_llm(self):
        """Instantiate ChatOpenAI with the configured parameters.

        Returns:
            ChatOpenAI instance.
        """
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=self.config.get("model", "gpt-4o"),
            temperature=float(self.config.get("temperature", 0.1)),
            max_tokens=int(self.config.get("max_tokens", 256)),
            timeout=int(self.config.get("api_timeout", 30)),
            max_retries=int(self.config.get("retry_attempts", 3)),
        )

    def _get_local_map_description(self, node_id: str, radius: int = 2) -> str:
        """Generate a textual description of the local map subgraph.

        Args:
            node_id: Center node ID.
            radius: Number of hops to include.

        Returns:
            Multi-line text describing the subgraph for LLM context.
        """
        subgraph = self.topological_map.get_subgraph(node_id, radius=radius)
        lines = [f"Local map centered at '{node_id}' (radius={radius} hops):"]
        for nid in subgraph.nodes():
            node = self.topological_map.get_node(nid)
            if node is None:
                continue
            neighbors = list(subgraph.neighbors(nid))
            neighbor_labels = []
            for nb_id in neighbors:
                nb = self.topological_map.get_node(nb_id)
                nb_label = nb.semantic_label if nb and nb.semantic_label else nb_id
                neighbor_labels.append(nb_label)
            label = node.semantic_label or nid
            pos = node.position
            lines.append(
                f"  - {label} (id={nid}, pos=[{pos[0]:.1f},{pos[1]:.1f},{pos[2]:.1f}])"
                f" → connects to: {', '.join(neighbor_labels) or 'none'}"
            )
        return "\n".join(lines)

    def _update_progress(
        self,
        completed_waypoints: List[str],
        instruction: str,
    ) -> str:
        """Generate a progress description for the LLM.

        Args:
            completed_waypoints: Waypoints already visited.
            instruction: Original instruction.

        Returns:
            Human-readable progress string.
        """
        if not completed_waypoints:
            return f"Starting navigation. Instruction: {instruction}"
        completed_str = " → ".join(completed_waypoints)
        return f"Completed: {completed_str}. Continuing: {instruction}"

    def _parse_action_response(self, response_text: str) -> NavigationAction:
        """Parse the LLM's free-text response into a NavigationAction.

        Expects lines like:
        ``ACTION: MOVE_TO``
        ``TARGET: node_abc123``
        ``REASON: Heading toward the kitchen.``

        Args:
            response_text: Raw LLM response.

        Returns:
            Parsed NavigationAction.
        """
        action_type = ActionType.STOP
        target = "goal"
        reason = ""

        for line in response_text.splitlines():
            line = line.strip()
            if line.upper().startswith("ACTION:"):
                action_str = line.split(":", 1)[1].strip().upper()
                # Match to enum
                for at in ActionType:
                    if action_str.startswith(at.value):
                        action_type = at
                        break
            elif line.upper().startswith("TARGET:"):
                target = line.split(":", 1)[1].strip()
            elif line.upper().startswith("REASON:"):
                reason = line.split(":", 1)[1].strip()

        return NavigationAction(
            action_type=action_type,
            target=target,
            reason=reason,
        )
