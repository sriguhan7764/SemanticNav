"""Online and offline map builder for SemanticNav."""

from __future__ import annotations

import time
import uuid
from typing import Any, Dict, List, Optional

import numpy as np

from semanticnav.mapping.semantic_node import SemanticNode
from semanticnav.mapping.topological_map import TopologicalMap
from semanticnav.utils.geometry import euclidean_distance


class MapBuilder:
    """Builds and updates a topological map from trajectory data or live observations.

    Supports two modes:
    - **Offline**: Build from a recorded trajectory (``build_from_trajectory``).
    - **Online**: Incrementally update the map as the robot navigates (``update``).
    """

    def __init__(
        self,
        config: Dict[str, Any],
        scene_descriptor: Optional[Any] = None,
    ) -> None:
        """Initialize the MapBuilder.

        Args:
            config: Map configuration dictionary. Expected keys:
                - ``min_node_distance`` (float): minimum movement to add a node.
                - ``node_connection_distance`` (float): auto-connect within this radius.
            scene_descriptor: Optional SceneDescriptor for generating descriptions.
        """
        self.config = config
        self.scene_descriptor = scene_descriptor
        self.min_node_distance: float = float(config.get("min_node_distance", 0.5))
        self.connection_distance: float = float(config.get("node_connection_distance", 2.0))

        self.topological_map = TopologicalMap()
        self._last_node_id: Optional[str] = None
        self._last_position: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Offline build
    # ------------------------------------------------------------------

    def build_from_trajectory(self, trajectory_data: List[Dict[str, Any]]) -> TopologicalMap:
        """Build a topological map from a recorded trajectory.

        Each element of ``trajectory_data`` should be a dict with:
        - ``position`` (list[float]): [x, y, z] world coordinates.
        - ``orientation`` (list[float], optional): [x, y, z, w] quaternion.
        - ``rgb_image`` (list or None, optional): encoded image array.
        - ``depth_image`` (list or None, optional): encoded depth array.
        - ``semantic_label`` (str, optional): room/area label.
        - ``description`` (str, optional): scene description text.

        Args:
            trajectory_data: Sequence of observation dictionaries.

        Returns:
            The constructed TopologicalMap.
        """
        self.topological_map = TopologicalMap()
        self._last_node_id = None
        self._last_position = None

        for obs in trajectory_data:
            self.update(obs)

        return self.topological_map

    # ------------------------------------------------------------------
    # Online update
    # ------------------------------------------------------------------

    def update(self, observation: Dict[str, Any]) -> Optional[str]:
        """Process one observation and update the map if a new node is needed.

        Args:
            observation: Observation dict with at least a ``position`` key.

        Returns:
            Node ID of the newly added node, or None if no new node was added.
        """
        position = np.asarray(observation["position"], dtype=np.float64)
        if len(position) == 2:
            position = np.append(position, 0.0)  # promote to 3D

        if not self._should_add_node(position):
            return None

        # Generate a unique node ID
        node_id = observation.get("node_id") or f"node_{uuid.uuid4().hex[:8]}"

        # Build the SemanticNode
        orientation = np.asarray(
            observation.get("orientation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64
        )
        rgb_image: Optional[np.ndarray] = None
        if observation.get("rgb_image") is not None:
            rgb_image = np.asarray(observation["rgb_image"], dtype=np.uint8)

        depth_image: Optional[np.ndarray] = None
        if observation.get("depth_image") is not None:
            depth_image = np.asarray(observation["depth_image"], dtype=np.float32)

        description = observation.get("description", "")
        if not description and self.scene_descriptor is not None and rgb_image is not None:
            try:
                description = self.scene_descriptor.describe_for_navigation(
                    rgb_image, depth_image
                )
            except Exception:
                description = ""

        node = SemanticNode(
            node_id=node_id,
            position=position,
            orientation=orientation,
            rgb_image=rgb_image,
            depth_image=depth_image,
            semantic_label=observation.get("semantic_label", ""),
            description=description,
            timestamp=observation.get("timestamp", time.time()),
        )
        self.topological_map.add_node(node)
        self._connect_new_node(node_id)

        self._last_node_id = node_id
        self._last_position = position.copy()
        return node_id

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _should_add_node(self, position: np.ndarray) -> bool:
        """Determine whether a new node should be added at the given position.

        A new node is needed if:
        - The map is empty (no nodes yet), OR
        - The robot has moved more than ``min_node_distance`` from the last node.

        Args:
            position: Candidate position.

        Returns:
            True if a new node should be added.
        """
        if self._last_position is None:
            return True
        dist = euclidean_distance(position, self._last_position)
        return dist >= self.min_node_distance

    def _connect_new_node(self, new_node_id: str) -> None:
        """Connect a newly added node to nearby existing nodes.

        Connects to any node within ``connection_distance``. Also always connects
        to the sequential predecessor (last node added) to maintain path continuity.

        Args:
            new_node_id: ID of the newly added node.
        """
        new_pos = self.topological_map._node_positions.get(new_node_id)
        if new_pos is None:
            return

        # Connect to all nearby nodes
        for existing_id, existing_pos in self.topological_map._node_positions.items():
            if existing_id == new_node_id:
                continue
            dist = euclidean_distance(new_pos, existing_pos)
            if dist <= self.connection_distance:
                if not self.topological_map.graph.has_edge(new_node_id, existing_id):
                    self.topological_map.add_edge(new_node_id, existing_id, distance=dist)

        # Ensure sequential connectivity even if predecessor is slightly beyond threshold
        if (
            self._last_node_id is not None
            and self._last_node_id != new_node_id
            and not self.topological_map.graph.has_edge(new_node_id, self._last_node_id)
        ):
            prev_pos = self.topological_map._node_positions.get(self._last_node_id)
            if prev_pos is not None:
                dist = euclidean_distance(new_pos, prev_pos)
                self.topological_map.add_edge(new_node_id, self._last_node_id, distance=dist)

    @property
    def map(self) -> TopologicalMap:
        """The current topological map."""
        return self.topological_map
