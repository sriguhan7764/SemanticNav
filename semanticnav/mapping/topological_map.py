"""Topological map using networkx for SemanticNav."""

from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

from semanticnav.mapping.semantic_node import SemanticNode
from semanticnav.utils.geometry import euclidean_distance


class TopologicalMap:
    """A topological map that stores semantic nodes and their navigable connections.

    Internally backed by a ``networkx.Graph``. Supports A* path finding using
    Euclidean distance as the heuristic, semantic similarity search, and
    JSON serialization.
    """

    def __init__(self) -> None:
        self.graph: nx.Graph = nx.Graph()
        self._node_positions: Dict[str, np.ndarray] = {}  # fast position lookup

    # ------------------------------------------------------------------
    # Node / Edge management
    # ------------------------------------------------------------------

    def add_node(self, node: SemanticNode) -> None:
        """Add a SemanticNode to the map.

        Args:
            node: The node to add. Its ``node_id`` must be unique.
        """
        self.graph.add_node(node.node_id, node=node)
        self._node_positions[node.node_id] = node.position.copy()

    def remove_node(self, node_id: str) -> None:
        """Remove a node and all its edges from the map.

        Args:
            node_id: ID of the node to remove.
        """
        if node_id in self.graph:
            self.graph.remove_node(node_id)
            self._node_positions.pop(node_id, None)

    def add_edge(
        self,
        node_id_1: str,
        node_id_2: str,
        distance: Optional[float] = None,
        navigable: bool = True,
    ) -> None:
        """Add an edge between two nodes.

        Args:
            node_id_1: ID of the first node.
            node_id_2: ID of the second node.
            distance: Edge weight (Euclidean distance if None).
            navigable: Whether the edge is traversable by the robot.
        """
        if node_id_1 not in self.graph or node_id_2 not in self.graph:
            raise KeyError(
                f"Both nodes must exist before adding an edge. "
                f"Missing: {[n for n in [node_id_1, node_id_2] if n not in self.graph]}"
            )
        if distance is None:
            p1 = self._node_positions[node_id_1]
            p2 = self._node_positions[node_id_2]
            distance = euclidean_distance(p1, p2)
        self.graph.add_edge(node_id_1, node_id_2, weight=distance, navigable=navigable)

    def get_node(self, node_id: str) -> Optional[SemanticNode]:
        """Retrieve a node by ID.

        Args:
            node_id: The node identifier.

        Returns:
            The SemanticNode, or None if not found.
        """
        data = self.graph.nodes.get(node_id)
        if data is None:
            return None
        return data.get("node")

    def get_neighbors(
        self, node_id: str, radius: Optional[float] = None
    ) -> List[SemanticNode]:
        """Get neighboring nodes from the graph, optionally filtered by distance.

        Args:
            node_id: Central node ID.
            radius: If provided, only return neighbors within this distance.

        Returns:
            List of neighboring SemanticNode objects.
        """
        if node_id not in self.graph:
            return []
        neighbors = []
        center_pos = self._node_positions.get(node_id)
        for neighbor_id in self.graph.neighbors(node_id):
            node = self.get_node(neighbor_id)
            if node is None:
                continue
            if radius is not None and center_pos is not None:
                dist = euclidean_distance(center_pos, node.position)
                if dist > radius:
                    continue
            neighbors.append(node)
        return neighbors

    # ------------------------------------------------------------------
    # Path finding
    # ------------------------------------------------------------------

    def find_path(self, start_id: str, end_id: str) -> List[str]:
        """Find the shortest path between two nodes using A*.

        Uses Euclidean distance as the A* heuristic.

        Args:
            start_id: Starting node ID.
            end_id: Goal node ID.

        Returns:
            List of node IDs from start to end (inclusive). Returns an empty
            list if no path exists.

        Raises:
            KeyError: If start or end node is not in the graph.
        """
        if start_id not in self.graph:
            raise KeyError(f"Start node '{start_id}' not in map.")
        if end_id not in self.graph:
            raise KeyError(f"End node '{end_id}' not in map.")

        def heuristic(u: str, v: str) -> float:
            pu = self._node_positions.get(u, np.zeros(3))
            pv = self._node_positions.get(v, np.zeros(3))
            return euclidean_distance(pu, pv)

        try:
            path = nx.astar_path(self.graph, start_id, end_id, heuristic=heuristic, weight="weight")
            return list(path)
        except nx.NetworkXNoPath:
            return []
        except nx.NodeNotFound:
            return []

    def find_nearest_node(self, position: np.ndarray) -> Optional[str]:
        """Find the node closest to a given position.

        Args:
            position: Query position as numpy array.

        Returns:
            Node ID of the nearest node, or None if the map is empty.
        """
        if not self._node_positions:
            return None
        position = np.asarray(position, dtype=float)
        best_id = None
        best_dist = float("inf")
        for node_id, node_pos in self._node_positions.items():
            d = euclidean_distance(position, node_pos)
            if d < best_dist:
                best_dist = d
                best_id = node_id
        return best_id

    def find_nodes_by_semantic(
        self,
        query: str,
        top_k: int = 5,
    ) -> List[Tuple[str, float]]:
        """Find nodes by semantic label or description text match.

        Searches node labels and descriptions for the query string.
        If visual embeddings are available, uses cosine similarity; otherwise
        falls back to string containment scoring.

        Args:
            query: Query text (e.g., "kitchen", "TV", "sofa").
            top_k: Maximum number of results to return.

        Returns:
            List of (node_id, score) tuples sorted by score descending.
        """
        query_lower = query.lower()
        scores: List[Tuple[str, float]] = []

        for node_id, data in self.graph.nodes(data=True):
            node: Optional[SemanticNode] = data.get("node")
            if node is None:
                continue

            # Text-based scoring (always available)
            label_score = 1.0 if query_lower in node.semantic_label.lower() else 0.0
            desc_score = 0.5 if query_lower in node.description.lower() else 0.0
            text_score = max(label_score, desc_score)

            scores.append((node_id, text_score))

        # Sort by score descending, return top_k
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def find_nodes_by_embedding(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        min_similarity: float = 0.0,
    ) -> List[Tuple[str, float]]:
        """Find nodes by cosine similarity to a query embedding vector.

        Args:
            query_embedding: Unit-normalized embedding vector.
            top_k: Maximum results.
            min_similarity: Minimum cosine similarity threshold.

        Returns:
            List of (node_id, similarity) sorted descending.
        """
        query_embedding = np.asarray(query_embedding, dtype=np.float32)
        norm = np.linalg.norm(query_embedding)
        if norm > 1e-8:
            query_embedding = query_embedding / norm

        scores: List[Tuple[str, float]] = []
        for node_id, data in self.graph.nodes(data=True):
            node: Optional[SemanticNode] = data.get("node")
            if node is None or node.visual_embedding is None:
                continue
            emb = node.visual_embedding.astype(np.float32)
            emb_norm = np.linalg.norm(emb)
            if emb_norm < 1e-8:
                continue
            similarity = float(np.dot(query_embedding, emb / emb_norm))
            if similarity >= min_similarity:
                scores.append((node_id, similarity))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    # ------------------------------------------------------------------
    # Subgraph and description
    # ------------------------------------------------------------------

    def get_subgraph(self, center_id: str, radius: int = 2) -> nx.Graph:
        """Get a local subgraph centered on a node up to a given hop radius.

        Args:
            center_id: Central node ID.
            radius: Number of hops to include.

        Returns:
            Subgraph as a networkx.Graph (view).
        """
        if center_id not in self.graph:
            return nx.Graph()
        # BFS to collect nodes within `radius` hops
        visited = {center_id}
        frontier = {center_id}
        for _ in range(radius):
            next_frontier: set = set()
            for nid in frontier:
                for neighbor in self.graph.neighbors(nid):
                    if neighbor not in visited:
                        visited.add(neighbor)
                        next_frontier.add(neighbor)
            frontier = next_frontier
        return self.graph.subgraph(visited).copy()

    def describe_node(self, node_id: str) -> str:
        """Generate a human-readable description of a node for LLM context.

        Args:
            node_id: The node to describe.

        Returns:
            Text description of the node and its connections.
        """
        node = self.get_node(node_id)
        if node is None:
            return f"Node '{node_id}' not found in map."

        pos_str = f"({node.position[0]:.1f}, {node.position[1]:.1f}, {node.position[2]:.1f})"
        neighbors = self.get_neighbors(node_id)
        neighbor_descs = []
        for nb in neighbors:
            d = euclidean_distance(node.position, nb.position)
            label = nb.semantic_label or nb.node_id
            neighbor_descs.append(f"{label} ({d:.1f}m away)")

        desc_parts = [
            f"Node ID: {node_id}",
            f"Location: {pos_str}",
            f"Semantic label: {node.semantic_label or 'unknown'}",
        ]
        if node.description:
            desc_parts.append(f"Scene: {node.description}")
        if neighbor_descs:
            desc_parts.append(f"Navigable to: {', '.join(neighbor_descs)}")
        else:
            desc_parts.append("Navigable to: (no connections)")

        return "\n".join(desc_parts)

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_json(self, path: str) -> None:
        """Save the topological map to a JSON file.

        Args:
            path: Output file path.
        """
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        data: Dict[str, Any] = {
            "nodes": {},
            "edges": [],
        }
        for node_id, node_data in self.graph.nodes(data=True):
            node: Optional[SemanticNode] = node_data.get("node")
            if node is not None:
                data["nodes"][node_id] = node.to_dict()

        for u, v, edge_data in self.graph.edges(data=True):
            data["edges"].append(
                {
                    "from": u,
                    "to": v,
                    "weight": edge_data.get("weight", 1.0),
                    "navigable": edge_data.get("navigable", True),
                }
            )

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def from_json(cls, path: str) -> "TopologicalMap":
        """Load a topological map from a JSON file.

        Args:
            path: Path to the JSON file produced by ``to_json()``.

        Returns:
            Reconstructed TopologicalMap.
        """
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        topo_map = cls()
        for node_id, node_dict in data.get("nodes", {}).items():
            node = SemanticNode.from_dict(node_dict)
            topo_map.add_node(node)

        for edge in data.get("edges", []):
            try:
                topo_map.add_edge(
                    edge["from"],
                    edge["to"],
                    distance=edge.get("weight"),
                    navigable=edge.get("navigable", True),
                )
            except KeyError:
                pass  # skip edges with missing nodes (corrupt data)

        return topo_map

    # ------------------------------------------------------------------
    # Convenience properties
    # ------------------------------------------------------------------

    @property
    def num_nodes(self) -> int:
        """Number of nodes in the map."""
        return self.graph.number_of_nodes()

    @property
    def num_edges(self) -> int:
        """Number of edges in the map."""
        return self.graph.number_of_edges()

    def __repr__(self) -> str:
        return f"TopologicalMap(nodes={self.num_nodes}, edges={self.num_edges})"
