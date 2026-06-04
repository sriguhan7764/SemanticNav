"""Tests for TopologicalMap, SemanticNode, and MapBuilder."""

import json
import os
import tempfile
import unittest

import numpy as np

from semanticnav.mapping.map_builder import MapBuilder
from semanticnav.mapping.semantic_node import SemanticNode
from semanticnav.mapping.topological_map import TopologicalMap
from semanticnav.utils.geometry import euclidean_distance


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _make_node(node_id: str, pos: list, label: str = "") -> SemanticNode:
    return SemanticNode(
        node_id=node_id,
        position=np.array(pos, dtype=float),
        semantic_label=label,
        description=f"A {label} area." if label else "",
    )


def _make_linear_map(n: int = 5) -> TopologicalMap:
    """Build a linear chain map: n0 - n1 - n2 - ... - n(n-1)."""
    topo_map = TopologicalMap()
    for i in range(n):
        node = _make_node(f"n{i}", [float(i * 2), 0.0, 0.0], label=f"room_{i}")
        topo_map.add_node(node)
    for i in range(n - 1):
        topo_map.add_edge(f"n{i}", f"n{i + 1}")
    return topo_map


# ---------------------------------------------------------------------------
# SemanticNode tests
# ---------------------------------------------------------------------------


class TestSemanticNode(unittest.TestCase):
    """Tests for SemanticNode serialization and construction."""

    def test_construction_defaults(self):
        node = _make_node("test", [1.0, 2.0, 3.0], label="kitchen")
        self.assertEqual(node.node_id, "test")
        np.testing.assert_array_almost_equal(node.position, [1.0, 2.0, 3.0])
        self.assertEqual(node.semantic_label, "kitchen")
        self.assertIsNone(node.rgb_image)
        self.assertIsNone(node.visual_embedding)

    def test_to_dict_roundtrip(self):
        node = _make_node("abc", [0.5, 1.5, 2.5], label="hallway")
        d = node.to_dict()
        restored = SemanticNode.from_dict(d)

        self.assertEqual(restored.node_id, node.node_id)
        np.testing.assert_array_almost_equal(restored.position, node.position)
        self.assertEqual(restored.semantic_label, node.semantic_label)
        self.assertEqual(restored.description, node.description)

    def test_to_dict_with_embedding(self):
        node = _make_node("emb_node", [0.0, 0.0, 0.0])
        node.visual_embedding = np.array([0.1, 0.2, 0.3], dtype=np.float32)
        d = node.to_dict()
        restored = SemanticNode.from_dict(d)
        np.testing.assert_array_almost_equal(restored.visual_embedding, node.visual_embedding)

    def test_to_dict_with_images(self):
        node = _make_node("img_node", [0.0, 0.0, 0.0])
        node.rgb_image = np.zeros((4, 4, 3), dtype=np.uint8)
        node.depth_image = np.ones((4, 4), dtype=np.float32) * 2.5
        d = node.to_dict()
        restored = SemanticNode.from_dict(d)
        self.assertIsNotNone(restored.rgb_image)
        self.assertIsNotNone(restored.depth_image)
        self.assertEqual(restored.rgb_image.shape, (4, 4, 3))
        np.testing.assert_array_almost_equal(restored.depth_image, node.depth_image)

    def test_repr(self):
        node = _make_node("r_node", [1.0, 0.0, 0.0], label="bedroom")
        r = repr(node)
        self.assertIn("r_node", r)
        self.assertIn("bedroom", r)


# ---------------------------------------------------------------------------
# TopologicalMap tests
# ---------------------------------------------------------------------------


class TestTopologicalMap(unittest.TestCase):
    """Tests for TopologicalMap graph operations and pathfinding."""

    def setUp(self):
        self.topo_map = _make_linear_map(5)

    def test_add_node_increments_count(self):
        initial_count = self.topo_map.num_nodes
        new_node = _make_node("new_node", [100.0, 0.0, 0.0], label="lab")
        self.topo_map.add_node(new_node)
        self.assertEqual(self.topo_map.num_nodes, initial_count + 1)

    def test_remove_node(self):
        self.topo_map.remove_node("n0")
        self.assertEqual(self.topo_map.num_nodes, 4)
        self.assertIsNone(self.topo_map.get_node("n0"))

    def test_add_edge_requires_existing_nodes(self):
        with self.assertRaises(KeyError):
            self.topo_map.add_edge("n0", "nonexistent_node")

    def test_find_path_linear(self):
        path = self.topo_map.find_path("n0", "n4")
        self.assertEqual(path, ["n0", "n1", "n2", "n3", "n4"])

    def test_find_path_no_connection(self):
        isolated = _make_node("isolated", [50.0, 0.0, 0.0])
        self.topo_map.add_node(isolated)
        path = self.topo_map.find_path("n0", "isolated")
        self.assertEqual(path, [])

    def test_find_path_same_node(self):
        path = self.topo_map.find_path("n2", "n2")
        self.assertEqual(path, ["n2"])

    def test_find_nearest_node(self):
        # Position closest to n3 = [6, 0, 0]
        nearest = self.topo_map.find_nearest_node(np.array([5.9, 0.0, 0.0]))
        self.assertEqual(nearest, "n3")

    def test_find_nearest_node_exact(self):
        nearest = self.topo_map.find_nearest_node(np.array([0.0, 0.0, 0.0]))
        self.assertEqual(nearest, "n0")

    def test_find_nearest_node_empty_map(self):
        empty_map = TopologicalMap()
        result = empty_map.find_nearest_node(np.array([0.0, 0.0, 0.0]))
        self.assertIsNone(result)

    def test_get_neighbors(self):
        neighbors = self.topo_map.get_neighbors("n2")
        neighbor_ids = {n.node_id for n in neighbors}
        self.assertEqual(neighbor_ids, {"n1", "n3"})

    def test_get_neighbors_with_radius(self):
        # n2 is at [4, 0, 0]; n1 at [2,0,0], n3 at [6,0,0] — both 2.0m away
        # With radius=2.5, should get both; with radius=1.0, should get neither
        neighbors_wide = self.topo_map.get_neighbors("n2", radius=2.5)
        self.assertEqual(len(neighbors_wide), 2)
        neighbors_narrow = self.topo_map.get_neighbors("n2", radius=1.0)
        self.assertEqual(len(neighbors_narrow), 0)

    def test_find_nodes_by_semantic(self):
        results = self.topo_map.find_nodes_by_semantic("room_2", top_k=3)
        self.assertIsInstance(results, list)
        if results:
            top_id, top_score = results[0]
            self.assertEqual(top_id, "n2")
            self.assertGreater(top_score, 0)

    def test_get_subgraph(self):
        subgraph = self.topo_map.get_subgraph("n2", radius=1)
        # Within 1 hop of n2: n1, n2, n3
        self.assertIn("n2", subgraph.nodes())
        self.assertIn("n1", subgraph.nodes())
        self.assertIn("n3", subgraph.nodes())
        self.assertNotIn("n0", subgraph.nodes())

    def test_describe_node(self):
        desc = self.topo_map.describe_node("n2")
        self.assertIn("n2", desc)
        self.assertIn("room_2", desc)

    def test_describe_nonexistent_node(self):
        desc = self.topo_map.describe_node("ghost_node")
        self.assertIn("not found", desc.lower())

    def test_num_nodes_and_edges(self):
        self.assertEqual(self.topo_map.num_nodes, 5)
        self.assertEqual(self.topo_map.num_edges, 4)

    def test_serialization_roundtrip_json(self):
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            tmp_path = f.name

        try:
            self.topo_map.to_json(tmp_path)
            restored = TopologicalMap.from_json(tmp_path)

            self.assertEqual(restored.num_nodes, self.topo_map.num_nodes)
            self.assertEqual(restored.num_edges, self.topo_map.num_edges)

            for node_id in ["n0", "n1", "n2", "n3", "n4"]:
                orig = self.topo_map.get_node(node_id)
                rest = restored.get_node(node_id)
                self.assertIsNotNone(rest)
                np.testing.assert_array_almost_equal(orig.position, rest.position)
                self.assertEqual(orig.semantic_label, rest.semantic_label)
        finally:
            os.unlink(tmp_path)

    def test_serialization_preserves_edges(self):
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            tmp_path = f.name
        try:
            self.topo_map.to_json(tmp_path)
            restored = TopologicalMap.from_json(tmp_path)
            # Path should still work after restoration
            path = restored.find_path("n0", "n4")
            self.assertEqual(path, ["n0", "n1", "n2", "n3", "n4"])
        finally:
            os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# MapBuilder tests
# ---------------------------------------------------------------------------


class TestMapBuilder(unittest.TestCase):
    """Tests for MapBuilder online and offline map construction."""

    def setUp(self):
        self.config = {
            "min_node_distance": 0.5,
            "node_connection_distance": 2.0,
        }
        self.builder = MapBuilder(self.config)

    def test_build_from_empty_trajectory(self):
        topo_map = self.builder.build_from_trajectory([])
        self.assertEqual(topo_map.num_nodes, 0)

    def test_build_from_single_observation(self):
        obs = [{"position": [0.0, 0.0, 0.0], "semantic_label": "entrance"}]
        topo_map = self.builder.build_from_trajectory(obs)
        self.assertEqual(topo_map.num_nodes, 1)

    def test_build_from_trajectory_creates_edges(self):
        trajectory = [
            {"position": [0.0, 0.0, 0.0], "semantic_label": "start"},
            {"position": [1.0, 0.0, 0.0], "semantic_label": "hallway"},
            {"position": [2.0, 0.0, 0.0], "semantic_label": "kitchen"},
        ]
        topo_map = self.builder.build_from_trajectory(trajectory)
        self.assertGreaterEqual(topo_map.num_nodes, 3)
        self.assertGreater(topo_map.num_edges, 0)

    def test_min_node_distance_filtering(self):
        """Observations too close together should not add duplicate nodes."""
        trajectory = [
            {"position": [0.0, 0.0, 0.0]},
            {"position": [0.1, 0.0, 0.0]},  # < 0.5m, should not add
            {"position": [0.2, 0.0, 0.0]},  # < 0.5m, should not add
            {"position": [0.6, 0.0, 0.0]},  # >= 0.5m from start, should add
        ]
        topo_map = self.builder.build_from_trajectory(trajectory)
        self.assertEqual(topo_map.num_nodes, 2)  # only [0,0,0] and [0.6,0,0]

    def test_update_online(self):
        """update() should incrementally add nodes."""
        builder = MapBuilder(self.config)
        builder.update({"position": [0.0, 0.0, 0.0], "semantic_label": "a"})
        self.assertEqual(builder.map.num_nodes, 1)
        builder.update({"position": [0.3, 0.0, 0.0]})  # too close
        self.assertEqual(builder.map.num_nodes, 1)
        builder.update({"position": [1.0, 0.0, 0.0], "semantic_label": "b"})
        self.assertEqual(builder.map.num_nodes, 2)

    def test_should_add_node_logic(self):
        """_should_add_node returns True for first observation or sufficient movement."""
        builder = MapBuilder(self.config)
        self.assertTrue(builder._should_add_node(np.array([0.0, 0.0, 0.0])))
        # Simulate first node added
        builder._last_position = np.array([0.0, 0.0, 0.0])
        self.assertFalse(builder._should_add_node(np.array([0.2, 0.0, 0.0])))
        self.assertTrue(builder._should_add_node(np.array([0.6, 0.0, 0.0])))


if __name__ == "__main__":
    unittest.main()
