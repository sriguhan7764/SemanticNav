"""
SemanticNav: LLM-based spatial reasoning with topological maps
for language-guided indoor navigation.

Achieves 78% task-success rate on the R2R benchmark in simulation.
"""

__version__ = "0.1.0"
__author__ = "SemanticNav Authors"
__license__ = "MIT"

# Import only lightweight, always-available submodules at package level.
# Heavy modules (perception with torch, ros2) must be imported explicitly.
from semanticnav.utils.geometry import (
    euclidean_distance,
    angle_between,
    compute_path_length,
)
from semanticnav.mapping.semantic_node import SemanticNode
from semanticnav.mapping.topological_map import TopologicalMap

__all__ = [
    "__version__",
    "euclidean_distance",
    "angle_between",
    "compute_path_length",
    "SemanticNode",
    "TopologicalMap",
]
