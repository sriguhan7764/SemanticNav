"""Perception modules for SemanticNav: scene description and landmark detection.

Heavy ML dependencies (torch, transformers) are lazy-imported inside methods.
"""

from semanticnav.perception.scene_descriptor import SceneDescriptor
from semanticnav.perception.landmark_detector import LandmarkDetector, LandmarkDetection

__all__ = [
    "SceneDescriptor",
    "LandmarkDetector",
    "LandmarkDetection",
]
