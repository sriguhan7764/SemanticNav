"""Semantic node representation for topological maps."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class SemanticNode:
    """A node in the topological map with spatial and semantic information.

    Attributes:
        node_id: Unique string identifier for this node.
        position: 3D position [x, y, z] in world coordinates (meters).
        orientation: Orientation as a quaternion [x, y, z, w].
        rgb_image: Optional RGB image as HxWx3 numpy array captured at this node.
        depth_image: Optional depth image as HxW numpy array (meters).
        semantic_label: Human-readable label (e.g., "kitchen", "hallway").
        visual_embedding: Optional CLIP/visual embedding vector (float32).
        description: Natural language description of this location.
        timestamp: Unix timestamp when this node was created.
    """

    node_id: str
    position: np.ndarray  # [x, y, z]
    orientation: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0, 1.0]))
    rgb_image: Optional[np.ndarray] = None
    depth_image: Optional[np.ndarray] = None
    semantic_label: str = ""
    visual_embedding: Optional[np.ndarray] = None
    description: str = ""
    timestamp: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        self.position = np.asarray(self.position, dtype=np.float64)
        self.orientation = np.asarray(self.orientation, dtype=np.float64)
        if self.visual_embedding is not None:
            self.visual_embedding = np.asarray(self.visual_embedding, dtype=np.float32)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize this node to a JSON-compatible dictionary.

        Returns:
            Dictionary with all node fields serialized.
        """
        data: Dict[str, Any] = {
            "node_id": self.node_id,
            "position": self.position.tolist(),
            "orientation": self.orientation.tolist(),
            "semantic_label": self.semantic_label,
            "description": self.description,
            "timestamp": self.timestamp,
            "rgb_image": None,
            "depth_image": None,
            "visual_embedding": None,
        }
        if self.rgb_image is not None:
            data["rgb_image"] = self.rgb_image.tolist()
        if self.depth_image is not None:
            data["depth_image"] = self.depth_image.tolist()
        if self.visual_embedding is not None:
            data["visual_embedding"] = self.visual_embedding.tolist()
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SemanticNode":
        """Deserialize a SemanticNode from a dictionary.

        Args:
            data: Dictionary produced by ``to_dict()``.

        Returns:
            Reconstructed SemanticNode.
        """
        rgb_image = None
        if data.get("rgb_image") is not None:
            rgb_image = np.array(data["rgb_image"], dtype=np.uint8)

        depth_image = None
        if data.get("depth_image") is not None:
            depth_image = np.array(data["depth_image"], dtype=np.float32)

        visual_embedding = None
        if data.get("visual_embedding") is not None:
            visual_embedding = np.array(data["visual_embedding"], dtype=np.float32)

        return cls(
            node_id=data["node_id"],
            position=np.array(data["position"], dtype=np.float64),
            orientation=np.array(data["orientation"], dtype=np.float64),
            rgb_image=rgb_image,
            depth_image=depth_image,
            semantic_label=data.get("semantic_label", ""),
            visual_embedding=visual_embedding,
            description=data.get("description", ""),
            timestamp=data.get("timestamp", 0.0),
        )

    def compute_embedding(self, encoder: Any) -> np.ndarray:
        """Compute and store a CLIP visual embedding for this node's RGB image.

        The encoder is expected to have a method ``encode_image(image_tensor)``
        compatible with OpenCLIP / CLIP conventions. The result is stored as
        ``self.visual_embedding`` and also returned.

        Args:
            encoder: A CLIP-compatible image encoder object.

        Returns:
            Computed embedding as a float32 numpy array of shape (D,).

        Raises:
            ValueError: If no RGB image is available at this node.
        """
        if self.rgb_image is None:
            raise ValueError(f"Node {self.node_id} has no RGB image; cannot compute embedding.")

        # Lazy import of torch / PIL to avoid hard dependency at module level.
        try:
            import torch
            from PIL import Image
        except ImportError as exc:
            raise ImportError(
                "torch and Pillow are required to compute embeddings. "
                "Install with: pip install torch Pillow"
            ) from exc

        pil_image = Image.fromarray(self.rgb_image)

        # Attempt to use a preprocess callable if the encoder provides one.
        if hasattr(encoder, "preprocess"):
            img_tensor = encoder.preprocess(pil_image).unsqueeze(0)
        else:
            # Fall back: basic resize + normalize
            from torchvision import transforms

            preprocess = transforms.Compose(
                [
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.48145466, 0.4578275, 0.40821073],
                        std=[0.26862954, 0.26130258, 0.27577711],
                    ),
                ]
            )
            img_tensor = preprocess(pil_image).unsqueeze(0)

        with torch.no_grad():
            embedding = encoder.encode_image(img_tensor)

        # Normalize to unit sphere
        embedding_np = embedding.squeeze(0).cpu().numpy().astype(np.float32)
        norm = np.linalg.norm(embedding_np)
        if norm > 1e-8:
            embedding_np = embedding_np / norm

        self.visual_embedding = embedding_np
        return embedding_np

    def __repr__(self) -> str:
        pos_str = f"[{self.position[0]:.2f}, {self.position[1]:.2f}, {self.position[2]:.2f}]"
        return (
            f"SemanticNode(id={self.node_id!r}, pos={pos_str}, "
            f"label={self.semantic_label!r})"
        )
