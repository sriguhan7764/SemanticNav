"""Landmark detector using DETR (via HuggingFace Transformers) for SemanticNav."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# Object categories relevant for indoor navigation
_NAVIGATION_LABELS = {
    "door", "window", "chair", "table", "couch", "sofa", "bed", "desk",
    "refrigerator", "oven", "sink", "toilet", "bathtub", "shower",
    "tv", "television", "monitor", "keyboard", "laptop", "person",
    "stairs", "elevator", "plant", "lamp", "bookshelf", "cabinet",
    "microwave", "dishwasher", "washer", "dryer",
}


@dataclass
class LandmarkDetection:
    """A single detected landmark in an image.

    Attributes:
        label: Object class name.
        bbox: Bounding box as [x1, y1, x2, y2] in pixel coordinates.
        confidence: Detection confidence in [0, 1].
        depth_estimate: Optional estimated depth in meters.
        center: Center pixel [cx, cy] of the bounding box.
    """

    label: str
    bbox: List[float]
    confidence: float
    depth_estimate: Optional[float] = None
    center: List[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.center and len(self.bbox) == 4:
            x1, y1, x2, y2 = self.bbox
            self.center = [(x1 + x2) / 2.0, (y1 + y2) / 2.0]


class LandmarkDetector:
    """Detects navigation-relevant landmarks using DETR object detection.

    Lazy-loads the model on first use.

    Args:
        config: Configuration dict. Expected keys:
            - ``model_name`` (str): HuggingFace model name, default
              ``"facebook/detr-resnet-50"``.
            - ``device`` (str): ``"cuda"`` or ``"cpu"``.
            - ``landmark_confidence_threshold`` (float): Minimum confidence, default 0.7.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.model_name: str = config.get("model_name", "facebook/detr-resnet-50")
        self.device: str = config.get("device", "cpu")
        self.confidence_threshold: float = float(
            config.get("landmark_confidence_threshold", 0.7)
        )
        self._model = None
        self._processor = None
        self._initialized = False

    def _ensure_initialized(self) -> None:
        """Lazy-load the DETR model."""
        if self._initialized:
            return
        try:
            from transformers import DetrForObjectDetection, DetrImageProcessor
            import torch

            self._processor = DetrImageProcessor.from_pretrained(self.model_name)
            self._model = DetrForObjectDetection.from_pretrained(self.model_name)
            self._model.to(self.device)
            self._model.eval()
            self._initialized = True
        except ImportError as exc:
            raise ImportError(
                "torch and transformers are required for LandmarkDetector. "
                "Install with: pip install torch transformers"
            ) from exc

    def detect(
        self,
        image: np.ndarray,
        depth_image: Optional[np.ndarray] = None,
    ) -> List[LandmarkDetection]:
        """Detect all objects in the image and return landmark detections.

        Args:
            image: HxWx3 uint8 RGB image.
            depth_image: Optional HxW float32 depth map for depth estimation.

        Returns:
            List of LandmarkDetection filtered to navigation-relevant objects.
        """
        self._ensure_initialized()
        import torch
        from PIL import Image

        pil_image = Image.fromarray(image)
        h, w = image.shape[:2]
        inputs = self._processor(images=pil_image, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self._model(**inputs)

        # Post-process to [x1, y1, x2, y2] format
        target_sizes = torch.tensor([[h, w]])
        results = self._processor.post_process_object_detection(
            outputs,
            target_sizes=target_sizes,
            threshold=self.confidence_threshold,
        )[0]

        detections: List[LandmarkDetection] = []
        for score, label_id, box in zip(
            results["scores"], results["labels"], results["boxes"]
        ):
            label_str = self._model.config.id2label.get(int(label_id.item()), "unknown")
            bbox = [float(v) for v in box.tolist()]
            confidence = float(score.item())

            # Estimate depth at center of bbox if depth available
            depth_est = None
            if depth_image is not None:
                x1, y1, x2, y2 = bbox
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                cx = max(0, min(cx, w - 1))
                cy = max(0, min(cy, h - 1))
                d = float(depth_image[cy, cx])
                if 0.1 < d < 20.0:
                    depth_est = d

            det = LandmarkDetection(
                label=label_str,
                bbox=bbox,
                confidence=confidence,
                depth_estimate=depth_est,
            )
            detections.append(det)

        return self._filter_navigation_relevant(detections)

    def _filter_navigation_relevant(
        self, detections: List[LandmarkDetection]
    ) -> List[LandmarkDetection]:
        """Keep only detections with navigation-relevant labels.

        Args:
            detections: All raw detections.

        Returns:
            Filtered list of navigation-relevant LandmarkDetection objects.
        """
        filtered = []
        for det in detections:
            label_lower = det.label.lower().strip()
            # Check for substring match against navigation labels
            is_nav_relevant = any(nav_label in label_lower for nav_label in _NAVIGATION_LABELS)
            if is_nav_relevant:
                filtered.append(det)
        # Sort by confidence descending
        filtered.sort(key=lambda d: d.confidence, reverse=True)
        return filtered
