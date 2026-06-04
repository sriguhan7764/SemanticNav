"""Scene descriptor using BLIP-2 captioning for SemanticNav."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# Navigation-relevant object categories used to filter scene descriptions
_NAV_KEYWORDS = [
    "door", "doorway", "entrance", "exit", "hallway", "corridor",
    "stairs", "elevator", "room", "kitchen", "bedroom", "bathroom",
    "living room", "dining room", "office", "sofa", "table", "chair",
    "wall", "window", "floor", "ceiling", "path", "passage",
]


class SceneDescriptor:
    """Generates natural language descriptions of RGB images using BLIP-2.

    Lazy-loads the BLIP-2 model on first use so that the class can be imported
    without requiring torch or transformers to be installed.

    Args:
        config: Configuration dict. Expected keys:
            - ``model_name`` (str): HuggingFace model name, default
              ``"Salesforce/blip2-opt-2.7b"``.
            - ``device`` (str): ``"cuda"`` or ``"cpu"``.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.model_name: str = config.get("model_name", "Salesforce/blip2-opt-2.7b")
        self.device: str = config.get("device", "cpu")
        self._model = None
        self._processor = None
        self._initialized = False

    def _ensure_initialized(self) -> None:
        """Lazy-load the BLIP-2 model and processor."""
        if self._initialized:
            return
        try:
            from transformers import Blip2ForConditionalGeneration, Blip2Processor
            import torch

            self._processor = Blip2Processor.from_pretrained(self.model_name)
            self._model = Blip2ForConditionalGeneration.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            )
            self._model.to(self.device)
            self._model.eval()
            self._initialized = True
        except ImportError as exc:
            raise ImportError(
                "torch and transformers are required for SceneDescriptor. "
                "Install with: pip install torch transformers"
            ) from exc

    def describe(self, rgb_image: np.ndarray) -> str:
        """Generate a natural language description of an RGB image.

        Args:
            rgb_image: HxWx3 uint8 RGB image as numpy array.

        Returns:
            Caption string from BLIP-2.
        """
        self._ensure_initialized()
        import torch
        from PIL import Image

        pil_image = Image.fromarray(rgb_image)
        inputs = self._processor(images=pil_image, return_tensors="pt").to(self.device)

        with torch.no_grad():
            generated_ids = self._model.generate(
                **inputs,
                max_new_tokens=128,
                num_beams=4,
                early_stopping=True,
            )
        caption = self._processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return caption.strip()

    def describe_for_navigation(
        self,
        rgb_image: np.ndarray,
        depth_image: Optional[np.ndarray] = None,
    ) -> str:
        """Generate a navigation-focused description emphasizing landmarks and paths.

        Combines BLIP-2 captioning with depth cues and navigation keyword filtering
        to produce a description that is maximally useful for a navigation agent.

        Args:
            rgb_image: HxWx3 uint8 RGB image.
            depth_image: Optional HxW float32 depth map (meters).

        Returns:
            Navigation-relevant description string.
        """
        base_caption = self.describe(rgb_image)
        nav_cues = self._extract_navigation_cues(base_caption)

        depth_summary = ""
        if depth_image is not None:
            depth_summary = self._summarize_depth(depth_image)

        parts = [base_caption]
        if nav_cues:
            parts.append(f"Navigation cues: {', '.join(nav_cues)}.")
        if depth_summary:
            parts.append(depth_summary)

        return " ".join(parts)

    def _extract_navigation_cues(self, description: str) -> List[str]:
        """Parse navigation-relevant spatial cues from a scene description.

        Args:
            description: Raw scene description text.

        Returns:
            List of navigation-relevant phrases found in the description.
        """
        description_lower = description.lower()
        cues: List[str] = []

        for keyword in _NAV_KEYWORDS:
            if keyword in description_lower:
                # Find the surrounding context (up to 5 words)
                pattern = rf"(?:\w+\s+){{0,2}}{re.escape(keyword)}(?:\s+\w+){{0,2}}"
                matches = re.findall(pattern, description_lower)
                cues.extend(matches)

        # Also extract directional phrases
        directional_patterns = [
            r"\b(?:left|right|ahead|front|back|behind|above|below)\b",
            r"\b(?:open|closed|narrow|wide)\s+(?:door|passage|corridor|path)\b",
        ]
        for pat in directional_patterns:
            matches = re.findall(pat, description_lower)
            cues.extend(matches)

        # Deduplicate preserving order
        seen = set()
        unique_cues = []
        for cue in cues:
            cue_stripped = cue.strip()
            if cue_stripped and cue_stripped not in seen:
                seen.add(cue_stripped)
                unique_cues.append(cue_stripped)

        return unique_cues[:10]  # limit to top 10 cues

    def _summarize_depth(self, depth_image: np.ndarray) -> str:
        """Produce a text summary of depth information for navigation.

        Args:
            depth_image: HxW float32 depth map in meters.

        Returns:
            Short text description of the depth structure.
        """
        h, w = depth_image.shape[:2]

        # Mask invalid values
        valid = depth_image[(depth_image > 0) & (depth_image < 10.0)]
        if valid.size == 0:
            return ""

        mean_depth = float(np.mean(valid))
        min_depth = float(np.min(valid))
        max_depth = float(np.max(valid))

        # Split image into left/center/right thirds
        left = depth_image[:, : w // 3]
        center = depth_image[:, w // 3 : 2 * w // 3]
        right = depth_image[:, 2 * w // 3 :]

        def region_mean(region: np.ndarray) -> float:
            v = region[(region > 0) & (region < 10.0)]
            return float(np.mean(v)) if v.size > 0 else 0.0

        left_m = region_mean(left)
        center_m = region_mean(center)
        right_m = region_mean(right)

        summary_parts = [f"Depth: mean={mean_depth:.1f}m (range {min_depth:.1f}-{max_depth:.1f}m)."]
        if center_m > 0.1:
            passable = "open" if center_m > 1.5 else "blocked"
            summary_parts.append(
                f"Center is {passable} ({center_m:.1f}m). "
                f"Left: {left_m:.1f}m, Right: {right_m:.1f}m."
            )
        return " ".join(summary_parts)
