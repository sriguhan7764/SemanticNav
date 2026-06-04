"""Visualization utilities for SemanticNav trajectories and maps."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import numpy as np

if TYPE_CHECKING:
    from semanticnav.mapping.topological_map import TopologicalMap
    from semanticnav.perception.landmark_detector import LandmarkDetection


class Visualizer:
    """Visualization tools for topological maps, navigation overlays, and videos."""

    def __init__(self, figsize: Tuple[int, int] = (12, 10)) -> None:
        self.figsize = figsize

    def draw_topological_map(
        self,
        topo_map: "TopologicalMap",
        trajectory: Optional[List[str]] = None,
        save_path: Optional[str] = None,
    ) -> None:
        """Draw a 2D overhead view of the topological map.

        Args:
            topo_map: The topological map to visualize.
            trajectory: Optional list of node IDs forming the trajectory.
            save_path: If provided, save figure to this path.
        """
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        import networkx as nx

        fig, ax = plt.subplots(figsize=self.figsize)

        graph = topo_map.graph
        nodes = list(graph.nodes(data=True))

        if not nodes:
            ax.text(0.5, 0.5, "Empty Map", ha="center", va="center", transform=ax.transAxes)
            if save_path:
                _ensure_dir(save_path)
                plt.savefig(save_path, dpi=150, bbox_inches="tight")
            plt.show()
            plt.close(fig)
            return

        # Build position dict for networkx layout
        pos = {}
        labels = {}
        for node_id, data in nodes:
            node_obj = data.get("node")
            if node_obj is not None:
                p = np.asarray(node_obj.position, dtype=float)
                # Use XZ plane (index 0 and 2) for overhead 2D plot; fall back to XY
                if len(p) >= 3:
                    pos[node_id] = (p[0], p[2])
                else:
                    pos[node_id] = (p[0], p[1])
                labels[node_id] = node_obj.semantic_label or str(node_id)[:6]

        # Draw edges
        edge_color = "#999999"
        for u, v, edata in graph.edges(data=True):
            if u in pos and v in pos:
                x_vals = [pos[u][0], pos[v][0]]
                y_vals = [pos[u][1], pos[v][1]]
                lw = 1.5 if edata.get("navigable", True) else 0.5
                ax.plot(x_vals, y_vals, color=edge_color, linewidth=lw, zorder=1)

        # Draw trajectory if provided
        if trajectory and len(trajectory) >= 2:
            traj_color = "#E74C3C"
            for i in range(len(trajectory) - 1):
                n1, n2 = trajectory[i], trajectory[i + 1]
                if n1 in pos and n2 in pos:
                    ax.annotate(
                        "",
                        xy=pos[n2],
                        xytext=pos[n1],
                        arrowprops=dict(arrowstyle="->", color=traj_color, lw=2.0),
                        zorder=3,
                    )

        # Determine node colors
        trajectory_set = set(trajectory) if trajectory else set()
        node_colors = []
        node_ids_in_pos = [nid for nid in graph.nodes() if nid in pos]
        for nid in node_ids_in_pos:
            if trajectory and nid == trajectory[0]:
                node_colors.append("#2ECC71")  # start = green
            elif trajectory and nid == trajectory[-1]:
                node_colors.append("#E74C3C")  # end = red
            elif nid in trajectory_set:
                node_colors.append("#F39C12")  # visited = orange
            else:
                node_colors.append("#3498DB")  # unvisited = blue

        # Draw nodes
        for nid, color in zip(node_ids_in_pos, node_colors):
            ax.scatter(*pos[nid], c=color, s=120, zorder=4, edgecolors="white", linewidths=1)

        # Draw labels
        for nid, (x, y) in pos.items():
            short_label = labels.get(nid, str(nid)[:6])
            ax.annotate(short_label, (x, y), textcoords="offset points", xytext=(5, 5),
                        fontsize=7, zorder=5)

        # Legend
        legend_handles = [
            mpatches.Patch(color="#3498DB", label="Unvisited Node"),
            mpatches.Patch(color="#F39C12", label="Visited Node"),
            mpatches.Patch(color="#2ECC71", label="Start"),
            mpatches.Patch(color="#E74C3C", label="Goal / End"),
        ]
        ax.legend(handles=legend_handles, loc="upper left", fontsize=9)

        ax.set_xlabel("X (m)")
        ax.set_ylabel("Z (m)")
        ax.set_title("SemanticNav Topological Map")
        ax.grid(True, alpha=0.3)
        ax.set_aspect("equal")
        plt.tight_layout()

        if save_path:
            _ensure_dir(save_path)
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.show()
        plt.close(fig)

    def draw_navigation_overlay(
        self,
        image: np.ndarray,
        detections: List["LandmarkDetection"],
        waypoint: Optional[np.ndarray],
        save_path: Optional[str] = None,
    ) -> np.ndarray:
        """Draw navigation overlay on a first-person RGB image.

        Draws bounding boxes for detected landmarks and an arrow toward the waypoint.

        Args:
            image: HxWx3 RGB image as numpy array.
            detections: List of LandmarkDetection objects.
            waypoint: Optional 2D pixel coordinate of next waypoint.
            save_path: If provided, save annotated image to this path.

        Returns:
            Annotated image as numpy array.
        """
        try:
            import cv2
        except ImportError:
            raise ImportError(
                "opencv-python is required for draw_navigation_overlay. "
                "Install with: pip install opencv-python"
            )

        annotated = image.copy()
        if annotated.dtype != np.uint8:
            annotated = (np.clip(annotated, 0, 255)).astype(np.uint8)

        # Draw landmark bounding boxes
        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det.bbox]
            color = (0, 200, 0)  # green
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            label_text = f"{det.label} {det.confidence:.2f}"
            cv2.putText(
                annotated,
                label_text,
                (x1, max(y1 - 5, 0)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )

        # Draw waypoint arrow
        if waypoint is not None:
            h, w = annotated.shape[:2]
            center = (w // 2, h // 2)
            wp = (int(waypoint[0]), int(waypoint[1]))
            cv2.arrowedLine(annotated, center, wp, (0, 0, 255), 3, tipLength=0.3)
            cv2.circle(annotated, wp, 8, (0, 0, 255), -1)
            cv2.putText(
                annotated,
                "Waypoint",
                (wp[0] + 10, wp[1]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

        if save_path:
            _ensure_dir(save_path)
            cv2.imwrite(save_path, cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))

        return annotated

    def create_trajectory_video(
        self,
        frames: List[np.ndarray],
        save_path: str,
        fps: int = 10,
    ) -> None:
        """Create an mp4 video from a list of RGB frames.

        Args:
            frames: List of HxWx3 RGB numpy arrays.
            save_path: Output path for the .mp4 video.
            fps: Frames per second.
        """
        if not frames:
            raise ValueError("No frames provided for video creation.")

        try:
            import cv2
        except ImportError:
            raise ImportError(
                "opencv-python is required for create_trajectory_video. "
                "Install with: pip install opencv-python"
            )

        _ensure_dir(save_path)

        h, w = frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(save_path, fourcc, fps, (w, h))

        for frame in frames:
            if frame.dtype != np.uint8:
                frame = np.clip(frame, 0, 255).astype(np.uint8)
            # OpenCV expects BGR
            bgr_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            writer.write(bgr_frame)

        writer.release()


def _ensure_dir(path: str) -> None:
    """Create parent directories for a file path if they don't exist."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
