"""Geometry utilities for SemanticNav navigation and mapping."""

import math
from typing import Sequence, Tuple

import numpy as np


def euclidean_distance(p1: np.ndarray, p2: np.ndarray) -> float:
    """Compute Euclidean distance between two points.

    Args:
        p1: First point as numpy array (2D or 3D).
        p2: Second point as numpy array (2D or 3D).

    Returns:
        Scalar Euclidean distance.
    """
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    return float(np.linalg.norm(p1 - p2))


def angle_between(v1: np.ndarray, v2: np.ndarray) -> float:
    """Compute the angle in radians between two vectors.

    Args:
        v1: First vector.
        v2: Second vector.

    Returns:
        Angle in radians in [0, pi].
    """
    v1 = np.asarray(v1, dtype=float)
    v2 = np.asarray(v2, dtype=float)
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-10 or n2 < 1e-10:
        return 0.0
    cos_angle = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return float(np.arccos(cos_angle))


def quaternion_to_euler(q: Sequence[float]) -> Tuple[float, float, float]:
    """Convert a quaternion to Euler angles (roll, pitch, yaw) in radians.

    Args:
        q: Quaternion as (x, y, z, w).

    Returns:
        Tuple of (roll, pitch, yaw) in radians.
    """
    x, y, z, w = q
    # Roll (x-axis rotation)
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    # Pitch (y-axis rotation)
    sinp = 2.0 * (w * y - z * x)
    if abs(sinp) >= 1.0:
        pitch = math.copysign(math.pi / 2, sinp)
    else:
        pitch = math.asin(sinp)

    # Yaw (z-axis rotation)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)

    return roll, pitch, yaw


def euler_to_quaternion(roll: float, pitch: float, yaw: float) -> Tuple[float, float, float, float]:
    """Convert Euler angles to quaternion.

    Args:
        roll: Rotation around x-axis in radians.
        pitch: Rotation around y-axis in radians.
        yaw: Rotation around z-axis in radians.

    Returns:
        Quaternion as (x, y, z, w).
    """
    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)
    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)

    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy

    return x, y, z, w


def rotate_point(point: np.ndarray, angle: float) -> np.ndarray:
    """Rotate a 2D point around the origin by the given angle.

    Args:
        point: 2D point as numpy array [x, y].
        angle: Rotation angle in radians (counter-clockwise positive).

    Returns:
        Rotated point as numpy array [x, y].
    """
    point = np.asarray(point, dtype=float)
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    rotation_matrix = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
    return rotation_matrix @ point[:2]


def interpolate_poses(
    pose1: np.ndarray,
    pose2: np.ndarray,
    t: float,
) -> np.ndarray:
    """Linearly interpolate between two poses.

    Args:
        pose1: Start pose as numpy array.
        pose2: End pose as numpy array.
        t: Interpolation factor in [0, 1].

    Returns:
        Interpolated pose.
    """
    pose1 = np.asarray(pose1, dtype=float)
    pose2 = np.asarray(pose2, dtype=float)
    t = float(np.clip(t, 0.0, 1.0))
    return pose1 + t * (pose2 - pose1)


def compute_path_length(waypoints: Sequence[np.ndarray]) -> float:
    """Compute the total length of a path defined by waypoints.

    Args:
        waypoints: Sequence of position arrays.

    Returns:
        Total path length in the same units as the waypoints.
    """
    if len(waypoints) < 2:
        return 0.0
    total = 0.0
    for i in range(len(waypoints) - 1):
        total += euclidean_distance(waypoints[i], waypoints[i + 1])
    return total


def wrap_angle(angle: float) -> float:
    """Wrap an angle to [-pi, pi].

    Args:
        angle: Angle in radians.

    Returns:
        Wrapped angle in radians.
    """
    return float((angle + math.pi) % (2 * math.pi) - math.pi)


def heading_from_positions(from_pos: np.ndarray, to_pos: np.ndarray) -> float:
    """Compute the heading angle from one position to another in the XZ plane.

    In navigation coordinates: X forward, Z left (right-hand robot frame).
    Returns the yaw angle in radians.

    Args:
        from_pos: Start position.
        to_pos: Target position.

    Returns:
        Heading angle in radians.
    """
    from_pos = np.asarray(from_pos, dtype=float)
    to_pos = np.asarray(to_pos, dtype=float)
    dx = to_pos[0] - from_pos[0]
    # Use Z if 3D, otherwise Y for 2D
    if len(from_pos) >= 3:
        dy = to_pos[2] - from_pos[2]
    else:
        dy = to_pos[1] - from_pos[1]
    return math.atan2(dy, dx)
