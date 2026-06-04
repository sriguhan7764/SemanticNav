"""Navigation evaluation metrics for the R2R benchmark.

All metric implementations follow the formulas from:
  Anderson et al., "Vision-and-Language Navigation: Interpreting visually-grounded
  navigation instructions in real environments", CVPR 2018.
"""

from __future__ import annotations

from typing import Any, Dict, List


def success_rate(results: List[Dict[str, Any]]) -> float:
    """Compute the fraction of successfully completed navigation episodes.

    An episode is successful if the agent stops within ``success_distance`` of
    the goal. The ``success`` field in each result dict must be a bool.

    Args:
        results: List of per-episode result dicts, each containing:
            - ``success`` (bool): Whether the episode was successful.

    Returns:
        Success rate in [0, 1]. Returns 0.0 if results is empty.
    """
    if not results:
        return 0.0
    num_success = sum(1 for r in results if r.get("success", False))
    return num_success / len(results)


def spl(results: List[Dict[str, Any]]) -> float:
    """Compute Success weighted by (normalized inverse) Path Length (SPL).

    SPL = (1/N) * sum_i [ S_i * (l_i / max(p_i, l_i)) ]

    where:
      - N is the total number of episodes.
      - S_i is 1 if episode i is successful, 0 otherwise.
      - l_i is the shortest-path length from start to goal.
      - p_i is the agent's actual path length.

    Args:
        results: List of per-episode result dicts, each containing:
            - ``success`` (bool): Successful episode flag.
            - ``path_length`` (float): Actual path length in meters.
            - ``shortest_path_length`` (float): Oracle shortest path length in meters.

    Returns:
        SPL score in [0, 1]. Returns 0.0 if results is empty.
    """
    if not results:
        return 0.0

    total_spl = 0.0
    for r in results:
        success = r.get("success", False)
        if not success:
            continue
        path_len = float(r.get("path_length", 0.0))
        shortest_path_len = float(r.get("shortest_path_length", 0.0))
        if path_len <= 0.0 and shortest_path_len <= 0.0:
            total_spl += 1.0  # trivially at goal
        elif max(path_len, shortest_path_len) > 0.0:
            total_spl += shortest_path_len / max(path_len, shortest_path_len)

    return total_spl / len(results)


def navigation_error(results: List[Dict[str, Any]]) -> float:
    """Compute mean Navigation Error (NE) — average final distance to goal.

    NE = (1/N) * sum_i distance(stop_position_i, goal_position_i)

    Args:
        results: List of per-episode result dicts, each containing:
            - ``goal_distance`` (float): Distance from agent stop position to goal (m).

    Returns:
        Mean navigation error in meters. Returns 0.0 if results is empty.
    """
    if not results:
        return 0.0
    total_error = sum(float(r.get("goal_distance", 0.0)) for r in results)
    return total_error / len(results)


def oracle_success_rate(results: List[Dict[str, Any]]) -> float:
    """Compute Oracle Success Rate (Oracle SR).

    An episode counts as oracle-successful if the agent was ever within
    ``success_distance`` of the goal at any point along its trajectory —
    i.e., the minimum distance to the goal across all trajectory positions
    is within the threshold.

    Args:
        results: List of per-episode result dicts, each containing:
            - ``oracle_success`` (bool): True if the agent was ever within
              success_distance of the goal.

    Returns:
        Oracle success rate in [0, 1]. Returns 0.0 if results is empty.
    """
    if not results:
        return 0.0
    num_oracle = sum(1 for r in results if r.get("oracle_success", False))
    return num_oracle / len(results)


def compute_all_metrics(results: List[Dict[str, Any]]) -> Dict[str, float]:
    """Compute all standard R2R navigation metrics.

    Args:
        results: List of per-episode result dicts.

    Returns:
        Dictionary with keys:
        - ``success_rate`` (SR)
        - ``spl`` (SPL)
        - ``ne`` (Navigation Error in meters)
        - ``oracle_sr`` (Oracle Success Rate)
    """
    return {
        "success_rate": success_rate(results),
        "spl": spl(results),
        "ne": navigation_error(results),
        "oracle_sr": oracle_success_rate(results),
    }
