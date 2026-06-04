#!/usr/bin/env python3
"""
SemanticNav ROS2 Node

Exposes the SemanticNav pipeline as a ROS2 node that:
- Subscribes to RGB/depth camera topics and odometry
- Exposes a /navigate service accepting free-form instructions
- Publishes velocity commands to /cmd_vel
- Publishes waypoint markers for RViz visualization

Usage:
    ros2 run semanticnav semanticnav_node --ros-args \
        -p map_path:=data/maps/house.json \
        -p llm_config:=configs/llm.yaml

Requires ROS2 Humble + rclpy.
"""

import threading
import yaml
import numpy as np

try:
    import rclpy
    from rclpy.node import Node
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.callback_groups import ReentrantCallbackGroup

    from std_msgs.msg import String, Bool
    from std_srvs.srv import SetBool
    from geometry_msgs.msg import Twist, PoseStamped, Point
    from sensor_msgs.msg import Image, CameraInfo
    from nav_msgs.msg import Odometry
    from visualization_msgs.msg import Marker, MarkerArray
    from cv_bridge import CvBridge
    ROS2_AVAILABLE = True
except ImportError:
    ROS2_AVAILABLE = False
    # Stub base class for offline development / testing
    class Node:
        def __init__(self, name):
            self.name = name
        def get_logger(self):
            import logging
            return logging.getLogger(self.name)

from semanticnav.llm.instruction_parser import InstructionParser
from semanticnav.llm.waypoint_planner import WaypointPlanner
from semanticnav.mapping.topological_map import TopologicalMap
from semanticnav.navigation.navigator import SemanticNavigator
from semanticnav.navigation.local_planner import LocalPlanner


class SemanticNavNode(Node):
    """
    ROS2 node integrating the SemanticNav pipeline with real robot sensors.

    Parameters (declared via ROS2 parameter server):
        map_path (str): Path to a pre-built topological map JSON.
        llm_config (str): Path to LLM YAML config.
        nav_config (str): Path to navigation YAML config.
        linear_velocity (float): Default linear velocity (m/s).
        angular_velocity (float): Default angular velocity (rad/s).
    """

    def __init__(self) -> None:
        super().__init__("semanticnav_node")

        # ── Declare parameters ───────────────────────────────────────────
        self.declare_parameter("map_path", "data/maps/house.json")
        self.declare_parameter("llm_config", "configs/llm.yaml")
        self.declare_parameter("nav_config", "configs/navigation.yaml")
        self.declare_parameter("linear_velocity", 0.3)
        self.declare_parameter("angular_velocity", 0.5)
        self.declare_parameter("cmd_vel_topic", "/cmd_vel")
        self.declare_parameter("rgb_topic", "/camera/rgb/image_raw")
        self.declare_parameter("depth_topic", "/camera/depth/image_raw")
        self.declare_parameter("odom_topic", "/odom")

        # ── Load configs ─────────────────────────────────────────────────
        llm_config_path = self.get_parameter("llm_config").value
        nav_config_path = self.get_parameter("nav_config").value
        map_path = self.get_parameter("map_path").value

        with open(llm_config_path) as f:
            self._llm_config = yaml.safe_load(f)
        with open(nav_config_path) as f:
            self._nav_config = yaml.safe_load(f)

        self.get_logger().info(f"Loading topological map from {map_path}")
        self._topo_map = TopologicalMap.from_json(map_path)

        # ── Pipeline components ──────────────────────────────────────────
        self._parser = InstructionParser(self._llm_config)
        self._planner = WaypointPlanner(self._llm_config, self._topo_map)
        self._local_planner = LocalPlanner(self._nav_config)
        self._navigator = SemanticNavigator(
            self._nav_config, self._planner, self._topo_map, self._local_planner
        )

        # ── State ────────────────────────────────────────────────────────
        self._current_pose: np.ndarray = np.zeros(3)  # x, y, yaw
        self._latest_rgb: np.ndarray = None
        self._latest_depth: np.ndarray = None
        self._navigation_active: bool = False
        self._nav_lock = threading.Lock()

        if not ROS2_AVAILABLE:
            self.get_logger().warning(
                "ROS2 not available — running in offline mode."
            )
            return

        # ── Callback group (reentrant allows service + subscriber overlap) ─
        cb_group = ReentrantCallbackGroup()

        # ── Subscribers ──────────────────────────────────────────────────
        rgb_topic = self.get_parameter("rgb_topic").value
        depth_topic = self.get_parameter("depth_topic").value
        odom_topic = self.get_parameter("odom_topic").value

        self._bridge = CvBridge()

        self.create_subscription(
            Image, rgb_topic, self._rgb_callback, 10, callback_group=cb_group
        )
        self.create_subscription(
            Image, depth_topic, self._depth_callback, 10, callback_group=cb_group
        )
        self.create_subscription(
            Odometry, odom_topic, self._odom_callback, 10, callback_group=cb_group
        )

        # ── Publishers ───────────────────────────────────────────────────
        cmd_vel_topic = self.get_parameter("cmd_vel_topic").value
        self._cmd_vel_pub = self.create_publisher(Twist, cmd_vel_topic, 10)
        self._waypoint_pub = self.create_publisher(
            MarkerArray, "/semanticnav/waypoint_markers", 10
        )
        self._status_pub = self.create_publisher(
            String, "/semanticnav/status", 10
        )

        # ── Service ──────────────────────────────────────────────────────
        self._nav_service = self.create_service(
            SetBool,
            "/semanticnav/navigate",
            self._navigate_callback,
            callback_group=cb_group,
        )

        self.get_logger().info(
            "SemanticNavNode ready. "
            f"Map: {self._topo_map.num_nodes} nodes, {self._topo_map.num_edges} edges."
        )

    # ------------------------------------------------------------------
    # Subscribers
    # ------------------------------------------------------------------

    def _rgb_callback(self, msg: "Image") -> None:
        try:
            self._latest_rgb = self._bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
        except Exception as e:
            self.get_logger().warning(f"RGB callback error: {e}")

    def _depth_callback(self, msg: "Image") -> None:
        try:
            self._latest_depth = self._bridge.imgmsg_to_cv2(msg, desired_encoding="32FC1")
        except Exception as e:
            self.get_logger().warning(f"Depth callback error: {e}")

    def _odom_callback(self, msg: "Odometry") -> None:
        pos = msg.pose.pose.position
        orient = msg.pose.pose.orientation
        # Extract yaw from quaternion
        siny_cosp = 2.0 * (orient.w * orient.z + orient.x * orient.y)
        cosy_cosp = 1.0 - 2.0 * (orient.y ** 2 + orient.z ** 2)
        yaw = np.arctan2(siny_cosp, cosy_cosp)
        self._current_pose = np.array([pos.x, pos.y, yaw], dtype=np.float32)

    # ------------------------------------------------------------------
    # Navigation service
    # ------------------------------------------------------------------

    def _navigate_callback(
        self, request: "SetBool.Request", response: "SetBool.Response"
    ) -> "SetBool.Response":
        """
        ROS2 service handler for /semanticnav/navigate.

        The SetBool service is repurposed: request.data=True triggers navigation.
        The instruction is read from a separate String topic or embedded as metadata.

        For a real deployment, use a custom action server with the instruction as goal.
        Here we implement a simplified service for demo purposes.
        """
        if not request.data:
            self._stop_robot()
            with self._nav_lock:
                self._navigation_active = False
            response.success = True
            response.message = "Navigation stopped."
            return response

        with self._nav_lock:
            if self._navigation_active:
                response.success = False
                response.message = "Navigation already in progress."
                return response
            self._navigation_active = True

        # Run navigation in a background thread to not block ROS2 executor
        def nav_thread():
            try:
                instruction = "Navigate to the goal location."  # Placeholder
                start_node = self._topo_map.find_nearest_node(self._current_pose[:2])
                self.get_logger().info(
                    f"Starting navigation from {start_node}: '{instruction}'"
                )
                self._publish_status(f"NAVIGATING: {instruction}")
                result = self._navigator.navigate(
                    instruction=instruction,
                    start_node_id=start_node,
                    env=None,  # ROS2 mode uses real robot
                )
                self._publish_status(
                    f"DONE: success={result.success}, SPL={result.spl:.3f}"
                )
            except Exception as e:
                self.get_logger().error(f"Navigation error: {e}")
                self._publish_status(f"ERROR: {e}")
            finally:
                with self._nav_lock:
                    self._navigation_active = False
                self._stop_robot()

        threading.Thread(target=nav_thread, daemon=True).start()

        response.success = True
        response.message = "Navigation started."
        return response

    # ------------------------------------------------------------------
    # Robot control helpers
    # ------------------------------------------------------------------

    def _publish_velocity(
        self, linear_x: float = 0.0, angular_z: float = 0.0
    ) -> None:
        if not ROS2_AVAILABLE:
            return
        msg = Twist()
        msg.linear.x = float(linear_x)
        msg.angular.z = float(angular_z)
        self._cmd_vel_pub.publish(msg)

    def _stop_robot(self) -> None:
        self._publish_velocity(0.0, 0.0)

    def _publish_status(self, status: str) -> None:
        if not ROS2_AVAILABLE:
            self.get_logger().info(f"Status: {status}")
            return
        msg = String()
        msg.data = status
        self._status_pub.publish(msg)

    def _publish_waypoint_markers(self, waypoint_positions: list) -> None:
        if not ROS2_AVAILABLE:
            return
        marker_array = MarkerArray()
        for i, pos in enumerate(waypoint_positions):
            marker = Marker()
            marker.header.frame_id = "map"
            marker.id = i
            marker.type = Marker.SPHERE
            marker.action = Marker.ADD
            marker.pose.position.x = float(pos[0])
            marker.pose.position.y = float(pos[1])
            marker.pose.position.z = 0.5
            marker.scale.x = marker.scale.y = marker.scale.z = 0.3
            marker.color.r = 0.0
            marker.color.g = 1.0
            marker.color.b = 0.0
            marker.color.a = 0.8
            marker_array.markers.append(marker)
        self._waypoint_pub.publish(marker_array)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(args=None):
    if not ROS2_AVAILABLE:
        print("ERROR: ROS2 (rclpy) is not installed. Cannot launch ROS2 node.")
        print("Install ROS2 Humble and source the environment, then re-run.")
        return

    rclpy.init(args=args)
    node = SemanticNavNode()

    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)

    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node._stop_robot()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
