#!/usr/bin/env python3
"""MPPI Controller Node — ROS2 action server for path following.

Replaces the CasADi MPC tracker with an MPPI-based controller.
Implements the flo_msgs/action/Path action interface.
"""

import time
from math import hypot
from threading import Lock

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.executors import MultiThreadedExecutor
from rclpy.action import ActionServer, CancelResponse, GoalResponse

from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry, OccupancyGrid
from visualization_msgs.msg import Marker, MarkerArray

from flo_msgs.action import Path as PathAction
from flo_utils.ros2_utils import spin, Rate
from flo_perception_control.utils import yaw_from_quaternion

from mppi_controller.optimizer import MPPIOptimizer
from mppi_controller.motion_models import UnicycleModel
from mppi_controller.path_handler import PathHandler
from mppi_controller.costmap_bridge import CostmapBridge
from mppi_controller.critics.constraint_critic import ConstraintCritic
from mppi_controller.critics.cost_critic import CostCritic
from mppi_controller.critics.path_follow_critic import PathFollowCritic
from mppi_controller.critics.path_align_critic import PathAlignCritic
from mppi_controller.critics.path_angle_critic import PathAngleCritic
from mppi_controller.critics.prefer_forward_critic import PreferForwardCritic
from mppi_controller.critics.velocity_deadband_critic import VelocityDeadbandCritic


class MPPIControllerNode(Node):
    def __init__(self):
        super().__init__('mppi_controller')
        self._load_params()
        self._init_modules()
        self._init_ros()

        self.goal_handle = None
        self.goal_lock = Lock()
        self.current_v = 0.0
        self.current_w = 0.0

        self.get_logger().info('MPPI Controller initialized')

    # ── Parameter loading ────────────────────────────────────────────────

    def _param(self, name, default):
        self.declare_parameter(name, default)
        return self.get_parameter(name).value

    def _load_params(self):
        # Controller params
        self.control_hz = self._param('controller.control_hz', 30.0)
        self.goal_tolerance = self._param('controller.goal_tolerance', 0.20)

        # Deadlock / recovery params
        self.deadlock_cycles_threshold = self._param(
            'controller.deadlock_cycles_threshold', 60)
        self.wait_timeout_s = self._param('controller.wait_timeout_s', 30.0)
        self.wait_recheck_interval_s = self._param(
            'controller.wait_recheck_interval_s', 3.0)
        self.goal_blocked_radius_m = self._param(
            'controller.goal_blocked_radius_m', 1.0)

        # MPPI optimizer params
        self.mppi_config = {
            'iteration_count': self._param('mppi.iteration_count', 1),
            'batch_size': self._param('mppi.batch_size', 1000),
            'time_steps': self._param('mppi.time_steps', 56),
            'model_dt': self._param('mppi.model_dt', 0.05),
            'temperature': self._param('mppi.temperature', 0.3),
            'vx_std': self._param('mppi.vx_std', 0.2),
            'wz_std': self._param('mppi.wz_std', 0.4),
            'vx_max': self._param('mppi.vx_max', 0.5),
            'vx_min': self._param('mppi.vx_min', 0.0),
            'wz_max': self._param('mppi.wz_max', 1.0),
            'ax_max': self._param('mppi.ax_max', 0.5),
            'ax_min': self._param('mppi.ax_min', -0.5),
            'az_max': self._param('mppi.az_max', 1.5),
        }
        self.all_failed_cost_threshold = self._param(
            'controller.all_failed_cost_threshold', 1e5)
        self.mppi_config['all_failed_cost_threshold'] = \
            self.all_failed_cost_threshold
        self.visualize = self._param('mppi.visualize', True)

        # Path handler params
        self.path_config = {
            'ds': self._param('path_handler.ds', 0.1),
            'lookbehind_points': self._param('path_handler.lookbehind_points', 5),
            'lookahead_points': self._param('path_handler.lookahead_points', 100),
        }

        # Critic configs
        self.constraint_config = self._load_critic_params('ConstraintCritic', {
            'cost_weight': 4.0, 'cost_power': 1,
            'vx_max': 0.5, 'vx_min': 0.0, 'wz_max': 1.0,
        })
        self.costmap_inflation_radius = self._param(
            'costmap.inflation_radius', 0.6)
        self.cost_config = self._load_critic_params('CostCritic', {
            'cost_weight': 8.0, 'cost_power': 1,
            'critical_cost': 300.0, 'collision_cost': 1000000.0,
            'near_collision_cost': 253, 'trajectory_point_step': 2,
            'near_goal_distance': 0.5,
            'robot_radius': 0.475,      # half-width of robot (95cm / 2)
            'footprint_points': 3,      # left edge, center, right edge
        })
        self.path_follow_config = self._load_critic_params('PathFollowCritic', {
            'cost_weight': 5.0, 'cost_power': 1,
            'offset_from_furthest': 6, 'threshold_to_consider': 1.4,
        })
        self.path_align_config = self._load_critic_params('PathAlignCritic', {
            'cost_weight': 4.0, 'cost_power': 1,
            'max_path_occupancy_ratio': 0.07, 'threshold_to_consider': 0.5,
            'trajectory_point_step': 4, 'offset_from_furthest': 20,
            'use_path_orientations': False, 'lookahead_check_dist': 40,
        })
        self.path_angle_config = self._load_critic_params('PathAngleCritic', {
            'cost_weight': 2.2, 'cost_power': 1,
            'offset_from_furthest': 4, 'threshold_to_consider': 0.5,
            'max_angle_to_furthest': 0.785,
        })
        self.prefer_forward_config = self._load_critic_params('PreferForwardCritic', {
            'cost_weight': 5.0, 'cost_power': 1,
            'threshold_to_consider': 0.5,
        })
        self.velocity_deadband_config = self._load_critic_params('VelocityDeadbandCritic', {
            'cost_weight': 35.0, 'cost_power': 1,
            'deadband_velocities': [0.106, 0.0, 0.206],
        }, default_enabled=False)

    def _load_critic_params(self, prefix, defaults, default_enabled=True):
        config = {'enabled': self._param(f'{prefix}.enabled', default_enabled)}
        for key, default_val in defaults.items():
            config[key] = self._param(f'{prefix}.{key}', default_val)
        return config

    # ── Module initialization ────────────────────────────────────────────

    def _init_modules(self):
        logger = self.get_logger()

        self.path_handler = PathHandler(self.path_config)
        self.costmap_bridge = CostmapBridge(
            inflation_radius=self.costmap_inflation_radius)

        motion_model = UnicycleModel(self.mppi_config)

        critics = [
            ConstraintCritic(self.constraint_config, logger),
            CostCritic(self.cost_config, logger),
            PathFollowCritic(self.path_follow_config, logger),
            PathAlignCritic(self.path_align_config, logger),
            PathAngleCritic(self.path_angle_config, logger),
            PreferForwardCritic(self.prefer_forward_config, logger),
            VelocityDeadbandCritic(self.velocity_deadband_config, logger),
        ]

        self.optimizer = MPPIOptimizer(
            self.mppi_config, motion_model, critics, logger)

    # ── ROS2 wiring ──────────────────────────────────────────────────────

    def _init_ros(self):
        self.action_server = ActionServer(
            node=self,
            action_type=PathAction,
            action_name='path',
            execute_callback=self.execute_cb,
            handle_accepted_callback=self.handle_accepted_cb,
            cancel_callback=self.cancel_cb,
            result_timeout=2000
        )

        self.cmd_vel_pub = self.create_publisher(Twist, 'cmd_vel', 10)

        self.create_subscription(
            OccupancyGrid, '/obstacle_submap', self.costmap_cb, 1)
        self.create_subscription(
            Odometry, 'odom', self.odom_cb, 10)

        if self.visualize:
            self.traj_viz_pub = self.create_publisher(
                MarkerArray, '/mppi/trajectories', 1)

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)

    # ── Action server callbacks ──────────────────────────────────────────

    def handle_accepted_cb(self, goal_handle):
        self.get_logger().info('Received path goal')
        with self.goal_lock:
            if self.goal_handle is not None and self.goal_handle.is_active:
                self.get_logger().info(
                    'Aborting ongoing action as new action is given')
                self.goal_handle.abort()
            self.goal_handle = goal_handle
        goal_handle.execute()

    def cancel_cb(self, goal_handle):
        self.get_logger().info('Cancel requested')
        return CancelResponse.ACCEPT

    def execute_cb(self, goal_handle):
        execute_frame = goal_handle.request.header.frame_id
        result = PathAction.Result()

        # Parse waypoints from goal
        points = goal_handle.request.path.points
        if len(points) == 0:
            result.success = False
            result.message = 'Path given is empty!'
            goal_handle.abort()
            return result

        waypoints = np.zeros((len(points), 2))
        for i, pt in enumerate(points):
            waypoints[i, 0] = pt.x
            waypoints[i, 1] = pt.y

        # Initial TF check
        robot_state = self.get_robot_state(execute_frame)
        if robot_state is None:
            result.success = False
            result.message = 'Error in looking up current bot position'
            goal_handle.abort()
            return result

        # Initialize path and optimizer
        self.path_handler.set_path(waypoints)
        self.optimizer.reset()
        goal_x, goal_y = self.path_handler.get_goal()

        self.get_logger().info(
            f'Executing path: {len(points)} waypoints, '
            f'{self.path_handler.get_path_length():.1f}m, '
            f'goal=({goal_x:.2f}, {goal_y:.2f})')

        # Goal-blocked detection (TC8)
        eff_goal_x, eff_goal_y, goal_is_blocked = \
            self._get_effective_goal(goal_x, goal_y)
        if goal_is_blocked:
            self.get_logger().warn(
                f'Goal blocked, using effective goal '
                f'({eff_goal_x:.2f}, {eff_goal_y:.2f})')

        rate = Rate(self.control_hz)
        cycle_warn_threshold = 1.0 / self.control_hz * 1.33  # 33% over budget
        deadlock_counter = 0
        cycle_counter = 0

        while rclpy.ok():
            cycle_start = time.monotonic()

            # Cancel check
            if goal_handle.is_cancel_requested:
                self.set_cmd_vel(0.0, 0.0)
                goal_handle.canceled()
                result.success = False
                result.message = 'Cancelled'
                self.get_logger().info('Path cancelled')
                return result

            if not goal_handle.is_active:
                self.set_cmd_vel(0.0, 0.0)
                result.success = False
                result.message = 'Goal no longer active'
                return result

            # Get robot pose from TF
            robot_state = self.get_robot_state(execute_frame)
            if robot_state is None:
                rate.sleep()
                continue

            rx, ry, ryaw = robot_state

            # Update path tracking
            self.path_handler.update_furthest_reached(rx, ry)

            # Periodic goal-blocked re-check (~1Hz)
            cycle_counter += 1
            if cycle_counter % int(self.control_hz) == 0:
                eff_goal_x, eff_goal_y, goal_is_blocked = \
                    self._get_effective_goal(goal_x, goal_y)

            # Goal check (using effective goal)
            dist_to_goal = hypot(rx - eff_goal_x, ry - eff_goal_y)
            if dist_to_goal < self.goal_tolerance:
                self.set_cmd_vel(0.0, 0.0)
                goal_handle.succeed()
                result.success = True
                result.message = 'Goal reached'
                self.get_logger().info(
                    f'Goal reached (dist={dist_to_goal:.3f}m)')
                return result

            # Build data dict for optimizer
            data = {
                'path_handler': self.path_handler,
                'costmap': self.costmap_bridge,
            }

            # Run MPPI
            cmd_vx, cmd_wz, all_failed = self.optimizer.optimize(
                robot_state, data)

            # Deadlock detection
            if all_failed:
                deadlock_counter += 1
                self.set_cmd_vel(0.0, 0.0)

                if deadlock_counter >= self.deadlock_cycles_threshold:
                    self.get_logger().warn(
                        f'Deadlock detected ({deadlock_counter} consecutive '
                        f'all-failed cycles), entering WAIT state')

                    cleared = self._wait_for_clear(
                        goal_handle, execute_frame)

                    if cleared:
                        deadlock_counter = 0
                        # Re-check goal blocked after wait
                        eff_goal_x, eff_goal_y, goal_is_blocked = \
                            self._get_effective_goal(goal_x, goal_y)
                        continue
                    else:
                        # Check if it was a cancel
                        if goal_handle.is_cancel_requested:
                            self.set_cmd_vel(0.0, 0.0)
                            goal_handle.canceled()
                            result.success = False
                            result.message = 'Cancelled during wait'
                            return result
                        if not goal_handle.is_active:
                            self.set_cmd_vel(0.0, 0.0)
                            result.success = False
                            result.message = 'Goal no longer active'
                            return result

                        # Timeout — ABORT
                        self.set_cmd_vel(0.0, 0.0)
                        goal_handle.abort()
                        result.success = False
                        result.message = (
                            f'Aborted: deadlock timeout '
                            f'({self.wait_timeout_s}s)')
                        self.get_logger().error(result.message)
                        return result
            else:
                deadlock_counter = 0
                self.set_cmd_vel(cmd_vx, cmd_wz)

            # Visualization
            if self.visualize:
                self._publish_best_trajectory(
                    execute_frame, robot_state)

            # Cycle timing check — only warn when over budget
            cycle_ms = (time.monotonic() - cycle_start) * 1000
            if cycle_ms > cycle_warn_threshold * 1000:
                self.get_logger().warn(
                    f'MPPI cycle took {cycle_ms:.1f}ms '
                    f'(budget: {1000/self.control_hz:.1f}ms)')

            rate.sleep()

        # rclpy shutdown
        self.set_cmd_vel(0.0, 0.0)
        result.success = False
        result.message = 'Node shutdown'
        goal_handle.abort()
        return result

    # ── TF lookup ────────────────────────────────────────────────────────

    def get_robot_state(self, execute_frame):
        try:
            tf = self._tf_buffer.lookup_transform(
                execute_frame, 'base_footprint', Time())
            x = tf.transform.translation.x
            y = tf.transform.translation.y
            yaw = yaw_from_quaternion(
                tf.transform.rotation.w, tf.transform.rotation.z)
            return (x, y, yaw)
        except Exception as e:
            self.get_logger().warn(
                f'TF lookup failed ({e}), skipping cycle')
            return None

    # ── Subscription callbacks ───────────────────────────────────────────

    def costmap_cb(self, msg):
        self.costmap_bridge.update(msg)

    def odom_cb(self, msg):
        self.current_v = msg.twist.twist.linear.x
        self.current_w = msg.twist.twist.angular.z

    # ── Command publishing ───────────────────────────────────────────────

    def set_cmd_vel(self, v, w):
        msg = Twist()
        msg.linear.x = float(v)
        msg.angular.z = float(w)
        self.cmd_vel_pub.publish(msg)

    # ── Deadlock / recovery ─────────────────────────────────────────────

    def _get_effective_goal(self, goal_x, goal_y):
        """Check if goal is blocked in costmap. If so, walk backwards along
        path to find last clear point (TC8).

        Returns:
            (eff_goal_x, eff_goal_y, is_blocked)
        """
        if not self.costmap_bridge.is_valid:
            return goal_x, goal_y, False

        goal_cost = self.costmap_bridge.get_cost(
            np.array([goal_x]), np.array([goal_y]))

        if float(goal_cost[0]) < 253.0:
            return goal_x, goal_y, False

        # Goal is blocked — walk backwards along path
        self.get_logger().warn(
            'Goal position is blocked, finding nearest clear point')
        path_array = self.path_handler.path_array

        for i in range(len(path_array) - 1, -1, -1):
            px, py = path_array[i, 0], path_array[i, 1]
            cost = self.costmap_bridge.get_cost(
                np.array([px]), np.array([py]))
            if float(cost[0]) < 253.0:
                self.get_logger().info(
                    f'Effective goal moved to path index {i} '
                    f'({px:.2f}, {py:.2f})')
                return float(px), float(py), True

        self.get_logger().error('Entire path is blocked in costmap')
        return goal_x, goal_y, True

    def _wait_for_clear(self, goal_handle, execute_frame):
        """WAITING state: stop robot, periodically re-run optimizer.

        Returns:
            True if path cleared (resume EXECUTING).
            False if timeout exceeded or cancel/inactive (caller handles).
        """
        self.get_logger().warn(
            f'Entering WAIT state (timeout={self.wait_timeout_s}s, '
            f'recheck every {self.wait_recheck_interval_s}s)')

        self.set_cmd_vel(0.0, 0.0)
        wait_start = time.monotonic()

        while rclpy.ok():
            # Check cancel / inactive
            if goal_handle.is_cancel_requested:
                return False
            if not goal_handle.is_active:
                return False

            # Check timeout
            elapsed = time.monotonic() - wait_start
            if elapsed > self.wait_timeout_s:
                self.get_logger().error(
                    f'WAIT timeout ({self.wait_timeout_s}s) exceeded')
                return False

            # Sleep for recheck interval
            time.sleep(self.wait_recheck_interval_s)

            # Re-run optimizer to check if any trajectories are now clear
            robot_state = self.get_robot_state(execute_frame)
            if robot_state is None:
                continue

            self.path_handler.update_furthest_reached(
                robot_state[0], robot_state[1])

            data = {
                'path_handler': self.path_handler,
                'costmap': self.costmap_bridge,
            }

            _, _, all_failed = self.optimizer.optimize(robot_state, data)

            if not all_failed:
                elapsed = time.monotonic() - wait_start
                self.get_logger().info(
                    f'Path cleared after {elapsed:.1f}s wait, '
                    f'resuming EXECUTING')
                return True

            elapsed = time.monotonic() - wait_start
            self.get_logger().info(
                f'Still blocked ({elapsed:.1f}s / '
                f'{self.wait_timeout_s}s)')
            self.set_cmd_vel(0.0, 0.0)

        return False

    # ── Visualization ────────────────────────────────────────────────────

    def _publish_best_trajectory(self, frame_id, robot_state):
        """Publish the optimizer's best trajectory as a line strip marker."""
        marker_array = MarkerArray()

        # Delete all previous markers
        delete_marker = Marker()
        delete_marker.action = Marker.DELETEALL
        marker_array.markers.append(delete_marker)

        # Best trajectory from the last optimizer warm-start
        T = self.optimizer.T
        dt = self.optimizer.model_dt
        vx = self.optimizer.control_sequence_vx
        wz = self.optimizer.control_sequence_wz

        # Roll out the best sequence
        x, y, yaw = robot_state
        xs, ys = [x], [y]
        for t in range(T):
            yaw = yaw + wz[t] * dt
            x = x + vx[t] * np.cos(yaw) * dt
            y = y + vx[t] * np.sin(yaw) * dt
            xs.append(x)
            ys.append(y)

        marker = Marker()
        marker.header.frame_id = frame_id
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = 'mppi_best'
        marker.id = 0
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD
        marker.scale.x = 0.03
        marker.color.r = 0.0
        marker.color.g = 1.0
        marker.color.b = 0.0
        marker.color.a = 0.8

        from geometry_msgs.msg import Point
        for i in range(len(xs)):
            p = Point()
            p.x = float(xs[i])
            p.y = float(ys[i])
            p.z = 0.05
            marker.points.append(p)

        marker_array.markers.append(marker)
        self.traj_viz_pub.publish(marker_array)


def main(args=None):
    rclpy.init(args=args)
    node = MPPIControllerNode()
    executor = MultiThreadedExecutor()
    try:
        spin(node, executor=executor, hz=200)
    except KeyboardInterrupt:
        print('Killing mppi_controller!')


if __name__ == '__main__':
    main()