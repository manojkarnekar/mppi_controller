#!/usr/bin/env python3
"""MPPI Controller Node — Production ROS2 action server for path following.

Replaces the CasADi MPC tracker with an MPPI-based controller.
Implements the flo_msgs/action/Path action interface.

Production features (ported from pure_pursuit_tracker.py):
- Flexible TF frame support (base_footprint / base_link)
- Email alerts on stuck/abort (SMTP)
- /alerts topic for monitoring
- Status topics (mppi/bot_stuck, mppi/stuck_due_to_obstacle)
- Runtime velocity adjustment via topics
- Enable/disable service
- Stuck detection observer (1 Hz)
- CAN brake command on explicit stop
"""

import time
import smtplib
import ssl
from math import hypot
from threading import Lock
from email.message import EmailMessage
from datetime import datetime

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.executors import MultiThreadedExecutor
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup

from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry, OccupancyGrid
from visualization_msgs.msg import Marker, MarkerArray
from rcl_interfaces.msg import Log
from std_msgs.msg import Float32, Bool, UInt32MultiArray

from flo_msgs.action import Path as PathAction
from flo_msgs.srv import Enable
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
from mppi_controller.critics.smoothness_critic import SmoothnessCritic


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
        self._wz_ema = 0.0

        # Stuck observer state
        self.x = 0.0
        self.y = 0.0
        self.prev_x = 0.0
        self.prev_y = 0.0
        self._is_executing = False
        self._enabled = True
        self.reset_alerts()

        self.get_logger().info('MPPI Controller initialized (production)')

    # ── Parameter loading ────────────────────────────────────────────────

    def _param(self, name, default):
        self.declare_parameter(name, default)
        return self.get_parameter(name).value

    def _load_params(self):
        # Controller params
        self.control_hz = self._param('controller.control_hz', 20.0)
        self.goal_tolerance = self._param('controller.goal_tolerance', 0.20)

        # Deadlock / recovery params
        self.deadlock_cycles_threshold = self._param(
            'controller.deadlock_cycles_threshold', 40)
        self.wait_timeout_s = self._param('controller.wait_timeout_s', 30.0)
        self.wait_recheck_interval_s = self._param(
            'controller.wait_recheck_interval_s', 3.0)
        self.goal_blocked_radius_m = self._param(
            'controller.goal_blocked_radius_m', 1.0)

        # MPPI optimizer params
        self.mppi_config = {
            'iteration_count': self._param('mppi.iteration_count', 2),
            'batch_size': self._param('mppi.batch_size', 300),
            'time_steps': self._param('mppi.time_steps', 20),
            'model_dt': self._param('mppi.model_dt', 0.16),
            'temperature': self._param('mppi.temperature', 0.35),
            'vx_std': self._param('mppi.vx_std', 0.5),
            'wz_std': self._param('mppi.wz_std', 0.7),
            'vx_max': self._param('mppi.vx_max', 1.0),
            'vx_min': self._param('mppi.vx_min', 0.0),
            'wz_max': self._param('mppi.wz_max', 1.5),
            'ax_max': self._param('mppi.ax_max', 1.0),
            'ax_min': self._param('mppi.ax_min', -1.0),
            'az_max': self._param('mppi.az_max', 2.0),
        }
        self.all_failed_cost_threshold = self._param(
            'controller.all_failed_cost_threshold', 1e5)
        self.mppi_config['all_failed_cost_threshold'] = \
            self.all_failed_cost_threshold
        self.visualize = self._param('mppi.visualize', False)

        # Path handler params
        self.path_config = {
            'ds': self._param('path_handler.ds', 0.1),
            'lookbehind_points': self._param('path_handler.lookbehind_points', 5),
            'lookahead_points': self._param('path_handler.lookahead_points', 100),
        }

        # Critic configs
        self.constraint_config = self._load_critic_params('ConstraintCritic', {
            'cost_weight': 4.0, 'cost_power': 1,
            'vx_max': 1.0, 'vx_min': 0.0, 'wz_max': 1.5,
        })
        self.costmap_inflation_radius = self._param(
            'costmap.inflation_radius', 0.55)
        self.cost_config = self._load_critic_params('CostCritic', {
            'cost_weight': 10.0, 'cost_power': 1,
            'critical_cost': 300.0, 'collision_cost': 1000000.0,
            'near_collision_cost': 253, 'trajectory_point_step': 2,
            'near_goal_distance': 0.3,
        })
        self.path_follow_config = self._load_critic_params('PathFollowCritic', {
            'cost_weight': 10.0, 'cost_power': 1,
            'offset_from_furthest': 18, 'threshold_to_consider': 0.8,
        })
        self.path_align_config = self._load_critic_params('PathAlignCritic', {
            'cost_weight': 3.0, 'cost_power': 1,
            'max_path_occupancy_ratio': 0.07, 'threshold_to_consider': 0.5,
            'trajectory_point_step': 2, 'offset_from_furthest': 2,
            'use_path_orientations': False, 'lookahead_check_dist': 20,
        })
        self.path_angle_config = self._load_critic_params('PathAngleCritic', {
            'cost_weight': 2.0, 'cost_power': 1,
            'offset_from_furthest': 2, 'threshold_to_consider': 0.5,
            'max_angle_to_furthest': 0.5,
        })
        self.prefer_forward_config = self._load_critic_params('PreferForwardCritic', {
            'cost_weight': 5.0, 'cost_power': 1,
            'threshold_to_consider': 0.5,
        })
        self.velocity_deadband_config = self._load_critic_params('VelocityDeadbandCritic', {
            'cost_weight': 35.0, 'cost_power': 1,
            'deadband_velocities': [0.106, 0.0, 0.206],
        }, default_enabled=False)
        self.smoothness_config = self._load_critic_params('SmoothnessCritic', {
            'cost_weight': 5.0, 'cost_power': 1,
        })

        # Output smoothing
        self.wz_ema_alpha = self._param('mppi.wz_ema_alpha', 0.3)

        # Production features
        self.can_enabled = self._param('can', False)
        self.bot_name = self._param('bot_name', 'mmr')
        self.sender_email = self._param('sender_email', 'manoj@flomobility.com')
        self.declare_parameter('recipients_email',
                               ['contact@flomobility.com', 'tech@flomobility.com'])
        self.recipients_email = self.get_parameter(
            'recipients_email').get_parameter_value().string_array_value
        self.app_password = self._param('app_password', 'rowmtxpwqkefbmwg')
        self.stuck_timeout = self._param('stuck_timeout', 15.0)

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

        self.motion_model = UnicycleModel(self.mppi_config)

        critics = [
            ConstraintCritic(self.constraint_config, logger),
            CostCritic(self.cost_config, logger),
            PathFollowCritic(self.path_follow_config, logger),
            PathAlignCritic(self.path_align_config, logger),
            PathAngleCritic(self.path_angle_config, logger),
            PreferForwardCritic(self.prefer_forward_config, logger),
            VelocityDeadbandCritic(self.velocity_deadband_config, logger),
            SmoothnessCritic(self.smoothness_config, logger),
        ]

        self.optimizer = MPPIOptimizer(
            self.mppi_config, self.motion_model, critics, logger)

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

        # Alerts publisher
        self.alerts_pub = self.create_publisher(Log, '/alerts', 10)

        # Status publishers
        self.bot_stuck_pub = self.create_publisher(
            Bool, 'mppi/bot_stuck', 10)
        self.stuck_due_to_obstacle_pub = self.create_publisher(
            Bool, 'mppi/stuck_due_to_obstacle', 10)

        # Enable service
        self.enable_service = self.create_service(
            Enable, '/mppi_controller/enable',
            self._enable_cb,
            callback_group=MutuallyExclusiveCallbackGroup())

        # Runtime velocity adjustment subscribers
        self.create_subscription(
            Float32, 'mppi/desired_linear_vel', self._desired_vx_cb, 10)
        self.create_subscription(
            Float32, 'mppi/desired_angular_vel', self._desired_wz_cb, 10)

        # CAN brake publisher
        if self.can_enabled:
            self.can_device_pub = self.create_publisher(
                UInt32MultiArray, 'can_data/in', 10)

        # Stuck observer timer (1 Hz)
        self.robot_stuck_observer_timer = self.create_timer(
            timer_period_sec=1.0,
            callback=self._robot_stuck_observer_cb,
            callback_group=MutuallyExclusiveCallbackGroup())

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
        # Check if controller is enabled
        if not self._enabled:
            result = PathAction.Result()
            result.success = False
            result.message = 'MPPI controller is disabled'
            goal_handle.abort()
            return result

        self._is_executing = True
        self.reset_alerts()

        execute_frame = goal_handle.request.header.frame_id
        result = PathAction.Result()

        # Parse waypoints from goal
        points = goal_handle.request.path.points
        if len(points) == 0:
            result.success = False
            result.message = 'Path given is empty!'
            goal_handle.abort()
            self._is_executing = False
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
            self._is_executing = False
            return result

        # Initialize path and optimizer
        self.path_handler.set_path(waypoints)
        self.optimizer.reset()
        self._wz_ema = 0.0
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
                self.set_cmd_vel(0.0, 0.0, send_brake=True)
                goal_handle.canceled()
                result.success = False
                result.message = 'Cancelled'
                self.get_logger().info('Path cancelled')
                self._is_executing = False
                return result

            if not goal_handle.is_active:
                self.set_cmd_vel(0.0, 0.0, send_brake=True)
                result.success = False
                result.message = 'Goal no longer active'
                self._is_executing = False
                return result

            # Get robot pose from TF
            robot_state = self.get_robot_state(execute_frame)
            if robot_state is None:
                rate.sleep()
                continue

            rx, ry, ryaw = robot_state

            # Update position for stuck observer
            self.x = rx
            self.y = ry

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
                self._is_executing = False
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
                    self._stuck_due_to_obstacle = True
                    self._publish_alert(
                        30, 'Deadlock detected, entering WAIT state')

                    cleared = self._wait_for_clear(
                        goal_handle, execute_frame)

                    if cleared:
                        deadlock_counter = 0
                        self._stuck_due_to_obstacle = False
                        self._publish_alert(
                            20, 'Path cleared, resuming EXECUTING')
                        # Re-check goal blocked after wait
                        eff_goal_x, eff_goal_y, goal_is_blocked = \
                            self._get_effective_goal(goal_x, goal_y)
                        continue
                    else:
                        # Check if it was a cancel
                        if goal_handle.is_cancel_requested:
                            self.set_cmd_vel(0.0, 0.0, send_brake=True)
                            goal_handle.canceled()
                            result.success = False
                            result.message = 'Cancelled during wait'
                            self._is_executing = False
                            self._stuck_due_to_obstacle = False
                            return result
                        if not goal_handle.is_active:
                            self.set_cmd_vel(0.0, 0.0, send_brake=True)
                            result.success = False
                            result.message = 'Goal no longer active'
                            self._is_executing = False
                            self._stuck_due_to_obstacle = False
                            return result

                        # Timeout — ABORT
                        self.set_cmd_vel(0.0, 0.0, send_brake=True)
                        goal_handle.abort()
                        result.success = False
                        result.message = (
                            f'Aborted: deadlock timeout '
                            f'({self.wait_timeout_s}s)')
                        self.get_logger().error(result.message)
                        self._publish_alert(40, result.message)
                        self.send_email(
                            f"[{self.bot_name}] Deadlock Timeout",
                            f"Robot aborted due to deadlock timeout "
                            f"({self.wait_timeout_s}s)")
                        self._is_executing = False
                        self._stuck_due_to_obstacle = False
                        return result
            else:
                deadlock_counter = 0
                # EMA filter on angular velocity to suppress residual oscillation
                self._wz_ema = self.wz_ema_alpha * cmd_wz + (1.0 - self.wz_ema_alpha) * self._wz_ema
                self.set_cmd_vel(cmd_vx, self._wz_ema)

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
        self.set_cmd_vel(0.0, 0.0, send_brake=True)
        result.success = False
        result.message = 'Node shutdown'
        goal_handle.abort()
        self._is_executing = False
        return result

    # ── TF lookup ────────────────────────────────────────────────────────

    def get_robot_state(self, execute_frame):
        # Flexible child frame: base_link for NDT frames, base_footprint otherwise
        child_frame = 'base_link' if execute_frame in (
            'map_ndt', 'odom_ndt') else 'base_footprint'
        try:
            tf = self._tf_buffer.lookup_transform(
                execute_frame, child_frame, Time())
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

    def set_cmd_vel(self, v, w, send_brake=False):
        if not self._enabled:
            return
        msg = Twist()
        msg.linear.x = float(v)
        msg.angular.z = float(w)
        self.cmd_vel_pub.publish(msg)
        if send_brake and v == 0.0 and w == 0.0:
            self._send_brake()

    # ── CAN Brake ────────────────────────────────────────────────────────

    def _send_brake(self):
        """Send CAN brake command. Only when can param is True."""
        if self.can_enabled:
            brake_msg = UInt32MultiArray()
            brake_msg.data = [
                0x1F3, 0x03, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]
            self.can_device_pub.publish(brake_msg)

    # ── Enable service ───────────────────────────────────────────────────

    def _enable_cb(self, req, res):
        self._enabled = req.enable
        if not req.enable:
            self.set_cmd_vel(0.0, 0.0)
            self.get_logger().info('MPPI controller DISABLED')
        else:
            self.get_logger().info('MPPI controller ENABLED')
        res.success = True
        res.message = f'MPPI controller {"enabled" if req.enable else "disabled"}'
        return res

    # ── Runtime velocity adjustment ──────────────────────────────────────

    def _desired_vx_cb(self, msg):
        new_vx_max = msg.data
        self.mppi_config['vx_max'] = new_vx_max
        self.motion_model.vx_max = new_vx_max
        self.get_logger().info(f'vx_max updated to {new_vx_max}')

    def _desired_wz_cb(self, msg):
        new_wz_max = msg.data
        self.mppi_config['wz_max'] = new_wz_max
        self.motion_model.wz_max = new_wz_max
        self.get_logger().info(f'wz_max updated to {new_wz_max}')

    # ── Alerts ───────────────────────────────────────────────────────────

    def _publish_alert(self, level, msg_text):
        """Publish alert to /alerts topic.

        Args:
            level: Log level (20=INFO, 30=WARN, 40=ERROR, 50=FATAL)
            msg_text: Alert message string
        """
        alert = Log()
        alert.stamp = self.get_clock().now().to_msg()
        alert.level = level
        alert.msg = msg_text
        self.alerts_pub.publish(alert)

    def send_email(self, sub, mail):
        """Send email alert via SMTP. Never crashes the controller."""
        try:
            msg = EmailMessage()
            msg["Subject"] = sub
            msg["From"] = f"{self.bot_name} <{self.sender_email}>"
            msg["To"] = ", ".join(self.recipients_email)
            msg.set_content(
                f"{mail},\n\n"
                f"Automated message sent at "
                f"{datetime.now():%Y-%m-%d %H:%M:%S}.\n")

            with smtplib.SMTP("smtp.gmail.com", 587) as server:
                server.starttls(context=ssl.create_default_context())
                server.login(self.sender_email, self.app_password)
                server.send_message(
                    msg, from_addr=self.sender_email,
                    to_addrs=self.recipients_email)

            self.get_logger().warn(
                f"Email dispatched to {', '.join(self.recipients_email)}")
        except Exception as e:
            self.get_logger().error(f'Email send failed: {e}')

    def reset_alerts(self):
        """Reset all stuck/alert state."""
        self._robot_stuck = False
        self._stuck_due_to_obstacle = False
        self.stuck_time = None
        self.stuck_warn_time = None

    # ── Stuck detection observer (1 Hz) ──────────────────────────────────

    def _robot_stuck_observer_cb(self):
        """1 Hz timer: detect if robot is stuck (not moving while executing)."""
        if not self._is_executing:
            self.stuck_time = None
            self._robot_stuck = False
            self._publish_stuck_status()
            return

        # Check if robot moved > 0.2m since last check
        dx = hypot(self.x - self.prev_x, self.y - self.prev_y)
        if dx < 0.2:
            self._handle_robot_stuck()
        else:
            if self._robot_stuck:
                self.get_logger().info("Robot is back in motion")
                self._robot_stuck = False
            self.stuck_time = None

        self.prev_x = self.x
        self.prev_y = self.y
        self._publish_stuck_status()

    def _handle_robot_stuck(self):
        """Handle stuck detection with escalating alerts + email."""
        if self.stuck_time is None:
            self.stuck_time = self.get_clock().now()
            self.stuck_warn_time = None
            return

        dt = (self.get_clock().now() - self.stuck_time).nanoseconds / 1e9
        dt_int = int(dt)

        if dt > self.stuck_timeout:
            self._robot_stuck = True
            if self.stuck_warn_time is None:
                self._publish_alert(
                    40, f"Robot stuck for past {dt_int} secs")
                self.stuck_warn_time = self.get_clock().now()
                self.send_email(
                    f"[{self.bot_name}] Robot Stuck",
                    f"Robot has been stuck for {dt_int} seconds")
                return

            dt_w = (self.get_clock().now() -
                    self.stuck_warn_time).nanoseconds / 1e9
            if dt_w >= 5.0:
                self._publish_alert(
                    40, f"Robot stuck for past {dt_int} secs")
                self.stuck_warn_time = self.get_clock().now()

    def _publish_stuck_status(self):
        """Publish stuck status on Bool topics."""
        msg1 = Bool()
        msg1.data = self._robot_stuck
        self.bot_stuck_pub.publish(msg1)

        msg2 = Bool()
        msg2.data = self._stuck_due_to_obstacle
        self.stuck_due_to_obstacle_pub.publish(msg2)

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

        self.set_cmd_vel(0.0, 0.0, send_brake=True)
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
            self.set_cmd_vel(0.0, 0.0, send_brake=True)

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
