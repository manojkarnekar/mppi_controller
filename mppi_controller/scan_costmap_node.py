#!/usr/bin/env python3
"""Scan Costmap Node — raycasts raw /scan directly into an OccupancyGrid.

Replaces the obstacle_tracker for the MPPI pipeline. Instead of clustering,
tracking, and bounding-box inflation, this node:
  1. Raycasts each LiDAR ray into a persistent grid (Bresenham)
  2. Marks traversed cells FREE, endpoint cells OCCUPIED
  3. Applies temporal decay so unrefreshed cells fade

The CostmapBridge in the MPPI controller handles inflation (smooth gradient).

Subscriptions:
    /scan (sensor_msgs/LaserScan) — raw LiDAR data
    TF: execute_frame -> base_footprint — robot pose

Publications:
    /obstacle_submap (nav_msgs/OccupancyGrid) — same topic as obstacle_tracker
"""

import math

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.duration import Duration

from sensor_msgs.msg import LaserScan
from nav_msgs.msg import OccupancyGrid
import tf2_ros


class ScanCostmapNode(Node):

    def __init__(self):
        super().__init__('scan_costmap_node')

        # ── Parameters ───────────────────────────────────────────────────
        self.declare_parameter('execute_frame', 'odom')
        self.declare_parameter('resolution', 0.05)
        self.declare_parameter('max_range_m', 8.0)
        self.declare_parameter('min_range_m', 0.5)
        self.declare_parameter('decay_rate', 5)

        self.execute_frame = self.get_parameter('execute_frame').value
        self.resolution = self.get_parameter('resolution').value
        self.max_range_m = self.get_parameter('max_range_m').value
        self.min_range_m = self.get_parameter('min_range_m').value
        self.decay_rate = self.get_parameter('decay_rate').value

        # ── Grid setup ───────────────────────────────────────────────────
        self.grid_size = int(2.0 * self.max_range_m / self.resolution)
        self.grid = np.zeros((self.grid_size, self.grid_size), dtype=np.int8)

        # Grid center tracks robot position. Initially at origin.
        self.center_x = 0.0
        self.center_y = 0.0
        self.origin_x = -self.max_range_m
        self.origin_y = -self.max_range_m

        # Re-center threshold in meters
        self._recenter_thresh = self.resolution * 10.0  # 0.5m

        # ── TF ───────────────────────────────────────────────────────────
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # ── Subscribers / Publishers ─────────────────────────────────────
        self.scan_sub = self.create_subscription(
            LaserScan, '/scan', self._scan_cb, 1)
        self.submap_pub = self.create_publisher(
            OccupancyGrid, '/obstacle_submap', 1)

        self.get_logger().info(
            f'ScanCostmapNode started — frame={self.execute_frame}, '
            f'range={self.max_range_m}m, res={self.resolution}m, '
            f'grid={self.grid_size}x{self.grid_size}')

    # ─── Scan callback ──────────────────────────────────────────────────

    def _scan_cb(self, msg: LaserScan):
        # 1. TF lookup: execute_frame -> base_footprint
        try:
            tf = self.tf_buffer.lookup_transform(
                self.execute_frame, 'base_footprint',
                rclpy.time.Time(), timeout=Duration(seconds=0.1))
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException) as e:
            self.get_logger().warning(
                f'TF lookup failed: {e}', throttle_duration_sec=2.0)
            return

        tx = tf.transform.translation.x
        ty = tf.transform.translation.y
        q = tf.transform.rotation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                         1.0 - 2.0 * (q.y * q.y + q.z * q.z))

        # 2. Re-center grid if robot moved too far from center
        self._maybe_recenter(tx, ty)

        # 3. Convert polar scan to cartesian in execute_frame
        ranges = np.array(msg.ranges, dtype=np.float64)
        angles = np.arange(
            msg.angle_min,
            msg.angle_min + len(ranges) * msg.angle_increment,
            msg.angle_increment)[:len(ranges)]

        valid = (np.isfinite(ranges)
                 & (ranges > self.min_range_m)
                 & (ranges <= self.max_range_m))
        ranges_v = ranges[valid]
        angles_v = angles[valid]

        if len(ranges_v) == 0:
            return

        cos_yaw = math.cos(yaw)
        sin_yaw = math.sin(yaw)

        # Points in base_footprint -> execute_frame
        lx = ranges_v * np.cos(angles_v)
        ly = ranges_v * np.sin(angles_v)
        ex = cos_yaw * lx - sin_yaw * ly + tx
        ey = sin_yaw * lx + cos_yaw * ly + ty

        # 4. Temporal decay — occupied cells lose value each scan
        if self.decay_rate > 0:
            occupied = self.grid > 0
            self.grid[occupied] = np.clip(
                self.grid[occupied].astype(np.int16) - self.decay_rate,
                0, 100).astype(np.int8)

        # 5. Raycast each beam: robot -> endpoint
        #    Robot position in grid coordinates
        rx = int((tx - self.origin_x) / self.resolution)
        ry = int((ty - self.origin_y) / self.resolution)

        gs = self.grid_size
        res = self.resolution
        ox = self.origin_x
        oy = self.origin_y
        grid = self.grid

        for i in range(len(ranges_v)):
            # Endpoint in grid coordinates
            hx = int((ex[i] - ox) / res)
            hy = int((ey[i] - oy) / res)

            # Bresenham line: mark traversed cells FREE, endpoint OCCUPIED
            _bresenham_raycast(grid, gs, rx, ry, hx, hy)

        # 6. Publish OccupancyGrid
        self._publish_grid()

    # ─── Grid re-centering ──────────────────────────────────────────────

    def _maybe_recenter(self, robot_x: float, robot_y: float):
        dx = robot_x - self.center_x
        dy = robot_y - self.center_y

        if abs(dx) < self._recenter_thresh and abs(dy) < self._recenter_thresh:
            return

        res = self.resolution
        shift_cols = int(round(dx / res))
        shift_rows = int(round(dy / res))

        if shift_cols == 0 and shift_rows == 0:
            return

        gs = self.grid_size

        # Shift grid contents (opposite direction to movement)
        if abs(shift_cols) >= gs or abs(shift_rows) >= gs:
            # Robot moved more than entire grid — just clear
            self.grid[:] = 0
        else:
            # Roll and zero-fill exposed edges
            if shift_cols != 0:
                self.grid = np.roll(self.grid, -shift_cols, axis=1)
                if shift_cols > 0:
                    self.grid[:, -shift_cols:] = 0
                else:
                    self.grid[:, :-shift_cols] = 0

            if shift_rows != 0:
                self.grid = np.roll(self.grid, -shift_rows, axis=0)
                if shift_rows > 0:
                    self.grid[-shift_rows:, :] = 0
                else:
                    self.grid[:-shift_rows:, :] = 0

        # Update center and origin
        self.center_x += shift_cols * res
        self.center_y += shift_rows * res
        self.origin_x = self.center_x - self.max_range_m
        self.origin_y = self.center_y - self.max_range_m

    # ─── Publish ────────────────────────────────────────────────────────

    def _publish_grid(self):
        msg = OccupancyGrid()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.execute_frame
        msg.info.resolution = self.resolution
        msg.info.width = self.grid_size
        msg.info.height = self.grid_size
        msg.info.origin.position.x = self.origin_x
        msg.info.origin.position.y = self.origin_y
        msg.info.origin.position.z = 0.0
        msg.info.origin.orientation.w = 1.0
        msg.data = self.grid.ravel().tolist()
        self.submap_pub.publish(msg)


def _bresenham_raycast(grid, gs, x0, y0, x1, y1):
    """Bresenham line from (x0,y0) to (x1,y1) in grid coords.

    Marks all intermediate cells as FREE (0) and endpoint as OCCUPIED (100).
    Cells outside grid bounds are skipped.
    """
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy

    cx, cy = x0, y0

    while True:
        at_end = (cx == x1 and cy == y1)

        if 0 <= cx < gs and 0 <= cy < gs:
            if at_end:
                grid[cy, cx] = 100  # OCCUPIED
            else:
                grid[cy, cx] = 0    # FREE (ray passed through)

        if at_end:
            break

        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            cx += sx
        if e2 < dx:
            err += dx
            cy += sy


def main(args=None):
    rclpy.init(args=args)
    node = ScanCostmapNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
