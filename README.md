# MPPI Controller

A Model Predictive Path Integral (MPPI) controller for differential-drive mobile robots, implemented as a ROS 2 Python package. It performs real-time trajectory optimization for path tracking with integrated obstacle avoidance, deadlock recovery, and hardware-ready output smoothing.


---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Package Structure](#package-structure)
- [Algorithm](#algorithm)
- [Critics (Cost Functions)](#critics-cost-functions)
- [ROS 2 Interfaces](#ros-2-interfaces)
- [Parameters](#parameters)
- [Installation](#installation)
- [Usage](#usage)
- [Tuning Guide](#tuning-guide)
- [Performance](#performance)

---

## Overview

MPPI is a sampling-based optimal control algorithm. At each control cycle, the controller:

1. Samples **K** noised control trajectories around a warm-started mean
2. Rolls them forward **T** timesteps using a unicycle dynamics model
3. Scores each trajectory against multiple cost functions (critics)
4. Computes a new control via importance-weighted averaging (softmin)
5. Publishes the first command and shifts the warm-start for the next cycle

Unlike reactive controllers (DWA, TEB), MPPI evaluates full trajectories and naturally handles multi-objective trade-offs between path tracking, obstacle avoidance, and steering smoothness.

---

## Architecture

```
                    flo_msgs/action/Path
    Nav2 Planner ──────────────────────────> ┌──────────────────────┐
                                             │   Controller Node    │
    /obstacle_submap (OccupancyGrid) ──────> │                      │
    /odom (Odometry) ───────────────────────>│  State Machine       │
    TF (map -> base_footprint) ────────────> │  (EXECUTING / WAIT)  │
                                             │                      │
                                             │  ┌────────────────┐  │
                                             │  │ MPPI Optimizer  │  │
                                             │  │  ┌───────────┐ │  │
                                             │  │  │ Critics    │ │  │
                                             │  │  └───────────┘ │  │
                                             │  │  ┌───────────┐ │  │
                                             │  │  │ Motion     │ │  │
                                             │  │  │ Model      │ │  │
                                             │  │  └───────────┘ │  │
                                             │  └────────────────┘  │
                                             │                      │
                                             │  Path Handler        │
                                             │  Costmap Bridge      │
                                             └──────────┬───────────┘
                                                        │
                                              cmd_vel (Twist)
                                                        │
                                                        v
                                                   Robot Base
```

---

## Package Structure

```
mppi_controller/
├── CMakeLists.txt
├── package.xml
├── TUNING.md                        # Tuning history and knobs reference
├── config/
│   └── mppi_params.yaml             # All configurable parameters
├── launch/
│   └── mppi_launch.py               # ROS 2 launch file
└── mppi_controller/
    ├── __init__.py
    ├── controller_node.py            # Main ROS 2 node, action server, state machine
    ├── optimizer.py                  # Core MPPI algorithm (sampling, weighting, warmstart)
    ├── motion_models.py              # Unicycle dynamics, velocity/acceleration constraints
    ├── path_handler.py               # Cubic spline interpolation, KDTree lookups
    ├── costmap_bridge.py             # OccupancyGrid processing, inflation, cost lookups
    └── critics/
        ├── __init__.py
        ├── base_critic.py            # Base class (weight, power application)
        ├── cost_critic.py            # Obstacle repulsion + collision penalty
        ├── path_follow_critic.py     # Forward "carrot" pulling robot along path
        ├── path_align_critic.py      # Lateral path tracking (auto-disables near obstacles)
        ├── path_angle_critic.py      # Heading alignment with dead zone
        ├── constraint_critic.py      # Velocity bound violations (disabled)
        ├── prefer_forward_critic.py  # Backward motion penalty (disabled)
        ├── velocity_deadband_critic.py  # BLDC motor deadband (disabled)
        └── smoothness_critic.py      # Angular velocity jerk penalty
```

---

## Algorithm

### MPPI Optimizer

Each control cycle runs `iteration_count` refinement passes:

```
For each iteration:
    1. Sample K noise sequences:
         vx_noise ~ N(0, vx_std),  wz_noise ~ N(0, wz_std)
         state_vx = control_mean_vx + vx_noise
         state_wz = control_mean_wz + wz_noise

    2. Apply motion model constraints:
         - Hard clamp: vx in [vx_min, vx_max], wz in [-wz_max, wz_max]
         - Sequential acceleration limits per timestep

    3. Rollout unicycle dynamics (vectorized):
         yaw = cumsum(wz * dt)
         x   = cumsum(vx * cos(yaw) * dt)
         y   = cumsum(vx * sin(yaw) * dt)

    4. Score trajectories with enabled critics:
         cost[k] = sum( weight_i * critic_i(trajectory_k) )

    5. Compute importance weights (softmin):
         w[k] = exp(-cost[k] / temperature) / sum(w)

    6. Update control mean:
         control_vx = state_vx.T @ w
         control_wz = state_wz.T @ w

    7. Shift warm-start for next cycle

Output: (cmd_vx, cmd_wz) from first timestep, filtered through EMA
```

All computation is fully vectorized with NumPy -- no Python loops in the hot path.

### Motion Model (Unicycle)

```
Velocity constraints:
    vx  in [vx_min, vx_max]
    wz  in [-wz_max, wz_max]

Acceleration constraints (per timestep):
    dvx in [ax_min * dt, ax_max * dt]
    dwz in [-az_max * dt, az_max * dt]

Forward integration (Euler):
    yaw(t+1) = yaw(t) + wz(t) * dt
    x(t+1)   = x(t) + vx(t) * cos(yaw(t)) * dt
    y(t+1)   = y(t) + vx(t) * sin(yaw(t)) * dt
```

### Costmap Bridge

Receives `/obstacle_submap` (OccupancyGrid) and applies exponential inflation:

```
inflated_cost = 254 * exp(-distance_m / inflation_radius)
```

This creates a smooth repulsion gradient around obstacles, giving MPPI a gradient signal for proactive avoidance even from binary occupancy data.

### Path Handler

- Cubic spline interpolation at configurable `ds` spacing for smooth reference paths
- KDTree-based nearest-point queries (O(log M) per lookup)
- Monotonic progress tracking via `furthest_reached_idx`
- Configurable lookahead and lookbehind window sizes

---

## Critics (Cost Functions)

All critics inherit from `BaseCritic` and accumulate costs into a shared `(K,)` array.

| Critic | Weight | Description |
|--------|--------|-------------|
| **CostCritic** | configurable | Obstacle avoidance. Applies a large penalty for lethal collisions, smooth repulsion from inflated costmap for near-misses. Subsamples trajectory points for efficiency. |
| **PathFollowCritic** | configurable | Primary forward motion driver. Places a "carrot" at `furthest_reached + offset` steps along the path. Skips past obstacles to pull the robot around them. Deactivates near the goal. |
| **PathAlignCritic** | configurable | Lateral path tracking using KDTree distance. Auto-disables when path ahead is occupied beyond a threshold, allowing the robot to deviate around obstacles. |
| **PathAngleCritic** | configurable | Heading alignment toward path tangent. Has a configurable dead zone to avoid corrections on straight segments. |
| **SmoothnessCritic** | configurable | Penalizes angular velocity jerk (`mean(\|delta_wz\|)`). Reduces hardware oscillation. |
| ConstraintCritic | configurable | Velocity bound violation penalty. Can be disabled if the motion model already hard-clamps velocities. |
| PreferForwardCritic | configurable | Backward motion penalty. No effect when `vx_min=0.0`. |
| VelocityDeadbandCritic | configurable | Motor deadband penalty. Enable if your drive motors have a deadband region. |

---

## ROS 2 Interfaces

### Action Server

| Name | Type | Description |
|------|------|-------------|
| `path` | `flo_msgs/action/Path` | Accepts a path goal (waypoints + frame_id). Supports cancellation. |

### Subscriptions

| Topic | Type | Description |
|-------|------|-------------|
| `/obstacle_submap` | `nav_msgs/OccupancyGrid` | Local costmap from obstacle tracker |
| `odom` | `nav_msgs/Odometry` | Robot odometry for velocity extraction |
| `mppi/desired_linear_vel` | `std_msgs/Float32` | Runtime override for `vx_max` |
| `mppi/desired_angular_vel` | `std_msgs/Float32` | Runtime override for `wz_max` |

### Publications

| Topic | Type | Description |
|-------|------|-------------|
| `cmd_vel` | `geometry_msgs/Twist` | Velocity commands to the robot |
| `mppi/bot_stuck` | `std_msgs/Bool` | Stuck detection signal (1 Hz) |
| `mppi/stuck_due_to_obstacle` | `std_msgs/Bool` | Deadlock state indicator |
| `/alerts` | `rcl_interfaces/Log` | Alerts with severity levels for monitoring |
| `/mppi/trajectories` | `visualization_msgs/MarkerArray` | Best trajectory visualization (disabled by default) |

### Services

| Name | Type | Description |
|------|------|-------------|
| `/mppi_controller/enable` | `flo_msgs/srv/Enable` | Enable/disable the controller at runtime |

### TF

Requires transform from the execution frame (e.g., `map`, `odom`, `map_ndt`) to `base_footprint` (or `base_link` for NDT frames).

---

## Parameters

All parameters are defined in `config/mppi_params.yaml`. The defaults below are starting points -- tune them for your robot's dynamics, compute budget, and environment. Key groups:

### Controller

| Parameter | Default | Description |
|-----------|---------|-------------|
| `controller.control_hz` | 20.0 | Control loop frequency |
| `controller.goal_tolerance` | 0.20 | Distance (m) to consider goal reached |
| `controller.deadlock_cycles_threshold` | 40 | Cycles before entering WAIT state |
| `controller.wait_timeout_s` | 30.0 | Max time in WAIT before aborting |

### MPPI Optimizer

| Parameter | Default | Description |
|-----------|---------|-------------|
| `mppi.batch_size` | 300 | Number of sampled trajectories (K) |
| `mppi.time_steps` | 20 | Prediction horizon steps (T) |
| `mppi.model_dt` | 0.16 | Seconds per timestep (horizon = T * dt) |
| `mppi.temperature` | 0.35 | Softmin temperature (lower = greedier) |
| `mppi.iteration_count` | 2 | Refinement passes per cycle |
| `mppi.vx_max` | 1.0 | Max forward velocity (m/s) |
| `mppi.wz_max` | 1.5 | Max angular velocity (rad/s) |
| `mppi.vx_std` | 0.5 | Linear velocity sampling noise std |
| `mppi.wz_std` | 0.4 | Angular velocity sampling noise std |
| `mppi.wz_ema_alpha` | 0.3 | EMA filter on angular output (0=max smooth, 1=no filter) |

### Costmap

| Parameter | Default | Description |
|-----------|---------|-------------|
| `costmap.inflation_radius` | 0.55 | Exponential decay radius (m) around obstacles |

See `config/mppi_params.yaml` for the full parameter list including all critic-specific parameters.

---

## Installation

### Dependencies

```bash
# ROS 2 packages
sudo apt install ros-${ROS_DISTRO}-nav-msgs ros-${ROS_DISTRO}-sensor-msgs \
    ros-${ROS_DISTRO}-geometry-msgs ros-${ROS_DISTRO}-visualization-msgs \
    ros-${ROS_DISTRO}-tf2-ros ros-${ROS_DISTRO}-tf2-geometry-msgs

# Python dependencies
pip install numpy scipy
```

Additionally requires workspace-local packages:
- `flo_msgs` -- custom action/service definitions (`flo_msgs/action/Path`, `flo_msgs/srv/Enable`)
- `flo_utils` -- utility functions
- `flo_perception_control` -- cubic spline planner

### Build

```bash
cd <your_ros2_workspace>
colcon build --packages-select mppi_controller
source install/setup.bash
```

---

## Usage

### Launch

```bash
ros2 launch mppi_controller mppi_launch.py
```

The default launch file includes topic remappings for `cmd_vel` and `odom`. Edit `launch/mppi_launch.py` to match your robot's topic names (e.g., your velocity controller input and odometry source).

### Send a Path Goal

Using the action client CLI:

```bash
ros2 action send_goal /path flo_msgs/action/Path \
  "{waypoints: [{x: 1.0, y: 0.0}, {x: 2.0, y: 1.0}, {x: 3.0, y: 1.0}], frame_id: 'map'}"
```

Or programmatically from a planner node using a `rclpy` action client targeting the `path` action.

### Enable/Disable at Runtime

```bash
# Disable
ros2 service call /mppi_controller/enable flo_msgs/srv/Enable "{enable: false}"

# Re-enable
ros2 service call /mppi_controller/enable flo_msgs/srv/Enable "{enable: true}"
```

### Adjust Velocity Limits at Runtime

```bash
ros2 topic pub --once mppi/desired_linear_vel std_msgs/Float32 "{data: 0.5}"
ros2 topic pub --once mppi/desired_angular_vel std_msgs/Float32 "{data: 1.0}"
```

### Visualize Trajectories

Set `mppi.visualize: true` in `mppi_params.yaml` (increases CPU usage), then view `/mppi/trajectories` in RViz as a MarkerArray.

---

## Tuning Guide

See [TUNING.md](TUNING.md) for full tuning history and rationale.

### Quick Reference

| Symptom | Fix |
|---------|-----|
| Robot too slow | Increase `vx_std` (try 0.6), increase `PathFollowCritic.cost_weight` |
| Left-right oscillation | Increase `SmoothnessCritic.cost_weight`, reduce `wz_std`, reduce `az_max`, reduce `wz_ema_alpha` |
| Sluggish turns | Reduce `SmoothnessCritic.cost_weight`, increase `az_max`, increase `wz_ema_alpha` toward 1.0 |
| Hits obstacles | Increase `CostCritic.cost_weight`, increase `inflation_radius` |
| Can't fit through tight spaces | Reduce `inflation_radius`, reduce `CostCritic.cost_weight` |
| Stops too far from goal | Reduce `goal_tolerance` |

### Key Learnings

- **`vx_std` must be ~50% of `vx_max`** for the robot to reach full speed. Lower values cause the weighted average to collapse toward zero.
- **`wz_std` should be ~25-30% of `wz_max`** for smooth steering.
- **Three-layer oscillation defense:** SmoothnessCritic (optimizer bias) + tight `wz_std`/`az_max` (sampling) + EMA filter (output).

---

## Performance

With the default parameters (K=300, T=20, 2 iterations, 20 Hz control rate):

| Metric | Value |
|--------|-------|
| Cycle budget | 50 ms |
| Typical cycle time | 32-44 ms |
| Trajectory points evaluated/sec | ~120,000 |
| Memory footprint | ~290 KB |

Actual CPU usage depends on your hardware. Scales linearly with `batch_size`, `time_steps`, and the number of enabled critics. Adjust these parameters to fit your platform's compute budget.

---

## State Machine

The controller node manages execution via a state machine:

```
     Path Goal Received
            │
            v
      ┌───────────┐
      │ EXECUTING  │ ──── goal reached ──── > SUCCESS
      └─────┬──────┘
            │
       all trajectories
       fail for 2s
            │
            v
      ┌───────────┐
      │   WAIT     │ ──── clears ──── > back to EXECUTING
      └─────┬──────┘
            │
       timeout (30s)
            │
            v
         ABORT
   (+ optional alert)
```

Additional behaviors:
- **Goal-blocked detection:** If the goal itself is in an obstacle, the controller walks backwards along the path to find the last clear point and uses that as the effective goal.
- **Stuck observer (1 Hz):** Independent timer checks if the robot has made sufficient progress. Publishes `mppi/bot_stuck` and can send alerts after a configurable timeout.
- **Cancellation:** Action goals can be cancelled at any time; the robot stops immediately.
