"""Motion models for MPPI trajectory rollout.

Pure numpy — no ROS2 dependencies. Consumed by the Optimizer which passes
sampled controls through apply_constraints() then predict().
"""

from abc import ABC, abstractmethod
import numpy as np


class MotionModel(ABC):
    """Abstract base class for motion models."""

    @abstractmethod
    def predict(self, state_vx, state_wz, initial_state, dt):
        """Rollout K trajectories forward T steps.

        Args:
            state_vx: (K, T) linear velocities (post-constraint)
            state_wz: (K, T) angular velocities (post-constraint)
            initial_state: (x, y, yaw) current robot pose
            dt: timestep duration in seconds

        Returns:
            x: (K, T) x positions
            y: (K, T) y positions
            yaw: (K, T) headings
        """
        pass

    @abstractmethod
    def apply_constraints(self, state_vx, state_wz, dt):
        """Apply model-specific velocity and acceleration constraints in-place.

        Args:
            state_vx: (K, T) — modified in place
            state_wz: (K, T) — modified in place
            dt: float
        """
        pass


class UnicycleModel(MotionModel):
    """Unicycle (differential-drive) motion model.

    Params from config dict:
        vx_max (0.5): max forward velocity m/s
        vx_min (-0.1): max reverse velocity m/s
        wz_max (1.0): max angular velocity rad/s
        ax_max (0.5): max forward acceleration m/s²
        ax_min (-0.5): max braking deceleration m/s²
        az_max (1.5): max angular acceleration rad/s²
    """

    def __init__(self, config: dict):
        self.vx_max = config.get('vx_max', 0.5)
        self.vx_min = config.get('vx_min', -0.1)
        self.wz_max = config.get('wz_max', 1.0)
        self.ax_max = config.get('ax_max', 0.5)
        self.ax_min = config.get('ax_min', -0.5)
        self.az_max = config.get('az_max', 1.5)

    def apply_constraints(self, state_vx, state_wz, dt):
        """Apply velocity clamps then sequential acceleration limits."""
        # Hard clamp velocities
        np.clip(state_vx, self.vx_min, self.vx_max, out=state_vx)
        np.clip(state_wz, -self.wz_max, self.wz_max, out=state_wz)

        # Enforce acceleration limits sequentially over T (vectorised over K)
        max_dvx_pos = self.ax_max * dt
        max_dvx_neg = self.ax_min * dt
        max_dwz = self.az_max * dt

        _, T = state_vx.shape
        for t in range(1, T):
            dvx = state_vx[:, t] - state_vx[:, t - 1]
            state_vx[:, t] = state_vx[:, t - 1] + np.clip(dvx, max_dvx_neg, max_dvx_pos)

            dwz = state_wz[:, t] - state_wz[:, t - 1]
            state_wz[:, t] = state_wz[:, t - 1] + np.clip(dwz, -max_dwz, max_dwz)

    def predict(self, state_vx, state_wz, initial_state, dt):
        """Euler integration: fully vectorised with cumsum (no Python loop)."""
        K, T = state_vx.shape
        cx, cy, cyaw = initial_state

        # Yaw is independent of position — cumsum over angular velocities
        yaw = cyaw + np.cumsum(state_wz * dt, axis=1)  # (K, T)

        # Position uses *previous* yaw (Euler forward method)
        # prev_yaw at t=0 is cyaw, at t>0 is yaw[:,t-1]
        prev_yaw = np.empty((K, T))
        prev_yaw[:, 0] = cyaw
        prev_yaw[:, 1:] = yaw[:, :-1]

        dx = state_vx * np.cos(prev_yaw) * dt  # (K, T)
        dy = state_vx * np.sin(prev_yaw) * dt  # (K, T)
        x = cx + np.cumsum(dx, axis=1)  # (K, T)
        y = cy + np.cumsum(dy, axis=1)  # (K, T)

        return x, y, yaw


class BicycleModel(MotionModel):
    """Bicycle model stub — reserved for future use."""

    def __init__(self, config: dict = None):
        pass

    def predict(self, state_vx, state_wz, initial_state, dt):
        raise NotImplementedError(
            "Bicycle model not yet implemented. "
            "Set motion_model: 'unicycle' in config.")

    def apply_constraints(self, state_vx, state_wz, dt):
        raise NotImplementedError(
            "Bicycle model not yet implemented. "
            "Set motion_model: 'unicycle' in config.")
