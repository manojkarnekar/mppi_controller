"""MPPI Optimizer — core importance-weighted sampling loop.

Pure numpy — no ROS2 dependencies. Consumed by the controller node which
feeds robot state, path data, and costmap each cycle.
"""

import csv
import os
import time
import numpy as np


class MPPIOptimizer:
    """Model Predictive Path Integral optimizer.

    Samples K noised control sequences around a warm-started mean,
    rolls them out through a motion model, scores with critics,
    and updates the mean via importance-weighted averaging.

    Config keys:
        iteration_count (1): optimization iterations per cycle
        batch_size (1000): K, number of sampled trajectories
        time_steps (56): T, prediction horizon steps
        model_dt (0.05): seconds per timestep
        temperature (0.3): λ, softmin temperature
        vx_std (0.2): noise σ for linear velocity sampling
        wz_std (0.4): noise σ for angular velocity sampling
        seed (None): RNG seed for reproducibility (None = random)
    """

    def __init__(self, config: dict, motion_model, critics: list, logger=None):
        self.K = config.get('batch_size', 1000)
        self.T = config.get('time_steps', 56)
        self.iteration_count = config.get('iteration_count', 1)
        self.model_dt = config.get('model_dt', 0.05)
        self.temperature = config.get('temperature', 0.3)
        self.vx_std = config.get('vx_std', 0.2)
        self.wz_std = config.get('wz_std', 0.4)
        self.all_failed_cost_threshold = config.get(
            'all_failed_cost_threshold', 1e5)

        self.motion_model = motion_model
        self.critics = critics
        self.logger = logger
        self._log_counter = 0
        self._log_interval = 10  # log critic costs every N cycles

        seed = config.get('seed', None)
        self.rng = np.random.default_rng(seed)

        # Pre-allocated noise buffers (float64 required by numpy RNG)
        self._noise_vx = np.empty((self.K, self.T))
        self._noise_wz = np.empty((self.K, self.T))

        # Warm-started control sequences
        self.control_sequence_vx = np.zeros(self.T)
        self.control_sequence_wz = np.zeros(self.T)

        # CSV logging
        self._csv_file = None
        self._csv_writer = None
        self._init_csv_log()

    def _init_csv_log(self):
        """Initialize CSV log file for tuning diagnostics.

        Uses auto-incrementing run numbers: run_01.csv, run_02.csv, etc.
        Each node restart creates a new file.
        """
        log_dir = os.path.expanduser('~/mppi_sim_ws/src/mppi_controller/logs')
        os.makedirs(log_dir, exist_ok=True)

        # Find next run number
        existing = [f for f in os.listdir(log_dir) if f.startswith('run_') and f.endswith('.csv')]
        if existing:
            nums = []
            for f in existing:
                try:
                    nums.append(int(f.split('_')[1].split('.')[0]))
                except (IndexError, ValueError):
                    pass
            next_num = max(nums) + 1 if nums else 1
        else:
            next_num = 1

        log_path = os.path.join(log_dir, f'run_{next_num:02d}.csv')
        self._csv_file = open(log_path, 'w', newline='')
        self._csv_writer = csv.writer(self._csv_file)
        if self.logger:
            self.logger.info(f'MPPI CSV log: {log_path}')
        self._csv_writer.writerow([
            'cycle', 'cmd_vx', 'cmd_wz',
            'robot_x', 'robot_y',
            'opt_ms',
            'n_collision',
            'CostCritic', 'PathFollowCritic', 'PathAlignCritic',
            'PathAngleCritic',
        ])
        self._csv_file.flush()

    def _write_csv_row(self, row_data):
        """Write a single row to the CSV log."""
        if self._csv_writer is not None:
            self._csv_writer.writerow(row_data)
            # Flush every 10 cycles to balance I/O and data freshness
            if self._log_counter % 10 == 0:
                self._csv_file.flush()

    def optimize(self, robot_state, data):
        """Run MPPI optimization and return best (cmd_vx, cmd_wz, all_failed).

        Args:
            robot_state: (x, y, yaw) current robot pose
            data: dict with 'path', 'costmap', etc. passed to critics

        Returns:
            (cmd_vx, cmd_wz, all_failed): best control command (scalars)
                and boolean indicating all K trajectories exceeded
                the cost threshold (deadlock signal).
        """
        K, T = self.K, self.T
        do_log = (self.logger is not None and
                  self._log_counter % self._log_interval == 0)

        for _ in range(self.iteration_count):
            # 1. Sample noised controls around warm-started sequence
            #    (in-place fill of pre-allocated float32 buffers)
            t0 = time.monotonic()
            self.rng.standard_normal(out=self._noise_vx)
            self._noise_vx *= self.vx_std
            self.rng.standard_normal(out=self._noise_wz)
            self._noise_wz *= self.wz_std
            state_vx = self._noise_vx + self.control_sequence_vx[None, :]
            state_wz = self._noise_wz + self.control_sequence_wz[None, :]

            # 2-3. Apply constraints via motion model
            t1 = time.monotonic()
            self.motion_model.apply_constraints(state_vx, state_wz, self.model_dt)

            # 4. Rollout trajectories
            t2 = time.monotonic()
            x, y, yaw = self.motion_model.predict(
                state_vx, state_wz, robot_state, self.model_dt)
            t3 = time.monotonic()
            trajectories = {'x': x, 'y': y, 'yaw': yaw}
            state = {'vx': state_vx, 'wz': state_wz}

            # 5. Score with critics
            data['robot_state'] = robot_state
            costs = np.zeros(K)
            critic_mean_costs = {}
            for critic in self.critics:
                if critic.enabled:
                    if do_log:
                        costs_before = costs.copy()
                    critic.score(costs, trajectories, state, data)
                    if do_log:
                        delta = costs - costs_before
                        critic_mean_costs[critic.name] = float(delta.mean())
                    else:
                        critic_mean_costs[critic.name] = 0.0
                else:
                    critic_mean_costs[critic.name] = 0.0
            t4 = time.monotonic()
            self._log_counter += 1

            # 5b. Detect all-failed (deadlock signal)
            all_failed = bool(costs.min() > self.all_failed_cost_threshold)

            # 6. Importance weights (softmin)
            costs_normalized = costs - costs.min()
            weights = np.exp(-costs_normalized / self.temperature)
            weight_sum = weights.sum()
            if weight_sum < 1e-10:
                # Numerical safety: fall back to uniform weights
                weights = np.ones(K) / K
            else:
                weights /= weight_sum

            # 7. Update control sequence (weighted average)
            self.control_sequence_vx = state_vx.T @ weights
            self.control_sequence_wz = state_wz.T @ weights

        # 8. Extract first control
        cmd_vx = float(self.control_sequence_vx[0])
        cmd_wz = float(self.control_sequence_wz[0])

        # Diagnostic logging (throttled)
        if self.logger is not None and self._log_counter % self._log_interval == 0:
            # Count collision trajectories (cost > collision threshold)
            n_collision = int(np.sum(costs > 1e5))
            n_free = K - n_collision
            cost_min = float(costs.min())
            cost_max = float(costs.max())
            cost_mean = float(costs.mean())
            # Check velocity stats from the weighted result
            vx_mean = float(self.control_sequence_vx.mean())
            vx_min_val = float(self.control_sequence_vx.min())
            self.logger.info(
                f'MPPI diag: cmd=({cmd_vx:.3f}, {cmd_wz:.3f}) '
                f'collision={n_collision}/{K} free={n_free} '
                f'cost=[{cost_min:.1f}, {cost_mean:.1f}, {cost_max:.1f}] '
                f'vx_seq=[min={vx_min_val:.3f}, mean={vx_mean:.3f}]')

        # 9. CSV logging — every cycle
        n_collision = int(np.sum(costs > 1e5))
        self._write_csv_row([
            self._log_counter,
            f'{cmd_vx:.3f}', f'{cmd_wz:.3f}',
            f'{robot_state[0]:.2f}', f'{robot_state[1]:.2f}',
            f'{1000*(t4-t0):.1f}',
            n_collision,
            f'{critic_mean_costs.get("CostCritic", 0):.2f}',
            f'{critic_mean_costs.get("PathFollowCritic", 0):.2f}',
            f'{critic_mean_costs.get("PathAlignCritic", 0):.2f}',
            f'{critic_mean_costs.get("PathAngleCritic", 0):.2f}',
        ])

        # 10. Warm-start shift: shift left, repeat last element
        self.control_sequence_vx = np.roll(self.control_sequence_vx, -1)
        self.control_sequence_wz = np.roll(self.control_sequence_wz, -1)
        self.control_sequence_vx[-1] = self.control_sequence_vx[-2]
        self.control_sequence_wz[-1] = self.control_sequence_wz[-2]

        return cmd_vx, cmd_wz, all_failed

    def reset(self):
        """Zero out control sequences. Call when a new path is received."""
        self.control_sequence_vx = np.zeros(self.T)
        self.control_sequence_wz = np.zeros(self.T)
