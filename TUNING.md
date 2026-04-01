# MPPI Controller Tuning Document

Living document tracking all tuning learnings for the Surat MMR robot's MPPI controller.

---

## Current Parameter Summary

| Parameter | Value | Phase | Notes |
|-----------|-------|-------|-------|
| batch_size | 300 | 2c | Was 500. 40% CPU reduction |
| time_steps | 20 | 1 | Was 40 |
| model_dt | 0.16 | 1 | Was 0.08. Maintains 3.2s horizon |
| temperature | 0.35 | 2d | Was 0.3. Smoother selection at K=300 |
| iteration_count | 2 | 2d | Was 1. Second pass refines mean |
| control_hz | 20.0 | 2c | Was 30. Reduces CPU 33% |
| vx_max | 1.0 | 2 | Full speed |
| vx_min | 0.0 | - | No reverse |
| wz_max | 1.5 | - | |
| ax_max | 1.0 | 2c | Was 0.8. Faster ramp-up |
| ax_min | -1.0 | 2c | Was -0.8. Firm braking |
| az_max | 1.2 | 4 | Was 2.0. Limits angular jerk |
| vx_std | 0.5 | 2c | Was 0.3. Root fix for slow speed |
| wz_std | 0.4 | 4 | Was 0.7. Tighter angular sampling |
| wz_ema_alpha | 0.3 | 4 | EMA filter on cmd_wz output |

### Active Critics

| Critic | Weight | Notes |
|--------|--------|-------|
| CostCritic | 10.0 | Obstacle repulsion. collision_cost=1e6 |
| PathFollowCritic | 10.0 | Primary speed driver. offset_from_furthest=18 |
| PathAlignCritic | 3.0 | Lateral path tracking. Auto-disables when path blocked |
| PathAngleCritic | 2.0 | Heading alignment. Dead zone +/-29 deg |
| SmoothnessCritic | 5.0 | Phase 4: penalises angular velocity jerk |

### Disabled Critics

| Critic | Reason |
|--------|--------|
| ConstraintCritic | Produces 0 cost -- motion model already clamps |
| PreferForwardCritic | Produces 0 cost with vx_min=0.0 |
| VelocityDeadbandCritic | Not needed -- works in hardware without it |

---

## Tuning History

### Phase 1: Horizon Reduction
- Reduced time_steps 40 -> 20, model_dt 0.08 -> 0.16
- Maintained 3.2s horizon, faster computation

### Phase 2a-2d: CPU Optimization + Speed Fix
- Batch size 500 -> 300 (40% CPU reduction)
- Temperature 0.3 -> 0.35 (smoother at lower K)
- control_hz 30 -> 20 (33% CPU reduction)
- vx_std 0.3 -> 0.5 (ROOT FIX for slow speed -- ~0.5x vx_max)
- wz_std 0.4 -> 0.7 (matched with vx_std increase)
- iteration_count 1 -> 2 (refine around improved mean)
- Visualization disabled to save CPU

### Phase 3: Critic Tuning
- CostCritic weight 6.0 -> 10.0
- PathFollowCritic weight 6.0 -> 10.0 (primary speed driver)
- PathAlignCritic weight 4.0 -> 3.0 (reduce to not fight speed)
- Disabled ConstraintCritic, PreferForwardCritic (zero-cost)

### Phase 4: Angular Oscillation Fix (current)
**Problem:** Robot exhibited noticeable left-right oscillatory motion during path following on hardware. Path tracking and obstacle avoidance were fine -- the issue was purely smoothness.

**Root causes identified:**
1. No smoothness cost -- optimizer had no incentive to prefer smooth steering over jerky steering. Two trajectories reaching the same point but one via smooth arc and the other via left-right wobble scored identically.
2. wz_std=0.7 was 47% of wz_max=1.5 -- very noisy angular samples created jerky weighted averages.
3. az_max=2.0 allowed angular velocity to change by 0.32 rad/s per timestep -- rapid direction reversals.
4. No output filtering -- raw cmd_wz went straight to motors.

**Fixes applied (three complementary layers):**

1. **SmoothnessCritic (weight=5.0)** -- Penalises mean |delta_wz| between consecutive timesteps. This is the core fix. Forces the optimizer to prefer smooth steering trajectories. Based on the Smooth MPPI (SMPPI) concept of penalizing control derivatives.

2. **Parameter tuning:**
   - wz_std: 0.7 -> 0.4 (27% of wz_max, still covers +/-0.8 rad/s at 2-sigma)
   - az_max: 2.0 -> 1.2 (per-step angular change limited to 0.19 rad/s, was 0.32)

3. **EMA filter on cmd_wz output (alpha=0.3):** Output is 30% new + 70% previous. Time constant ~0.17s at 20Hz. Acts as safety net for residual high-frequency noise. Only applied to tracking commands, NOT stop/brake commands.

**Hardware tuning strategy:**
- Test SmoothnessCritic alone first -- if oscillation reduced, the critic works
- Increase weight to 8.0 if still wobbly, decrease to 3.0 if turns become sluggish
- wz_ema_alpha: try 0.5 (lighter) if robot feels laggy, 0.2 (heavier) if still wobbly
- If az_max=1.2 is too tight for sharp corners, try 1.5 as compromise

---

## Key Learnings

1. **vx_std must be ~50% of vx_max** for the robot to reach full speed. Lower values cause the weighted average to collapse toward zero.

2. **wz_std should be ~25-30% of wz_max** for smooth steering. Higher values (like 47%) create oscillatory weighted averages even with proper critics.

3. **PathAlignCritic can cause oscillation** if it fights PathFollowCritic. Nav2 docs confirm: increasing offset_from_furthest or reducing weight helps. Current weight=3.0 is balanced.

4. **Output filtering (EMA) is essential** for real hardware. Simulation may mask oscillation. The optimizer produces discrete weighted averages that inherently have some high-frequency content.

5. **Angular acceleration limit (az_max) is the most direct physical constraint** for oscillation. Lower values physically prevent rapid direction reversals in sampled trajectories.

6. **Three-layer defense against oscillation:**
   - Layer 1 (optimizer): SmoothnessCritic biases toward smooth trajectories
   - Layer 2 (sampling): Tight wz_std + low az_max reduces jerky samples
   - Layer 3 (output): EMA filter suppresses residual noise

7. **VelocityDeadbandCritic not needed** on this hardware -- robot works without it.

---

## Tuning Knobs Quick Reference

**Robot too slow:** Increase vx_std (try 0.6), increase PathFollowCritic weight, decrease PathAlignCritic weight

**Robot oscillates left-right:** Increase SmoothnessCritic weight, reduce wz_std, reduce az_max, reduce wz_ema_alpha

**Robot too sluggish in turns:** Reduce SmoothnessCritic weight, increase az_max, increase wz_ema_alpha toward 1.0

**Robot hits obstacles:** Increase CostCritic weight, increase inflation_radius, reduce near_goal_distance

**Robot can't navigate tight spaces:** Reduce inflation_radius, reduce CostCritic weight slightly

**Robot stops too far from goal:** Reduce goal_tolerance, reduce PathAngleCritic threshold_to_consider
