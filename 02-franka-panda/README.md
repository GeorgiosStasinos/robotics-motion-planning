# 02 · Franka Panda Task-Space Control

A seven-degree-of-freedom manipulator simulation with separate translation and orientation feedback, wrench-to-torque mapping and a redundant-joint posture controller.

**Implementation status:** later AI-assisted reconstruction of Homework II (April 2024); the original student controller source was not recovered. The figures and metrics below are newly generated results from the NumPy reference backend, not results from the original submission or a verified Pinocchio run.

<p align="center">
  <img src="results/robot_motion.png" alt="Panda link-center model during combined motion" width="55%" />
</p>

## Implementation

| File | Purpose |
| --- | --- |
| [`model.py`](model.py) | Mesh-free URDF generator, `load_franka()`, Pinocchio and NumPy dynamics backends |
| [`controller.py`](controller.py) | `step_world()`, joint limits, separate PID channels and null-space torque |
| [`profiles.py`](profiles.py) | Four smooth Cartesian pose profiles and desired twists |
| [`evaluate.py`](evaluate.py) | Simulation, CSV telemetry, error metrics and Matplotlib figures |
| [`model/panda_coursework.urdf`](model/panda_coursework.urdf) | Self-contained dynamics-only model constructed from supplied numerical parameters |

## 1. Modeling and simulation

The primary backend uses Pinocchio to load the fixed-base, seven-revolute-joint model, evaluate forward kinematics and compute joint acceleration through the articulated-body algorithm. The gripper is fixed. The model includes the `panda_ee` frame. The forward dynamics are

$$M(q)\dot v + h(q,v) + Dv = \tau,$$

where $h$ contains Coriolis/centrifugal and gravity terms and $D$ represents the joint damping specified by the course URDF. Damping is applied explicitly before forward dynamics. A semi-implicit Euler step first updates velocity, then calls `pin.integrate(model, q, dt * v_next)` in the primary backend. Torque and velocity are clipped to their URDF bounds; positions are projected onto the joint interval and outward velocity is removed at a bound. This is a simple numerical joint stop, not an impact/contact model.

A deterministic home configuration `[0, -0.5, 0, -2.0, 0, 1.6, 0.7]` (rad) avoids random initial singularities and makes the runs comparable. Initial velocity is zero. The Matplotlib link-center view is intentionally mesh-free.

The independent NumPy reference computes rigid-body mass matrices from translational and rotational COM Jacobians, with fixed-body inertia merged into its moving parent. It obtains bias forces by projecting world-frame Newton–Euler inertial forces into joint space. All joints are bounded revolute coordinates, so its integration reduces to addition. This backend is a verification aid; it does not replace the required Pinocchio implementation for assessing the original homework.

## 2. Task-space controller

For current pose $(p,R)$ and reference $(p_d,R_d)$, the independent errors are

$$e_p=p_d-p,\qquad e_R=\operatorname{Log}(R_dR^T)^\vee.$$

The Jacobian uses world-aligned axes centered at the end-effector origin (`LOCAL_WORLD_ALIGNED`), with linear rows first and angular rows second. The stacked error is `[e_p, e_R]` to match this convention, rather than the angular-first notation of the assignment handout. The derivative feedback uses desired minus actual twist, an approximation to the orientation-log derivative for small errors.

$$w=K_pe+K_i\int e\,dt+K_d(V_d-Jv),$$

$$\tau=g(q)+J^T w+(I-J^+J)\,[k_q(q_0-q)-d_qv].$$

Gravity compensation prevents the task PID from having to support the nominal weight. The Jacobian transpose maps a wrench at the end-effector to joint torques through virtual work. The pseudoinverse projector regularizes the redundant posture around the initial configuration; it is a **kinematic** null-space projector, not a dynamically consistent operational-space projector. Integral values are bounded and the integral is frozen if a commanded joint torque saturates.

| Channel | Kp | Ki | Kd |
| --- | ---: | ---: | ---: |
| Translation (each axis) | 300 | 12 | 65 |
| Orientation (each axis) | 45 | 2 | 15 |

Posture stiffness: 8 Nm/rad; posture damping: 3 Nm·s/rad. Integral limits: 0.15 m·s and 0.3 rad·s per axis. The positive diagonal gains are manually selected for the simplified model and modest motions; they are not derived from an optimization or a formal stability proof.

## 3. Evaluation

Each test starts from the same home configuration and runs for 6 s at **dt = 0.001 s**: 4 s of motion followed by 2 s of settling. A quintic time scaling yields zero initial and final reference velocities.

| Profile | Position reference | Orientation reference |
| --- | --- | --- |
| Translation | Displacement (-6, 6, 5) cm | Fixed |
| Circle | Radius 4.5 cm, YZ plane | Fixed |
| Orientation | Fixed | 0.35 rad about world Y |
| Combined | Displacement (-5.5, -5.5, 3.5) cm | -0.30 rad about world axis (1, 0, 1)/sqrt(2) |

![Actual and desired end-effector paths](results/trajectory_comparison.png)

### Measured results — NumPy reference backend

| Profile | Position RMS (mm) | Orientation RMS (deg) | Final position error (mm) | Final orientation error (deg) |
| --- | ---: | ---: | ---: | ---: |
| Translation | 0.949 | 0.078 | 0.084 | 0.010 |
| Circle | 7.011 | 0.554 | 0.049 | 0.009 |
| Orientation | 2.228 | 0.303 | 0.303 | 0.040 |
| Combined | 0.685 | 0.132 | 0.052 | 0.012 |

![Position and orientation error histories](results/tracking_errors.png)

RMS is the root mean square of the norm of the error vector over all 6,001 samples per profile, including the settling period. The circle has the highest transient error; acceleration and changing direction make it more demanding than the straight path. The orientation-only test shows small translation drift, reflecting dynamic coupling despite separate feedback channels. All four runs finished with finite states, no joint-limit violations and no commanded torque saturation. This is not a general stability guarantee or hardware validation.

See the [full metrics](results/metrics.csv), [run metadata](results/run_info.json) and recorded trajectories: [translation](results/translation.csv), [circle](results/circle.csv), [orientation](results/orientation.csv), [combined](results/combined.csv). CSV telemetry is decimated to 100 Hz for repository size; metrics use the full 1 kHz trajectories.

## Run locally

From the repository root, with Python 3.11:

```bash
# Primary assignment implementation (Pinocchio)
python -m pip install -r requirements-pinocchio.txt
python 02-franka-panda/evaluate.py --backend pinocchio

# Independent NumPy reference (also works without Pinocchio)
python -m pip install -r requirements.txt
python 02-franka-panda/evaluate.py --backend numpy
```

Results are written to `02-franka-panda/runs/<backend>/`, keeping the committed reference results unchanged. Use `--profile circle` to run a single case or `--output path/to/results` for a different directory. To use the original locally held course model rather than the included dynamics-only model, pass `--urdf path/to/robot/franka.urdf`; no mesh files are required for these numerical simulations. To regenerate the included mesh-free model, run `python 02-franka-panda/model.py`.

## Validation and limitations

- Seven local tests passed: finite-difference Jacobian, mass/gravity consistency, Coriolis energy identity, joint stops, profile/twist consistency, null-space projection and model regeneration. The optional direct comparison with Pinocchio was skipped because the library was unavailable locally. GitHub Actions includes a separate Pinocchio check; its result must be verified on GitHub.
- The original course model uses simplified inertial parameters; it is not a calibrated physical Panda model. There is no collision checking, motor model, contact dynamics or self-collision avoidance. The code is for offline simulation only.
- The independently reconstructed URDF retains numerical geometry, masses, inertia and limits but omits all original visual/collision meshes. MeshCat is not required: Matplotlib provides the visualization. The optional task-space inertia and QP bonus exercises are not implemented.
- The original report described hand-tuned PID with limited accuracy and four endpoint moves, but no recoverable controller source or numeric results. These new continuous profiles and results are not attributed to the 2024 submission.

**References:** Robotic Systems I, Homework II, University of Patras, 22 April 2024 (assignment and local model supplied by the student); [Pinocchio documentation](https://gepettoweb.laas.fr/doc/stack-of-tasks/pinocchio/master/doxygen-html/namespacepinocchio.html).
