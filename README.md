# Robotics I — Kinematics & Motion Planning

Two projects from the Robotic Systems I course at the University of Patras: mobile robot motion planning and seven-axis manipulator pose tracking.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243) ![Pinocchio](https://img.shields.io/badge/Pinocchio-Rigid%20Body%20Dynamics-555555)

## Projects

| Project | Methods |
| --- | --- |
| [01 · Mobile Robot & RRT](01-mobile-robot/) | Differential-drive kinematics, numerical integration, goal tracking, random-tree exploration |
| [02 · Franka Panda Pose Control](02-franka-panda/) | 7-DoF dynamics, independent translation/orientation PID, Jacobian-transpose torque control, null-space regularization |

## Simulation highlights

<p align="center">
  <img src="01-mobile-robot/results/rrt_success.png" alt="Original RRT exploration example" width="43%" />
  <img src="02-franka-panda/results/robot_motion.png" alt="Reconstructed Panda controller link-center visualization" width="49%" />
</p>
<p align="center"><sub>Left: original mobile-robot coursework figure. Right: new Panda simulation, NumPy reference backend.</sub></p>

The reconstructed Panda controller was evaluated on four smooth pose profiles at a 1 ms timestep. All four reference runs respected the numerical position, velocity and torque limits. See the [tracking errors](02-franka-panda/results/tracking_errors.png), [metrics](02-franka-panda/results/metrics.csv) and [technical documentation](02-franka-panda/).

## Quick start

Use Python 3.11 in a virtual environment. From the repository root:

```bash
python -m pip install -r requirements.txt
python 01-mobile-robot/go_to_goal.py
python 02-franka-panda/evaluate.py --backend numpy
```

For the assignment's Pinocchio backend:

```bash
python -m pip install -r requirements-pinocchio.txt
python 02-franka-panda/evaluate.py --backend pinocchio
```

## Provenance and scope

**Georgios Stasinos — Robotic Systems I coursework.** Assignment 01 preserves the original student code and figures, including known limitations. Assignment 02 is a later AI-assisted reconstruction based on the 2024 assignment specification, the original report and model parameters; it is not the recovered original submission. The committed numerical results were produced with the NumPy reference backend. Pinocchio execution has not yet been verified locally.

[Source and validation notes](docs/source-notes.md) · [Tests](tests/)
