# 01 · Differential-Drive Robot Modeling & RRT

This assignment explores planar mobile-robot kinematics, numerical integration, random-tree exploration and wheel-speed-based goal tracking.

## Implementations

| File | Purpose |
| --- | --- |
| [`differential_drive_modeling.py`](differential_drive_modeling.py) | Compare a forward Euler update with the original attempted fourth-order Runge–Kutta implementation. |
| [`go_to_goal.py`](go_to_goal.py) | Drive from an initial heading of π/3 toward (5, 5) using wheel-speed commands. |
| [`rrt.py`](rrt.py) | Sample a 2D workspace, extend a nearest-node tree and test proximity to the goal. |
| [`rrt_path_following_experiment.py`](rrt_path_following_experiment.py) | Experimental integration of random-tree expansion and differential-drive motion. |

The robot uses wheel radius 0.1, half-track parameter 0.25 and integration timestep 0.1. The source stores the state in the order `[heading, x, y]`. The modeling script uses 10,000 random wheel-speed samples between 0 and 0.5. The RRT samples the square [-5, 5] × [-5, 5], extends by at most 0.2 per iteration and considers a node within 0.1 of (4, 4) a success.

## Run

After installing the root `requirements.txt`, run from the repository root:

```bash
python 01-mobile-robot/differential_drive_modeling.py
python 01-mobile-robot/go_to_goal.py
python 01-mobile-robot/rrt.py
```

The scripts open Matplotlib windows. Random sampling is unseeded in the original code, so results vary. The combined experiment can run for a long time or fail to converge; run separately and interrupt if needed.

## Original results

<p align="center">
  <img src="results/rrt_success.png" alt="Successful RRT example" width="47%" />
  <img src="results/rrt_failure.png" alt="Unsuccessful RRT example" width="47%" />
</p>
<p align="center"><sub>Successful and unsuccessful RRT examples from the original report.</sub></p>

<p align="center">
  <img src="results/goal_tracking_success.png" alt="Successful goal approach" width="47%" />
  <img src="results/goal_tracking_loop.png" alt="Goal approach with oscillatory loop" width="47%" />
</p>
<p align="center"><sub>Goal tracking examples: convergence and looping near the goal.</sub></p>

Additional figures: [integration comparison](results/integration_comparison.png), [heading-error example](results/goal_tracking_heading_error.png), [unsuccessful combined RRT experiment](results/combined_rrt_failure.png).

## Limitations

- The original Runge–Kutta routine uses position increments in intermediate heading expressions rather than evaluating the full state derivative at each stage; it is not a verified RK4 implementation. Euler plot coordinates are formatted as strings, which may affect the plot axes.
- The standalone RRT expands a tree but does not extract a start-to-goal path. Optional circular-obstacle checks are commented out; this is not a collision-avoidance planner.
- The combined experiment uses only ten RRT iterations, iterates over tree edges rather than an extracted route, and constructs some states inconsistently with the heading-first convention. Its goal-tracking loop has no iteration cap.
- The original report records circling, abrupt changes of direction, failed tracking and expensive per-point plotting. These limitations remain in the preserved source.

The files have been renamed for clarity without changing their contents. The report figures are original examples, not newly generated validation results.
