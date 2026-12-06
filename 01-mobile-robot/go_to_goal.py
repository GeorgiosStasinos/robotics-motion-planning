import numpy as np
import matplotlib.pyplot as plt

# CONSTANT VARIABLES
d = 0.25
r = 0.1
dt = 0.1

# STARTING POINT
first_y = 0
first_x = 0
first_theta = np.pi / 3

# GOAL POINT
goal_x = 5
goal_y = 5

# LIST OF ITEMS
x = [first_theta, first_x, first_y]  # STARTING POINT
all_x_appear = [first_x]  # LIST OF X FOR KINEMATICS
all_y_appear = [first_y]  # LIST OF Y FOR KINEMATICS
all_theta_appear = [first_theta]  # LIST OF THETA FOR KINEMATICS


def diffkin(x1, ul, ur):
    u = np.array([ul, ur])
    U = u.reshape(2, 1)
    R = np.array([[-r / (2 * d), r / (2 * d)],
                  [(r / 2) * np.cos(x1[0]), (r / 2) * np.cos(x1[0])],
                  [(r / 2) * np.sin(x1[0]), (r / 2) * np.sin(x1[0])]])
    return R @ u


def get_control_input(x, goal_x, goal_y):
    dx = goal_x - x[1]  # FIND DISTANCE ON X
    dy = goal_y - x[2]  # FIND DISTANCE ON Y

    theta_goal = np.arctan2(dy, dx)  # FIND ANGLE

    d_theta = theta_goal - x[0]  # DIFFERENCE BETWEEN THETA
    d_theta = (d_theta + np.pi) % (2 * np.pi) - np.pi  # MAKE SURE ITS WITHIN [-π,π]

    distance_to_goal = np.sqrt(dx ** 2 + dy ** 2)  # DISTANCE

    v = min(0.5, distance_to_goal / dt)  # GET VELOCITY BUT <0.5
    v_x = v * np.cos(d_theta)
    v_y = v * np.sin(d_theta)

    # FIND UR AND UL BASED ON V
    ul = (2 / r) * (v_x - (d / 2) * v_y)
    ur = (2 / r) * (v_x + (d / 2) * v_y)

    return ul, ur


# Run until the robot reaches the goal
reached_goal = False
while not reached_goal:
    Ul, Ur = get_control_input(x, goal_x, goal_y)
    x_dot = diffkin(x, Ul, Ur)
    x[1] = x[1] + x_dot[1] * dt
    all_x_appear.append(x[1])
    x[2] = x[2] + x_dot[2] * dt
    all_y_appear.append(x[2])
    x[0] = x[0] + x_dot[0] * dt
    all_theta_appear.append(x[0])

    #  YOU HIT GOAL POINT
    if np.sqrt((x[1] - goal_x) ** 2 + (x[2] - goal_y) ** 2) < 0.1:
        reached_goal = True

plt.figure()
plt.title("With Kinematics")
plt.scatter(all_x_appear, all_y_appear, s=1)
plt.scatter(goal_x, goal_y, color='red', marker='o', label='Goal')
plt.legend()
plt.grid()
plt.show()
