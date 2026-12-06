import numpy as np
import matplotlib.pyplot as plt
import random

# CONSTANT VARIABLES
d = 0.25
r = 0.1
dt = 0.1

# STARTING POINT
first_y = 0
first_x = 0
first_theta = np.pi / 6

# LIST OF ITEMS
x = [first_theta, first_x, first_y]  # STARTING POINT
all_x_appear = [first_x]  # LIST OF X FOR KINEMATICS
all_y_appear = [first_y]  # LIST OF Y FOR KINEMATICS
all_theta_appear = [first_theta]  # LIST OF THETA FOR KINEMATICS

all_x_new = [first_x]  # LIST OF X FOR RUNGE-KUTTA
all_y_new = [first_y]  # LIST OF Y FOR RUNGE-KUTTA
all_theta_new = [first_theta]  # LIST OF THETA FOR RUNGE-KUTTA


def diffkin(x1, ul, ur):
    u = np.array([ul, ur])
    U = u.reshape(2, 1)
    R = np.array([[-r / (2 * d), r / (2 * d)],
                  [(r / 2) * np.cos(x1[0]), (r / 2) * np.cos(x1[0])],
                  [(r / 2) * np.sin(x1[0]), (r / 2) * np.sin(x1[0])]])
    return R @ u


def RungeKutta(Ul, Ur, theta, theta_dot):
    v = ((Ur + Ul) * r) / 2
    k1_x = v * np.cos(theta) * dt
    k1_y = v * np.sin(theta) * dt

    k2_x = v * np.cos(theta + 0.5 * k1_x) * dt
    k2_y = v * np.sin(theta + 0.5 * k1_y) * dt

    k3_x = v * np.cos(theta + 0.5 * k2_x) * dt
    k3_y = v * np.sin(theta + 0.5 * k2_y) * dt

    k4_x = v * np.cos(theta + k3_x) * dt
    k4_y = v * np.sin(theta + k3_y) * dt

    all_x_new.append(all_x_new[-1] + (1 / 6) * (k1_x + 2 * k2_x + 2 * k3_x + k4_x))
    all_y_new.append(all_y_new[-1] + (1 / 6) * (k1_y + 2 * k2_y + 2 * k3_y + k4_y))
    all_theta_new.append(theta + (1 / 6) * (theta_dot + 2 * theta_dot + 2 * theta_dot + theta_dot) * dt)
    return


i = 0
while i in range(10000):  # 10000 STEPS
    Ul = random.uniform(0.0, 0.5)  # RANDOM UL BETWEEN 0.0 AND 0.5
    Ur = random.uniform(0.0, 0.5)  # RANDOM UR BETWEEN 0.0 AND 0.5
    x_dot = diffkin(x, Ul, Ur)
    x[1] = x[1] + x_dot[1] * dt
    all_x_appear.append("{:2.4f}".format(x[1]))
    x[2] = x[2] + x_dot[2] * dt
    all_y_appear.append("{:2.4f}".format(x[2]))
    x[0] = x[0] + x_dot[0] * dt
    all_theta_appear.append("{:2.4f}".format(x[0]))
    RungeKutta(Ul, Ur, all_theta_new[-1], x_dot[0])
    i = i + 1

plt.figure()
plt.subplot(1, 2, 1)
plt.title("With kinematics\nTheta end: " + str(all_theta_appear[-1]))
plt.scatter(all_x_appear, all_y_appear, s=1)
plt.grid()
plt.subplot(1, 2, 2)
plt.title("With Runge Kutta\nTheta end: %.5f" % all_theta_new[-1])
plt.scatter(all_x_new, all_y_new, s=1)
plt.grid()
plt.show()
