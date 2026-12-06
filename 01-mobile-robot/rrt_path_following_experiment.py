import numpy as np
import matplotlib.pyplot as plt

x_init = np.zeros((2, 1))  # STARTING POINT (0,0)
x_goal = np.array([[4., 4.]]).T  # GOAL POINT (4, 4)


def diffkin(x1, ul, ur):
    u = np.array([ul, ur])
    R = np.array([[-r / (2 * d), r / (2 * d)],
                  [(r / 2) * np.cos(x1[0]), (r / 2) * np.cos(x1[0])],
                  [(r / 2) * np.sin(x1[0]), (r / 2) * np.sin(x1[0])]])
    return R @ u


def get_control_input(x, goal_x, goal_y):
    dx = goal_x - x[1]  # FIND DISTANCE ON X
    dy = goal_y - x[2]  # FIND DISTANCE ON Y

    theta_goal = np.arctan2(dy, dx)  # FIND ANGLE

    d_theta = theta_goal - x[0]  # DIFFERENCE BETWEEN THETA

    distance_to_goal = np.sqrt(dx ** 2 + dy ** 2)  # DISTANCE

    v = min(0.5, distance_to_goal / dt)  # GET VELOCITY BUT <0.5
    v_x = v * np.cos(d_theta)
    v_y = v * np.sin(d_theta)

    # FIND UR AND UL BASED ON V
    ul = (2 / r) * (v_x - (d / 2) * v_y)
    ur = (2 / r) * (v_x + (d / 2) * v_y)

    return ul, ur


def state_to_tuple(xx):
    return tuple(xx.flatten())


def tuple_to_state(t):
    return np.array(t).reshape((-1, 1))


def sample_state():
    return np.random.rand(2, 1) * 10. - 5.  # CREATES RANDOM POINT IN [-5., 5.]


def nearest(x, tree):
    dist = np.inf
    near = None
    for t in tree:  # FOR EACH NODE
        s = tuple_to_state(t)  # MAKE STATE
        d = np.linalg.norm(s - x)  # FIND DISTANCE

        # SIMPLE CHECK WITH DISTANCE IS LOWER
        if d < dist:
            dist = d
            near = s
    return near


def connect(x_start, x_target):
    max_dist = 0.2
    direction = x_target - x_start  # FIND VECTOR
    distance = np.linalg.norm(direction)  # FIND DISTANCE

    # CHECK FOR DISTANCE AND CALCULATE NEW_POINT IF AVAILABLE
    if distance > max_dist:
        direction = direction / distance
        new_point = x_start + max_dist * direction
        return new_point
    else:
        return x_target


def valid_state(x):
    # CHECK IF POINT IS OUT OF [-5., 5.]
    if (np.abs(x) > 5.).any():
        return False
    return True


def RRT(x_start, x_goal, max_iters=1000):
    tree = {}
    tree[state_to_tuple(x_start)] = []

    for i in range(max_iters):
        x_sample = sample_state()
        x_nearest = nearest(x_sample, tree)

        # IF YOU CANT FIND NEAR THEN GO NEXT
        if x_nearest is None:
            continue
        x_new = connect(x_nearest, x_sample)

        # CHECK IF POINT IS VALID
        if not valid_state(x_new):
            continue

        # ADD NODE TO TREE
        tree[state_to_tuple(x_new)] = []
        tree[state_to_tuple(x_nearest)].append(x_new.flatten())

        # CHECK IF STATE IS CLOSE ENOUGH TO X GOAL
        if np.linalg.norm(x_goal - x_new) < 0.1:
            return True, tree

    return False, tree


def from_node_to_node(x,goal_x,goal_y):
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
    return None


valid, tree = RRT(x_init, x_goal, 10)
print(valid, len(tree))

# CONSTANT VARIABLES
d = 0.25
r = 0.1
dt = 0.1

# STARTING POINT

first_theta = 0

# GOAL POINT
goal_x = 5
goal_y = 5

# LIST OF ITEMS
x = [first_theta, x_init[0], x_init[1]]  # STARTING POINT
all_x_appear = [x_init[0]]  # LIST OF X FOR KINEMATICS
all_y_appear = [x_init[1]]  # LIST OF Y FOR KINEMATICS
all_theta_appear = [first_theta]  # LIST OF THETA FOR KINEMATICS

# VISUALIZE
fig = plt.figure()
ax = fig.add_subplot(111)

for s in tree:
    ax.plot(s[0], s[1], '.', zorder=2)
    for c in tree[s]:
        point = [s[0], c[0], all_theta_appear[-1]]
        from_node_to_node(point, s[0], s[1])  # This should add more points on trajectory from node to node

# VISUALIZE INITIAL POINT WITH GREEN X
ax.plot(x_init[0], x_init[1], 'X', color='green', markersize=7, label='Initial')

# VISUALIZE GOAL POINT WITH RED X
ax.plot(x_goal[0], x_goal[1], 'X', color='red', markersize=7, label='Goal')

print(int(len(all_y_appear)))
for i in range(int(len(all_y_appear))):
    plt.scatter(all_x_appear[i], all_y_appear[i], s=2, color='black') #IT GOES TERRIBLE AND TAKES A LOT OF TIME
    print(i)

plt.ylim(-5., 5.)
plt.xlim(-5., 5.)
plt.show()
