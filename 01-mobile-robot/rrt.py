import numpy as np
import matplotlib.pyplot as plt

x_init = np.zeros((2, 1))  # STARTING POINT (0,0)
x_goal = np.array([[4., 4.]]).T  # GOAL POINT (4, 4)

# obstacle_center = np.array([[1.5], [1.5]])  # CENTER OF CIRCLE OBSTACLE
# obstacle_radius = 1.0  # RADIUS OF CIRCLE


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
    # CHECK IF POINT IS IN OBSTACLE
    # if np.linalg.norm(x - obstacle_center) < obstacle_radius:
    # return False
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


valid, tree = RRT(x_init, x_goal, 2000)
print(valid, len(tree))

# VISUALIZE
fig = plt.figure()
ax = fig.add_subplot(111)

for s in tree:
    ax.plot(s[0], s[1], '.', zorder=2)
    for c in tree[s]:
        ax.plot([s[0], c[0]], [s[1], c[1]], zorder=1)

# VISUALIZE OBSTACLE
# obstacle_circle = plt.Circle((obstacle_center[0], obstacle_center[1]), obstacle_radius, color='gray', zorder=0)
# ax.add_artist(obstacle_circle)

# VISUALIZE INITIAL POINT WITH GREEN X
ax.plot(x_init[0], x_init[1], 'X', color='green', markersize=7, label='Initial')

# VISUALIZE GOAL POINT WITH RED X
ax.plot(x_goal[0], x_goal[1], 'X', color='red', markersize=7, label='Goal')

plt.ylim(-5., 5.)
plt.xlim(-5., 5.)
plt.show()
