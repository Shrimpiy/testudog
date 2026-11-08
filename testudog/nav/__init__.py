"""Navigation layer (design Stage 5): picks a path around what the dog cannot cross
and drives the frozen locomotion policy with its velocity command.

Numpy only, so it can run on the robot. ``costmap`` turns an elevation grid into a
traversability cost, ``planner`` finds a path on it (A*), ``follower`` turns the
path into (forward speed, yaw rate) commands, and ``controller.NavController`` ties
them together. The simulation test is ``testudog.rl.mjlab.nav_course``.
"""
