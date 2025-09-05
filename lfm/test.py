# import numpy as np
# import math
# import matplotlib.pyplot as plt
# import pandas as pd


# # -------------------------
# # Midpoint (RK2) and RK4
# # -------------------------
# def midpoint_step(f, t, y, dt):
#     k1 = f(t, y)
#     k2 = f(t + dt / 2, y + dt / 2 * k1)
#     return y + dt * k2


# def rk4_step(f, t, y, dt):
#     k1 = f(t, y)
#     k2 = f(t + dt / 2, y + dt / 2 * k1)
#     k3 = f(t + dt / 2, y + dt / 2 * k2)
#     k4 = f(t + dt, y + dt * k3)
#     return y + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6


# def leapfrog_step(f, t, y, dt, y_prev):
#     if y_prev is None:
#         # First step: use Euler method to get y_prev
#         y_prev = y - dt * f(t, y)
#     # Leapfrog step
#     y_next = y_prev + 2 * dt * f(t, y)
#     return y_next


# # -------------------------
# # Test ODE: y' = -y, y(0)=1
# # Exact solution: y(t) = exp(-t)
# # -------------------------
# def f(t, y):
#     return -y


# y0 = 1.0
# T = 1.0

# # dt values: 0.5, 0.25, ..., 1/256
# dt_list = np.array([2 ** (-k) for k in range(1, 9)])

# errors_midpoint = []
# errors_rk4 = []
# errors_leapfrog = []
# steps_record = []

# for dt in dt_list:
#     n_steps = int(round(T / dt))
#     steps_record.append(n_steps)

#     # Midpoint
#     y = y0
#     t = 0.0
#     for i in range(n_steps):
#         y = midpoint_step(f, t, y, dt)
#         t += dt
#     err_mid = abs(y - math.exp(-T))
#     errors_midpoint.append(err_mid)

#     # RK4
#     y = y0
#     t = 0.0
#     for i in range(n_steps):
#         y = rk4_step(f, t, y, dt)
#         t += dt
#     err_rk4 = abs(y - math.exp(-T))
#     errors_rk4.append(err_rk4)

#     # Leapfrog
#     y = y0
#     t = 0.0
#     y_prev = None
#     for i in range(n_steps):
#         y_next = leapfrog_step(f, t, y, dt, y_prev)
#         y_prev = y
#         y = y_next
#         t += dt
#     err_leapfrog = abs(y - math.exp(-T))
#     errors_leapfrog.append(err_leapfrog)

# print(errors_midpoint)
# print(errors_rk4)
# print(errors_leapfrog)
A = [1, 2, 3, 4, 5]
print(A.index(3))
