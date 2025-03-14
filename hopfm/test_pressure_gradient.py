import numpy as np
import taichi as ti
from mgpcg import *
from mac_field import *

random_seed = 0

ti.init(arch=ti.gpu, random_seed=random_seed)

# parameters
itrs = 100
lr = 0.01
dim = 2
res = [8, 8]
boundary_types = ti.Matrix([[2, 2], [2, 2]], ti.i32)


# mgpcg solver
grad_solver = MGPCG_2_grad(boundary_types=boundary_types, N=res, base_level=3)
solver = MGPCG_2(boundary_types=boundary_types, N=res, base_level=3)

# tensor
mac_u0 = MacField(dim, res, float, float, if_grad=False)
mac_u_prime = MacField(dim, res, float, float, if_grad=True)
mac_u = MacField(dim, res, float, float, if_grad=True)
loss = ti.field(dtype=ti.f32, shape=(), needs_grad=True)


@ti.kernel
def init(u_x: ti.template(), u_y: ti.template()):
    for i, j in u_x:
        u_x[i, j] = ti.random() * 10 - 5
    for i, j in u_y:
        u_y[i, j] = ti.random() * 10 - 5


@ti.kernel
def compute_loss(u_x: ti.template(), u_y: ti.template()):
    for i, j in u_x:
        loss[None] += (u_x[i, j] - mac_u0.data[0][i, j]) ** 2

    for i, j in u_y:
        loss[None] += (u_y[i, j] - mac_u0.data[1][i, j]) ** 2


@ti.ad.grad_replaced
def forward():
    copy_to(mac_u.data[0], mac_u_prime.data[0])
    copy_to(mac_u.data[1], mac_u_prime.data[1])
    solver.Poisson(mac_u_prime.data[0], mac_u_prime.data[1])
    compute_loss(mac_u_prime.data[0], mac_u_prime.data[1])


@ti.ad.grad_for(forward)
def backward():
    compute_loss.grad(mac_u_prime.data[0], mac_u_prime.data[1])
    grad_solver.Poisson_grad(mac_u_prime.data[0], mac_u_prime.data[1], mac_u.data[0], mac_u.data[1])


@ti.kernel
def gradient_descent(u: ti.template(), lr: float):
    for i, j in u:
        u[i, j] -= lr * u.grad[i, j]


def draw_loss(loss_record):
    import matplotlib.pyplot as plt

    plt.plot(loss_record)
    plt.show()


# solve pressure gradient
init(mac_u.data[0], mac_u.data[1])
init(mac_u0.data[0], mac_u0.data[1])

loss_record = []
for i in range(itrs):

    # forward
    with ti.ad.Tape(loss):
        forward()

    # gradient descent
    gradient_descent(mac_u.data[0], lr=lr)
    gradient_descent(mac_u.data[1], lr=lr)

    loss_record.append(loss[None])
    print(f"Iter {i}, loss={loss[None]}")

draw_loss(loss_record)
