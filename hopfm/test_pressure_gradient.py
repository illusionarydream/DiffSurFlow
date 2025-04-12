import numpy as np
import taichi as ti
from mgpcg import *
from mac_field import *
from mac_boundary import *
from taichi_utils import *

random_seed = 0

ti.init(arch=ti.gpu, random_seed=random_seed)

dim = 2
res = [256, 256]
boundary_types = ti.Matrix([[2, 2], [2, 1]], ti.i32)
ckpt_path_ux = "logs/wind-256x256-tmp0/backward/mac_uprime_gradx_194.npy"
ckpt_path_uy = "logs/wind-256x256-tmp0/backward/mac_uprime_grady_194.npy"

# parameters
mac_u = MacField(dim, res, float, float, needs_grad=True)
mac_uprime = MacField(dim, res, float, float, needs_grad=True)
mac_bc = MacBC(dim, res, float, float, needs_grad=True)
grid_u = ti.Vector.field(dim, dtype=ti.f32, shape=res)


# load from numpy
mac_uprime_x = np.load(ckpt_path_ux)
mac_uprime_y = np.load(ckpt_path_uy)

# pressure gradient
grad_solver = MGPCG_2_grad(boundary_types=boundary_types, N=res, base_level=3)


def asign_grad():
    mac_uprime.data[0].grad.from_numpy(mac_uprime_x)
    mac_uprime.data[1].grad.from_numpy(mac_uprime_y)


def save_to_numpy():
    get_central_vector(
        mac_u.data[0].grad,
        mac_u.data[1].grad,
        grid_u,
    )
    np.save(
        "logs/backward/mac_u_grad_0.npy",
        {"u_grad": grid_u.to_numpy()},
    )


def main():
    # asign grad
    asign_grad()

    # solve pressure gradient
    grad_solver.Poisson_grad(
        mac_uprime.data[0],
        mac_uprime.data[1],
        mac_u.data[0],
        mac_u.data[1],
        mac_bc,
        verbose=True,
    )

    # save to numpy
    save_to_numpy()


if __name__ == "__main__":
    main()
