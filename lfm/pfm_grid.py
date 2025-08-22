import taichi as ti
import numpy as np

from taichi_utils import *
from mac_field import MacField


@ti.data_oriented
class PfmGrid:
    def __init__(self, dim, res, steps_shape, needs_grad=False):
        self.dim = dim
        self.res = res
        self.steps_shape = steps_shape
        self.needs_grad = needs_grad
        self.mac_res = (
            [[res[0] + 1, res[1]], [res[0], res[1] + 1]]
            if dim == 2
            else [[res[0] + 1, res[1], res[2]], [res[0], res[1] + 1, res[2]], [res[0], res[1], res[2] + 1]]
        )
        self.dx = 1.0 / res[1]

        print("PfmGrid:", self.dim, self.res, self.steps_shape, self.mac_res, self.dx)

        if self.dim == 2:
            vecr = ti.math.vec2
            matr = ti.math.mat2
        elif self.dim == 3:
            vecr = ti.math.vec3
            matr = ti.math.mat3

        # undeformed coordinates (cell center and faces)
        self.ctr_X0 = ti.Vector.field(dim, float, shape=res)
        self.mac_X0 = MacField(dim, res, None, vecr, float)
        self.mac_T0 = MacField(dim, res, None, vecr, float)

        # velocity storage
        self.mac_u = MacField(dim, res, steps_shape[0], float, float, needs_grad=needs_grad)
        self.mac_uprime = MacField(dim, res, steps_shape[0], float, float, needs_grad=needs_grad)
        self.mac_u_hat = MacField(dim, res, 3, float, float, needs_grad=needs_grad)  # u0-mn, u1-u^0, u2-e
        self.mac_u_constant = MacField(dim, res, 1, float, float)

        # flow map storage
        self.mac_phi = MacField(dim, res, steps_shape[0], vecr, float, needs_grad=needs_grad)
        self.mac_psi = MacField(dim, res, steps_shape[0], vecr, float, needs_grad=needs_grad)
        self.mac_F = MacField(dim, res, steps_shape[0], vecr, float, needs_grad=needs_grad)
        self.mac_T = MacField(dim, res, steps_shape[0], vecr, float, needs_grad=needs_grad)

        # pressure storage: use for pressure projection gradient computation
        self.mac_p = MacField(dim, res, steps_shape[0], float, float)

        # auxiliary fields
        self.grid_u = ti.Vector.field(self.dim, float, shape=self.res, needs_grad=needs_grad)
        self.grid_w = (
            ti.field(float, shape=self.res, needs_grad=needs_grad)  # 2D -> scalar
            if self.dim == 2
            else ti.Vector.field(self.dim, float, shape=self.res, needs_grad=needs_grad)  # 3D -> vector
        )

        # smoke color
        self.grid_c = ti.Vector.field(3, float, (steps_shape[0], *res), needs_grad=needs_grad)
        self.grid_c_forward = ti.Vector.field(3, float, (steps_shape[0], *res), needs_grad=needs_grad)
        self.grid_c_backward = ti.Vector.field(3, float, (steps_shape[0], *res), needs_grad=needs_grad)
        self.grid_c_correction = ti.Vector.field(3, float, (steps_shape[0], *res), needs_grad=needs_grad)
        self.grid_c_goal = ti.Vector.field(3, float, (1, *res))
        self.grid_c_auxiliary = ti.Vector.field(3, float, shape=res)

        # ckpt fields
        self.mac_uprime_ckpt = MacField(dim, res, steps_shape[1], float, float, needs_grad=needs_grad)
        self.grid_c_ckpt = ti.Vector.field(3, float, (steps_shape[1], *res), needs_grad=needs_grad)
