import taichi as ti
import numpy as np
import math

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
        self.dx = 1.0 / res[1] if dim == 2 else 1.0 / res[2]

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
        self.mac_uprime_ckpt = MacField(dim, res, steps_shape[1], float, float, needs_grad=needs_grad)

        # flow map storage
        self.mac_phi = MacField(dim, res, steps_shape[0], vecr, float, needs_grad=needs_grad)
        self.mac_psi = MacField(dim, res, steps_shape[0], vecr, float, needs_grad=needs_grad)
        self.mac_F = MacField(dim, res, steps_shape[0], vecr, float, needs_grad=needs_grad)
        self.mac_T = MacField(dim, res, steps_shape[0], vecr, float, needs_grad=needs_grad)

        # pressure storage: use for pressure projection gradient computation
        self.grid_p = ti.field(float, shape=(steps_shape[0], *res), needs_grad=needs_grad)

        # velocity extrapolation
        self.is_valid = MacField(dim, res, None, ti.i32, ti.i32)

        # coarsest z for mgpcg
        # TODO: the shape should be the same as mgpcg coarsest_z
        l = int(math.log2(min(self.res))) - 3  # TODO: base level is 3
        self.coarsest_z = ti.field(float, shape=(steps_shape[0], 30, *[r // 2**l for r in res]))
        self.coarsest_z_ckpt = ti.field(float, shape=(steps_shape[1], *self.coarsest_z.shape))
        print("PfmGrid: coarsest_z shape:", self.coarsest_z.shape)

        # auxiliary fields
        self.grid_u = ti.Vector.field(self.dim, float, shape=self.res, needs_grad=needs_grad)
        self.grid_w = (
            ti.field(float, shape=self.res, needs_grad=needs_grad)  # 2D -> scalar
            if self.dim == 2
            else ti.Vector.field(self.dim, float, shape=self.res, needs_grad=needs_grad)  # 3D -> vector
        )

        # smoke color
        # if min(self.res) < 32:
        #     sample_factor = 2
        # elif min(self.res) < 64:
        #     sample_factor = 2
        # else:
        #     sample_factor = 2
        sample_factor = 2
        self.c_dx = self.dx / sample_factor
        self.c_res = [int(r * sample_factor) for r in res]

        self.ctr_c_X0 = ti.Vector.field(dim, float, shape=self.c_res)
        self.grid_c = ti.Vector.field(3, float, (steps_shape[0], *self.c_res), needs_grad=needs_grad)
        self.grid_c_hat = ti.Vector.field(3, float, (3, *self.c_res), needs_grad=needs_grad)
        self.grid_c_goal = ti.Vector.field(3, float, (1, *self.c_res))
        self.grid_c_auxiliary = ti.Vector.field(3, float, shape=self.c_res)
        self.grid_c_ckpt = ti.Vector.field(3, float, (steps_shape[1], *self.c_res), needs_grad=needs_grad)
