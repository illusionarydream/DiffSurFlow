import taichi as ti
import numpy as np
import math
from functools import reduce
from operator import mul

from taichi_utils import *
from mac_field import MacField


@ti.data_oriented
class DsfGrid:
    def __init__(self, dim, res, steps_shape, needs_grad=False):
        """
        NOTE:
        1. Main Sim: Manual adjoint kernel; 'x' and 'x_adj' are separate fields.
        2. Branching: Autograd-based; adjoint values are stored in 'x.grad'.
        """
        self.dim = dim
        self.res = res
        self.steps_shape = steps_shape
        self.needs_grad = needs_grad
        self.mac_res = self.define_mac_res(dim, res)
        self.dx = 1.0 / res[-1]

        print("DsfGrid:", self.dim, self.res, self.steps_shape, self.mac_res, self.dx)

        if self.dim == 2:
            vecr = ti.math.vec2
        elif self.dim == 3:
            vecr = ti.math.vec3

        # undeformed coordinates (cell center and faces)
        self.ctr_X0 = ti.Vector.field(dim, float, shape=res)
        self.mac_X0 = MacField(dim, res, None, vecr, float)
        self.mac_T0 = MacField(dim, res, None, vecr, float)

        # velocity storage
        self.mac_u = MacField(dim, res, steps_shape[0], float, float, needs_grad=needs_grad)
        self.mac_u_hat = MacField(dim, res, 3, float, float, needs_grad=needs_grad)  # used for BFECC

        # flow map storage
        self.mac_phi = MacField(dim, res, 1, vecr, float)
        self.mac_psi = MacField(dim, res, 1, vecr, float)
        self.mac_F = MacField(dim, res, 1, vecr, float)
        self.mac_T = MacField(dim, res, 1, vecr, float)

        self.mac_phi_adj = MacField(dim, res, 1, vecr, float)
        self.mac_psi_adj = MacField(dim, res, 1, vecr, float)
        self.mac_F_adj = MacField(dim, res, 1, vecr, float)
        self.mac_T_adj = MacField(dim, res, 1, vecr, float)

        # pressure storage: use for pressure projection gradient computation
        self.grid_p = ti.field(float, shape=(steps_shape[0], *res), needs_grad=needs_grad)

        # checkpoint fields
        self.define_checkpoint_fields()

        # coarsest level caching for mgpcg
        self.define_coarsest_level_solution_caching()

        # auxiliary fields
        self.define_auxiliary_fields()

    def define_mac_res(self, dim, res):
        if dim == 2:
            return [res[0] + 1, res[1]]
        elif dim == 3:
            return [res[0] + 1, res[1], res[2]]

    def define_auxiliary_fields(self):
        # auxiliary fields
        self.grid_u = ti.Vector.field(self.dim, float, shape=self.res, needs_grad=self.needs_grad)
        self.grid_w = (
            ti.field(float, shape=self.res, needs_grad=self.needs_grad)  # 2D -> scalar
            if self.dim == 2
            else ti.Vector.field(self.dim, float, shape=self.res, needs_grad=self.needs_grad)  # 3D -> vector
        )

    def define_coarsest_level_solution_caching(self):
        # TODO: base level is 3, the shape should be the same as mgpcg coarsest_z
        l = int(math.log2(min(self.res))) - 3

        self.coarsest_z = ti.field(float, shape=(self.steps_shape[0], 30, *[r // 2**l for r in self.res]))
        self.coarsest_z_ckpt = ti.field(float, shape=(self.steps_shape[1], *self.coarsest_z.shape))

        print("DsfGrid: coarsest_z shape:", self.coarsest_z.shape)

    def define_checkpoint_fields(self):
        # velocity checkpoints on CPU
        self.mac_u_ckpt = [np.zeros((self.steps_shape[1], *self.mac_u.data[d].shape[1:]), dtype=np.float32) for d in range(self.dim)]
        # Small GPU staging fields used to move a single checkpoint slice between GPU and CPU.
        self.mac_u_ckpt_staging = MacField(self.dim, self.res, None, float, float, needs_grad=self.needs_grad)

        # flow map checkpoints on CPU
        self.mac_phi_ckpt = [np.zeros((self.steps_shape[1], *self.mac_phi.data[d].shape[1:], self.dim), dtype=np.float32) for d in range(self.dim)]
        self.mac_psi_ckpt = [np.zeros((self.steps_shape[1], *self.mac_psi.data[d].shape[1:], self.dim), dtype=np.float32) for d in range(self.dim)]
        self.mac_F_ckpt = [np.zeros((self.steps_shape[1], *self.mac_F.data[d].shape[1:], self.dim), dtype=np.float32) for d in range(self.dim)]
        self.mac_T_ckpt = [np.zeros((self.steps_shape[1], *self.mac_T.data[d].shape[1:], self.dim), dtype=np.float32) for d in range(self.dim)]
