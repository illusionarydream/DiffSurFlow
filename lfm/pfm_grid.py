import taichi as ti
import numpy as np
import math
from functools import reduce
from operator import mul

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
        l = int(math.log2(min(self.res))) - 3  # TODO: base level is 3, the shape should be the same as mgpcg coarsest_z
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
        self.c_sample_factor = 2
        self.c_dx = self.dx / self.c_sample_factor
        self.c_res = [int(r * self.c_sample_factor) for r in res]

        self.ctr_c_X0 = ti.Vector.field(dim, float, shape=self.c_res)
        self.grid_c = ti.Vector.field(3, float, (steps_shape[0], *self.c_res), needs_grad=needs_grad)
        self.grid_c_hat = ti.Vector.field(3, float, (3, *self.c_res), needs_grad=needs_grad)
        self.grid_c_goal = ti.Vector.field(3, float, (1, *self.c_res))
        self.grid_c_auxiliary = ti.Vector.field(3, float, shape=self.c_res)
        self.grid_c_ckpt = ti.Vector.field(3, float, (steps_shape[1], *self.c_res), needs_grad=needs_grad)

        # adjoint INTP intermediate storage
        self.interm_scalar_adj1 = ti.Vector.field(3, float, shape=self.c_res)

        self.g_res = [max(self.res[d] + 1, self.c_res[d]) for d in range(dim)]
        self.interm_x1 = ti.Vector.field(dim, float, shape=self.g_res)
        self.interm_interp_adj1 = [ti.field(float, shape=self.g_res) for _ in range(dim)]
        self.interm_partial_adj1 = [ti.Vector.field(dim, float, shape=self.g_res) for _ in range(dim)]

        self.interm_x2 = ti.Vector.field(dim, float, shape=self.g_res)
        self.interm_interp_adj2 = [ti.field(float, shape=self.g_res) for _ in range(dim)]
        self.interm_partial_adj2 = [ti.Vector.field(dim, float, shape=self.g_res) for _ in range(dim)]

        self.interm_x3 = ti.Vector.field(dim, float, shape=self.g_res)
        self.interm_interp_adj3 = [ti.field(float, shape=self.g_res) for _ in range(dim)]
        self.interm_partial_adj3 = [ti.Vector.field(dim, float, shape=self.g_res) for _ in range(dim)]

        self.interm_x4 = ti.Vector.field(dim, float, shape=self.g_res)
        self.interm_interp_adj4 = [ti.field(float, shape=self.g_res) for _ in range(dim)]
        self.interm_partial_adj4 = [ti.Vector.field(dim, float, shape=self.g_res) for _ in range(dim)]

    # ----------------------------------------------------------------------
    # Memory Reporting
    # ----------------------------------------------------------------------
    def get_field_size(self, field):
        """
        Compute memory size of a taichi field (in bytes).
        Supports: scalar, vector, matrix fields.
        """
        np_data = field.to_numpy()
        num_entries = reduce(mul, np_data.shape, 1)
        dtype_size = np_data.dtype.itemsize

        # judge whether field needs grad
        channels = 1
        if hasattr(field, "grad"):
            channels = 2

        return num_entries * dtype_size * channels

    def memory_report(self, verbose=False):
        """
        Traverse all attributes of this class and sum memory usage
        for every Taichi field (including fields inside MacField.data).
        """
        total = 0
        details = []

        for name, value in self.__dict__.items():

            # Case 1: direct Taichi field
            if isinstance(value, ti.Field):
                size = self.get_field_size(value)
                total += size
                if verbose:
                    details.append((name, size))

            # Case 2: MacField-like object containing .data (a list of fields)
            elif hasattr(value, "data"):
                # iterate value.data list
                for i, subfield in enumerate(value.data):
                    if isinstance(subfield, ti.Field):
                        size = self.get_field_size(subfield)
                        total += size
                        if verbose:
                            details.append((f"{name}.data[{i}]", size))

            # # Case 3: list/tuple of fields (e.g. interm_interp_adj1)
            elif isinstance(value, (list, tuple)):
                for i, item in enumerate(value):
                    if isinstance(item, ti.Field):
                        size = self.get_field_size(item)
                        total += size
                        if verbose:
                            details.append((f"{name}[{i}]", size))

        if verbose:
            print("---- Memory Breakdown ----")
            for n, s in details:
                print(f"{n:40s} : {s/1024/1024:.3f} MB")

        print(f"\nTotal memory = {total/1024/1024:.3f} MB")
        return total


if __name__ == "__main__":
    ti.init(arch=ti.gpu)

    dim = 3
    res = [128, 128, 128]
    steps_shape = [10, 5]
    pfm_grid = PfmGrid(dim, res, steps_shape, needs_grad=True)
    pfm_grid.memory_report(verbose=True)
