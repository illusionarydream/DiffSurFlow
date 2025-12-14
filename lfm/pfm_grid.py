import taichi as ti
import numpy as np
import math
import json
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

        # TODO: super sampling for smoke
        self.c_sample_factor = 1
        self.c_dx = self.dx / self.c_sample_factor
        self.c_res = [int(r * self.c_sample_factor) for r in res]

        print("PfmGrid:", self.dim, self.res, self.steps_shape, self.mac_res, self.dx)
        self.mem_info = self.record_memory()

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

        # ? debug: track the location of vortices cores
        self.vortex_locations = ti.Vector.field(dim, float, shape=(steps_shape[1], 4), needs_grad=needs_grad)
        self.vortex_locations_viz = ti.Vector.field(dim, float, shape=4)

        # get practial memory
        self.mem_info["Practical Mem"] = self.memory_report() / 1024**2
        print("Memory Report (in MB):", self.mem_info)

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
        if hasattr(field, "grad") and hasattr(field.grad, "shape"):
            channels = 2

        return num_entries * dtype_size * channels

    def memory_report(self, fields=None, verbose=False):
        """
        Report memory usage of Taichi fields.

        Args:
            fields:
                - None: traverse all fields in self.__dict__
                - list: each element may be:
                    * ti.Field
                    * object with .data (list of fields)
                    * list/tuple of fields
            verbose: print per-field details
        """
        total = 0
        details = []

        # Determine list of items to traverse
        if fields is None:
            items = list(self.__dict__.items())  # (name, value)
        else:
            # fabricate names for list elements
            items = [(f"input[{i}]", f) for i, f in enumerate(fields)]

        # Unified traversal
        for name, value in items:

            # Case 1: direct Taichi field
            if isinstance(value, ti.Field):
                size = self.get_field_size(value)
                total += size
                if verbose:
                    details.append((name, size))

            # Case 2: object with .data list
            elif hasattr(value, "data"):
                for i, sub in enumerate(value.data):
                    if isinstance(sub, ti.Field):
                        size = self.get_field_size(sub)
                        total += size
                        if verbose:
                            details.append((f"{name}.data[{i}]", size))

            # Case 3: list or tuple of fields
            elif isinstance(value, (list, tuple)):
                for i, item in enumerate(value):
                    if isinstance(item, ti.Field):
                        size = self.get_field_size(item)
                        total += size
                        if verbose:
                            details.append((f"{name}[{i}]", size))

        # Verbose output
        if verbose:
            print("---- Memory Breakdown ----")
            for n, s in details:
                print(f"{n:40s} : {s/1024/1024:.3f} MB")

            print(f"\nTotal memory = {total/1024/1024:.3f} MB")
        return total

    # * Forward Theory Memory Setup
    def get_forward_mem(self, verbose=False):
        grid_entries = reduce(mul, self.res, 1)
        scalar_entries = reduce(mul, self.c_res, 1)
        mac_entries = sum(reduce(mul, shape, 1) for shape in self.mac_res)

        # velocity storage
        mac_uprime = self.steps_shape[0] * mac_entries * 1 * 4
        mac_u_hat = 3 * mac_entries * 1 * 4

        # pressure
        grid_p = 1 * grid_entries * 1 * 4

        # flow map storage
        mac_phi = 1 * mac_entries * self.dim * 4
        mac_psi = 1 * mac_entries * self.dim * 4
        mac_F = 1 * mac_entries * self.dim * 4
        mac_T = 1 * mac_entries * self.dim * 4

        # smoke color
        grid_c = 1 * scalar_entries * 3 * 4
        grid_c_hat = 3 * scalar_entries * 3 * 4

        # report memory
        total_mem = mac_uprime + mac_u_hat + mac_phi + mac_psi + mac_F + mac_T + grid_c + grid_c_hat
        return total_mem

    def get_full_grad_mem(self, verbose=False):
        grid_entries = reduce(mul, self.res, 1)
        scalar_entries = reduce(mul, self.c_res, 1)
        mac_entries = sum(reduce(mul, shape, 1) for shape in self.mac_res)

        # velocity storage
        mac_uprime = self.steps_shape[0] * mac_entries * 1 * 4
        mac_u_adj = self.steps_shape[0] * mac_entries * 1 * 4
        mac_u_hat = 3 * mac_entries * 1 * 4
        mac_u_hat_adj = 3 * mac_entries * 1 * 4

        # ? pressure storage
        grid_p = self.steps_shape[0] * grid_entries * 1 * 4
        grid_p_adj = 1 * grid_entries * 1 * 4

        # flow map storage
        mac_phi = self.steps_shape[0] * mac_entries * self.dim * 4
        mac_psi = self.steps_shape[0] * mac_entries * self.dim * 4
        mac_F = self.steps_shape[0] * mac_entries * self.dim * 4
        mac_T = self.steps_shape[0] * mac_entries * self.dim * 4
        mac_phi_adj = 1 * mac_entries * self.dim * 4
        mac_psi_adj = 1 * mac_entries * self.dim * 4
        mac_F_adj = 1 * mac_entries * self.dim * 4
        mac_T_adj = 1 * mac_entries * self.dim * 4

        # smoke color
        grid_c = self.steps_shape[0] * scalar_entries * 3 * 4
        grid_c_adj = 1 * scalar_entries * 3 * 4
        grid_c_hat_adj = 3 * scalar_entries * 3 * 4

        # report memory
        total_mem = (
            mac_uprime
            + mac_u_adj
            + mac_u_hat
            + mac_u_hat_adj
            + mac_phi
            + mac_psi
            + mac_F
            + mac_T
            + mac_phi_adj
            + mac_psi_adj
            + mac_F_adj
            + mac_T_adj
            + grid_c
            + grid_c_adj
            + grid_c_hat_adj
        )
        return total_mem

    def get_surrogate_grad_mem(self, verbose=False):
        grid_entries = reduce(mul, self.res, 1)
        scalar_entries = reduce(mul, self.c_res, 1)
        mac_entries = sum(reduce(mul, shape, 1) for shape in self.mac_res)

        # velocity storage
        mac_uprime = self.steps_shape[0] * mac_entries * 1 * 4
        mac_u_adj = 1 * mac_entries * 1 * 4
        mac_u_hat = 3 * mac_entries * 1 * 4
        mac_u_hat_adj = 3 * mac_entries * 1 * 4

        # ? pressure storage
        grid_p = self.steps_shape[0] // 2 * grid_entries * 1 * 4
        grid_p_adj = 1 * grid_entries * 1 * 4

        # flow map storage
        mac_phi = 1 * mac_entries * self.dim * 4
        mac_psi = 1 * mac_entries * self.dim * 4
        mac_F = 1 * mac_entries * self.dim * 4
        mac_T = 1 * mac_entries * self.dim * 4
        mac_phi_adj = 1 * mac_entries * self.dim * 4
        mac_psi_adj = 1 * mac_entries * self.dim * 4
        mac_F_adj = 1 * mac_entries * self.dim * 4
        mac_T_adj = 1 * mac_entries * self.dim * 4

        # smoke color
        grid_c = self.steps_shape[0] * scalar_entries * 3 * 4
        grid_c_adj = 1 * scalar_entries * 3 * 4
        grid_c_hat_adj = 3 * scalar_entries * 3 * 4

        # report memory
        total_mem = (
            mac_uprime
            + mac_u_adj
            + mac_u_hat
            + mac_u_hat_adj
            + mac_phi
            + mac_psi
            + mac_F
            + mac_T
            + mac_phi_adj
            + mac_psi_adj
            + mac_F_adj
            + mac_T_adj
            + grid_c
            + grid_c_adj
            + grid_c_hat_adj
        )
        return total_mem

    def get_ckpt_mem(self, verbose=False):
        grid_entries = reduce(mul, self.res, 1)
        scalar_entries = reduce(mul, self.c_res, 1)
        mac_entries = sum(reduce(mul, shape, 1) for shape in self.mac_res)

        # velocity storage
        mac_uprime_ckpt = self.steps_shape[1] * mac_entries * 1 * 4

        # smoke color
        grid_c_ckpt = self.steps_shape[1] * scalar_entries * 3 * 4

        # report memory
        total_mem = mac_uprime_ckpt + grid_c_ckpt
        return total_mem

    def get_gathering_mem(self, verbose=False):
        scalar_entries = reduce(mul, self.c_res, 1)

        # adjoint INTP intermediate storage
        interm_scalar_adj1 = 1 * scalar_entries * 3 * 4

        g_res = [max(self.res[d] + 1, self.c_res[d]) for d in range(self.dim)]
        g_entries = reduce(mul, g_res, 1)

        interm_x1 = 1 * g_entries * self.dim * 4
        interm_interp_adj1 = 1 * g_entries * self.dim * 4
        interm_partial_adj1 = 1 * g_entries * self.dim * self.dim * 4

        interm_x2 = 1 * g_entries * self.dim * 4
        interm_interp_adj2 = 1 * g_entries * self.dim * 4
        interm_partial_adj2 = 1 * g_entries * self.dim * self.dim * 4

        interm_x3 = 1 * g_entries * self.dim * 4
        interm_interp_adj3 = 1 * g_entries * self.dim * 4
        interm_partial_adj3 = 1 * g_entries * self.dim * self.dim * 4

        interm_x4 = 1 * g_entries * self.dim * 4
        interm_interp_adj4 = 1 * g_entries * self.dim * 4
        interm_partial_adj4 = 1 * g_entries * self.dim * self.dim * 4

        # report memory
        total_mem = (
            interm_scalar_adj1
            + interm_x1
            + interm_interp_adj1
            + interm_partial_adj1
            + interm_x2
            + interm_interp_adj2
            + interm_partial_adj2
            + interm_x3
            + interm_interp_adj3
            + interm_partial_adj3
            + interm_x4
            + interm_interp_adj4
            + interm_partial_adj4
        )
        return total_mem

    def get_coarse_ckpt_mem(self, verbose=False):
        l = int(math.log2(min(self.res))) - 3  # TODO: base level is 3, the shape should be the same as mgpcg coarsest_z
        coarsest_z_shape = self.steps_shape[0] * 30 * np.prod([r // 2**l for r in self.res])
        coarsest_z_ckpt_shape = self.steps_shape[1] * coarsest_z_shape

        total_mem = (coarsest_z_shape + coarsest_z_ckpt_shape) * 4
        return total_mem

    def record_memory(self, verbose=False):
        forward_mem = self.get_forward_mem(verbose=verbose)
        full_grad_mem = self.get_full_grad_mem(verbose=verbose)
        surrogate_grad_mem = self.get_surrogate_grad_mem(verbose=verbose)
        ckpt_mem = self.get_ckpt_mem(verbose=verbose)
        gathering_mem = self.get_gathering_mem(verbose=verbose)
        coarse_ckpt_mem = self.get_coarse_ckpt_mem(verbose=verbose)

        mem_dict = {
            "Runtime Forward": 0.0,
            "Runtime Backward": 0.0,
            "Before Init": 0.0,
            "After Init": 0.0,
            "Practical Mem": 0.0,
            "Theoretical Forward": forward_mem / 1024**2,
            "Theoretical Full_grad": full_grad_mem / 1024**2,
            "Theoretical Surrogate_grad": surrogate_grad_mem / 1024**2,
            "Checkpoint": ckpt_mem / 1024**2,
            "Gathering": gathering_mem / 1024**2,
            "Coarse_checkpoint": coarse_ckpt_mem / 1024**2,
        }
        return mem_dict


if __name__ == "__main__":
    ti.init(arch=ti.gpu)

    dim = 3
    res = [128, 128, 128]
    steps_shape = [10, 20]
    pfm_grid = PfmGrid(dim, res, steps_shape, needs_grad=True)
