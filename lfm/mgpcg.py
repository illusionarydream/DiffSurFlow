import math
import time
import numpy as np

from taichi_utils import *
from io_utils import *
from write_vtk import write_grid_vtk, write_mac_grid_vtk
import level_set_utils


@ti.data_oriented
class MGPCG:
    """
    Grid-based MGPCG solver for the possion equation.

    .. note::

        This solver only runs on CPU and CUDA backends since it requires the
        ``pointer`` SNode.
    """

    def __init__(self, boundary_types, mac_types, mac_alpha, cell_types, N, dim=2, base_level=3, real=float):
        """
        :parameter boundary_types: Boundary types of the grid.
        :parameter mac_types: mac edge type, including FLUID, SOLID, AIR.
        :parameter mac_alpha: mac edge fluid permeability, range [0, 1].
        :parameter cell_types: Cell types of the grid.
        :parameter dim: Dimensionality of the fields.
        :parameter N: Grid resolutions.
        :parameter n_mg_levels: Number of multigrid levels.
        """

        # grid parameters
        self.use_multigrid = True

        self.N = N
        self.n_mg_levels = int(math.log2(min(N))) - base_level + 1
        self.pre_and_post_smoothing = 2
        self.bottom_smoothing = 50
        self.dim = dim
        self.real = real

        # * setup sparse simulation data arrays
        # self.r = [ti.field(dtype=self.real) for _ in range(self.n_mg_levels)]  # residual
        # self.z = [ti.field(dtype=self.real) for _ in range(self.n_mg_levels)]  # M^-1 self.r
        # self.x = ti.field(dtype=self.real)  # solution
        # self.p = ti.field(dtype=self.real)  # conjugate gradient
        # self.Ap = ti.field(dtype=self.real)  # matrix-vector product
        # self.alpha = ti.field(dtype=self.real)  # step size
        # self.beta = ti.field(dtype=self.real)  # step size
        # self.sum = ti.field(dtype=self.real)  # storage for reductions
        # self.r_mean = ti.field(dtype=self.real)  # storage for avg of r
        # self.num_entries = math.prod(self.N)

        # indices = ti.ijk if self.dim == 3 else ti.ij
        # self.grid = ti.root.pointer(indices, [n // 4 for n in self.N]).dense(indices, 4).place(self.x, self.p, self.Ap)

        # for l in range(self.n_mg_levels):
        #     self.grid = ti.root.pointer(indices, [n // (4 * 2**l) for n in self.N]).dense(indices, 4).place(self.r[l], self.z[l])

        # ti.root.place(self.alpha, self.beta, self.sum, self.r_mean)

        # * setup dense simulation data arrays
        self.r = [ti.field(dtype=self.real, shape=[n // 2**l for n in self.N]) for l in range(self.n_mg_levels)]  # residual
        self.z = [ti.field(dtype=self.real, shape=[n // 2**l for n in self.N]) for l in range(self.n_mg_levels)]  # M^-1 self.r
        self.x = ti.field(dtype=self.real, shape=self.N)  # solution
        self.p = ti.field(dtype=self.real, shape=self.N)  # conjugate gradient
        self.Ap = ti.field(dtype=self.real, shape=self.N)
        self.alpha = ti.field(dtype=self.real, shape=())
        self.beta = ti.field(dtype=self.real, shape=())
        self.sum = ti.field(dtype=self.real, shape=())
        self.r_mean = ti.field(dtype=self.real, shape=())
        self.num_entries = math.prod(self.N)

        # ! for serialization summation
        # Tree reduction summation
        self.sum_tmp = [ti.field(dtype=self.real, shape=[n // 2 ** (l + 1) for n in self.N]) for l in range(self.n_mg_levels - 1)]

        # ! for coarsest fast recover
        self.recover_num = 30
        self.coarsest_z = ti.field(dtype=self.real, shape=[self.recover_num, *self.z[self.n_mg_levels - 1].shape])

        # field will be updated online automatically
        self.boundary_types = boundary_types
        self.cell_types = cell_types  # no gradient
        self.mac_types = mac_types  # multi-level, no gradient
        self.mac_alpha = mac_alpha  # multi-level, has gradient

        # Select function by dimension
        if self.dim == 2:
            self.neighbor_sum = self.neighbor_sum2D
            self.off_diagonal_sum = self.off_diagonal_sum2D
            self.num_fluid_neighbors = self.num_fluid_neighbors2D
        elif self.dim == 3:
            self.neighbor_sum = self.neighbor_sum3D
            self.off_diagonal_sum = self.off_diagonal_sum3D
            self.num_fluid_neighbors = self.num_fluid_neighbors3D

    @ti.func
    def init_r(self, I, r_I):
        self.r[0][I] = r_I
        self.z[0][I] = 0
        self.Ap[I] = 0
        self.p[I] = 0
        self.x[I] = 0

        # * Warm start
        # self.Ap[I] = self.num_fluid_neighbors(self.x, I, 0) * self.x[I] - self.neighbor_sum(self.x, I, 0)
        # self.r[0][I] = r_I - self.Ap[I]
        # self.z[0][I] = 0
        # self.p[I] = 0

    @ti.kernel
    def init(self, r: ti.template(), k: ti.template()):
        """
        Set up the solver for $\nabla^2 x = k r$, a scaled Poisson problem.
        :parameter k: (scalar) A scaling factor of the right-hand side.
        :parameter r: (ti.field) Unscaled right-hand side.
        """
        for I in ti.grouped(ti.ndrange(*self.N)):
            self.init_r(I, r[I] * k)

        self.alpha.fill(0)
        self.beta.fill(0)

    @ti.kernel
    def get_result(self, x: ti.template()):
        """
        Get the solution field.

        :parameter x: (ti.field) The field to store the solution
        """
        for I in ti.grouped(ti.ndrange(*self.N)):
            x[I] = self.x[I]

    @ti.func
    def neighbor_sum2D(self, x: ti.template(), I: ti.template(), l: ti.template()):
        """
        mac_type[i', j'] == Fluid => Ap[i', j'] += alpha * p[i', j']
        # TODO: Really dummy realization, need to be optimized
        """
        ret = ti.cast(0.0, self.real)
        i, j = I[0], I[1]
        if self.mac_types[l].data[0][i, j] == level_set_utils.FLUID:
            ret += self.mac_alpha[l].data[0][i, j] * sample2D_zero_boundary(x, i - 1, j)
        if self.mac_types[l].data[0][i + 1, j] == level_set_utils.FLUID:
            ret += self.mac_alpha[l].data[0][i + 1, j] * sample2D_zero_boundary(x, i + 1, j)
        if self.mac_types[l].data[1][i, j] == level_set_utils.FLUID:
            ret += self.mac_alpha[l].data[1][i, j] * sample2D_zero_boundary(x, i, j - 1)
        if self.mac_types[l].data[1][i, j + 1] == level_set_utils.FLUID:
            ret += self.mac_alpha[l].data[1][i, j + 1] * sample2D_zero_boundary(x, i, j + 1)
        return ret

    @ti.func
    def neighbor_sum3D(self, x: ti.template(), I: ti.template(), l: ti.template()):
        """
        mac_type[i', j'] == Fluid => Ap[i', j'] += alpha * p[i', j']
        # TODO: Really dummy realization, need to be optimized
        """
        ret = ti.cast(0.0, self.real)
        i, j, k = I[0], I[1], I[2]
        if self.mac_types[l].data[0][i, j, k] == level_set_utils.FLUID:
            ret += self.mac_alpha[l].data[0][i, j, k] * sample3D_zero_boundary(x, i - 1, j, k)
        if self.mac_types[l].data[0][i + 1, j, k] == level_set_utils.FLUID:
            ret += self.mac_alpha[l].data[0][i + 1, j, k] * sample3D_zero_boundary(x, i + 1, j, k)
        if self.mac_types[l].data[1][i, j, k] == level_set_utils.FLUID:
            ret += self.mac_alpha[l].data[1][i, j, k] * sample3D_zero_boundary(x, i, j - 1, k)
        if self.mac_types[l].data[1][i, j + 1, k] == level_set_utils.FLUID:
            ret += self.mac_alpha[l].data[1][i, j + 1, k] * sample3D_zero_boundary(x, i, j + 1, k)
        if self.mac_types[l].data[2][i, j, k] == level_set_utils.FLUID:
            ret += self.mac_alpha[l].data[2][i, j, k] * sample3D_zero_boundary(x, i, j, k - 1)
        if self.mac_types[l].data[2][i, j, k + 1] == level_set_utils.FLUID:
            ret += self.mac_alpha[l].data[2][i, j, k + 1] * sample3D_zero_boundary(x, i, j, k + 1)
        return ret

    @ti.func
    def off_diagonal_sum2D(self, I: ti.template(), l: ti.template()):
        ret = ti.cast(0.0, self.real)
        i, j = I[0], I[1]
        if self.mac_types[l].data[0][i, j] == level_set_utils.FLUID:
            ret += self.mac_alpha[l].data[0][i, j]
        if self.mac_types[l].data[0][i + 1, j] == level_set_utils.FLUID:
            ret += self.mac_alpha[l].data[0][i + 1, j]
        if self.mac_types[l].data[1][i, j] == level_set_utils.FLUID:
            ret += self.mac_alpha[l].data[1][i, j]
        if self.mac_types[l].data[1][i, j + 1] == level_set_utils.FLUID:
            ret += self.mac_alpha[l].data[1][i, j + 1]
        return ret

    @ti.func
    def off_diagonal_sum3D(self, I: ti.template(), l: ti.template()):
        ret = ti.cast(0.0, self.real)
        i, j, k = I[0], I[1], I[2]
        if self.mac_types[l].data[0][i, j, k] == level_set_utils.FLUID:
            ret += self.mac_alpha[l].data[0][i, j, k]
        if self.mac_types[l].data[0][i + 1, j, k] == level_set_utils.FLUID:
            ret += self.mac_alpha[l].data[0][i + 1, j, k]
        if self.mac_types[l].data[1][i, j, k] == level_set_utils.FLUID:
            ret += self.mac_alpha[l].data[1][i, j, k]
        if self.mac_types[l].data[1][i, j + 1, k] == level_set_utils.FLUID:
            ret += self.mac_alpha[l].data[1][i, j + 1, k]
        if self.mac_types[l].data[2][i, j, k] == level_set_utils.FLUID:
            ret += self.mac_alpha[l].data[2][i, j, k]
        if self.mac_types[l].data[2][i, j, k + 1] == level_set_utils.FLUID:
            ret += self.mac_alpha[l].data[2][i, j, k + 1]
        return ret

    @ti.func
    def num_fluid_neighbors2D(self, x: ti.template(), I: ti.template(), l: ti.template()):
        """
        Adiag(i, j) += alpha
        Fluid-Fluid: (0, 1]
        Fluid-Solid: {0}
        Fluid-Air: {1}
        # TODO: Really dummy realization, need to be optimized
        """
        num = (
            self.mac_alpha[l].data[0][I[0], I[1]]
            + self.mac_alpha[l].data[0][I[0] + 1, I[1]]
            + self.mac_alpha[l].data[1][I[0], I[1]]
            + self.mac_alpha[l].data[1][I[0], I[1] + 1]
        )
        return num

    @ti.func
    def num_fluid_neighbors3D(self, x: ti.template(), I: ti.template(), l: ti.template()):
        """
        Adiag(i, j) += alpha
        Fluid-Fluid: (0, 1]
        Fluid-Solid: {0}
        Fluid-Air: {1}
        # TODO: Really dummy realization, need to be optimized
        """
        num = (
            self.mac_alpha[l].data[0][I[0], I[1], I[2]]
            + self.mac_alpha[l].data[0][I[0] + 1, I[1], I[2]]
            + self.mac_alpha[l].data[1][I[0], I[1], I[2]]
            + self.mac_alpha[l].data[1][I[0], I[1] + 1, I[2]]
            + self.mac_alpha[l].data[2][I[0], I[1], I[2]]
            + self.mac_alpha[l].data[2][I[0], I[1], I[2] + 1]
        )
        return num

    @ti.kernel
    def check_diagnonal_dominance(self, l: ti.template()):
        for I in ti.grouped(self.z[l]):
            if self.cell_types[0][I] == level_set_utils.FLUID:
                diag = self.num_fluid_neighbors(self.z[l], I, l)
                off_diag = self.off_diagonal_sum(I, l)

                if diag < off_diag:
                    print("Warning: Matrix is not diagonally dominant at ", I, " level ", l, " diag ", diag, " off_diag ", off_diag)

    @ti.kernel
    def compute_Ap(self):
        for I in ti.grouped(self.Ap):
            # only compute Ap for fluid cells
            if self.cell_types[0][I] == level_set_utils.FLUID:
                multiplier = self.num_fluid_neighbors(self.p, I, 0)
                self.Ap[I] = multiplier * self.p[I] - self.neighbor_sum(self.p, I, 0)

    @ti.kernel
    def get_Ap(self, p: ti.template(), Ap: ti.template()):
        for I in ti.grouped(Ap):
            # only compute Ap for fluid cells
            if self.cell_types[0][I] == level_set_utils.FLUID:
                multiplier = self.num_fluid_neighbors(p, I, 0)
                Ap[I] = multiplier * p[I] - self.neighbor_sum(p, I, 0)

    @ti.kernel
    def reduce(self, p: ti.template(), q: ti.template()):
        # Parallel summation
        # self.sum[None] = 0
        # for I in ti.grouped(p):
        #     if self.cell_types[0][I] == level_set_utils.FLUID:
        #         self.sum[None] += p[I] * q[I]

        # clear temp field
        self.sum[None] = 0
        for d in ti.static(range(self.n_mg_levels - 1)):
            self.sum_tmp[d].fill(0)

        # Serial summation
        for I in ti.grouped(self.sum_tmp[0]):
            self.sum_tmp[0][I] = 0
            for offset in ti.static(ti.grouped(ti.ndrange(*[[0, 2] for _ in range(self.dim)]))):
                child = I * 2 + offset
                if self.cell_types[0][child] == level_set_utils.FLUID:
                    self.sum_tmp[0][I] += p[child] * q[child]

        for d in ti.static(range(1, self.n_mg_levels - 1)):
            for I in ti.grouped(self.sum_tmp[d]):
                self.sum_tmp[d][I] = 0
                for offset in ti.static(ti.grouped(ti.ndrange(*[[0, 2] for _ in range(self.dim)]))):
                    self.sum_tmp[d][I] += self.sum_tmp[d - 1][I * 2 + offset]

        ti.loop_config(serialize=True)
        tmp_shape = self.sum_tmp[self.n_mg_levels - 2].shape
        if ti.static(self.dim == 2):
            for i, j in ti.ndrange(tmp_shape[0], tmp_shape[1]):
                self.sum[None] += self.sum_tmp[self.n_mg_levels - 2][i, j]
        elif ti.static(self.dim == 3):
            for i, j, k in ti.ndrange(tmp_shape[0], tmp_shape[1], tmp_shape[2]):
                self.sum[None] += self.sum_tmp[self.n_mg_levels - 2][i, j, k]

    @ti.kernel
    def update_x(self):
        for I in ti.grouped(self.p):
            if self.cell_types[0][I] == level_set_utils.FLUID:
                self.x[I] += self.alpha[None] * self.p[I]

    @ti.kernel
    def update_r(self):
        for I in ti.grouped(self.p):
            if self.cell_types[0][I] == level_set_utils.FLUID:
                self.r[0][I] -= self.alpha[None] * self.Ap[I]

    @ti.kernel
    def update_p(self):
        for I in ti.grouped(self.p):
            if self.cell_types[0][I] == level_set_utils.FLUID:
                self.p[I] = self.z[0][I] + self.beta[None] * self.p[I]

    @ti.kernel
    def restrict(self, l: ti.template()):
        # has randomity
        # for I in ti.grouped(self.r[l]):
        #     if self.cell_types[l][I] == level_set_utils.FLUID:
        #         multiplier = self.num_fluid_neighbors(self.z[l], I, l)
        #         res = self.r[l][I] - (multiplier * self.z[l][I] - self.neighbor_sum(self.z[l], I, l))
        #         self.r[l + 1][I // 2] += res * 1.0 / (self.dim - 1.0)

        # no randomity
        for I in ti.grouped(self.r[l + 1]):
            for offset in ti.static(ti.grouped(ti.ndrange(*[[0, 2] for _ in range(self.dim)]))):
                parent = I * 2 + offset
                if self.cell_types[l][parent] == level_set_utils.FLUID:
                    multiplier = self.num_fluid_neighbors(self.z[l], parent, l)
                    res = self.r[l][parent] - (multiplier * self.z[l][parent] - self.neighbor_sum(self.z[l], parent, l))
                    self.r[l + 1][I] += res * 1.0 / (self.dim - 1.0)

    @ti.kernel
    def prolongate(self, l: ti.template()):
        for I in ti.grouped(self.z[l]):
            if self.cell_types[l][I] == level_set_utils.FLUID:
                self.z[l][I] += self.z[l + 1][I // 2]

    @ti.kernel
    def smooth(self, l: ti.template(), phase: ti.template()):
        # phase = red/black Gauss-Seidel phase
        for I in ti.grouped(self.r[l]):
            if (I.sum()) & 1 == phase and self.cell_types[l][I] == level_set_utils.FLUID:
                multiplier = self.num_fluid_neighbors(self.z[l], I, l)
                self.z[l][I] = (self.r[l][I] + self.neighbor_sum(self.z[l], I, l)) / multiplier

    @ti.kernel
    def recenter(self, r: ti.template()):  # so that the mean value of r is 0
        self.r_mean[None] = 0.0
        for I in ti.grouped(r):
            if self.cell_types[0][I] == level_set_utils.FLUID:
                self.r_mean[None] += r[I] / self.num_entries
        for I in ti.grouped(r):
            if self.cell_types[0][I] == level_set_utils.FLUID:
                r[I] -= self.r_mean[None]

    def apply_preconditioner(self, iter, use_fast_recover=False):
        self.z[0].fill(0)
        for l in range(self.n_mg_levels - 1):
            for _ in range(self.pre_and_post_smoothing):
                self.smooth(l, 0)
                self.smooth(l, 1)
            self.z[l + 1].fill(0)
            self.r[l + 1].fill(0)
            self.restrict(l)

        # * Fast recover for the coarsest level
        if use_fast_recover and iter < self.recover_num:
            # fast recover coarsest z
            if self.dim == 2:
                copy2D_with_src_time(self.coarsest_z, self.z[self.n_mg_levels - 1], iter)
            elif self.dim == 3:
                copy3D_with_src_time(self.coarsest_z, self.z[self.n_mg_levels - 1], iter)
        else:
            # normal bottom smoothing
            for _ in range(self.bottom_smoothing // 2):
                self.smooth(self.n_mg_levels - 1, 0)
                self.smooth(self.n_mg_levels - 1, 1)
            for _ in range(self.bottom_smoothing // 2):
                self.smooth(self.n_mg_levels - 1, 1)
                self.smooth(self.n_mg_levels - 1, 0)

            # save the coarsest z for fast recover
            if self.dim == 2 and iter < self.recover_num:
                copy2D_with_dst_time(self.z[self.n_mg_levels - 1], self.coarsest_z, iter)
            elif self.dim == 3 and iter < self.recover_num:
                copy3D_with_dst_time(self.z[self.n_mg_levels - 1], self.coarsest_z, iter)

        for l in reversed(range(self.n_mg_levels - 1)):
            self.prolongate(l)
            for _ in range(self.pre_and_post_smoothing):
                self.smooth(l, 1)
                self.smooth(l, 0)

    def solve(self, max_iters=-1, eps=1e-12, tol=1e-12, use_fast_recover=False, verbose=False):
        """
        Solve a Poisson problem.

        :parameter max_iters: Specify the maximal iterations. -1 for no limit.
        :parameter eps: Specify a non-zero value to prevent ZeroDivisionError.
        :parameter abs_tol: Specify the absolute tolerance of loss.
        :parameter rel_tol: Specify the tolerance of loss relative to initial loss.
        """
        all_neumann = self.boundary_types.sum() == level_set_utils.SOLID * 2 * self.dim

        # self.r = b - Ax = b    since self.x = 0
        # self.p = self.r = self.r + 0 self.p

        if all_neumann:
            self.recenter(self.r[0])
        if self.use_multigrid:
            self.apply_preconditioner(iter=0, use_fast_recover=use_fast_recover)
        else:
            self.z[0].copy_from(self.r[0])

        self.update_p()

        self.reduce(self.z[0], self.r[0])
        old_zTr = self.sum[None]

        # Conjugate gradients
        it = 0
        start_t = time.time()
        while max_iters == -1 or it < max_iters:
            # self.alpha = rTr / pTAp
            self.compute_Ap()
            self.reduce(self.p, self.Ap)
            pAp = self.sum[None]
            self.alpha[None] = old_zTr / (pAp + eps)

            # self.x = self.x + self.alpha self.p
            self.update_x()

            # self.r = self.r - self.alpha self.Ap
            self.update_r()

            # check for convergence
            self.reduce(self.r[0], self.r[0])
            rTr = self.sum[None]

            if verbose:
                print(f"iter {it}, |residual|_2={math.sqrt(rTr)}")

            if rTr < tol:
                end_t = time.time()
                if verbose:
                    print(
                        "[MGPCG] Converged at iter: ",
                        it,
                        " with final error: ",
                        math.sqrt(rTr),
                        " using time: ",
                        end_t - start_t,
                    )
                return

            if all_neumann:
                self.recenter(self.r[0])
            # self.z = M^-1 self.r
            if self.use_multigrid:
                self.apply_preconditioner(iter=it + 1, use_fast_recover=use_fast_recover)
            else:
                self.z[0].copy_from(self.r[0])

            # self.beta = new_rTr / old_rTr
            self.reduce(self.z[0], self.r[0])

            # ! WARNING: NON-CONVERGENCE DETECTION
            if max_iters != -1 and it == max_iters - 1:
                write_grid_vtk(
                    self.r[0].shape,
                    1 / self.r[0].shape[2],
                    {"r": self.r[0]},
                    f"temp/debug_mgpcg_r_{it}.vtk",
                )
                print("Wrote debug r field at iter ", it)
                assert False, "MGPCG not converging, wrote debug file."

            new_zTr = self.sum[None]
            self.beta[None] = new_zTr / (old_zTr + eps)

            # self.p = self.z + self.beta self.p
            self.update_p()
            old_zTr = new_zTr

            it += 1

        end_t = time.time()
        if verbose:
            print(
                "[MGPCG] Return without converging at iter: ",
                it,
                " with final error: ",
                math.sqrt(rTr),
                " using time: ",
                end_t - start_t,
            )


class MGPCG_2(MGPCG):

    def __init__(self, boundary_types, mac_types, mac_alpha, cell_types, mac_usolid, N, base_level=3, real=float, use_update_alpha=True):
        super().__init__(
            boundary_types,
            mac_types,
            mac_alpha,
            cell_types,
            N,
            dim=2,
            base_level=base_level,
            real=real,
        )
        """
        mac_types: denotes the mac edge types
        cell_types: denotes the cell types
        """

        self.u_div = ti.field(float, shape=N)
        self.p = ti.field(float, shape=N)
        self.mac_usolid = mac_usolid  # single level
        self.use_update_alpha = use_update_alpha

    @ti.func
    def interp_solid_and_fluid(self, u_fluid, u_solid, alpha):
        """
        Interpolate the velocity of solid and fluid.
        """
        return u_fluid * alpha + u_solid * (1 - alpha)

    @ti.kernel
    def apply_bc(
        self,
        u_horizontal: ti.template(),
        u_vertical: ti.template(),
        t: int,
    ):
        """
        Neumann boundary conditions:
        mac_types == SOLID => u = u_bc
        """
        for i, j in self.mac_usolid.data[0]:
            if self.mac_types[0].data[0][i, j] == level_set_utils.SOLID:
                u_horizontal[t, i, j] = self.mac_usolid.data[0][i, j]

        for i, j in self.mac_usolid.data[1]:
            if self.mac_types[0].data[1][i, j] == level_set_utils.SOLID:
                u_vertical[t, i, j] = self.mac_usolid.data[1][i, j]

    @ti.kernel
    def apply_bc_adjoint(
        self,
        u_horizontal: ti.template(),
        u_vertical: ti.template(),
        t: int,
    ):
        """
        Neumann boundary conditions:
        mac_types == SOLID =>
        u.grad = 0.0;
        u_solid.grad = u.grad.
        ! Maybe only useful for Neumann BC.
        """
        for i, j in ti.ndrange(u_horizontal.shape[1], u_horizontal.shape[2]):
            if self.mac_types[0].data[0][i, j] == level_set_utils.SOLID:
                self.mac_usolid.data[0].grad[i, j] += u_horizontal.grad[t, i, j]
                u_horizontal.grad[t, i, j] = 0.0

        for i, j in ti.ndrange(u_vertical.shape[1], u_vertical.shape[2]):
            if self.mac_types[0].data[1][i, j] == level_set_utils.SOLID:
                self.mac_usolid.data[1].grad[i, j] += u_vertical.grad[t, i, j]
                u_vertical.grad[t, i, j] = 0.0

    @ti.kernel
    def divergence(
        self,
        u_horizontal: ti.template(),
        u_vertical: ti.template(),
        t: int,
    ):
        """
        u_div = div (alpha * u + (1 - alpha) * u_solid)
        laplace p = u_div
        """
        for i, j in self.u_div:
            if self.cell_types[0][i, j] == level_set_utils.FLUID:
                vl = self.interp_solid_and_fluid(
                    u_horizontal[t, i, j],
                    self.mac_usolid.data[0][i, j],
                    self.mac_alpha[0].data[0][i, j],
                )
                vr = self.interp_solid_and_fluid(
                    u_horizontal[t, i + 1, j],
                    self.mac_usolid.data[0][i + 1, j],
                    self.mac_alpha[0].data[0][i + 1, j],
                )
                vb = self.interp_solid_and_fluid(
                    u_vertical[t, i, j],
                    self.mac_usolid.data[1][i, j],
                    self.mac_alpha[0].data[1][i, j],
                )
                vt = self.interp_solid_and_fluid(
                    u_vertical[t, i, j + 1],
                    self.mac_usolid.data[1][i, j + 1],
                    self.mac_alpha[0].data[1][i, j + 1],
                )
                self.u_div[i, j] = vr - vl + vt - vb

    @ti.kernel
    def divergence_adjoint(
        self,
        u_horizontal: ti.template(),
        u_vertical: ti.template(),
        pressure: ti.template(),
        t: int,
    ):
        """
        p.grad = div u*.grad
        laplace y = -p.grad
        assume u_solid.grad = 0.0
        """
        for i, j in self.u_div:
            if self.cell_types[0][i, j] == level_set_utils.FLUID:
                vl = u_horizontal.grad[t, i, j]
                vr = u_horizontal.grad[t, i + 1, j]
                vb = u_vertical.grad[t, i, j]
                vt = u_vertical.grad[t, i, j + 1]
                self.u_div[i, j] = -(vr - vl + vt - vb) - pressure.grad[t, i, j]

    @ti.kernel
    def subtract_grad_p(
        self,
        u_horizontal: ti.template(),
        u_vertical: ti.template(),
        t: int,
    ):
        """
        sample: if the index is out of bounds, return the most adjacent value.
        Different Interface:
        1. fluid-fluid: u = u - grad p
        2. fluid-solid: u = solid_velocity
        3. fluid-air: u = u - grad p, but p_boundary = 0.
        """

        u_dim, v_dim = self.p.shape
        for i, j in ti.ndrange(u_horizontal.shape[1], u_horizontal.shape[2]):
            pr = sample2D(self.p, i, j)
            pl = sample2D(self.p, i - 1, j)

            # boundary conditions: FLUID-AIR
            if i - 1 < 0 and self.mac_types[0].data[0][i, j] == level_set_utils.AIR:
                pl = 0
            if i >= u_dim and self.mac_types[0].data[0][i, j] == level_set_utils.AIR:
                pr = 0

            # if Fluid-Fluid
            if self.mac_types[0].data[0][i, j] != level_set_utils.SOLID:
                u_horizontal[t, i, j] -= pr - pl

        for i, j in ti.ndrange(u_vertical.shape[1], u_vertical.shape[2]):
            pt = sample2D(self.p, i, j)
            pb = sample2D(self.p, i, j - 1)

            # boundary conditions: FLUID-AIR
            if j - 1 < 0 and self.mac_types[0].data[1][i, j] == level_set_utils.AIR:
                pb = 0
            if j >= v_dim and self.mac_types[0].data[1][i, j] == level_set_utils.AIR:
                pt = 0

            # if Fluid-Fluid
            if self.mac_types[0].data[1][i, j] != level_set_utils.SOLID:
                u_vertical[t, i, j] -= pt - pb

    @ti.kernel
    def subtract_y_adjoint(
        self,
        u_horizontal: ti.template(),
        u_vertical: ti.template(),
        u_x: ti.template(),
        u_y: ti.template(),
        pressure: ti.template(),
        t: int,
        use_update_alpha: bool,
    ):
        """
        some gradient will be transferred to u_solid in apply_bc step.
        u.grad = u*.grad + grad y * alpha
        u_solid.grad = - grad y * alpha
        alpha.grad = grad y * (u - u_solid - grad p)
        NOTE: if use_update_alpha is False, there's no need to store mac_u (divergent field).
        """
        u_dim, v_dim = self.p.shape
        for i, j in ti.ndrange(u_horizontal.shape[1], u_horizontal.shape[2]):
            yr = sample2D(self.p, i, j)
            yl = sample2D(self.p, i - 1, j)
            pr = sample2D_with_time(pressure, i, j, t)
            pl = sample2D_with_time(pressure, i - 1, j, t)

            # boundary conditions: FLUID-AIR
            if i - 1 < 0 and self.mac_types[0].data[0][i, j] == level_set_utils.AIR:
                yl, pl = 0, 0
            if i >= u_dim and self.mac_types[0].data[0][i, j] == level_set_utils.AIR:
                yr, pr = 0, 0

            u_x.grad[t, i, j] += u_horizontal.grad[t, i, j] + (yr - yl) * self.mac_alpha[0].data[0][i, j]
            self.mac_usolid.data[0].grad[i, j] -= (yr - yl) * self.mac_alpha[0].data[0][i, j]

            # if Fluid-Fluid/Empty: ux_alpha.grad = - grad y * (u - u_solid - grad p)
            if self.mac_types[0].data[0][i, j] != level_set_utils.SOLID and use_update_alpha:
                self.mac_alpha[0].data[0].grad[i, j] += (u_x[t, i, j] - self.mac_usolid.data[0][i, j] - (pr - pl)) * (yr - yl)

        for i, j in ti.ndrange(u_vertical.shape[1], u_vertical.shape[2]):
            yt = sample2D(self.p, i, j)
            yb = sample2D(self.p, i, j - 1)
            pt = sample2D_with_time(pressure, i, j, t)
            pb = sample2D_with_time(pressure, i, j - 1, t)

            # boundary conditions: FLUID-AIR
            if j - 1 < 0 and self.mac_types[0].data[1][i, j] == level_set_utils.AIR:
                yb, pb = 0, 0
            if j >= v_dim and self.mac_types[0].data[1][i, j] == level_set_utils.AIR:
                yt, pt = 0, 0

            u_y.grad[t, i, j] += u_vertical.grad[t, i, j] + (yt - yb) * self.mac_alpha[0].data[1][i, j]
            self.mac_usolid.data[1].grad[i, j] -= (yt - yb) * self.mac_alpha[0].data[1][i, j]
            # if Fluid-Fluid/Empty: uy_alpha.grad = - grad y * (u - u_solid - grad p)
            if self.mac_types[0].data[1][i, j] != level_set_utils.SOLID and use_update_alpha:
                self.mac_alpha[0].data[1].grad[i, j] += (u_y[t, i, j] - self.mac_usolid.data[1][i, j] - (pt - pb)) * (yt - yb)

    def solve_pressure_MGPCG(self, use_fast_recover=False, verbose=False):
        self.init(self.u_div, -1)
        self.solve(
            max_iters=400,
            tol=1e-12,
            use_fast_recover=use_fast_recover,
            verbose=verbose,
        )
        self.get_result(self.p)

    def Poisson(self, mac_u, pressure, t, z_ckpt=None, use_fast_recover=False, verbose=False):
        """
        u_alpha:
        - data[0]: (res_x + 1, res_y).
        - data[1]: (res_x, res_y + 1).
        - Denotes the fluid and solid percentage of the cell edge (2D) or cell face (3D).
        u_solid:
        - data[0]: (res_x + 1, res_y).
        - data[1]: (res_x, res_y + 1).
        - Denotes the velocity of the solid edge (2D) or face (3D).
        """
        self.apply_bc(*mac_u.data, t)
        self.divergence(*mac_u.data, t)

        # recover coarsest z
        if z_ckpt is not None and use_fast_recover:
            copy3D_with_src_time(z_ckpt, self.coarsest_z, t)  # 2D + 1D

        self.solve_pressure_MGPCG(
            use_fast_recover=use_fast_recover,
            verbose=verbose,
        )

        # checkpoint grid p and coarsest z
        copy2D_with_dst_time(self.p, pressure, t)
        if z_ckpt is not None:
            copy3D_with_dst_time(self.coarsest_z, z_ckpt, t)  # 2D + 1D

        self.subtract_grad_p(*mac_u.data, t)
        self.apply_bc(*mac_u.data, t)

    def Poisson_adjoint(self, mac_uprime, mac_u, pressure, t, use_update_alpha=True, verbose=False):
        """
        u_prime.grad -> u.grad
        u_prime.grad -> u_alpha.grad
        u_alpha.grad -> u_solid.grad
        """
        # ? debug: whether to do shape optimization.
        use_update_alpha = self.use_update_alpha & use_update_alpha

        # u*.grad -> u_solid.grad
        self.apply_bc_adjoint(*mac_uprime.data, t)
        # div_p = div alpha * u*.grad
        self.divergence_adjoint(*mac_uprime.data, pressure, t)
        # laplacian alpha * y = div_p, get scalar field y.
        self.solve_pressure_MGPCG(verbose=verbose)
        # u*.grad -> u.grad, alpha.grad, u_solid.grad
        self.subtract_y_adjoint(*mac_uprime.data, *mac_u.data, pressure, t, use_update_alpha)
        # u.grad -> u_solid.grad
        self.apply_bc_adjoint(*mac_u.data, t)


class MGPCG_3(MGPCG):

    def __init__(self, boundary_types, mac_types, mac_alpha, cell_types, mac_usolid, N, base_level=3, real=float, use_update_alpha=True):
        super().__init__(
            boundary_types,
            mac_types,
            mac_alpha,
            cell_types,
            N,
            dim=3,
            base_level=base_level,
            real=real,
        )
        """
        mac_types: denotes the mac edge types
        cell_types: denotes the cell types
        """

        self.u_div = ti.field(float, shape=N)
        self.p = ti.field(float, shape=N)
        self.mac_usolid = mac_usolid  # single level
        self.use_update_alpha = use_update_alpha

    @ti.func
    def interp_solid_and_fluid(self, u_fluid, u_solid, alpha):
        """
        Interpolate the velocity of solid and fluid.
        """
        return u_fluid * alpha + u_solid * (1 - alpha)

    @ti.kernel
    def apply_bc(
        self,
        u_horizontal: ti.template(),
        u_vertical: ti.template(),
        u_depth: ti.template(),
        t: int,
    ):
        """
        Neumann boundary conditions:
        mac_types == SOLID => u = u_bc
        """
        for i, j, k in self.mac_usolid.data[0]:
            if self.mac_types[0].data[0][i, j, k] == level_set_utils.SOLID:
                u_horizontal[t, i, j, k] = self.mac_usolid.data[0][i, j, k]

        for i, j, k in self.mac_usolid.data[1]:
            if self.mac_types[0].data[1][i, j, k] == level_set_utils.SOLID:
                u_vertical[t, i, j, k] = self.mac_usolid.data[1][i, j, k]

        for i, j, k in self.mac_usolid.data[2]:
            if self.mac_types[0].data[2][i, j, k] == level_set_utils.SOLID:
                u_depth[t, i, j, k] = self.mac_usolid.data[2][i, j, k]

    @ti.kernel
    def apply_bc_adjoint(
        self,
        u_horizontal: ti.template(),
        u_vertical: ti.template(),
        u_depth: ti.template(),
        t: int,
    ):
        """
        Neumann boundary conditions:
        mac_types == SOLID =>
        u.grad = 0.0;
        u_solid.grad = u.grad.
        ! Maybe only useful for Neumann BC.
        """
        for i, j, k in ti.ndrange(u_horizontal.shape[1], u_horizontal.shape[2], u_horizontal.shape[3]):
            if self.mac_types[0].data[0][i, j, k] == level_set_utils.SOLID:
                self.mac_usolid.data[0].grad[i, j, k] += u_horizontal.grad[t, i, j, k]
                u_horizontal.grad[t, i, j, k] = 0.0

        for i, j, k in ti.ndrange(u_vertical.shape[1], u_vertical.shape[2], u_vertical.shape[3]):
            if self.mac_types[0].data[1][i, j, k] == level_set_utils.SOLID:
                self.mac_usolid.data[1].grad[i, j, k] += u_vertical.grad[t, i, j, k]
                u_vertical.grad[t, i, j, k] = 0.0

        for i, j, k in ti.ndrange(u_depth.shape[1], u_depth.shape[2], u_depth.shape[3]):
            if self.mac_types[0].data[2][i, j, k] == level_set_utils.SOLID:
                self.mac_usolid.data[2].grad[i, j, k] += u_depth.grad[t, i, j, k]
                u_depth.grad[t, i, j, k] = 0.0

    @ti.kernel
    def divergence(
        self,
        u_horizontal: ti.template(),
        u_vertical: ti.template(),
        u_depth: ti.template(),
        t: int,
    ):
        """
        u_div = div (alpha * u + (1 - alpha) * u_solid)
        laplace p = u_div
        """
        for i, j, k in self.u_div:
            if self.cell_types[0][i, j, k] == level_set_utils.FLUID:
                vl = self.interp_solid_and_fluid(
                    u_horizontal[t, i, j, k],
                    self.mac_usolid.data[0][i, j, k],
                    self.mac_alpha[0].data[0][i, j, k],
                )
                vr = self.interp_solid_and_fluid(
                    u_horizontal[t, i + 1, j, k],
                    self.mac_usolid.data[0][i + 1, j, k],
                    self.mac_alpha[0].data[0][i + 1, j, k],
                )
                vb = self.interp_solid_and_fluid(
                    u_vertical[t, i, j, k],
                    self.mac_usolid.data[1][i, j, k],
                    self.mac_alpha[0].data[1][i, j, k],
                )
                vt = self.interp_solid_and_fluid(
                    u_vertical[t, i, j + 1, k],
                    self.mac_usolid.data[1][i, j + 1, k],
                    self.mac_alpha[0].data[1][i, j + 1, k],
                )
                vn = self.interp_solid_and_fluid(
                    u_depth[t, i, j, k],
                    self.mac_usolid.data[2][i, j, k],
                    self.mac_alpha[0].data[2][i, j, k],
                )
                vf = self.interp_solid_and_fluid(
                    u_depth[t, i, j, k + 1],
                    self.mac_usolid.data[2][i, j, k + 1],
                    self.mac_alpha[0].data[2][i, j, k + 1],
                )
                self.u_div[i, j, k] = vr - vl + vt - vb + vf - vn

    @ti.kernel
    def divergence_adjoint(
        self,
        u_horizontal: ti.template(),
        u_vertical: ti.template(),
        u_depth: ti.template(),
        pressure: ti.template(),
        t: int,
    ):
        """
        p.grad = div u*.grad
        laplace y = -p.grad
        """
        for i, j, k in self.u_div:
            if self.cell_types[0][i, j, k] == level_set_utils.FLUID:
                vl = u_horizontal.grad[t, i, j, k]
                vr = u_horizontal.grad[t, i + 1, j, k]
                vb = u_vertical.grad[t, i, j, k]
                vt = u_vertical.grad[t, i, j + 1, k]
                vn = u_depth.grad[t, i, j, k]
                vf = u_depth.grad[t, i, j, k + 1]
                self.u_div[i, j, k] = -(vr - vl + vt - vb + vf - vn) - pressure.grad[t, i, j, k]

    @ti.kernel
    def subtract_grad_p(
        self,
        u_horizontal: ti.template(),
        u_vertical: ti.template(),
        u_depth: ti.template(),
        t: int,
    ):
        """
        sample: if the index is out of bounds, return the most adjacent value.
        Different Interface:
        1. fluid-fluid: u = u - grad p
        2. fluid-solid: u = solid_velocity
        3. fluid-air: u = u - grad p, but p_boundary = 0.
        """

        u_dim, v_dim, w_dim = self.p.shape
        for i, j, k in ti.ndrange(u_horizontal.shape[1], u_horizontal.shape[2], u_horizontal.shape[3]):
            pr = sample3D(self.p, i, j, k)
            pl = sample3D(self.p, i - 1, j, k)

            # boundary conditions: FLUID-AIR
            if i - 1 < 0 and self.mac_types[0].data[0][i, j, k] == level_set_utils.AIR:
                pl = 0
            if i >= u_dim and self.mac_types[0].data[0][i, j, k] == level_set_utils.AIR:
                pr = 0

            # if Fluid-Fluid
            if self.mac_types[0].data[0][i, j, k] != level_set_utils.SOLID:
                u_horizontal[t, i, j, k] -= pr - pl

        for i, j, k in ti.ndrange(u_vertical.shape[1], u_vertical.shape[2], u_vertical.shape[3]):
            pt = sample3D(self.p, i, j, k)
            pb = sample3D(self.p, i, j - 1, k)

            # boundary conditions: FLUID-AIR
            if j - 1 < 0 and self.mac_types[0].data[1][i, j, k] == level_set_utils.AIR:
                pb = 0
            if j >= v_dim and self.mac_types[0].data[1][i, j, k] == level_set_utils.AIR:
                pt = 0

            # if Fluid-Fluid
            if self.mac_types[0].data[1][i, j, k] != level_set_utils.SOLID:
                u_vertical[t, i, j, k] -= pt - pb

        for i, j, k in ti.ndrange(u_depth.shape[1], u_depth.shape[2], u_depth.shape[3]):
            pf = sample3D(self.p, i, j, k)
            pn = sample3D(self.p, i, j, k - 1)

            # boundary conditions: FLUID-AIR
            if k - 1 < 0 and self.mac_types[0].data[2][i, j, k] == level_set_utils.AIR:
                pn = 0
            if k >= w_dim and self.mac_types[0].data[2][i, j, k] == level_set_utils.AIR:
                pf = 0

            # if Fluid-Fluid
            if self.mac_types[0].data[2][i, j, k] != level_set_utils.SOLID:
                u_depth[t, i, j, k] -= pf - pn

    @ti.kernel
    def subtract_y_adjoint(
        self,
        u_horizontal: ti.template(),
        u_vertical: ti.template(),
        u_depth: ti.template(),
        u_x: ti.template(),
        u_y: ti.template(),
        u_z: ti.template(),
        pressure: ti.template(),
        t: int,
        use_update_alpha: bool,
    ):
        """
        some gradient will be transferred to u_solid in apply_bc step.
        u.grad = u*.grad + grad y * alpha
        u_solid.grad = - grad y * alpha
        alpha.grad = grad y * (u - u_solid - grad p)
        NOTE: if use_update_alpha is False, there's no need to store mac_u (divergent field).
        """
        u_dim, v_dim, w_dim = self.p.shape
        for i, j, k in ti.ndrange(u_horizontal.shape[1], u_horizontal.shape[2], u_horizontal.shape[3]):
            yr = sample3D(self.p, i, j, k)
            yl = sample3D(self.p, i - 1, j, k)
            pr = sample3D_with_time(pressure, i, j, k, t)
            pl = sample3D_with_time(pressure, i - 1, j, k, t)

            # boundary conditions: FLUID-AIR
            if i - 1 < 0 and self.mac_types[0].data[0][i, j, k] == level_set_utils.AIR:
                yl, pl = 0, 0
            if i >= u_dim and self.mac_types[0].data[0][i, j, k] == level_set_utils.AIR:
                yr, pr = 0, 0

            u_x.grad[t, i, j, k] += u_horizontal.grad[t, i, j, k] + (yr - yl) * self.mac_alpha[0].data[0][i, j, k]
            self.mac_usolid.data[0].grad[i, j, k] -= (yr - yl) * self.mac_alpha[0].data[0][i, j, k]

            # if Fluid-Fluid/Empty: ux_alpha.grad = - grad y * (u - u_solid - grad p)
            if self.mac_types[0].data[0][i, j, k] != level_set_utils.SOLID and use_update_alpha:
                self.mac_alpha[0].data[0].grad[i, j, k] += (u_x[t, i, j, k] - self.mac_usolid.data[0][i, j, k] - (pr - pl)) * (yr - yl)

        for i, j, k in ti.ndrange(u_vertical.shape[1], u_vertical.shape[2], u_vertical.shape[3]):
            yt = sample3D(self.p, i, j, k)
            yb = sample3D(self.p, i, j - 1, k)
            pt = sample3D_with_time(pressure, i, j, k, t)
            pb = sample3D_with_time(pressure, i, j - 1, k, t)

            # boundary conditions: FLUID-AIR
            if j - 1 < 0 and self.mac_types[0].data[1][i, j, k] == level_set_utils.AIR:
                yb, pb = 0, 0
            if j >= v_dim and self.mac_types[0].data[1][i, j, k] == level_set_utils.AIR:
                yt, pt = 0, 0

            u_y.grad[t, i, j, k] += u_vertical.grad[t, i, j, k] + (yt - yb) * self.mac_alpha[0].data[1][i, j, k]
            self.mac_usolid.data[1].grad[i, j, k] -= (yt - yb) * self.mac_alpha[0].data[1][i, j, k]

            # if Fluid-Fluid/Empty: uy_alpha.grad = - grad y * (u - u_solid - grad p)
            if self.mac_types[0].data[1][i, j, k] != level_set_utils.SOLID and use_update_alpha:
                self.mac_alpha[0].data[1].grad[i, j, k] += (u_y[t, i, j, k] - self.mac_usolid.data[1][i, j, k] - (pt - pb)) * (yt - yb)

        for i, j, k in ti.ndrange(u_depth.shape[1], u_depth.shape[2], u_depth.shape[3]):
            yf = sample3D(self.p, i, j, k)
            yn = sample3D(self.p, i, j, k - 1)
            pf = sample3D_with_time(pressure, i, j, k, t)
            pn = sample3D_with_time(pressure, i, j, k - 1, t)

            # boundary conditions: FLUID-AIR
            if k - 1 < 0 and self.mac_types[0].data[2][i, j, k] == level_set_utils.AIR:
                yn, pn = 0, 0
            if k >= w_dim and self.mac_types[0].data[2][i, j, k] == level_set_utils.AIR:
                yf, pf = 0, 0

            u_z.grad[t, i, j, k] += u_depth.grad[t, i, j, k] + (yf - yn) * self.mac_alpha[0].data[2][i, j, k]
            self.mac_usolid.data[2].grad[i, j, k] -= (yf - yn) * self.mac_alpha[0].data[2][i, j, k]

            # if Fluid-Fluid/Empty: uz_alpha.grad = - grad y * (u - u_solid - grad p)
            if self.mac_types[0].data[2][i, j, k] != level_set_utils.SOLID and use_update_alpha:
                self.mac_alpha[0].data[2].grad[i, j, k] += (u_z[t, i, j, k] - self.mac_usolid.data[2][i, j, k] - (pf - pn)) * (yf - yn)

    def solve_pressure_MGPCG(self, use_fast_recover=False, verbose=False):
        self.init(self.u_div, -1)
        self.solve(
            max_iters=400,
            tol=1.0e-12,
            use_fast_recover=use_fast_recover,
            verbose=verbose,
        )
        self.get_result(self.p)

    def Poisson(self, mac_u, pressure, t, z_ckpt=None, use_fast_recover=False, verbose=False):
        """
        u_alpha:
        - data[0]: (res_x + 1, res_y, res_z).
        - data[1]: (res_x, res_y + 1, res_z).
        - data[2]: (res_x, res_y, res_z + 1).
        - Denotes the fluid and solid percentage of the cell edge (2D) or cell face (3D).
        u_solid:
        - data[0]: (res_x + 1, res_y, res_z).
        - data[1]: (res_x, res_y + 1, res_z).
        - data[2]: (res_x, res_y, res_z + 1).
        - Denotes the velocity of the solid edge (2D) or face (3D).
        """
        self.apply_bc(*mac_u.data, t)
        self.divergence(*mac_u.data, t)

        # recover coarsest z
        if z_ckpt is not None and use_fast_recover:
            copy4D_with_src_time(z_ckpt, self.coarsest_z, t)  # 3D + 1D

        self.solve_pressure_MGPCG(
            use_fast_recover=use_fast_recover,
            verbose=verbose,
        )

        # checkpoint grid p and coarsest z
        copy3D_with_dst_time(self.p, pressure, t)
        if z_ckpt is not None:
            copy4D_with_dst_time(self.coarsest_z, z_ckpt, t)  # 3D + 1D

        self.subtract_grad_p(*mac_u.data, t)
        self.apply_bc(*mac_u.data, t)

    def Poisson_adjoint(self, mac_uprime, mac_u, pressure, t, use_update_alpha=True, verbose=False):
        """
        u_prime.grad -> u.grad
        u_prime.grad -> u_alpha.grad
        u_alpha.grad -> u_solid.grad
        """
        # ? debug: whether to do shape optimization.
        use_update_alpha = self.use_update_alpha & use_update_alpha

        # u*.grad -> u_solid.grad
        self.apply_bc_adjoint(*mac_uprime.data, t)
        # div_p = div alpha * u*.grad
        self.divergence_adjoint(*mac_uprime.data, pressure, t)
        # laplacian alpha * y = div_p, get scalar field y.
        self.solve_pressure_MGPCG(verbose=verbose)
        # u*.grad -> u.grad, alpha.grad, u_solid.grad
        self.subtract_y_adjoint(*mac_uprime.data, *mac_u.data, pressure, t, use_update_alpha)
        # u.grad -> u_solid.grad
        self.apply_bc_adjoint(*mac_u.data, t)
