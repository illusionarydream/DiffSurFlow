import math
import time
import numpy as np

from taichi_utils import *
import level_set_utils


@ti.data_oriented
class MGPCG:
    """
    Grid-based MGPCG solver for the possion equation.

    .. note::

        This solver only runs on CPU and CUDA backends since it requires the
        ``pointer`` SNode.
    """

    def __init__(self, boundary_types, mac_types, cell_types, N, dim=2, base_level=3, real=float):
        """
        :parameter boundary_types: Boundary types of the grid.
        :parameter mac_types: mac edge type, including FLUID, SOLID, AIR.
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

        # setup sparse simulation data arrays
        self.r = [ti.field(dtype=self.real) for _ in range(self.n_mg_levels)]  # residual
        self.z = [ti.field(dtype=self.real) for _ in range(self.n_mg_levels)]  # M^-1 self.r
        self.x = ti.field(dtype=self.real)  # solution
        self.p = ti.field(dtype=self.real)  # conjugate gradient
        self.Ap = ti.field(dtype=self.real)  # matrix-vector product
        self.alpha = ti.field(dtype=self.real)  # step size
        self.beta = ti.field(dtype=self.real)  # step size
        self.sum = ti.field(dtype=self.real)  # storage for reductions
        self.r_mean = ti.field(dtype=self.real)  # storage for avg of r
        self.num_entries = math.prod(self.N)

        indices = ti.ijk if self.dim == 3 else ti.ij
        self.grid = ti.root.pointer(indices, [n // 4 for n in self.N]).dense(indices, 4).place(self.x, self.p, self.Ap)

        for l in range(self.n_mg_levels):
            self.grid = ti.root.pointer(indices, [n // (4 * 2**l) for n in self.N]).dense(indices, 4).place(self.r[l], self.z[l])

        ti.root.place(self.alpha, self.beta, self.sum, self.r_mean)

        # field will be updated online automatically
        self.boundary_types = boundary_types
        self.cell_types = cell_types
        self.mac_types = mac_types  # multi-level

    @ti.func
    def init_r(self, I, r_I):
        self.r[0][I] = r_I
        self.z[0][I] = 0
        self.Ap[I] = 0
        self.p[I] = 0
        self.x[I] = 0

    @ti.kernel
    def init(self, r: ti.template(), k: ti.template()):
        """
        Set up the solver for $\nabla^2 x = k r$, a scaled Poisson problem.
        :parameter k: (scalar) A scaling factor of the right-hand side.
        :parameter r: (ti.field) Unscaled right-hand side.
        """
        for I in ti.grouped(ti.ndrange(*self.N)):
            self.init_r(I, r[I] * k)

    @ti.kernel
    def get_result(self, x: ti.template()):
        """
        Get the solution field.

        :parameter x: (ti.field) The field to store the solution
        """
        for I in ti.grouped(ti.ndrange(*self.N)):
            x[I] = self.x[I]

    @ti.func
    def neighbor_sum(self, x, I, ux_alpha, uy_alpha, ux_types, uy_types):
        """
        mac_type[i', j'] == Fluid => Ap[i', j'] += alpha * p[i', j']
        """
        ret = ti.cast(0.0, self.real)
        i, j = I[0], I[1]
        if ux_types[i, j] == level_set_utils.FLUID:
            ret += ux_alpha[i, j] * sample(x, i - 1, j)
        if ux_types[i + 1, j] == level_set_utils.FLUID:
            ret += ux_alpha[i + 1, j] * sample(x, i + 1, j)
        if uy_types[i, j] == level_set_utils.FLUID:
            ret += uy_alpha[i, j] * sample(x, i, j - 1)
        if uy_types[i, j + 1] == level_set_utils.FLUID:
            ret += uy_alpha[i, j + 1] * sample(x, i, j + 1)
        return ret

    @ti.func
    def num_fluid_neighbors(self, x, I, ux_alpha, uy_alpha):
        """
        Adiag(i, j) += alpha
        Fluid-Fluid: (0, 1]
        Fluid-Solid: {0}
        Fluid-Air: {1}
        """
        num = ux_alpha[I[0], I[1]] + uy_alpha[I[0], I[1]] + ux_alpha[I[0] + 1, I[1]] + uy_alpha[I[0], I[1] + 1]
        return num

    @ti.kernel
    def compute_Ap(self, ux_alpha: ti.template(), uy_alpha: ti.template()):
        # ! only support 2D for now
        for I in ti.grouped(self.Ap):
            # only compute Ap for fluid cells
            if self.cell_types[0][I] == level_set_utils.FLUID:
                multiplier = self.num_fluid_neighbors(self.p, I, ux_alpha, uy_alpha)
                self.Ap[I] = multiplier * self.p[I] - self.neighbor_sum(
                    self.p,
                    I,
                    ux_alpha,
                    uy_alpha,
                    self.mac_types[0].data[0],
                    self.mac_types[0].data[1],
                )

    @ti.kernel
    def get_Ap(self, p: ti.template(), Ap: ti.template(), ux_alpha: ti.template(), uy_alpha: ti.template()):
        for I in ti.grouped(Ap):
            # only compute Ap for fluid cells
            if self.cell_types[0][I] == level_set_utils.FLUID:
                multiplier = self.num_fluid_neighbors(p, I, ux_alpha, uy_alpha)
                Ap[I] = multiplier * p[I] - self.neighbor_sum(
                    p,
                    I,
                    ux_alpha,
                    uy_alpha,
                    self.mac_types[0].data[0],
                    self.mac_types[0].data[1],
                )

    @ti.kernel
    def reduce(self, p: ti.template(), q: ti.template()):
        self.sum[None] = 0
        for I in ti.grouped(p):
            if self.cell_types[0][I] == level_set_utils.FLUID:
                self.sum[None] += p[I] * q[I]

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
    def restrict(self, l: ti.template(), ux_alpha: ti.template(), uy_alpha: ti.template(), ux_types: ti.template(), uy_types: ti.template()):
        for I in ti.grouped(self.r[l]):
            if self.cell_types[l][I] == level_set_utils.FLUID:
                multiplier = self.num_fluid_neighbors(self.z[l], I, ux_alpha, uy_alpha)
                res = self.r[l][I] - (
                    multiplier * self.z[l][I]
                    - self.neighbor_sum(
                        self.z[l],
                        I,
                        ux_alpha,
                        uy_alpha,
                        ux_types,
                        uy_types,
                    )
                )
                self.r[l + 1][I // 2] += res * 1.0 / (self.dim - 1.0)

    @ti.kernel
    def prolongate(self, l: ti.template()):
        for I in ti.grouped(self.z[l]):
            if self.cell_types[l][I] == level_set_utils.FLUID:
                self.z[l][I] += self.z[l + 1][I // 2]

    @ti.kernel
    def smooth(
        self,
        l: ti.template(),
        phase: ti.template(),
        ux_alpha: ti.template(),
        uy_alpha: ti.template(),
        ux_types: ti.template(),
        uy_types: ti.template(),
    ):
        # phase = red/black Gauss-Seidel phase
        for I in ti.grouped(self.r[l]):
            if (I.sum()) & 1 == phase and self.cell_types[l][I] == level_set_utils.FLUID:
                multiplier = self.num_fluid_neighbors(self.z[l], I, ux_alpha, uy_alpha)
                self.z[l][I] = (
                    self.r[l][I]
                    + self.neighbor_sum(
                        self.z[l],
                        I,
                        ux_alpha,
                        uy_alpha,
                        ux_types,
                        uy_types,
                    )
                ) / multiplier

    @ti.kernel
    def recenter(self, r: ti.template()):  # so that the mean value of r is 0
        self.r_mean[None] = 0.0
        for I in ti.grouped(r):
            if self.cell_types[0][I] == level_set_utils.FLUID:
                self.r_mean[None] += r[I] / self.num_entries
        for I in ti.grouped(r):
            if self.cell_types[0][I] == level_set_utils.FLUID:
                r[I] -= self.r_mean[None]

    def apply_preconditioner(self, u_alpha):
        self.z[0].fill(0)
        for l in range(self.n_mg_levels - 1):
            for _ in range(self.pre_and_post_smoothing):
                self.smooth(
                    l,
                    0,
                    u_alpha[l].data[0],
                    u_alpha[l].data[1],
                    self.mac_types[l].data[0],
                    self.mac_types[l].data[1],
                )
                self.smooth(
                    l,
                    1,
                    u_alpha[l].data[0],
                    u_alpha[l].data[1],
                    self.mac_types[l].data[0],
                    self.mac_types[l].data[1],
                )
            self.z[l + 1].fill(0)
            self.r[l + 1].fill(0)
            self.restrict(
                l,
                u_alpha[l].data[0],
                u_alpha[l].data[1],
                self.mac_types[l].data[0],
                self.mac_types[l].data[1],
            )

        for _ in range(self.bottom_smoothing // 2):
            self.smooth(
                self.n_mg_levels - 1,
                0,
                u_alpha[self.n_mg_levels - 1].data[0],
                u_alpha[self.n_mg_levels - 1].data[1],
                self.mac_types[self.n_mg_levels - 1].data[0],
                self.mac_types[self.n_mg_levels - 1].data[1],
            )
            self.smooth(
                self.n_mg_levels - 1,
                1,
                u_alpha[self.n_mg_levels - 1].data[0],
                u_alpha[self.n_mg_levels - 1].data[1],
                self.mac_types[self.n_mg_levels - 1].data[0],
                self.mac_types[self.n_mg_levels - 1].data[1],
            )
        for _ in range(self.bottom_smoothing // 2):
            self.smooth(
                self.n_mg_levels - 1,
                1,
                u_alpha[self.n_mg_levels - 1].data[0],
                u_alpha[self.n_mg_levels - 1].data[1],
                self.mac_types[self.n_mg_levels - 1].data[0],
                self.mac_types[self.n_mg_levels - 1].data[1],
            )
            self.smooth(
                self.n_mg_levels - 1,
                0,
                u_alpha[self.n_mg_levels - 1].data[0],
                u_alpha[self.n_mg_levels - 1].data[1],
                self.mac_types[self.n_mg_levels - 1].data[0],
                self.mac_types[self.n_mg_levels - 1].data[1],
            )

        for l in reversed(range(self.n_mg_levels - 1)):
            self.prolongate(l)
            for _ in range(self.pre_and_post_smoothing):
                self.smooth(
                    l,
                    1,
                    u_alpha[l].data[0],
                    u_alpha[l].data[1],
                    self.mac_types[l].data[0],
                    self.mac_types[l].data[1],
                )
                self.smooth(
                    l,
                    0,
                    u_alpha[l].data[0],
                    u_alpha[l].data[1],
                    self.mac_types[l].data[0],
                    self.mac_types[l].data[1],
                )

    def solve(self, u_alpha, max_iters=-1, eps=1e-12, tol=1e-12, verbose=False):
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
            self.apply_preconditioner(u_alpha)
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
            self.compute_Ap(u_alpha[0].data[0], u_alpha[0].data[1])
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
                self.apply_preconditioner(u_alpha)
            else:
                self.z[0].copy_from(self.r[0])

            # self.beta = new_rTr / old_rTr
            self.reduce(self.z[0], self.r[0])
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
    def __init__(self, boundary_types, cell_types, mac_types, N, base_level=3, real=float):
        super().__init__(
            boundary_types,
            mac_types,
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
        self.cell_types = cell_types
        self.mac_types = mac_types  # multi-level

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
        ux_solid: ti.template(),
        uy_solid: ti.template(),
    ):
        """
        Neumann boundary conditions:
        mac_types == SOLID => u = u_bc
        """
        for I in ti.grouped(u_horizontal):
            if self.mac_types[0].data[0][I] == level_set_utils.SOLID:
                u_horizontal[I] = ux_solid[I]

        for I in ti.grouped(u_vertical):
            if self.mac_types[0].data[1][I] == level_set_utils.SOLID:
                u_vertical[I] = uy_solid[I]

    @ti.kernel
    def divergence(
        self,
        u_horizontal: ti.template(),
        u_vertical: ti.template(),
        ux_alpha: ti.template(),
        uy_alpha: ti.template(),
        ux_solid: ti.template(),
        uy_solid: ti.template(),
    ):
        """
        real_u = u_fluid * alpha + u_solid * (1 - alpha)
        Neumann BC: alpha = 0, real_u = u_solid
        """
        for i, j in self.u_div:
            if self.cell_types[0][i, j] == level_set_utils.FLUID:
                vl = self.interp_solid_and_fluid(
                    u_horizontal[i, j],
                    ux_solid[i, j],
                    ux_alpha[i, j],
                )
                vr = self.interp_solid_and_fluid(
                    u_horizontal[i + 1, j],
                    ux_solid[i + 1, j],
                    ux_alpha[i + 1, j],
                )
                vb = self.interp_solid_and_fluid(
                    u_vertical[i, j],
                    uy_solid[i, j],
                    uy_alpha[i, j],
                )
                vt = self.interp_solid_and_fluid(
                    u_vertical[i, j + 1],
                    uy_solid[i, j + 1],
                    uy_alpha[i, j + 1],
                )
                self.u_div[i, j] = vr - vl + vt - vb

    @ti.kernel
    def subtract_grad_p(
        self,
        u_horizontal: ti.template(),
        u_vertical: ti.template(),
        pressure_x: ti.template(),
        pressure_y: ti.template(),
    ):
        """
        sample: if the index is out of bounds, return the most adjacent value.
        Different Interface:
        1. fluid-fluid: u = u - grad(p)
        2. fluid-solid: u = solid_velocity
        3. fluid-air: u = u - grad(p), but p_boundary = 0.
        """

        u_dim, v_dim = self.p.shape
        for i, j in u_horizontal:
            pr = sample(self.p, i, j)
            pl = sample(self.p, i - 1, j)

            # boundary conditions: FLUID-AIR
            if i - 1 < 0 and self.mac_types[0].data[0][i, j] == level_set_utils.AIR:
                pl = 0
            if i >= u_dim and self.mac_types[0].data[0][i, j] == level_set_utils.AIR:
                pr = 0

            # if Fluid-Fluid
            if self.mac_types[0].data[0][i, j] != level_set_utils.SOLID:
                u_horizontal[i, j] -= pr - pl
                pressure_x[i, j] = pr - pl

        for i, j in u_vertical:
            pt = sample(self.p, i, j)
            pb = sample(self.p, i, j - 1)

            # boundary conditions: FLUID-AIR
            if j - 1 < 0 and self.mac_types[0].data[1][i, j] == level_set_utils.AIR:
                pb = 0
            if j >= v_dim and self.mac_types[0].data[1][i, j] == level_set_utils.AIR:
                pt = 0

            # if Fluid-Fluid
            if self.mac_types[0].data[1][i, j] != level_set_utils.SOLID:
                u_vertical[i, j] -= pt - pb
                pressure_y[i, j] = pt - pb

    def solve_pressure_MGPCG(self, u_alpha, verbose):
        self.init(self.u_div, -1)
        self.solve(
            u_alpha=u_alpha,
            max_iters=400,
            verbose=verbose,
            tol=1.0e-12,
        )
        self.get_result(self.p)

    def Poisson(self, u_horizontal, u_vertical, u_alpha, u_solid, pressure, verbose=False):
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
        self.apply_bc(u_horizontal, u_vertical, u_solid.data[0], u_solid.data[1])
        self.divergence(u_horizontal, u_vertical, u_alpha[0].data[0], u_alpha[0].data[1], u_solid.data[0], u_solid.data[1])
        self.solve_pressure_MGPCG(u_alpha, verbose=verbose)
        self.subtract_grad_p(u_horizontal, u_vertical, pressure.data[0], pressure.data[1])
        self.apply_bc(u_horizontal, u_vertical, u_solid.data[0], u_solid.data[1])

        # ? debug
        # np.save(
        #     "logs/alpha_0.npy",
        #     {
        #         "u_div": self.u_div.to_numpy(),
        #         "u_x": u_horizontal.to_numpy(),
        #         "u_y": u_vertical.to_numpy(),
        #     },
        # )

    def test_for_divergence(self, u, u_alpha, u_solid):
        self.divergence(
            u.data[0],
            u.data[1],
            u_alpha[0].data[0],
            u_alpha[0].data[1],
            u_solid.data[0],
            u_solid.data[1],
        )

        # ? debug
        np.save(
            "logs/alpha_0.npy",
            {
                "u_div": self.u_div.to_numpy(),
                "u_x": u.data[0].to_numpy(),
                "u_y": u.data[1].to_numpy(),
            },
        )
        assert False, "test_for_divergence: debug done."


class MGPCG_2_grad(MGPCG):
    def __init__(self, boundary_types, cell_types, mac_types, N, base_level=3, real=float):
        super().__init__(
            boundary_types,
            cell_types,
            mac_types,
            N,
            dim=2,
            base_level=base_level,
            real=real,
        )

        self.p_div = ti.field(float, shape=N)
        self.y = ti.field(float, shape=N)
        self.boundary_types = boundary_types
        self.cell_types = cell_types
        self.mac_types = mac_types  # multi-level

    @ti.kernel
    def apply_bc_grad(self, u_horizontal: ti.template(), u_vertical: ti.template(), ux_solid: ti.template(), uy_solid: ti.template()):
        """
        Neumann boundary conditions:
        mac_types == SOLID =>
        u.grad = 0.0;
        u_solid.grad = u.grad.
        ! Maybe only useful for Neumann BC.
        """
        for I in ti.grouped(u_horizontal):
            if self.mac_types[0].data[0][I] == level_set_utils.SOLID:
                ux_solid.grad[I] += u_horizontal.grad[I]
                u_horizontal.grad[I] = 0.0

        for I in ti.grouped(u_vertical):
            if self.mac_types[0].data[1][I] == level_set_utils.SOLID:
                uy_solid.grad[I] += u_vertical.grad[I]
                u_vertical.grad[I] = 0.0

    @ti.kernel
    def divergence_grad(
        self,
        u_horizontal: ti.template(),
        u_vertical: ti.template(),
    ):
        """
        p.div = div u*.grad
        assume u_solid.grad = 0.0
        """
        for i, j in self.p_div:
            if self.cell_types[0][i, j] == level_set_utils.FLUID:
                vl = u_horizontal.grad[i, j]
                vr = u_horizontal.grad[i + 1, j]
                vb = u_vertical.grad[i, j]
                vt = u_vertical.grad[i, j + 1]
                self.p_div[i, j] = vr - vl + vt - vb

    @ti.kernel
    def subtract_y_grad(
        self,
        u_horizontal: ti.template(),
        u_vertical: ti.template(),
        u_x: ti.template(),
        u_y: ti.template(),
        ux_alpha: ti.template(),
        uy_alpha: ti.template(),
        ux_solid: ti.template(),
        uy_solid: ti.template(),
        pressure_x: ti.template(),
        pressure_y: ti.template(),
    ):
        """
        some gradient will be transferred to u_solid in apply_bc step.
        ! u_solid gradient has no strict proof.
        """
        u_dim, v_dim = self.p.shape
        for i, j in u_horizontal:
            yr = sample(self.y, i, j)
            yl = sample(self.y, i - 1, j)

            # boundary conditions: FLUID-AIR
            if i - 1 < 0 and self.mac_types[0].data[0][i, j] == level_set_utils.AIR:
                yl = 0
            if i >= u_dim and self.mac_types[0].data[0][i, j] == level_set_utils.AIR:
                yr = 0

            u_x.grad[i, j] = u_horizontal.grad[i, j] - (yr - yl) * ux_alpha[i, j]
            ux_solid.grad[i, j] += (yr - yl) * (1 - ux_alpha[i, j])
            # if Fluid-Fluid/Empty: ux_alpha.grad = - grad y * (u - u_solid - grad p)
            if self.mac_types[0].data[0][i, j] != level_set_utils.SOLID:
                ux_alpha.grad[i, j] += (u_x[i, j] - ux_solid[i, j] - pressure_x[i, j]) * (yl - yr)

        for i, j in u_vertical:
            yt = sample(self.y, i, j)
            yb = sample(self.y, i, j - 1)

            # boundary conditions: FLUID-AIR
            if j - 1 < 0 and self.mac_types[0].data[1][i, j] == level_set_utils.AIR:
                yb = 0
            if j >= v_dim and self.mac_types[0].data[1][i, j] == level_set_utils.AIR:
                yt = 0

            u_y.grad[i, j] = u_vertical.grad[i, j] - (yt - yb) * uy_alpha[i, j]
            uy_solid.grad[i, j] += (yt - yb) * (1 - uy_alpha[i, j])
            # if Fluid-Fluid/Empty: uy_alpha.grad = - grad y * (u - u_solid - grad p)
            if self.mac_types[0].data[1][i, j] != level_set_utils.SOLID:
                uy_alpha.grad[i, j] += (u_y[i, j] - uy_solid[i, j] - pressure_y[i, j]) * (yb - yt)

    def solve_pressure_MGPCG_grad(self, u_alpha, verbose):
        self.init(self.p_div, -1)
        self.solve(u_alpha, max_iters=400, verbose=verbose, tol=1.0e-12)
        self.get_result(self.y)

    def Poisson_grad(self, ux_prime, uy_prime, ux, uy, u_alpha, u_solid, pressure, verbose=False):
        """
        u_prime.grad -> u.grad
        u_prime.grad -> u_alpha.grad
        u_alpha.grad -> u_solid.grad
        """
        # u*.grad -> u_solid.grad
        self.apply_bc_grad(ux_prime, uy_prime, u_solid.data[0], u_solid.data[1])
        # div_p = div alpha * u*.grad
        self.divergence_grad(ux_prime, uy_prime)
        # laplacian alpha * y = div_p, get scalar field y.
        self.solve_pressure_MGPCG_grad(u_alpha, verbose=verbose)
        # u*.grad -> u.grad, alpha.grad, u_solid.grad
        self.subtract_y_grad(
            ux_prime,
            uy_prime,
            ux,
            uy,
            u_alpha[0].data[0],
            u_alpha[0].data[1],
            u_solid.data[0],
            u_solid.data[1],
            pressure.data[0],
            pressure.data[1],
        )
        # u.grad -> u_solid.grad
        self.apply_bc_grad(ux, uy, u_solid.data[0], u_solid.data[1])


class MGPCG_3(MGPCG):

    def __init__(self, boundary_types, cell_types, N, base_level=3, real=float):
        super().__init__(
            boundary_types,
            cell_types,
            N,
            dim=3,
            base_level=base_level,
            real=real,
        )

        self.u_div = ti.field(float, shape=N)
        self.p = ti.field(float, shape=N)
        self.boundary_types = boundary_types

    @ti.kernel
    def apply_bc(self, u_x: ti.template(), u_y: ti.template(), u_z: ti.template()):
        u_dim, v_dim, w_dim = u_x.shape
        for i, j, k in u_x:
            if i == 0 and self.boundary_types[0, 0] == 2:
                u_x[i, j, k] = 0
            if i == u_dim - 1 and self.boundary_types[0, 1] == 2:
                u_x[i, j, k] = 0
        u_dim, v_dim, w_dim = u_y.shape
        for i, j, k in u_y:
            if j == 0 and self.boundary_types[1, 0] == 2:
                u_y[i, j, k] = 0
            if j == v_dim - 1 and self.boundary_types[1, 1] == 2:
                u_y[i, j, k] = 0
        u_dim, v_dim, w_dim = u_z.shape
        for i, j, k in u_z:
            if k == 0 and self.boundary_types[2, 0] == 2:
                u_z[i, j, k] = 0
            if k == w_dim - 1 and self.boundary_types[2, 1] == 2:
                u_z[i, j, k] = 0

    @ti.kernel
    def divergence(self, u_x: ti.template(), u_y: ti.template(), u_z: ti.template()):
        u_dim, v_dim, w_dim = self.u_div.shape
        for i, j, k in self.u_div:
            vl = sample(u_x, i, j, k)
            vr = sample(u_x, i + 1, j, k)
            vb = sample(u_y, i, j, k)
            vt = sample(u_y, i, j + 1, k)
            va = sample(u_z, i, j, k)
            vc = sample(u_z, i, j, k + 1)
            self.u_div[i, j, k] = vr - vl + vt - vb + vc - va

    @ti.kernel
    def subtract_grad_p(self, u_x: ti.template(), u_y: ti.template(), u_z: ti.template()):
        u_dim, v_dim, w_dim = self.p.shape
        for i, j, k in u_x:
            pr = sample(self.p, i, j, k)
            pl = sample(self.p, i - 1, j, k)
            if i - 1 < 0:
                pl = 0
            if i >= u_dim:
                pr = 0
            u_x[i, j, k] -= pr - pl
        for i, j, k in u_y:
            pt = sample(self.p, i, j, k)
            pb = sample(self.p, i, j - 1, k)
            if j - 1 < 0:
                pb = 0
            if j >= v_dim:
                pt = 0
            u_y[i, j, k] -= pt - pb
        for i, j, k in u_z:
            pc = sample(self.p, i, j, k)
            pa = sample(self.p, i, j, k - 1)
            if k - 1 < 0:
                pa = 0
            if k >= w_dim:
                pc = 0
            u_z[i, j, k] -= pc - pa

    def solve_pressure_MGPCG(self, verbose):
        self.init(self.u_div, -1)
        self.solve(max_iters=400, verbose=verbose, tol=1.0e-12)
        self.get_result(self.p)

    def Poisson(self, u_x, u_y, u_z, verbose=False):
        self.apply_bc(u_x, u_y, u_z)
        self.divergence(u_x, u_y, u_z)
        self.solve_pressure_MGPCG(verbose=verbose)
        self.subtract_grad_p(u_x, u_y, u_z)
        self.apply_bc(u_x, u_y, u_z)
