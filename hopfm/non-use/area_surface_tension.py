import taichi as ti

# import taichi_glsl as ts

from mgpcg import MGPCG
from mgpcg_poisson_solver import MGPCGPoissonSolver

import time
import level_set_utils
from level_set_utils import *


@ti.data_oriented
class AreaSurfaceTensionStrategy:
    def __init__(self, simulator, surface_tension):
        self.dim = simulator.dim
        # self.res = simulator.res
        self.dt = 1  # will be updated when solve_surface_tension()
        self.dx = simulator.dx
        self.real = simulator.real
        self.sigma = surface_tension.sigma

        self.simulator = simulator
        self.surface_tension = surface_tension

    @ti.kernel
    def build_b_kernel(self, velocity: ti.template(), kappa: ti.template(), n: ti.template(), b: ti.template()):
        print("explicit, curv vec only")

        offset = 0.5 * (1 - ti.Vector.unit(self.dim, self.d))
        for I in ti.grouped(b):
            b[I] = velocity[I] / self.dt
            scale = self.sigma * self.simulator.level_set.delta(level_set_utils.sample2D(self.simulator.level_set.phi, I + offset - 0.5))

            P = ti.Matrix.diag(self.dim, 1) - n[I].outer_product(n[I])

            # calculate Du/Dn
            grad_u = ti.Vector.zero(self.real, self.dim)
            for k in ti.static(range(self.dim)):
                unit = ti.Vector.unit(self.dim, k)
                # grad_u[k] -= velocity[I]
                # if I[k] + 1 < self.res[k]: grad_u[k] += velocity[I + unit]
                # grad_u[k] /= self.dx
                grad_u[k] += (level_set_utils.sample2D(velocity, I + unit * 0.5) - level_set_utils.sample2D(velocity, I - unit * 0.5)) / self.dx
            # Du_Dn = grad_u.dot(n[I])# this is wrong! should be gradu.transpose()@n!
            Du = self.dudx(I, self.d)
            Du_Dn = (P @ Du.transpose() @ (n[I]))[self.d]  # this is wrong! should be gradu.transpose()@n!

            # calculate D2u/Dn2
            # D2 = ti.Matrix.zero(self.real, self.dim, self.dim)

            # for k1 in ti.static(range(self.dim)):
            #     for k2 in ti.static(range(self.dim)):
            #         unit1 = ti.Vector.unit(self.dim, k1)
            #         unit2 = ti.Vector.unit(self.dim, k2)
            #         v00 = level_set_utils.sample2D(velocity, I - unit1 * 0.5 - unit2 * 0.5)
            #         v10 = level_set_utils.sample2D(velocity, I + unit1 * 0.5 - unit2 * 0.5)
            #         v01 = level_set_utils.sample2D(velocity, I - unit1 * 0.5 + unit2 * 0.5)
            #         v11 = level_set_utils.sample2D(velocity, I + unit1 * 0.5 + unit2 * 0.5)

            #         D2[k1, k2] = (v11 + v00 - v10 - v01) / (self.dx ** 2)
            # # D2u_Dn2 = (n[I].outer_product(D2 @ n[I]))[0, 0]
            # D2u_Dn2 = (n[I].dot(D2 @ n[I]))

            Dn = self.surface_tension.mac_grad_n[self.d][I]
            # Du=self.dudx(I,self.d)
            tr_term = (Dn @ P @ Du + Dn @ P @ Du.transpose()).trace() * n[I][self.d]

            Du2_x, Du2_y = self.dudx2(I, self.d)

            ## with laplacian
            # PDu_Dx2=ti.Vector([Du2_x.trace(),Du2_y.trace()])\
            #         -ti.Vector([n[I].dot(Du2_x@n[I]),n[I].dot(Du2_y@n[I])])
            ## without laplacian
            PDu_Dx2 = -ti.Vector([n[I].dot(Du2_x @ n[I]), n[I].dot(Du2_y @ n[I])])
            D2u_Dn2 = PDu_Dx2.dot(n[I]) * n[I][self.d]

            D2u_Lap = ti.Vector([Du2_x.trace(), Du2_y.trace()])

            # b[I] -= scale * (kappa[I] * n[I][self.d])
            # b[I] -= scale * (kappa[I] * n[I][self.d] - self.dt * (D2u_Dn2 + kappa[I] * Du_Dn + tr_term) + self.dt * D2u_Lap[self.d])
            b[I] -= scale * (kappa[I] * n[I][self.d] - self.dt * (D2u_Dn2 + kappa[I] * Du_Dn + tr_term))

    @ti.kernel
    def build_visb_kernel(self, our_b: ti.template(), implicit_b: ti.template()):
        for I in ti.grouped(our_b):
            our_b[I] = self.u(I, -1) / self.dt
            scale = self.sigma * self.simulator.level_set.delta(level_set_utils.sample2D(self.simulator.level_set.phi, I))
            n_I = self.surface_tension.center_n[I]

            P = ti.Matrix.diag(self.dim, 1) - n_I.outer_product(n_I)
            Du = self.dudx(I, -1)
            Du_Dn = P @ Du.transpose() @ (n_I)  # this is wrong! should be gradu.transpose()@n!

            Dn = self.surface_tension.center_grad_n[I]
            tr_term = (Dn @ P @ Du + Dn @ P @ Du.transpose()).trace() * n_I

            Du2_x, Du2_y = self.dudx2(I, -1)
            D2u_Dn2 = ti.Vector([n_I.dot(Du2_x @ n_I), n_I.dot(Du2_y @ n_I)])
            D2u_Dn2 = D2u_Dn2.dot(n_I) * n_I

            D2u_Lap = ti.Vector([Du2_x.trace(), Du2_y.trace()])
            D2u_proj_Lap = D2u_Lap.dot(n_I) * n_I

            # our_b[I] -= scale * (Dn.trace() * n_I - self.dt * (D2u_Dn2 + Dn.trace() * Du_Dn + tr_term))
            our_b[I] = scale * (self.dt * (D2u_proj_Lap - D2u_Dn2 + Dn.trace() * Du_Dn + tr_term))
            # our_b[I] = scale * ( self.dt * ( - D2u_Dn2 + Dn.trace() * Du_Dn + tr_term))
            # our_b[I] = scale * ( self.dt * ( - D2u_Dn2))

        for I in ti.grouped(implicit_b):
            implicit_b[I] = self.u(I, -1) / self.dt
            scale = self.sigma * self.simulator.level_set.delta(level_set_utils.sample2D(self.simulator.level_set.phi, I))
            n_I = self.surface_tension.center_n[I]

            P = ti.Matrix.diag(self.dim, 1) - n_I.outer_product(n_I)
            Du = self.dudx(I, -1)
            Du_Dn = Du @ (n_I)  # this is wrong! should be gradu.transpose()@n!

            Dn = self.surface_tension.center_grad_n[I]

            Du2_x, Du2_y = self.dudx2(I, -1)
            D2u_Dn2 = ti.Vector([n_I.dot(Du2_x @ n_I), n_I.dot(Du2_y @ n_I)])
            D2u_Lap = ti.Vector([Du2_x.trace(), Du2_y.trace()])

            # implicit_b[I] -= scale * (Dn.trace() * n_I + self.dt * (D2u_Dn2 + Dn.trace() * Du_Dn))
            implicit_b[I] = scale * (self.dt * (D2u_Lap - D2u_Dn2 - Dn.trace() * Du_Dn))
            # implicit_b[I] = scale * (self.dt * ( - D2u_Dn2 - Dn.trace() * Du_Dn))
            # implicit_b[I] = scale * (self.dt * ( - D2u_Dn2))

    @ti.func
    def u(self, I, d):
        u_I = ti.Vector.zero(self.real, self.dim)
        unit_fd = 1 - ti.Vector.unit(self.dim, d)
        if d < 0:
            unit_fd = ti.one(unit_fd)
        for u_d in ti.static(range(self.dim)):
            unit_fu_d = 1 - ti.Vector.unit(self.dim, u_d)
            Ix = I + unit_fd * 0.5 - unit_fu_d * 0.5
            u_I[u_d] = level_set_utils.sample2D(self.simulator.mac_grid_u.data[u_d], Ix)
        return u_I

    @ti.func
    def dudx(self, I, d):
        dudx = ti.Matrix.zero(self.real, self.dim, self.dim)
        unit_fd = 1 - ti.Vector.unit(self.dim, d)
        if d < 0:
            unit_fd = ti.one(unit_fd)

        for u_d in ti.static(range(self.dim)):
            unit_fu_d = 1 - ti.Vector.unit(self.dim, u_d)
            Ix = I + unit_fd * 0.5 - unit_fu_d * 0.5
            for k in ti.static(range(self.dim)):
                unit_k = ti.Vector.unit(self.dim, k)
                v0 = level_set_utils.sample2D(self.simulator.mac_grid_u.data[u_d], Ix - unit_k * 0.5)
                v1 = level_set_utils.sample2D(self.simulator.mac_grid_u.data[u_d], Ix + unit_k * 0.5)
                dudx[u_d, k] = (v1 - v0) / self.dx
        return dudx

    @ti.func
    def dudx2(self, I, d):
        dudx2 = [ti.Matrix.zero(self.real, self.dim, self.dim), ti.Matrix.zero(self.real, self.dim, self.dim)]
        unit_fd = 1 - ti.Vector.unit(self.dim, d)
        if d < 0:
            unit_fd = ti.one(unit_fd)

        for u_d in ti.static(range(self.dim)):
            unit_fu_d = 1 - ti.Vector.unit(self.dim, u_d)
            Ix = I + unit_fd * 0.5 - unit_fu_d * 0.5
            for k1 in ti.static(range(self.dim)):
                for k2 in ti.static(range(self.dim)):
                    unit1 = ti.Vector.unit(self.dim, k1)
                    unit2 = ti.Vector.unit(self.dim, k2)
                    v00 = level_set_utils.sample2D(self.simulator.mac_grid_u.data[u_d], Ix - unit1 * 0.5 - unit2 * 0.5)
                    v10 = level_set_utils.sample2D(self.simulator.mac_grid_u.data[u_d], Ix + unit1 * 0.5 - unit2 * 0.5)
                    v01 = level_set_utils.sample2D(self.simulator.mac_grid_u.data[u_d], Ix - unit1 * 0.5 + unit2 * 0.5)
                    v11 = level_set_utils.sample2D(self.simulator.mac_grid_u.data[u_d], Ix + unit1 * 0.5 + unit2 * 0.5)

                    dudx2[u_d][k1, k2] = (v11 + v00 - v10 - v01) / (self.dx**2)
        return dudx2[0], dudx2[1]

    def build_b(self, solver: MGPCGPoissonSolver):
        self.build_b_kernel(
            self.simulator.mac_grid_u.data[self.d], self.surface_tension.mac_kappa[self.d], self.surface_tension.mac_n[self.d], solver.b
        )

    @ti.kernel
    def build_A_kernel(self, Adiag: ti.template(), Ax: ti.template(), level: ti.template()):
        dx = self.dx * (2**level)
        for I in ti.grouped(Adiag):
            Adiag[I] = 1 / self.dt

        offset = 0.5 * (1 - ti.Vector.unit(self.dim, self.d))
        scale = self.sigma * self.dt / (dx**2)
        for I in ti.grouped(Adiag):
            for k in ti.static(range(self.dim)):
                unit = ti.Vector.unit(self.dim, k)
                if I[k] + 1 < Adiag.shape[k]:
                    # pass
                    Ax[I][k] = -scale * self.simulator.level_set.delta(
                        level_set_utils.sample2D(self.simulator.level_set.phi, (I + unit * 0.5 + offset - 0.5) * (2**level))
                    )
                    Adiag[I] += scale * self.simulator.level_set.delta(
                        level_set_utils.sample2D(self.simulator.level_set.phi, (I + unit * 0.5 + offset - 0.5) * (2**level))
                    )
                if I[k] - 1 >= 0:
                    # pass
                    Adiag[I] += scale * self.simulator.level_set.delta(
                        level_set_utils.sample2D(self.simulator.level_set.phi, (I - unit * 0.5 + offset - 0.5) * (2**level))
                    )

    def build_A(self, solver: MGPCGPoissonSolver, level):
        self.build_A_kernel(solver.Adiag[level], solver.Ax[level], level)


@ti.data_oriented
class AreaSurfaceTension:
    def __init__(self, simulator, sigma):
        self.dim = simulator.dim
        self.res = simulator.res
        self.dx = simulator.dx
        self.real = simulator.real

        self.sigma = sigma  # surface tension coefficient

        self.simulator = simulator
        self.level_set = simulator.level_set

        self.poisson_solve_iterations = 500
        # self.poisson_solver = simulator.solver
        self.mac_poisson_solver = simulator.mac_solver

        # self.n = ti.Vector.field(self.dim, dtype=self.real, shape=self.res) # n = grad phi / |grad phi|
        self.mac_n = [ti.Vector.field(self.dim, dtype=self.real, shape=res) for res in simulator.mac_res]  # n = grad phi / |grad phi|
        self.mac_grad_n = [ti.Matrix.field(self.dim, self.dim, dtype=self.real, shape=res) for res in simulator.mac_res]  # n = grad phi / |grad phi|
        # self.kappa = ti.field(dtype=self.real, shape=self.res) # mean curvature, kappa = div n
        self.mac_kappa = [ti.field(dtype=self.real, shape=res) for res in simulator.mac_res]  # mean curvature, kappa = div n
        # self.mac_grad_u = [ti.Matrix.field(self.dim, self.dim, dtype=self.real, shape=res) for res in simulator.mac_res] # grad u

        self.center_n = ti.Vector.field(self.dim, dtype=self.real, shape=self.res)
        self.center_grad_n = ti.Matrix.field(self.dim, self.dim, dtype=self.real, shape=self.res)

        self.strategy = AreaSurfaceTensionStrategy(simulator, self)

    # @ti.kernel
    # def calc_grad_u(self, d : ti.template()):
    #     offset = 0.5 * (1 - ti.Vector.unit(self.dim, d))
    #     for I in ti.grouped(self.mac_n[d]):
    #         pos=(I+offset)*self.simulator.dx
    #         u,grad_u=self.simulator.grid_intp.interp_u_MAC_grad(self.simulator.mac_grid_u.data[0], self.simulator.mac_grid_u.data[1], pos, self.simulator.dx)

    #         self.mac_grad_u[d][I]=grad_u

    @ti.kernel
    def calc_n(self, d: ti.template(), phi: ti.template()):
        offset = 0.5 * (1 - ti.Vector.unit(self.dim, d))
        for I in ti.grouped(self.mac_n[d]):
            for k in ti.static(range(self.dim)):
                unit = ti.Vector.unit(self.dim, k)
                self.mac_n[d][I][k] = (
                    level_set_utils.sample2D(phi, I + unit * 0.5 + offset - 0.5) - level_set_utils.sample2D(phi, I - unit * 0.5 + offset - 0.5)
                ) / self.dx

            norm = self.mac_n[d][I].norm()
            if norm > 0:
                self.mac_n[d][I] /= norm  # conditional normalize for numerical safety

        for I in ti.grouped(self.mac_n[d]):
            dn_dxT = ti.Matrix.zero(self.real, self.dim, self.dim)
            for k in ti.static(range(self.dim)):
                unit = ti.Vector.unit(self.dim, k)
                dn_dxT[k, :] = (
                    level_set_utils.sample2D(self.mac_n[d], I + unit * 0.5) - level_set_utils.sample2D(self.mac_n[d], I - unit * 0.5)
                ) / self.dx
            self.mac_grad_n[d][I] = dn_dxT.transpose()

    @ti.kernel
    def calc_center_n(self, phi: ti.template()):
        for I in ti.grouped(self.center_n):
            for k in ti.static(range(self.dim)):
                unit = ti.Vector.unit(self.dim, k)
                self.center_n[I][k] = (level_set_utils.sample2D(phi, I + unit * 0.5) - level_set_utils.sample2D(phi, I - unit * 0.5)) / self.dx

            norm = self.center_n[I].norm()
            if norm > 0:
                self.center_n[I] /= norm  # conditional normalize for numerical safety

        for I in ti.grouped(self.center_n):
            dn_dxT = ti.Matrix.zero(self.real, self.dim, self.dim)
            for k in ti.static(range(self.dim)):
                unit = ti.Vector.unit(self.dim, k)
                dn_dxT[k, :] = (
                    level_set_utils.sample2D(self.center_n, I + unit * 0.5) - level_set_utils.sample2D(self.center_n, I - unit * 0.5)
                ) / self.dx
            self.center_grad_n[I] = dn_dxT.transpose()

    @ti.kernel
    def calc_kappa(self, d: ti.template(), phi: ti.template()):
        for I in ti.grouped(self.mac_kappa[d]):
            self.mac_kappa[d][I] = ti.zero(self.mac_kappa[d][I])
            for k in ti.static(range(self.dim)):
                unit = ti.Vector.unit(self.dim, k)
                self.mac_kappa[d][I] += (
                    level_set_utils.sample2D(self.mac_n[d], I + unit * 0.5) - level_set_utils.sample2D(self.mac_n[d], I - unit * 0.5)
                )[k] / self.dx

    def solve_surface_tension(self, dt):
        self.strategy.dt = dt
        for k in range(self.dim):
            self.calc_n(k, self.level_set.phi)
            self.calc_kappa(k, self.level_set.phi)
            # self.calc_grad_u(k)
            self.strategy.d = k

            start1 = time.perf_counter()
            self.mac_poisson_solver[k].full_reinitialize(self.strategy)
            end1 = time.perf_counter()

            start2 = time.perf_counter()
            self.mac_poisson_solver[k].solve(self.poisson_solve_iterations, self.simulator.verbose)
            end2 = time.perf_counter()

            print(f"\033[33msolve surface tension ({k}), init cost {end1 - start1}s, solve cost {end2 - start2}s\033[0m")

        self.calc_center_n(self.level_set.phi)
        self.strategy.build_visb_kernel(self.simulator.grid_dfst_our, self.simulator.grid_dfst_implicit)

        for k in range(self.dim):
            level_set_utils.copy(self.mac_poisson_solver[k].x, self.simulator.mac_grid_u.data[k])
