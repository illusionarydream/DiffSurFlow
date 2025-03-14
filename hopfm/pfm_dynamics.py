import taichi as ti
import numpy as np

from mac_field import MacField
from tensor import *
from taichi_utils import *
from mgpcg import *
from io_utils import *

from pfm_particle import PfmParticle
from pfm_grid import PfmGrid
from intp import GridInterpolator

from hyperparameters import *


@ti.data_oriented
class PfmDynamics:
    def __init__(self, dim, res, steps_shape):
        self.dim = dim
        self.res = res
        self.steps_shape = steps_shape
        self.pfm_grid = PfmGrid(dim=dim, res=res)
        self.dx = self.pfm_grid.dx

        center_coords_func(self.pfm_grid.ctr_X, self.dx)
        horizontal_coords_func(self.pfm_grid.mac_X0.data[0], self.dx)
        vertical_coords_func(self.pfm_grid.mac_X0.data[1], self.dx)
        self.reset_to_identity_grid()

        # particle storage
        initial_particle_num = res[0] * res[1] * particles_per_cell
        self.particle_num = initial_particle_num * total_particles_num_ratio

        # paticles in each cell
        self.cell_max_particle_num = int(
            cell_max_particle_num_ratio * particles_per_cell
        )  # the max number of particles in each cell
        self.cell_particle_num = ti.field(int, shape=res)
        self.cell_particles_id = ti.field(int, shape=(res[0], res[1], self.cell_max_particle_num))

        self.pfm_particle = PfmParticle(dim, self.particle_num, steps_shape)

        self.grid_intp = GridInterpolator(dim=dim, intp_order=2)
        # use_grad_T_add_E=True

        # uniform distribute particles
        # self.particles_per_cell_axis = int(ti.sqrt(particles_per_cell))
        self.dist_between_neighbor = self.dx / particles_per_cell_axis

        # solver
        boundary_types = ti.Matrix([[2, 2], [2, 2]], ti.i32)  # boundaries: 1 means Dirichlet, 2 means Neumann
        if dim == 2:
            self.solver = MGPCG_2(boundary_types=boundary_types, N=[res[0], res[1]], base_level=3)
        elif dim == 3:
            self.solver = MGPCG_3(boundary_types=boundary_types, N=[res[0], res[1], res_z], base_level=3)

        # velocity storage
        self.grid_u = ti.Vector.field(dim, float, shape=res)  # velocity for visualization
        self.grid_w = ti.field(float, shape=res)  # vorticity for visualization

        # CFL related
        self.max_speed = ti.field(float, shape=())

        # smoke
        self.init_smoke = ti.Vector.field(3, float, shape=res)
        self.smoke = ti.Vector.field(3, float, shape=res)
        self.tmp_smoke = ti.Vector.field(3, float, shape=res)
        self.err_smoke = ti.Vector.field(3, float, shape=res)

    @ti.kernel
    def init_particles_pos_uniform(
        self,
        particles_pos: ti.template(),
        X: ti.template(),  # type: ignore
        res_x: int,
        particles_per_cell: int,
        dx: float,
        particles_per_cell_axis: int,
        dist_between_neighbor: float,
        t: int,
    ):

        particles_x_num = particles_per_cell_axis * res_x

        for i in ti.ndrange(particles_pos.shape[1]):
            id_x = i % particles_x_num
            id_y = i // particles_x_num
            particles_pos[t, i] = (ti.Vector([id_x, id_y]) + 0.5) * dist_between_neighbor

    @ti.kernel
    def init_particles_imp(
        self,
        particles_init_imp: ti.template(),
        particles_pos_const: ti.template(),  # type: ignore
        u_x: ti.template(),
        u_y: ti.template(),
        dx: float,
        tL: int,
    ):

        for i in ti.ndrange(particles_init_imp.shape[1]):
            particles_init_imp[tL + 1, i], _ = self.grid_intp.interp_u_MAC_grad(u_x, u_y, particles_pos_const[i], dx)

    @ti.kernel
    def init_particles_imp_grad_m(
        self,
        particles_pos: ti.template(),
        u_x: ti.template(),
        u_y: ti.template(),
        C: ti.template(),
        dx: float,
        t: int,
        tS: int,
    ):
        for i in ti.ndrange(particles_pos.shape[1]):
            _, C[tS + 1, i] = self.grid_intp.interp_u_MAC_grad(u_x, u_y, particles_pos[t, i], dx)  # value, gradient

    @ti.kernel
    def init_particles_imp_grad_m_at_long_reinit(
        self,
        particles_pos_const: ti.template(),
        u_x: ti.template(),
        u_y: ti.template(),
        C: ti.template(),
        dx: float,
        t: int,
        tS: int,
    ):
        for i in particles_pos_const:
            _, C[tS + 1, i] = self.grid_intp.interp_u_MAC_grad(u_x, u_y, particles_pos_const[i], dx)

    @ti.kernel
    def calc_max_speed(self):
        self.max_speed[None] = 1.0e-3  # avoid dividing by zero
        if ti.static(dim == 2):
            for i, j in ti.ndrange(self.res[0], self.res[1]):
                u = 0.5 * (self.pfm_grid.mac_uprime.data[0][i, j] + self.pfm_grid.mac_uprime.data[0][i + 1, j])
                v = 0.5 * (self.pfm_grid.mac_uprime.data[1][i, j] + self.pfm_grid.mac_uprime.data[1][i, j + 1])
                speed = ti.sqrt(u**2 + v**2)
                ti.atomic_max(self.max_speed[None], speed)
        elif ti.static(dim == 3):
            for i, j, k in ti.ndrange(self.res[0], self.res[1], self.res[2]):
                u = 0.5 * (self.pfm_grid.mac_uprime.data[0][i, j, k] + self.pfm_grid.mac_uprime.data[0][i + 1, j, k])
                v = 0.5 * (self.pfm_grid.mac_uprime.data[1][i, j, k] + self.pfm_grid.mac_uprime.data[1][i, j + 1, k])
                w = 0.5 * (self.pfm_grid.mac_uprime.data[2][i, j, k] + self.pfm_grid.mac_uprime.data[2][i, j, k + 1])
                speed = ti.sqrt(u**2 + v**2 + w**2)
                ti.atomic_max(self.max_speed[None], speed)

    @ti.kernel
    def reset_to_identity_grid(
        self,
    ):
        # reset the grid T to identity. (dim, res)
        for I in ti.grouped(self.pfm_grid.mac_T0.data[0]):
            self.pfm_grid.mac_T0.data[0][I] = ti.Vector.unit(dim, 0)
        for I in ti.grouped(self.pfm_grid.mac_T0.data[1]):
            self.pfm_grid.mac_T0.data[1][I] = ti.Vector.unit(dim, 1)

    @ti.kernel
    def reset_to_identity(self, T: ti.template()):  # type: ignore
        # reset the particles T to identity. (particle_idx)
        for i in T:
            T[i] = ti.Matrix.diag(dim, 1)

    @ti.kernel
    def RK4_grid(
        self,
        psi_x_out: ti.template(),
        T_x_out: ti.template(),  # type: ignore
        psi_x_in: ti.template(),
        T_x_in: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        dt: float,
        dx: float,
    ):
        # advance the grid psi and T of [i, j] and one particular direction using RK4 method.
        for i, j in psi_x_out:
            neg_dt = -1 * dt  # travel back in time
            # first
            u1, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x_in[i, j], dx)
            # u1, grad_u_at_psi = self.interp_u_MAC_grad(u_x0, u_y0, psi_x_in[i, j], dx)
            dT_x_dt1 = grad_u_at_psi @ T_x_in[i, j]  # time derivative of T
            # prepare second
            psi_x1 = psi_x_in[i, j] + 0.5 * neg_dt * u1  # advance 0.5 steps
            T_x1 = T_x_in[i, j] + 0.5 * neg_dt * dT_x_dt1
            # second
            u2, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x1, dx)
            # u2, grad_u_at_psi = self.interp_u_MAC_grad(u_x0, u_y0, psi_x1, dx)
            dT_x_dt2 = grad_u_at_psi @ T_x1  # time derivative of T
            # prepare third
            psi_x2 = psi_x_in[i, j] + 0.5 * neg_dt * u2  # advance 0.5 again
            T_x2 = T_x_in[i, j] + 0.5 * neg_dt * dT_x_dt2
            # third
            u3, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x2, dx)
            # u3, grad_u_at_psi = self.interp_u_MAC_grad(u_x0, u_y0, psi_x2, dx)
            dT_x_dt3 = grad_u_at_psi @ T_x2  # time derivative of T
            # prepare fourth
            psi_x3 = psi_x_in[i, j] + 1.0 * neg_dt * u3
            T_x3 = T_x_in[i, j] + 1.0 * neg_dt * dT_x_dt3  # advance 1.0
            # fourth
            u4, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x3, dx)
            # u4, grad_u_at_psi = self.interp_u_MAC_grad(u_x0, u_y0, psi_x3, dx)
            dT_x_dt4 = grad_u_at_psi @ T_x3  # time derivative of T
            # final advance
            psi_x_out[i, j] = psi_x_in[i, j] + neg_dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
            T_x_out[i, j] = T_x_in[i, j] + neg_dt * 1.0 / 6 * (
                dT_x_dt1 + 2 * dT_x_dt2 + 2 * dT_x_dt3 + dT_x_dt4
            )  # advance full

    @ti.kernel
    def RK4_T_forward(
        self,
        psi: ti.template(),
        T: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        dt: float,
        dx: float,
        advect_psi: int,
        t: int,
    ):
        # advance the particles psi and T using RK4 method.
        for i in ti.ndrange(psi.shape[1]):
            # first
            u1, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi[t, i], dx)
            dTdt1 = T[t, i] @ grad_u_at_psi
            # prepare second
            psi1 = psi[t, i] + 0.5 * dt * u1  # advance 0.5 steps
            T1 = T[t, i] - 0.5 * dt * dTdt1
            # second
            u2, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi1, dx)
            dTdt2 = T1 @ grad_u_at_psi
            # prepare third
            psi_x2 = psi[t, i] + 0.5 * dt * u2  # advance 0.5 again
            T2 = T[t, i] - 0.5 * dt * dTdt2
            # third
            u3, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x2, dx)
            dTdt3 = T2 @ grad_u_at_psi
            # prepare fourth
            psi_x3 = psi[t, i] + 1.0 * dt * u3
            T3 = T[t, i] - 1.0 * dt * dTdt3  # advance 1.0
            # fourth
            u4, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x3, dx)
            dTdt4 = T3 @ grad_u_at_psi
            # final advance
            if advect_psi:
                psi[t + 1, i] = psi[t, i] + dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
            T[t + 1, i] = T[t, i] - dt * 1.0 / 6 * (dTdt1 + 2 * dTdt2 + 2 * dTdt3 + dTdt4)

    @ti.kernel
    def RK4_T_forward_at_long_reinit(
        self,
        psi_out: ti.template(),
        T_out: ti.template(),
        psi_in: ti.template(),
        T_in: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        dt: float,
        dx: float,
        advect_psi: int,
        t: int,
    ):
        # advance the particles psi and T using RK4 method.
        for i in psi_in:
            # first
            u1, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_in[i], dx)
            dTdt1 = T_in[i] @ grad_u_at_psi
            # prepare second
            psi1 = psi_in[i] + 0.5 * dt * u1  # advance 0.5 steps
            T1 = T_in[i] - 0.5 * dt * dTdt1
            # second
            u2, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi1, dx)
            dTdt2 = T1 @ grad_u_at_psi
            # prepare third
            psi_x2 = psi_in[i] + 0.5 * dt * u2  # advance 0.5 again
            T2 = T_in[i] - 0.5 * dt * dTdt2
            # third
            u3, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x2, dx)
            dTdt3 = T2 @ grad_u_at_psi
            # prepare fourth
            psi_x3 = psi_in[i] + 1.0 * dt * u3
            T3 = T_in[i] - 1.0 * dt * dTdt3  # advance 1.0
            # fourth
            u4, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x3, dx)
            dTdt4 = T3 @ grad_u_at_psi
            # final advance
            if advect_psi:
                psi_out[t + 1, i] = psi_in[i] + dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
            T_out[t + 1, i] = T_in[i] - dt * 1.0 / 6 * (dTdt1 + 2 * dTdt2 + 2 * dTdt3 + dTdt4)

    @ti.kernel
    def RK4_T_forward_at_short_reinit(
        self,
        psi: ti.template(),
        T_out: ti.template(),
        T_in: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        dt: float,
        dx: float,
        advect_psi: int,
        t: int,
    ):
        # advance the particles psi and T using RK4 method.
        for i in ti.ndrange(psi.shape[1]):
            # first
            u1, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi[t, i], dx)
            dTdt1 = T_in[i] @ grad_u_at_psi
            # prepare second
            psi1 = psi[t, i] + 0.5 * dt * u1  # advance 0.5 steps
            T1 = T_in[i] - 0.5 * dt * dTdt1
            # second
            u2, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi1, dx)
            dTdt2 = T1 @ grad_u_at_psi
            # prepare third
            psi_x2 = psi[t, i] + 0.5 * dt * u2  # advance 0.5 again
            T2 = T_in[i] - 0.5 * dt * dTdt2
            # third
            u3, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x2, dx)
            dTdt3 = T2 @ grad_u_at_psi
            # prepare fourth
            psi_x3 = psi[t, i] + 1.0 * dt * u3
            T3 = T_in[i] - 1.0 * dt * dTdt3  # advance 1.0
            # fourth
            u4, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x3, dx)
            dTdt4 = T3 @ grad_u_at_psi
            # final advance
            if advect_psi:
                psi[t + 1, i] = psi[t, i] + dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
            T_out[t + 1, i] = T_in[i] - dt * 1.0 / 6 * (dTdt1 + 2 * dTdt2 + 2 * dTdt3 + dTdt4)

    @ti.kernel
    def update_grid_grad_u(
        self, grad_u_x: ti.template(), grad_u_y: ti.template(), u_x0: ti.template(), u_y0: ti.template(), dx: float
    ):
        for i, j in grad_u_x:
            x = ti.Vector([i, j + 0.5]) * dx  # same position as u_x
            u, grad_u = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, x, dx)
            grad_u_x[i, j] = grad_u

        for i, j in grad_u_y:
            x = ti.Vector([i + 0.5, j]) * dx  # same position as u_y
            u, grad_u = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, x, dx)
            grad_u_y[i, j] = grad_u

    # u_x0, u_y0 are the initial time quantities
    # u_x1, u_y1 are the current time quantities (to be modified)
    @ti.kernel
    def advect_u(
        self,
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_x1: ti.template(),
        u_y1: ti.template(),
        T_x: ti.template(),
        T_y: ti.template(),
        psi_x: ti.template(),
        psi_y: ti.template(),
        dx: float,
    ):
        # the u_xy1 actually is m^{mid}
        # this velocity will be taken to solve Poisson equation to force the velocity to be divergence-free
        # horizontal velocity
        for i, j in u_x1:
            # u_at_psi, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x[i, j], dx)
            u_at_psi, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x[i, j], dx)
            u_x1[i, j] = T_x[i, j].dot(u_at_psi)
        # vertical velocity
        for i, j in u_y1:
            # u_at_psi, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_y[i, j], dx)
            u_at_psi, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_y[i, j], dx)
            u_y1[i, j] = T_y[i, j].dot(u_at_psi)

    @ti.kernel
    def update_particles_grad_m(self, grad_m: ti.template(), grad_m0: ti.template(), T: ti.template(), t: int, tS: int):
        for i in grad_m:
            grad_m[i] = T[t, i].transpose() @ (grad_m0[tS, i] @ T[t, i])

    @ti.kernel
    def update_T(self, T_ac: ti.template(), T_ab: ti.template(), T_bc: ti.template(), t: int, tS: int):
        for i in T_ac:
            T_ac[i] = T_ab[tS, i] @ T_bc[t, i]

    @ti.kernel
    def update_particles_imp(self, m: ti.template(), m0: ti.template(), T: ti.template(), t: int, tL: int):
        for i in m:
            m[i] = T[i].transpose() @ m0[tL, i]

    @ti.kernel
    def P2G(
        self,
        m: ti.template(),
        grad_m: ti.template(),
        x: ti.template(),
        u_x: ti.template(),
        u_y: ti.template(),
        p2g_weight_x: ti.template(),
        p2g_weight_y: ti.template(),
        dx: float,
        t: int,
    ):
        """
        m, grad_m: particle impulse and gradient. mp, grad mp.
        x: particle position. xp.
        u_x, u_y: grid velocity (on MAC surface). ui.
        psi: backward mapping of particle position.
        psi_x_grid, psi_y_grid: backward mapping of grid position.
        p2g_weight_x, p2g_weight_y: weight for each grid point.


        Main Process:
        1. mp, grad mp -> ui (actually mi).
        2. psi_p -> psi_g.
        """
        for i in m:
            # horizontal impulse
            pos = x[t, i] / dx
            # base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 0)) + ti.Vector.unit(dim, 0)
            base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 1))
            for offset in ti.static(
                ti.grouped(ti.ndrange(*((self.grid_intp.shape_min, self.grid_intp.shape_max),) * dim))
            ):
                face_id = base_face_id + offset
                if 0 <= face_id[0] <= res_x and 0 <= face_id[1] < res_y:
                    weight = self.grid_intp.shape_N(pos[0] - face_id[0]) * self.grid_intp.shape_N(
                        pos[1] - face_id[1] - 0.5
                    )
                    dpos = ti.Vector([face_id[0] - pos[0], face_id[1] + 0.5 - pos[1]]) * dx
                    p2g_weight_x[face_id] += weight
                    delta = grad_m[i][0, :].dot(dpos)
                    # print(m[i][0], weight, delta)
                    if use_APIC:
                        u_x[face_id] += (m[i][0] + delta) * weight
                    else:
                        u_x[face_id] += (m[i][0]) * weight

            # vertical impulse
            # base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 1)) + ti.Vector.unit(dim, 1)
            base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 0))
            for offset in ti.static(
                ti.grouped(ti.ndrange(*((self.grid_intp.shape_min, self.grid_intp.shape_max),) * dim))
            ):
                face_id = base_face_id + offset
                if 0 <= face_id[0] < res_x and 0 <= face_id[1] <= res_y:
                    weight = self.grid_intp.shape_N(pos[0] - face_id[0] - 0.5) * self.grid_intp.shape_N(
                        pos[1] - face_id[1]
                    )
                    dpos = ti.Vector([face_id[0] + 0.5 - pos[0], face_id[1] - pos[1]]) * dx
                    p2g_weight_y[face_id] += weight
                    delta = grad_m[i][1, :].dot(dpos)
                    if use_APIC:
                        u_y[face_id] += (m[i][1] + delta) * weight
                    else:
                        u_y[face_id] += (m[i][1]) * weight

    # @ti.kernel
    # def P2G(
    #     self,
    #     m: ti.template(),
    #     grad_m: ti.template(),
    #     x: ti.template(),
    #     u_x: ti.template(),
    #     u_y: ti.template(),
    #     p2g_weight_x: ti.template(),
    #     p2g_weight_y: ti.template(),
    #     dx: float,
    #     t: int,
    # ):
    #     """
    #     m, grad_m: particle impulse and gradient. mp, grad mp.
    #     x: particle position. xp.
    #     u_x, u_y: grid velocity (on MAC surface). ui.
    #     psi: backward mapping of particle position.
    #     psi_x_grid, psi_y_grid: backward mapping of grid position.
    #     p2g_weight_x, p2g_weight_y: weight for each grid point.grid_intp.

    #     Main Process:
    #     1. mp, grad mp -> ui (actually mi).
    #     2. psi_p -> psi_g.
    #     """
    #     for i in m:
    #         # horizontal impulse
    #         self.grid_intp.interp_P2G(u_x, x[t, i], m[i], grad_m[i], p2g_weight_x, dx, use_APIC, 0, 0.5, 0)
    #         # vertical impulse
    #         self.grid_intp.interp_P2G(u_y, x[t, i], m[i], grad_m[i], p2g_weight_y, dx, use_APIC, 0.5, 0, 1)

    @ti.kernel
    def P2G_normalize(
        self, u_x: ti.template(), u_y: ti.template(), p2g_weight_x: ti.template(), p2g_weight_y: ti.template()
    ):
        for I in ti.grouped(p2g_weight_x):
            if p2g_weight_x[I] > 0:
                scale = 1.0 / p2g_weight_x[I]
                u_x[I] *= scale

        for I in ti.grouped(p2g_weight_y):
            if p2g_weight_y[I] > 0:
                scale = 1.0 / p2g_weight_y[I]
                u_y[I] *= scale

    @ti.kernel
    def P2G_normalize_grad(
        self, u_x: ti.template(), u_y: ti.template(), p2g_weight_x: ti.template(), p2g_weight_y: ti.template()
    ):
        """
        u' = s * u
        u.grad = u'.grad / s
        """
        for I in ti.grouped(p2g_weight_x):
            if p2g_weight_x[I] > 0:
                u_x.grad[I] *= p2g_weight_x[I]

        for I in ti.grouped(p2g_weight_y):
            if p2g_weight_y[I] > 0:
                u_y.grad[I] *= p2g_weight_y[I]

    ##################
    ##################
    ##################

    # * MAIN FUNCTION: Reinitalization of the short map
    def reinit_short_map(self, t: int, tS: int):
        """
        Main Process:
        1. Reset grad_m_b.
        2. Reset T_ab.
        """
        # pfm eq19: u -> grad_m
        self.init_particles_imp_grad_m(
            self.pfm_particle.x,
            self.pfm_grid.mac_uprime.data[0],
            self.pfm_grid.mac_uprime.data[1],
            self.pfm_particle.grad_m_b,
            self.dx,
            t,
            tS,
        )
        # T_ab=T_ac
        copy_to_with_time(self.pfm_particle.T_ac, self.pfm_particle.T_ab, tS + 1)

    # * MAIN FUNCTION: Reinitalization of the long map
    def reinit_long_map(self, t: int, tL: int, tS: int):
        """
        Main Process:
        1. Reset m_a.
        2. Reset grad_m_b.
        2. Reset T_ab.
        """
        # m_a=Interp(x0, mac_u)
        self.init_particles_imp(
            self.pfm_particle.m_a,
            self.pfm_particle.x0,
            self.pfm_grid.mac_uprime.data[0],
            self.pfm_grid.mac_uprime.data[1],
            self.dx,
            tL,
        )
        # pfm eq19: u -> grad_m
        self.init_particles_imp_grad_m_at_long_reinit(
            self.pfm_particle.x0,
            self.pfm_grid.mac_uprime.data[0],
            self.pfm_grid.mac_uprime.data[1],
            self.pfm_particle.grad_m_b,
            self.dx,
            t,
            tS,
        )
        # T_ab=I
        fill_with_time2D(self.pfm_particle.T_ab, ti.Matrix.diag(dim, 1), tS + 1)

    # * MAIN FUNCTION: Advection -> P2G -> Poisson -> G2P
    def advection(self, dt: float, t: int, Lflag: bool, Sflag: bool):
        """
        Step1: Advection
        1. Advect the particle position, deformation gradient: x, Tp.
        2. Compute the particle impulse and impulse gradient: mp, grad mp.
        =>
        Step2: P2G
        =>
        Step3: Poisson Solver
        """
        if use_midpoint_vel:
            # mac_psi, mac_T <- mac_X0, mac_T0, mac_u*
            self.RK4_grid(
                self.pfm_grid.mac_psi.data[0],
                self.pfm_grid.mac_T.data[0],
                self.pfm_grid.mac_X0.data[0],
                self.pfm_grid.mac_T0.data[0],
                self.pfm_grid.mac_uprime.data[0],
                self.pfm_grid.mac_uprime.data[1],
                0.5 * dt,
                self.dx,
            )
            self.RK4_grid(
                self.pfm_grid.mac_psi.data[1],
                self.pfm_grid.mac_T.data[1],
                self.pfm_grid.mac_X0.data[1],
                self.pfm_grid.mac_T0.data[1],
                self.pfm_grid.mac_uprime.data[0],
                self.pfm_grid.mac_uprime.data[1],
                0.5 * dt,
                self.dx,
            )
            self.advect_u(
                self.pfm_grid.mac_uprime.data[0],
                self.pfm_grid.mac_uprime.data[1],
                self.pfm_grid.mac_umid.data[0],
                self.pfm_grid.mac_umid.data[1],
                self.pfm_grid.mac_T.data[0],
                self.pfm_grid.mac_T.data[1],
                self.pfm_grid.mac_psi.data[0],
                self.pfm_grid.mac_psi.data[1],
                self.dx,
            )
            copy_to(self.pfm_grid.mac_umid.data[0], self.pfm_grid.mac_umidprime.data[0])
            copy_to(self.pfm_grid.mac_umid.data[1], self.pfm_grid.mac_umidprime.data[1])
            self.solver.Poisson(self.pfm_grid.mac_umidprime.data[0], self.pfm_grid.mac_umidprime.data[1])

        # advect x, T_bc
        if Lflag:  # if long reinit, then use the const T_bc0 and const x0 because they are reset.
            self.RK4_T_forward_at_long_reinit(
                self.pfm_particle.x,
                self.pfm_particle.T_bc,
                self.pfm_particle.x0,
                self.pfm_particle.T_bc0,
                self.pfm_grid.mac_umidprime.data[0],
                self.pfm_grid.mac_umidprime.data[1],
                dt,
                self.dx,
                1,
                t,
            )
        elif Sflag:  # if short reinit, then use the const T_bc0 and const x0 because they are reset.
            self.RK4_T_forward_at_short_reinit(
                self.pfm_particle.x,
                self.pfm_particle.T_bc,
                self.pfm_particle.T_bc0,
                self.pfm_grid.mac_umidprime.data[0],
                self.pfm_grid.mac_umidprime.data[1],
                dt,
                self.dx,
                1,
                t,
            )
        else:
            self.RK4_T_forward(
                self.pfm_particle.x,
                self.pfm_particle.T_bc,
                self.pfm_grid.mac_umidprime.data[0],
                self.pfm_grid.mac_umidprime.data[1],
                dt,
                self.dx,
                1,
                t,
            )  # update T and x.

    # * MAIN FUNCTION: Particle2Grid
    def particle_to_grid(self, t: int, tL: int, tS: int):
        """
        Main Process:
        1. Compute Tac.
        2. Compute mc, grad mc.
        2. P2G: mp, grad mp -> mac u
        3. Grid_op: Poisson
        """
        # T_ac=T_ab@T_bc
        self.update_T(self.pfm_particle.T_ac, self.pfm_particle.T_ab, self.pfm_particle.T_bc, t, tS)

        # m_c=T_ac^T@m_a
        self.update_particles_imp(self.pfm_particle.m, self.pfm_particle.m_a, self.pfm_particle.T_ac, t, tL)

        # update grad_m_c=T_bc^T@m_b@T_bc
        self.update_particles_grad_m(
            self.pfm_particle.grad_m, self.pfm_particle.grad_m_b, self.pfm_particle.T_bc, t, tS
        )

        # P2G: m_c, grad_m_c -> mac_u
        self.pfm_grid.mac_u.data[0].fill(0)
        self.pfm_grid.mac_u.data[1].fill(0)
        self.pfm_grid.mac_p2g_weight.data[0].fill(0)
        self.pfm_grid.mac_p2g_weight.data[1].fill(0)
        self.P2G(
            self.pfm_particle.m,
            self.pfm_particle.grad_m,
            self.pfm_particle.x,
            self.pfm_grid.mac_u.data[0],
            self.pfm_grid.mac_u.data[1],
            self.pfm_grid.mac_p2g_weight.data[0],
            self.pfm_grid.mac_p2g_weight.data[1],
            self.dx,
            t,
        )
        self.P2G_normalize(
            self.pfm_grid.mac_u.data[0],
            self.pfm_grid.mac_u.data[1],
            self.pfm_grid.mac_p2g_weight.data[0],
            self.pfm_grid.mac_p2g_weight.data[1],
        )

        # Poisson
        copy_to(self.pfm_grid.mac_u.data[0], self.pfm_grid.mac_uprime.data[0])
        copy_to(self.pfm_grid.mac_u.data[1], self.pfm_grid.mac_uprime.data[1])
        self.solver.Poisson(self.pfm_grid.mac_uprime.data[0], self.pfm_grid.mac_uprime.data[1])

    ##################
    ##################
    ##################

    # * MAIN FUNCTION: Reinitalization of the short map
    def reinit_short_map_grad(self, t: int, tS: int):
        # T_ab=T_ac
        copy_to_with_time.grad(self.pfm_particle.T_ac, self.pfm_particle.T_ab, tS + 1)
        # pfm eq19: u -> grad_m
        self.init_particles_imp_grad_m.grad(
            self.pfm_particle.x,
            self.pfm_grid.mac_uprime.data[0],
            self.pfm_grid.mac_uprime.data[1],
            self.pfm_particle.grad_m_b,
            self.dx,
            t,
            tS,
        )

    # * MAIN FUNCTION: Reinitalization of the long map
    def reinit_long_map_grad(self, t: int, tL: int, tS: int):
        # T_ab=I
        fill_with_time2D.grad(self.pfm_particle.T_ab, ti.Matrix.diag(dim, 1), tS + 1)
        # pfm eq19: u -> grad_m
        self.init_particles_imp_grad_m_at_long_reinit.grad(
            self.pfm_particle.x0,
            self.pfm_grid.mac_uprime.data[0],
            self.pfm_grid.mac_uprime.data[1],
            self.pfm_particle.grad_m_b,
            self.dx,
            t,
            tS,
        )
        # m_a=Interp(x0, mac_u)
        self.init_particles_imp.grad(
            self.pfm_particle.m_a,
            self.pfm_particle.x0,
            self.pfm_grid.mac_uprime.data[0],
            self.pfm_grid.mac_uprime.data[1],
            self.dx,
            tL,
        )

    # * MAIN FUNCTION: Advection -> P2G -> Poisson -> G2P
    def advection_grad(self, dt: float, t: int, Lflag: bool, Sflag: bool):
        # advect x, T_bc
        if Lflag:  # if long reinit, then use the const T_bc0 and const x0 because they are reset.
            self.RK4_T_forward_at_long_reinit.grad(
                self.pfm_particle.x,
                self.pfm_particle.T_bc,
                self.pfm_particle.x0,
                self.pfm_particle.T_bc0,
                self.pfm_grid.mac_umidprime.data[0],
                self.pfm_grid.mac_umidprime.data[1],
                dt,
                self.dx,
                1,
                t,
            )
        elif Sflag:  # if short reinit, then use the const T_bc0 and const x0 because they are reset.
            self.RK4_T_forward_at_short_reinit.grad(
                self.pfm_particle.x,
                self.pfm_particle.T_bc,
                self.pfm_particle.T_bc0,
                self.pfm_grid.mac_umidprime.data[0],
                self.pfm_grid.mac_umidprime.data[1],
                dt,
                self.dx,
                1,
                t,
            )
        else:
            self.RK4_T_forward.grad(
                self.pfm_particle.x,
                self.pfm_particle.T_bc,
                self.pfm_grid.mac_umidprime.data[0],
                self.pfm_grid.mac_umidprime.data[1],
                dt,
                self.dx,
                1,
                t,
            )  # update T and x.
        if use_midpoint_vel:
            # mac_psi, mac_T <- mac_X0, mac_T0, mac_u*
            # self.solver.Poisson.grad(self.pfm_grid.mac_umidprime.data[0], self.pfm_grid.mac_umidprime.data[1]) # TODO
            copy_to.grad(self.pfm_grid.mac_umid.data[0], self.pfm_grid.mac_umidprime.data[0])
            copy_to.grad(self.pfm_grid.mac_umid.data[1], self.pfm_grid.mac_umidprime.data[1])
            self.advect_u.grad(
                self.pfm_grid.mac_uprime.data[0],
                self.pfm_grid.mac_uprime.data[1],
                self.pfm_grid.mac_umid.data[0],
                self.pfm_grid.mac_umid.data[1],
                self.pfm_grid.mac_T.data[0],
                self.pfm_grid.mac_T.data[1],
                self.pfm_grid.mac_psi.data[0],
                self.pfm_grid.mac_psi.data[1],
                self.dx,
            )
            self.RK4_grid.grad(
                self.pfm_grid.mac_psi.data[0],
                self.pfm_grid.mac_T.data[0],
                self.pfm_grid.mac_X0.data[0],
                self.pfm_grid.mac_T0.data[0],
                self.pfm_grid.mac_uprime.data[0],
                self.pfm_grid.mac_uprime.data[1],
                0.5 * dt,
                self.dx,
            )
            self.RK4_grid.grad(
                self.pfm_grid.mac_psi.data[1],
                self.pfm_grid.mac_T.data[1],
                self.pfm_grid.mac_X0.data[1],
                self.pfm_grid.mac_T0.data[1],
                self.pfm_grid.mac_uprime.data[0],
                self.pfm_grid.mac_uprime.data[1],
                0.5 * dt,
                self.dx,
            )

    # * MAIN FUNCTION: Particle2Grid
    def particle_to_grid_grad(self, t: int, tL: int, tS: int):
        # self.solver.Poisson(self.pfm_grid.mac_uprime.data[0], self.pfm_grid.mac_uprime.data[1]) # TODO
        # Poisson
        copy_to.grad(self.pfm_grid.mac_u.data[0], self.pfm_grid.mac_uprime.data[0])
        copy_to.grad(self.pfm_grid.mac_u.data[1], self.pfm_grid.mac_uprime.data[1])
        # P2G: m_c, grad_m_c -> mac_u
        self.P2G_normalize_grad(
            self.pfm_grid.mac_u.data[0],
            self.pfm_grid.mac_u.data[1],
            self.pfm_grid.mac_p2g_weight.data[0],
            self.pfm_grid.mac_p2g_weight.data[1],
        )
        self.P2G.grad(
            self.pfm_particle.m,
            self.pfm_particle.grad_m,
            self.pfm_particle.x,
            self.pfm_grid.mac_u.data[0],
            self.pfm_grid.mac_u.data[1],
            self.pfm_grid.mac_p2g_weight.data[0],
            self.pfm_grid.mac_p2g_weight.data[1],
            self.dx,
            t,
        )
        # update grad_m_c=T_bc^T@m_b@T_bc
        self.update_particles_grad_m.grad(
            self.pfm_particle.grad_m, self.pfm_particle.grad_m_b, self.pfm_particle.T_bc, t, tS
        )
        # m_c=T_ac^T@m_a
        self.update_particles_imp.grad(self.pfm_particle.m, self.pfm_particle.m_a, self.pfm_particle.T_ac, t, tL)
        # T_ac=T_ab@T_bc
        self.update_T.grad(self.pfm_particle.T_ac, self.pfm_particle.T_ab, self.pfm_particle.T_bc, t, tS)
