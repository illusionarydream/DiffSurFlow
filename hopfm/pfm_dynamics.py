import taichi as ti
import numpy as np

from mac_field import MacField
from smoke import Smoke
from wind_source import Wind
from taichi_utils import *
from mgpcg import *
from io_utils import *
from level_set_utils import *

from pfm_particle import PfmParticle
from pfm_grid import PfmGrid
from intp import GridInterpolator
from level_set import NeuralLevelSet2D, NeuralLevelSet3D


@ti.data_oriented
class PfmDynamics:
    def __init__(self, config):
        # Load all config values automatically
        for key, value in config.items():
            setattr(self, key, value)

        # * Initialize the grid
        # Create grid
        self.pfm_grid = PfmGrid(
            dim=self.dim,
            res=self.res,
            steps_shape=self.steps_shape,
            needs_grad=self.use_gradient_descent,
        )
        self.dx = self.pfm_grid.dx

        # Initialize grid properties
        if self.dim == 2:
            center_coords_func2D(self.pfm_grid.ctr_X0, self.dx)
            mac_coords_func2D_with_time(self.pfm_grid.mac_X0.data[0], self.pfm_grid.mac_X0.data[1], self.dx, 0)
            self.reset_to_identity_grid2D(self.pfm_grid.mac_T0.data[0], self.pfm_grid.mac_T0.data[1])
        elif self.dim == 3:
            center_coords_func3D(self.pfm_grid.ctr_X0, self.dx)
            mac_coords_func3D_with_time(self.pfm_grid.mac_X0.data[0], self.pfm_grid.mac_X0.data[1], self.pfm_grid.mac_X0.data[2], self.dx, 0)
            self.reset_to_identity_grid3D(self.pfm_grid.mac_T0.data[0], self.pfm_grid.mac_T0.data[1], self.pfm_grid.mac_T0.data[2])

        # * Initialize the particles
        # Particle storage
        self.particles_per_cell = self.particles_per_cell_axis**self.dim
        self.particle_num = self.particles_per_cell * math.prod([self.res[i] + 2 * self.protected_region for i in range(self.dim)])
        self.dist_between_neighbor = self.dx / self.particles_per_cell_axis

        # Particle system
        self.pfm_particle = PfmParticle(
            dim=self.dim,
            num=self.particle_num,
            steps_shape=self.steps_shape,
            needs_grad=self.use_gradient_descent,
        )

        # * Intialize the auxiliary functions
        # Grid interpolation
        self.grid_intp = GridInterpolator(dim=self.dim)

        # Level set
        # AIR = Dirichlet, SOLID = Neumann
        self.boundary_types = (
            ti.Matrix([[SOLID, AIR], [SOLID, SOLID]], ti.i32) if self.dim == 2 else ti.Matrix([[SOLID, AIR], [SOLID, SOLID], [SOLID, SOLID]], ti.i32)
        )

        if self.dim == 2:
            self.level_set = NeuralLevelSet2D(
                dim=self.dim,
                res=self.res,
                dx=self.dx,
                boundary_types=self.boundary_types,
                base_level=3,
                needs_grad=self.use_gradient_descent,
            )
        elif self.dim == 3:
            self.level_set = NeuralLevelSet3D(
                dim=self.dim,
                res=self.res,
                dx=self.dx,
                boundary_types=self.boundary_types,
                base_level=3,
                needs_grad=self.use_gradient_descent,
            )

        # Solver setup
        if self.dim == 2:
            self.solver = MGPCG_2(
                boundary_types=self.boundary_types,
                mac_types=self.level_set.mac_types,
                mac_alpha=self.level_set.mac_alpha,
                cell_types=self.level_set.cell_type,
                mac_usolid=self.level_set.mac_usolid,
                N=self.res,
                base_level=3,
            )
            self.grad_solver = MGPCG_2_grad(
                boundary_types=self.boundary_types,
                mac_types=self.level_set.mac_types,
                mac_alpha=self.level_set.mac_alpha,
                cell_types=self.level_set.cell_type,
                mac_usolid=self.level_set.mac_usolid,
                N=self.res,
                base_level=3,
            )
        elif self.dim == 3:
            self.solver = MGPCG_3(
                boundary_types=self.boundary_types,
                mac_types=self.level_set.mac_types,
                mac_alpha=self.level_set.mac_alpha,
                cell_types=self.level_set.cell_type,
                mac_usolid=self.level_set.mac_usolid,
                N=[self.res[0], self.res[1], self.res_z],
                base_level=3,
            )

        # Velocity storage
        self.grid_init_u = ti.Vector.field(self.dim, float, shape=self.res)  # velocity for initialization
        self.grid_u = ti.Vector.field(self.dim, float, shape=self.res)  # velocity for visualization
        self.grid_w = ti.field(float, shape=self.res)  # vorticity for visualization

        # CFL related
        self.max_speed = ti.field(float, shape=(self.steps_shape[0],))
        self.curr_dt = ti.field(float, shape=(self.steps_shape[0],))

    @ti.kernel
    def init_particles_pos_uniform(
        self,
        particles_pos: ti.template(),
        res_x: int,
        particles_per_cell_axis: int,
        protected_region: int,
        dist_between_neighbor: float,
        tU: int,
    ):

        particles_x_num = particles_per_cell_axis * (res_x + 2 * protected_region)
        offset = ti.Vector([protected_region, protected_region]) * particles_per_cell_axis

        for i in ti.ndrange(particles_pos.shape[1]):
            id_x = i % particles_x_num
            id_y = i // particles_x_num
            particles_pos[tU, i] = (ti.Vector([id_x, id_y]) - offset + 0.5) * dist_between_neighbor

    @ti.kernel
    def init_particles_imp(
        self,
        particles_init_imp: ti.template(),
        particles_pos: ti.template(),
        u_x: ti.template(),
        u_y: ti.template(),
        dx: float,
        tU: int,
        tL: int,
        t_in: int,  # for particles_pos
    ):

        for i in ti.ndrange(particles_pos.shape[1]):
            particles_init_imp[tL + 1, i], _ = self.grid_intp.interp_u_MAC_grad(
                u_x,
                u_y,
                self.level_set.mac_alpha[0].data[0],
                self.level_set.mac_alpha[0].data[1],
                particles_pos[t_in, i],
                dx,
                tU,
            )

    @ti.kernel
    def init_particles_imp_grad_m(
        self,
        particles_pos: ti.template(),
        u_x: ti.template(),
        u_y: ti.template(),
        C: ti.template(),
        dx: float,
        tU: int,
        tS: int,
        t_in: int,  # for particles_pos
    ):
        for i in ti.ndrange(particles_pos.shape[1]):
            _, C[tS + 1, i] = self.grid_intp.interp_u_MAC_grad(
                u_x,
                u_y,
                self.level_set.mac_alpha[0].data[0],
                self.level_set.mac_alpha[0].data[1],
                particles_pos[t_in, i],
                dx,
                tU,
            )  # value, gradient

    @ti.kernel
    def calc_max_speed(self, tU: int):
        self.max_speed[tU] = 1.0e-3  # avoid dividing by zero
        if ti.static(dim == 2):
            for i, j in ti.ndrange(self.res[0], self.res[1]):
                u = 0.5 * (self.pfm_grid.mac_uprime.data[0][tU, i, j] + self.pfm_grid.mac_uprime.data[0][tU, i + 1, j])
                v = 0.5 * (self.pfm_grid.mac_uprime.data[1][tU, i, j] + self.pfm_grid.mac_uprime.data[1][tU, i, j + 1])
                speed = ti.sqrt(u**2 + v**2)
                ti.atomic_max(self.max_speed[tU], speed)
        elif ti.static(dim == 3):
            for i, j, k in ti.ndrange(self.res[0], self.res[1], self.res[2]):
                u = 0.5 * (self.pfm_grid.mac_uprime.data[0][tU, i, j, k] + self.pfm_grid.mac_uprime.data[0][tU, i + 1, j, k])
                v = 0.5 * (self.pfm_grid.mac_uprime.data[1][tU, i, j, k] + self.pfm_grid.mac_uprime.data[1][tU, i, j + 1, k])
                w = 0.5 * (self.pfm_grid.mac_uprime.data[2][tU, i, j, k] + self.pfm_grid.mac_uprime.data[2][tU, i, j, k + 1])
                speed = ti.sqrt(u**2 + v**2 + w**2)
                ti.atomic_max(self.max_speed[tU], speed)

    @ti.kernel
    def reset_to_identity_grid2D(self, mac_Tx: ti.template(), mac_Ty: ti.template()):
        # reset the grid T to identity. (dim, res)
        for I in ti.grouped(mac_Tx):
            mac_Tx[I] = ti.Vector.unit(self.dim, 0)
        for I in ti.grouped(mac_Ty):
            mac_Ty[I] = ti.Vector.unit(self.dim, 1)

    @ti.kernel
    def reset_to_identity_grid3D(self, mac_Tx: ti.template(), mac_Ty: ti.template(), mac_Tz: ti.template()):
        # reset the grid T to identity. (dim, res)
        for I in ti.grouped(mac_Tx):
            mac_Tx[I] = ti.Vector.unit(self.dim, 0)
        for I in ti.grouped(mac_Ty):
            mac_Ty[I] = ti.Vector.unit(self.dim, 1)
        for I in ti.grouped(mac_Tz):
            mac_Tz[I] = ti.Vector.unit(self.dim, 2)

    @ti.kernel
    def reset_to_identity_particle(self, T: ti.template()):
        # reset the particles T to identity. (particle_idx)
        for I in T:
            T[I] = ti.Matrix.diag(dim, 1)

    @ti.kernel
    def RK4_grid(
        self,
        psi_x_out: ti.template(),
        T_x_out: ti.template(),
        psi_x_in: ti.template(),  # constant, (1, res[0], res[1])
        T_x_in: ti.template(),  # constant, (1, res[0], res[1])
        u_x0: ti.template(),
        u_y0: ti.template(),
        dt: float,
        dx: float,
        tU: int,
    ):
        # advance the grid psi and T of [i, j] and one particular direction using RK4 method.
        for i, j in ti.ndrange(psi_x_out.shape[1], psi_x_out.shape[2]):
            neg_dt = -1 * dt  # travel back in time
            # first
            u1, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                self.level_set.mac_alpha[0].data[0],
                self.level_set.mac_alpha[0].data[1],
                psi_x_in[0, i, j],
                dx,
                tU,
            )
            dT_x_dt1 = grad_u_at_psi @ T_x_in[0, i, j]  # time derivative of T
            # prepare second
            psi_x1 = psi_x_in[0, i, j] + 0.5 * neg_dt * u1  # advance 0.5 steps
            T_x1 = T_x_in[0, i, j] + 0.5 * neg_dt * dT_x_dt1
            # second
            u2, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                self.level_set.mac_alpha[0].data[0],
                self.level_set.mac_alpha[0].data[1],
                psi_x1,
                dx,
                tU,
            )
            dT_x_dt2 = grad_u_at_psi @ T_x1  # time derivative of T
            # prepare third
            psi_x2 = psi_x_in[0, i, j] + 0.5 * neg_dt * u2  # advance 0.5 again
            T_x2 = T_x_in[0, i, j] + 0.5 * neg_dt * dT_x_dt2
            # third
            u3, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                self.level_set.mac_alpha[0].data[0],
                self.level_set.mac_alpha[0].data[1],
                psi_x2,
                dx,
                tU,
            )
            dT_x_dt3 = grad_u_at_psi @ T_x2  # time derivative of T
            # prepare fourth
            psi_x3 = psi_x_in[0, i, j] + 1.0 * neg_dt * u3
            T_x3 = T_x_in[0, i, j] + 1.0 * neg_dt * dT_x_dt3  # advance 1.0
            # fourth
            u4, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                self.level_set.mac_alpha[0].data[0],
                self.level_set.mac_alpha[0].data[1],
                psi_x3,
                dx,
                tU,
            )
            dT_x_dt4 = grad_u_at_psi @ T_x3  # time derivative of T
            # final advance
            psi_x_out[tU, i, j] = psi_x_in[0, i, j] + neg_dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
            T_x_out[tU, i, j] = T_x_in[0, i, j] + neg_dt * 1.0 / 6 * (dT_x_dt1 + 2 * dT_x_dt2 + 2 * dT_x_dt3 + dT_x_dt4)  # advance full

    @ti.kernel
    def RK4_particle(
        self,
        psi: ti.template(),
        T: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        dt: float,
        dx: float,
        advect_psi: int,
        tU: int,
    ):
        # advance the particles psi and T using RK4 method.
        for i in ti.ndrange(psi.shape[1]):
            # first
            u1, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                self.level_set.mac_alpha[0].data[0],
                self.level_set.mac_alpha[0].data[1],
                psi[tU, i],
                dx,
                tU,
            )
            dTdt1 = T[tU, i] @ grad_u_at_psi
            # prepare second
            psi1 = psi[tU, i] + 0.5 * dt * u1  # advance 0.5 steps
            T1 = T[tU, i] - 0.5 * dt * dTdt1
            # second
            u2, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                self.level_set.mac_alpha[0].data[0],
                self.level_set.mac_alpha[0].data[1],
                psi1,
                dx,
                tU,
            )
            dTdt2 = T1 @ grad_u_at_psi
            # prepare third
            psi_x2 = psi[tU, i] + 0.5 * dt * u2  # advance 0.5 again
            T2 = T[tU, i] - 0.5 * dt * dTdt2
            # third
            u3, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                self.level_set.mac_alpha[0].data[0],
                self.level_set.mac_alpha[0].data[1],
                psi_x2,
                dx,
                tU,
            )
            dTdt3 = T2 @ grad_u_at_psi
            # prepare fourth
            psi_x3 = psi[tU, i] + 1.0 * dt * u3
            T3 = T[tU, i] - 1.0 * dt * dTdt3  # advance 1.0
            # fourth
            u4, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                self.level_set.mac_alpha[0].data[0],
                self.level_set.mac_alpha[0].data[1],
                psi_x3,
                dx,
                tU,
            )
            dTdt4 = T3 @ grad_u_at_psi
            # final advance
            if advect_psi:
                psi[tU + 1, i] = psi[tU, i] + dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
            T[tU + 1, i] = T[tU, i] - dt * 1.0 / 6 * (dTdt1 + 2 * dTdt2 + 2 * dTdt3 + dTdt4)

    @ti.kernel
    def RK4_particle_at_long_reinit(
        self,
        psi_out: ti.template(),
        T_out: ti.template(),
        psi_in: ti.template(),  # constant
        T_in: ti.template(),  # constant
        u_x0: ti.template(),
        u_y0: ti.template(),
        dt: float,
        dx: float,
        advect_psi: int,
        tU: int,
    ):
        # advance the particles psi and T using RK4 method.
        for i in ti.ndrange(psi_in.shape[1]):
            # first
            u1, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                self.level_set.mac_alpha[0].data[0],
                self.level_set.mac_alpha[0].data[1],
                psi_in[0, i],
                dx,
                tU,
            )
            dTdt1 = T_in[0, i] @ grad_u_at_psi
            # prepare second
            psi1 = psi_in[0, i] + 0.5 * dt * u1  # advance 0.5 steps
            T1 = T_in[0, i] - 0.5 * dt * dTdt1
            # second
            u2, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                self.level_set.mac_alpha[0].data[0],
                self.level_set.mac_alpha[0].data[1],
                psi1,
                dx,
                tU,
            )
            dTdt2 = T1 @ grad_u_at_psi
            # prepare third
            psi_x2 = psi_in[0, i] + 0.5 * dt * u2  # advance 0.5 again
            T2 = T_in[0, i] - 0.5 * dt * dTdt2
            # third
            u3, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                self.level_set.mac_alpha[0].data[0],
                self.level_set.mac_alpha[0].data[1],
                psi_x2,
                dx,
                tU,
            )
            dTdt3 = T2 @ grad_u_at_psi
            # prepare fourth
            psi_x3 = psi_in[0, i] + 1.0 * dt * u3
            T3 = T_in[0, i] - 1.0 * dt * dTdt3  # advance 1.0
            # fourth
            u4, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                self.level_set.mac_alpha[0].data[0],
                self.level_set.mac_alpha[0].data[1],
                psi_x3,
                dx,
                tU,
            )
            dTdt4 = T3 @ grad_u_at_psi
            # final advance
            if advect_psi:
                psi_out[tU + 1, i] = psi_in[0, i] + dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
            T_out[tU + 1, i] = T_in[0, i] - dt * 1.0 / 6 * (dTdt1 + 2 * dTdt2 + 2 * dTdt3 + dTdt4)

    @ti.kernel
    def RK4_particle_at_short_reinit(
        self,
        psi: ti.template(),
        T_out: ti.template(),
        T_in: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        dt: float,
        dx: float,
        advect_psi: int,
        tU: int,
    ):
        # advance the particles psi and T using RK4 method.
        for i in ti.ndrange(psi.shape[1]):
            # first
            u1, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                self.level_set.mac_alpha[0].data[0],
                self.level_set.mac_alpha[0].data[1],
                psi[tU, i],
                dx,
                tU,
            )
            dTdt1 = T_in[0, i] @ grad_u_at_psi
            # prepare second
            psi1 = psi[tU, i] + 0.5 * dt * u1  # advance 0.5 steps
            T1 = T_in[0, i] - 0.5 * dt * dTdt1
            # second
            u2, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                self.level_set.mac_alpha[0].data[0],
                self.level_set.mac_alpha[0].data[1],
                psi1,
                dx,
                tU,
            )
            dTdt2 = T1 @ grad_u_at_psi
            # prepare third
            psi_x2 = psi[tU, i] + 0.5 * dt * u2  # advance 0.5 again
            T2 = T_in[0, i] - 0.5 * dt * dTdt2
            # third
            u3, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                self.level_set.mac_alpha[0].data[0],
                self.level_set.mac_alpha[0].data[1],
                psi_x2,
                dx,
                tU,
            )
            dTdt3 = T2 @ grad_u_at_psi
            # prepare fourth
            psi_x3 = psi[tU, i] + 1.0 * dt * u3
            T3 = T_in[0, i] - 1.0 * dt * dTdt3  # advance 1.0
            # fourth
            u4, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                self.level_set.mac_alpha[0].data[0],
                self.level_set.mac_alpha[0].data[1],
                psi_x3,
                dx,
                tU,
            )
            dTdt4 = T3 @ grad_u_at_psi
            # final advance
            if advect_psi:
                psi[tU + 1, i] = psi[tU, i] + dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
            T_out[tU + 1, i] = T_in[0, i] - dt * 1.0 / 6 * (dTdt1 + 2 * dTdt2 + 2 * dTdt3 + dTdt4)

    @ti.kernel
    def update_grid_grad_u(self, grad_u_x: ti.template(), grad_u_y: ti.template(), u_x0: ti.template(), u_y0: ti.template(), dx: float):
        for i, j in grad_u_x:
            x = ti.Vector([i, j + 0.5]) * dx  # same position as u_x
            u, grad_u = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                self.level_set.mac_alpha[0].data[0],
                self.level_set.mac_alpha[0].data[1],
                x,
                dx,
            )
            grad_u_x[i, j] = grad_u

        for i, j in grad_u_y:
            x = ti.Vector([i + 0.5, j]) * dx  # same position as u_y
            u, grad_u = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                self.level_set.mac_alpha[0].data[0],
                self.level_set.mac_alpha[0].data[1],
                x,
                dx,
            )
            grad_u_y[i, j] = grad_u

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
        tU: int,
    ):
        """
        u_x0, u_y0 are the initial time quantities
        u_x1, u_y1 are the current time quantities (to be modified)
        """
        # the u_xy1 actually is m^{mid}
        # this velocity will be taken to solve Poisson equation to force the velocity to be divergence-free
        # horizontal velocity
        for i, j in ti.ndrange(u_x1.shape[1], u_x1.shape[2]):
            u_at_psi, _ = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                self.level_set.mac_alpha[0].data[0],
                self.level_set.mac_alpha[0].data[1],
                psi_x[tU, i, j],
                dx,
                tU,
            )
            u_x1[tU, i, j] = T_x[tU, i, j].dot(u_at_psi)
        # vertical velocity
        for i, j in ti.ndrange(u_y1.shape[1], u_y1.shape[2]):
            u_at_psi, _ = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                self.level_set.mac_alpha[0].data[0],
                self.level_set.mac_alpha[0].data[1],
                psi_y[tU, i, j],
                dx,
                tU,
            )
            u_y1[tU, i, j] = T_y[tU, i, j].dot(u_at_psi)

    @ti.kernel
    def advect_smoke(
        self,
        smoke: ti.template(),
        psi_x: ti.template(),
        psi_y: ti.template(),
        dx: float,
        t: int,
    ):
        # ! temporay no-use.
        # horizontal velocity
        for i, j in ti.ndrange(smoke.shape[1], smoke.shape[2]):
            psi_c = 0.25 * (psi_x[i, j] + psi_x[i + 1, j] + psi_y[i, j] + psi_y[i, j + 1])
            self.grid_intp.interp_ctr_with_time(smoke, psi_c, dx, i, j, t, BL_x=0.5, BL_y=0.5)

    @ti.kernel
    def update_particles_grad_m(self, grad_m_c: ti.template(), grad_m_b: ti.template(), T_bc: ti.template(), tU: int, tS: int):
        for i in ti.ndrange(grad_m_c.shape[1]):
            grad_m_c[tU, i] = T_bc[tU, i].transpose() @ (grad_m_b[tS, i] @ T_bc[tU, i])

    @ti.kernel
    def update_T(self, T_ac: ti.template(), T_ab: ti.template(), T_bc: ti.template(), tU: int, tS: int):
        for i in ti.ndrange(T_ac.shape[1]):
            T_ac[tU, i] = T_ab[tS, i] @ T_bc[tU, i]

    @ti.kernel
    def update_particles_imp(self, m_c: ti.template(), m_a: ti.template(), T_ac: ti.template(), tU: int, tL: int):
        for i in ti.ndrange(m_c.shape[1]):
            m_c[tU, i] = T_ac[tU, i].transpose() @ m_a[tL, i]

    @ti.kernel
    def P2G(
        self,
        m_c: ti.template(),
        grad_m_c: ti.template(),
        x_c: ti.template(),
        u_x: ti.template(),
        u_y: ti.template(),
        p2g_weight_x: ti.template(),
        p2g_weight_y: ti.template(),
        dx: float,
        tU: int,
    ):
        """
        Input:
        m_c: the particles' position
        grad_m_c: the particles' velocity gradient
        x_c: the particles' velocity

        Output:
        u_x: the grid's velocity
        u_y: the grid's velocity
        p2g_weight_x: the grid's weight
        p2g_weight_y: the grid's weight
        """
        for i in ti.ndrange(m_c.shape[1]):
            # horizontal impulse
            self.grid_intp.interp_P2G(
                u_x,
                x_c[tU, i],
                m_c[tU, i],
                grad_m_c[tU, i],
                p2g_weight_x,
                dx,
                tU,
                self.use_APIC,
                0.0,
                0.5,
                0,
            )
            # vertical impulse
            self.grid_intp.interp_P2G(
                u_y,
                x_c[tU, i],
                m_c[tU, i],
                grad_m_c[tU, i],
                p2g_weight_y,
                dx,
                tU,
                self.use_APIC,
                0.5,
                0.0,
                1,
            )

    @ti.kernel
    def P2G_normalize(
        self,
        u_x: ti.template(),
        u_y: ti.template(),
        p2g_weight_x: ti.template(),
        p2g_weight_y: ti.template(),
        tU: int,
    ):
        threshold = 1.0
        for i, j in ti.ndrange(u_x.shape[1], u_x.shape[2]):
            if p2g_weight_x[tU, i, j] > 0:
                if p2g_weight_x[tU, i, j] < threshold and tU > 0:
                    u_x[tU, i, j] = (
                        u_x[tU, i, j] + self.pfm_grid.mac_umidprime.data[0][tU - 1, i, j] * (threshold - p2g_weight_x[tU, i, j])
                    ) / threshold
                else:
                    scale = 1.0 / (p2g_weight_x[tU, i, j] + eps)
                    u_x[tU, i, j] *= scale

        for i, j in ti.ndrange(u_y.shape[1], u_y.shape[2]):
            if p2g_weight_y[tU, i, j] > 0:
                if p2g_weight_y[tU, i, j] < threshold and tU > 0:
                    u_y[tU, i, j] = (
                        u_y[tU, i, j] + self.pfm_grid.mac_umidprime.data[1][tU - 1, i, j] * (threshold - p2g_weight_y[tU, i, j])
                    ) / threshold
                else:
                    scale = 1.0 / (p2g_weight_y[tU, i, j] + eps)
                    u_y[tU, i, j] *= scale

        # ! TRICK: AIR boundary set to zero
        for i in range(self.res[1] + 1):
            u_y[tU, self.res[0] - 2, i] = u_y[tU, self.res[0] - 3, i]
            u_y[tU, self.res[0] - 1, i] = u_y[tU, self.res[0] - 2, i]

        for i in range(self.res[1]):
            u_x[tU, self.res[0] - 1, i] = 0.0
            u_x[tU, self.res[0], i] = 0.0

    @ti.kernel
    def P2G_normalize_grad(
        self,
        u_x: ti.template(),
        u_y: ti.template(),
        p2g_weight_x: ti.template(),
        p2g_weight_y: ti.template(),
        tU: int,
    ):
        """
        u' = s * u
        u.grad = u'.grad / s
        """
        threshold = 1.0
        for i, j in ti.ndrange(u_x.shape[1], u_x.shape[2]):
            if p2g_weight_x[tU, i, j] > 0:
                u_x.grad[tU, i, j] /= ti.max(p2g_weight_x[tU, i, j], threshold)

        for i, j in ti.ndrange(u_y.shape[1], u_y.shape[2]):
            if p2g_weight_y[tU, i, j] > 0:
                u_y.grad[tU, i, j] /= ti.max(p2g_weight_y[tU, i, j], threshold)

    #######################################################
    ################## FORWARD VERSION ####################
    #######################################################

    # * MAIN FUNCTION: Save Checkpoint
    def save_checkpoint(self, tC: int, tU: int, tL: int, tS: int):
        """
        1. save m_ckpt, x_ckpt.
        2. reset all variables.
        """
        copy1D_with_time(self.pfm_particle.m_a, self.pfm_particle.m_ckpt, tL, tC)
        copy1D_with_time(self.pfm_particle.grad_m_b, self.pfm_particle.grad_m_ckpt, tS, tC)
        copy1D_with_time(self.pfm_particle.x_c, self.pfm_particle.x_ckpt, tU, tC)

        # Particle phase: T_ac, T_ab, T_bc
        fill_with_time2D(self.pfm_particle.T_ac, ti.Matrix.diag(dim, 1), 0)
        fill_with_time2D(self.pfm_particle.T_ab, ti.Matrix.diag(dim, 1), 0)
        fill_with_time2D(self.pfm_particle.T_bc, ti.Matrix.diag(dim, 1), 0)

        # m_a, grad_m_b, x_c
        copy1D_with_time(self.pfm_particle.m_ckpt, self.pfm_particle.m_a, tC, 0)
        copy1D_with_time(self.pfm_particle.grad_m_ckpt, self.pfm_particle.grad_m_b, tC, 0)
        copy1D_with_time(self.pfm_particle.x_ckpt, self.pfm_particle.x_c, tC, 0)

        # Grid phase: mac_p2g_weight, mac_u
        self.pfm_grid.mac_p2g_weight.data[0].fill(0.0)
        self.pfm_grid.mac_p2g_weight.data[1].fill(0.0)
        self.pfm_grid.mac_u.data[0].fill(0.0)
        self.pfm_grid.mac_u.data[1].fill(0.0)

    # * MAIN FUNCTION: Load Checkpoint
    def load_checkpoint(self, tC: int, tU: int, tL: int, tS: int):
        # Particle phase: T_ac, T_ab, T_bc
        fill_with_time2D(self.pfm_particle.T_ac, ti.Matrix.diag(dim, 1), 0)
        fill_with_time2D(self.pfm_particle.T_ab, ti.Matrix.diag(dim, 1), 0)
        fill_with_time2D(self.pfm_particle.T_bc, ti.Matrix.diag(dim, 1), 0)

        # m_a, grad_m_b, x_c
        copy1D_with_time(self.pfm_particle.m_ckpt, self.pfm_particle.m_a, tC, 0)
        copy1D_with_time(self.pfm_particle.grad_m_ckpt, self.pfm_particle.grad_m_b, tC, 0)
        copy1D_with_time(self.pfm_particle.x_ckpt, self.pfm_particle.x_c, tC, 0)

        # Grid phase: mac_p2g_weight, mac_u
        self.pfm_grid.mac_p2g_weight.data[0].fill(0.0)
        self.pfm_grid.mac_p2g_weight.data[1].fill(0.0)
        self.pfm_grid.mac_u.data[0].fill(0.0)
        self.pfm_grid.mac_u.data[1].fill(0.0)

    # * MAIN FUNCTION: Reinitalization of the short map
    def reinit_short_map(self, tU: int, tS: int):
        """
        Main Process:
        1. Reset grad_m_b.
        2. Reset T_ab.
        """
        # grad_m_b=Interp(x_c, mac_u)
        self.init_particles_imp_grad_m(
            self.pfm_particle.x_c,
            self.pfm_grid.mac_uprime.data[0],
            self.pfm_grid.mac_uprime.data[1],
            self.pfm_particle.grad_m_b,
            self.dx,
            tU=tU,
            tS=tS,
            t_in=tU,
        )
        # T_ab=T_ac
        copy1D_with_time(self.pfm_particle.T_ac, self.pfm_particle.T_ab, tU, tS + 1)

    # * MAIN FUNCTION: Reinitalization of the long map
    def reinit_long_map(self, tU: int, tL: int, tS: int):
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
            tU=tU,  # for mac_uprime
            tL=tL,  # for m_a
            t_in=0,  # for x0
        )
        # grad_m_b=Interp(x0, mac_u)
        self.init_particles_imp_grad_m(
            self.pfm_particle.x0,
            self.pfm_grid.mac_uprime.data[0],
            self.pfm_grid.mac_uprime.data[1],
            self.pfm_particle.grad_m_b,
            self.dx,
            tU=tU,  # for mac_uprime
            tS=tS,  # for grad_m_b
            t_in=0,  # for x0
        )
        # T_ab=I
        fill_with_time2D(self.pfm_particle.T_ab, ti.Matrix.diag(dim, 1), tS + 1)

    # * MAIN FUNCTION: Advection -> P2G -> Poisson -> G2P
    def advection(self, dt: float, tU: int, Lflag: bool, Sflag: bool):
        """
        Step1: Advection
        1. Advect the particle position, deformation gradient: x, Tp.
        2. Compute the particle impulse and impulse gradient: mp, grad mp.
        =>
        Step2: P2G
        =>
        Step3: Poisson Solver
        """
        if self.use_midpoint_vel:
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
                tU=tU,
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
                tU=tU,
            )
            # mac_umid <- mac_u*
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
                tU=tU,
            )
            # mac_umid* <- mac_umid
            copy2D_with_time(self.pfm_grid.mac_umid.data[0], self.pfm_grid.mac_umidprime.data[0], tU, tU)
            copy2D_with_time(self.pfm_grid.mac_umid.data[1], self.pfm_grid.mac_umidprime.data[1], tU, tU)
            self.solver.Poisson(
                self.pfm_grid.mac_umidprime.data[0],
                self.pfm_grid.mac_umidprime.data[1],
                pressure=self.pfm_grid.mac_pmid,
                t=tU,
            )

        # advect x, T_bc
        if Lflag:  # if long reinit, then use the const T_bc0 and const x0 because they are reset.
            self.RK4_particle_at_long_reinit(
                self.pfm_particle.x_c,
                self.pfm_particle.T_bc,
                self.pfm_particle.x0,
                self.pfm_particle.T_bc0,
                self.pfm_grid.mac_umidprime.data[0],
                self.pfm_grid.mac_umidprime.data[1],
                dt,
                self.dx,
                1,
                tU=tU,
            )
        elif Sflag:  # if short reinit, then use the const T_bc0 and const x0 because they are reset.
            self.RK4_particle_at_short_reinit(
                self.pfm_particle.x_c,
                self.pfm_particle.T_bc,
                self.pfm_particle.T_bc0,
                self.pfm_grid.mac_umidprime.data[0],
                self.pfm_grid.mac_umidprime.data[1],
                dt,
                self.dx,
                1,
                tU=tU,
            )
        else:
            self.RK4_particle(
                self.pfm_particle.x_c,
                self.pfm_particle.T_bc,
                self.pfm_grid.mac_umidprime.data[0],
                self.pfm_grid.mac_umidprime.data[1],
                dt,
                self.dx,
                1,
                tU=tU,
            )  # update T and x.

    # * MAIN FUNCTION: Particle2Grid
    def particle_to_grid(self, tU: int, tL: int, tS: int):
        """
        Main Process:
        1. Compute Tac.
        2. Compute mc, grad mc.
        2. P2G: mp, grad mp -> mac u
        3. Grid_op: Poisson
        """
        # T_ac=T_ab@T_bc
        self.update_T(self.pfm_particle.T_ac, self.pfm_particle.T_ab, self.pfm_particle.T_bc, tU=tU, tS=tS)

        # m_c=T_ac^T@m_a
        self.update_particles_imp(self.pfm_particle.m_c, self.pfm_particle.m_a, self.pfm_particle.T_ac, tU=tU, tL=tL)

        # grad_m_c=T_bc^T@m_b@T_bc
        self.update_particles_grad_m(self.pfm_particle.grad_m_c, self.pfm_particle.grad_m_b, self.pfm_particle.T_bc, tU=tU, tS=tS)

        # mac_u=Interp(x_c, m_c, grad_m_c)
        self.P2G(
            self.pfm_particle.m_c,
            self.pfm_particle.grad_m_c,
            self.pfm_particle.x_c,
            self.pfm_grid.mac_u.data[0],
            self.pfm_grid.mac_u.data[1],
            self.pfm_grid.mac_p2g_weight.data[0],
            self.pfm_grid.mac_p2g_weight.data[1],
            self.dx,
            tU=tU,
        )
        self.P2G_normalize(
            self.pfm_grid.mac_u.data[0],
            self.pfm_grid.mac_u.data[1],
            self.pfm_grid.mac_p2g_weight.data[0],
            self.pfm_grid.mac_p2g_weight.data[1],
            tU=tU,
        )

        # Poisson
        copy2D_with_time(self.pfm_grid.mac_u.data[0], self.pfm_grid.mac_uprime.data[0], tU, tU)
        copy2D_with_time(self.pfm_grid.mac_u.data[1], self.pfm_grid.mac_uprime.data[1], tU, tU)
        self.solver.Poisson(
            self.pfm_grid.mac_uprime.data[0],
            self.pfm_grid.mac_uprime.data[1],
            pressure=self.pfm_grid.mac_p,
            t=tU,
        )

    # * MAIN FUNCTION: Intermediate Loss
    def compute_intermediate_loss(self, tU: int, loss_func: ti.template()):
        loss_func.compute_U_MSE(
            ux=self.pfm_grid.mac_umidprime.data[0],
            uy=self.pfm_grid.mac_umidprime.data[1],
            ux_alpha=self.level_set.mac_alpha[0].data[0],
            uy_alpha=self.level_set.mac_alpha[0].data[1],
            cell_alpha=self.level_set.cell_alpha,
            cell_type=self.level_set.cell_type[0],
            time_step=tU,
        )

    ########################################################
    ################## BACKWARD VERSION ####################
    ########################################################

    def clear_temporary_grad(self):
        # Grid phase
        self.pfm_grid.mac_u.data[0].grad.fill(0)
        self.pfm_grid.mac_umid.data[0].grad.fill(0)
        self.pfm_grid.mac_uprime.data[0].grad.fill(0)
        self.pfm_grid.mac_umidprime.data[0].grad.fill(0)
        self.pfm_grid.mac_T.data[0].grad.fill(0)
        self.pfm_grid.mac_psi.data[0].grad.fill(0)

        self.pfm_grid.mac_u.data[1].grad.fill(0)
        self.pfm_grid.mac_umid.data[1].grad.fill(0)
        self.pfm_grid.mac_uprime.data[1].grad.fill(0)
        self.pfm_grid.mac_umidprime.data[1].grad.fill(0)
        self.pfm_grid.mac_T.data[1].grad.fill(0)
        self.pfm_grid.mac_psi.data[1].grad.fill(0)

        # Particle phase
        self.pfm_particle.x_c.grad.fill(0)
        self.pfm_particle.m_c.grad.fill(0)
        self.pfm_particle.m_a.grad.fill(0)
        self.pfm_particle.grad_m_c.grad.fill(0)
        self.pfm_particle.grad_m_b.grad.fill(0)
        self.pfm_particle.T_ac.grad.fill(0)
        self.pfm_particle.T_ab.grad.fill(0)
        self.pfm_particle.T_bc.grad.fill(0)

    def clear_constant_grad(self):
        self.pfm_particle.x_ckpt.grad.fill(0)
        self.pfm_particle.m_ckpt.grad.fill(0)
        self.pfm_particle.grad_m_ckpt.grad.fill(0)

        # clear the gradient of bc
        self.pfm_grid.mac_bc.clear_grad()

        # clear the level set gradient
        self.level_set.clear_grad()

        # * MAIN FUNCTION: Save Checkpoint

    def save_checkpoint_grad(self, tC: int, tU: int, tL: int, tS: int):
        """
        Gradient from the checkpoint to the current time step.
        """
        # m_a, grad_m_b, x_c
        copy1D_with_time.grad(self.pfm_particle.m_a, self.pfm_particle.m_ckpt, tL, tC)
        copy1D_with_time.grad(self.pfm_particle.grad_m_b, self.pfm_particle.grad_m_ckpt, tS, tC)
        copy1D_with_time.grad(self.pfm_particle.x_c, self.pfm_particle.x_ckpt, tU, tC)

    def load_checkpoint_grad(self, tC: int, tU: int, tL: int, tS: int):
        """
        Gradient from the current time step to the checkpoint.
        """
        # m_a, grad_m_b, x_c
        copy1D_with_time.grad(self.pfm_particle.m_ckpt, self.pfm_particle.m_a, tC, 0)
        copy1D_with_time.grad(self.pfm_particle.grad_m_ckpt, self.pfm_particle.grad_m_b, tC, 0)
        copy1D_with_time.grad(self.pfm_particle.x_ckpt, self.pfm_particle.x_c, tC, 0)

    # * MAIN FUNCTION: Reinitalization of the short map
    def reinit_short_map_grad(self, tU: int, tS: int):
        # T_ab=T_ac
        copy1D_with_time.grad(self.pfm_particle.T_ac, self.pfm_particle.T_ab, tU, tS + 1)
        # pfm eq19: u -> grad_m
        self.init_particles_imp_grad_m.grad(
            self.pfm_particle.x_c,
            self.pfm_grid.mac_uprime.data[0],
            self.pfm_grid.mac_uprime.data[1],
            self.pfm_particle.grad_m_b,
            self.dx,
            tU=tU,
            tS=tS,
            t_in=tU,
        )

    # * MAIN FUNCTION: Reinitalization of the long map
    def reinit_long_map_grad(self, tU: int, tL: int, tS: int):
        # T_ab=I
        fill_with_time2D.grad(self.pfm_particle.T_ab, ti.Matrix.diag(dim, 1), tS + 1)
        # grad_m_b=Interp(x0, mac_u)
        self.init_particles_imp_grad_m.grad(
            self.pfm_particle.x0,
            self.pfm_grid.mac_uprime.data[0],
            self.pfm_grid.mac_uprime.data[1],
            self.pfm_particle.grad_m_b,
            self.dx,
            tU=tU,
            tS=tS,
            t_in=0,
        )
        # m_a=Interp(x0, mac_u)
        self.init_particles_imp.grad(
            self.pfm_particle.m_a,
            self.pfm_particle.x0,
            self.pfm_grid.mac_uprime.data[0],
            self.pfm_grid.mac_uprime.data[1],
            self.dx,
            tU=tU,
            tL=tL,
            t_in=0,
        )

    # * MAIN FUNCTION: Advection -> P2G -> Poisson -> G2P
    def advection_grad(self, dt: float, tU: int, Lflag: bool, Sflag: bool):
        # advect x, T_bc
        if Lflag:  # if long reinit, then use the const T_bc0 and const x0 because they are reset.
            self.RK4_particle_at_long_reinit.grad(
                self.pfm_particle.x_c,
                self.pfm_particle.T_bc,
                self.pfm_particle.x0,
                self.pfm_particle.T_bc0,
                self.pfm_grid.mac_umidprime.data[0],
                self.pfm_grid.mac_umidprime.data[1],
                dt,
                self.dx,
                1,
                tU=tU,
            )
        elif Sflag:  # if short reinit, then use the const T_bc0 and const x0 because they are reset.
            self.RK4_particle_at_short_reinit.grad(
                self.pfm_particle.x_c,
                self.pfm_particle.T_bc,
                self.pfm_particle.T_bc0,
                self.pfm_grid.mac_umidprime.data[0],
                self.pfm_grid.mac_umidprime.data[1],
                dt,
                self.dx,
                1,
                tU=tU,
            )
        else:
            self.RK4_particle.grad(
                self.pfm_particle.x_c,
                self.pfm_particle.T_bc,
                self.pfm_grid.mac_umidprime.data[0],
                self.pfm_grid.mac_umidprime.data[1],
                dt,
                self.dx,
                1,
                tU=tU,
            )  # update T and x.
        if self.use_midpoint_vel:
            # mac_psi, mac_T <- mac_X0, mac_T0, mac_u*
            self.grad_solver.Poisson_grad(
                self.pfm_grid.mac_umidprime.data[0],
                self.pfm_grid.mac_umidprime.data[1],
                self.pfm_grid.mac_umid.data[0],
                self.pfm_grid.mac_umid.data[1],
                pressure=self.pfm_grid.mac_pmid,
                t=tU,
            )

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
                tU=tU,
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
                tU=tU,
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
                tU=tU,
            )

    # * MAIN FUNCTION: Particle2Grid
    def particle_to_grid_grad(self, tU: int, tL: int, tS: int):
        # Poisson
        self.grad_solver.Poisson_grad(
            self.pfm_grid.mac_uprime.data[0],
            self.pfm_grid.mac_uprime.data[1],
            self.pfm_grid.mac_u.data[0],
            self.pfm_grid.mac_u.data[1],
            pressure=self.pfm_grid.mac_p,
            t=tU,
        )

        self.P2G_normalize_grad(
            self.pfm_grid.mac_u.data[0],
            self.pfm_grid.mac_u.data[1],
            self.pfm_grid.mac_p2g_weight.data[0],
            self.pfm_grid.mac_p2g_weight.data[1],
            tU=tU,
        )
        self.P2G.grad(
            self.pfm_particle.m_c,
            self.pfm_particle.grad_m_c,
            self.pfm_particle.x_c,
            self.pfm_grid.mac_u.data[0],
            self.pfm_grid.mac_u.data[1],
            self.pfm_grid.mac_p2g_weight.data[0],
            self.pfm_grid.mac_p2g_weight.data[1],
            self.dx,
            tU=tU,
        )

        # grad_m_c=T_bc^T@m_b@T_bc
        self.update_particles_grad_m.grad(self.pfm_particle.grad_m_c, self.pfm_particle.grad_m_b, self.pfm_particle.T_bc, tU=tU, tS=tS)
        # m_c=T_ac^T@m_a
        self.update_particles_imp.grad(self.pfm_particle.m_c, self.pfm_particle.m_a, self.pfm_particle.T_ac, tU=tU, tL=tL)
        # T_ac=T_ab@T_bc
        self.update_T.grad(self.pfm_particle.T_ac, self.pfm_particle.T_ab, self.pfm_particle.T_bc, tU=tU, tS=tS)

    # * MAIN FUNCTION: Intermediate Loss
    def compute_intermediate_loss_grad(self, tU: int, loss_func: ti.template()):
        loss_func.compute_U_MSE.grad(
            ux=self.pfm_grid.mac_umidprime.data[0],
            uy=self.pfm_grid.mac_umidprime.data[1],
            ux_alpha=self.level_set.mac_alpha[0].data[0],
            uy_alpha=self.level_set.mac_alpha[0].data[1],
            cell_alpha=self.level_set.cell_alpha,
            cell_type=self.level_set.cell_type[0],
            time_step=tU,
        )
