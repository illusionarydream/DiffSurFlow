import taichi as ti
import numpy as np

from mac_field import MacField
from taichi_utils import *
from mgpcg import *
from level_set_utils import *
from io_utils import *

from pfm_particle import PfmParticle
from pfm_grid import PfmGrid
from intp import GridInterpolator
from level_set import NeuralLevelSet2D, NeuralLevelSet3D
from pfm_wind import PfmWind

import init_func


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

        # ? debug
        ti.sync()
        print_gpu_memory("grid init")

        # Initialize grid properties
        center_coords_func2D(self.pfm_grid.ctr_X0, self.dx)
        mac_coords_func2D(self.pfm_grid.mac_X0.data[0], self.pfm_grid.mac_X0.data[1], self.dx)
        reset_mac_identity2D(self.pfm_grid.mac_T0.data[0], self.pfm_grid.mac_T0.data[1])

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

        # ? debug
        ti.sync()
        print_gpu_memory("particle init")

        # * Initialize level set
        # AIR = Dirichlet, SOLID = Neumann
        self.boundary_types = ti.Matrix([[SOLID, SOLID], [SOLID, SOLID]], ti.i32)  # for wind
        # self.boundary_types = ti.Matrix([[SOLID, AIR], [SOLID, SOLID]], ti.i32)  # for karman

        self.level_set = NeuralLevelSet2D(
            dim=self.dim,
            res=self.res,
            dx=self.dx,
            boundary_types=self.boundary_types,
            base_level=3,
            needs_grad=self.use_gradient_descent,
        )

        # ? debug
        ti.sync()
        print_gpu_memory("levelset init")

        # * Initialize the wind
        self.pfm_wind = PfmWind(
            dim=self.dim,
            res=self.res,
            needs_grad=self.use_gradient_descent,
        )

        # ? debug
        ti.sync()
        print_gpu_memory("wind init")

        # * Intialize the auxiliary functions
        # Grid interpolation
        self.grid_intp = GridInterpolator(
            dim=self.dim,
            dx=self.dx,
            mac_alpha=self.level_set.mac_alpha,
            cell_type=self.level_set.cell_type[0],
            use_APIC=self.use_APIC,
        )

        # ? debug
        ti.sync()
        print_gpu_memory("intp init")

        # Solver setup
        self.solver = MGPCG_2(
            boundary_types=self.boundary_types,
            mac_types=self.level_set.mac_types,
            mac_alpha=self.level_set.mac_alpha,
            cell_types=self.level_set.cell_type,
            mac_usolid=self.level_set.mac_usolid,
            N=self.res,
            base_level=3,
        )

        self.solver_adjoint = MGPCG_2_adjoint(
            boundary_types=self.boundary_types,
            mac_types=self.level_set.mac_types,
            mac_alpha=self.level_set.mac_alpha,
            cell_types=self.level_set.cell_type,
            mac_usolid=self.level_set.mac_usolid,
            N=self.res,
            base_level=3,
        )

        # ? debug
        ti.sync()
        print_gpu_memory("solver init")

        # CFL related
        self.max_speed = ti.field(float, shape=(self.steps_shape[0],))
        self.curr_dt = ti.field(float, shape=(self.steps_shape[0],))

        # time list
        self.time_list = {"Grid RK4": [], "Particle RK4": [], "Pressure Project": [], "P2G": [], "G2P": []}

    # Initialize particle position
    @ti.kernel
    def init_particles_pos_uniform2D(
        self,
        particles_pos: ti.template(),
        res_x: int,
        particles_per_cell_axis: int,
        protected_region: int,
        dist_between_neighbor: float,
        tP: int,
    ):

        particles_x_num = particles_per_cell_axis * (res_x + 2 * protected_region)
        offset = ti.Vector([protected_region, protected_region]) * particles_per_cell_axis

        for i in ti.ndrange(particles_pos.shape[1]):
            id_x = i % particles_x_num
            id_y = i // particles_x_num
            particles_pos[tP, i] = (ti.Vector([id_x, id_y]) - offset + 0.5) * dist_between_neighbor

    @ti.kernel
    def init_particles_pos_uniform3D(
        self,
        particles_pos: ti.template(),
        res_x: int,
        res_y: int,
        particles_per_cell_axis: int,
        protected_region: int,
        dist_between_neighbor: float,
        tP: int,
    ):

        particles_x_num = particles_per_cell_axis * (res_x + 2 * protected_region)
        particles_y_num = particles_per_cell_axis * (res_y + 2 * protected_region)
        offset = ti.Vector([protected_region, protected_region, protected_region]) * particles_per_cell_axis

        for i in ti.ndrange(particles_pos.shape[1]):
            id_x = i % particles_x_num
            id_y = (i // particles_x_num) % particles_y_num
            id_z = i // (particles_x_num * particles_y_num)

            particles_pos[tP, i] = (ti.Vector([id_x, id_y, id_z]) - offset + 0.5) * dist_between_neighbor

    # Initialize particle velocity/impulse and gradient
    @ti.kernel
    def init_particles_imp2D(
        self,
        particles_init_imp: ti.template(),
        particles_pos: ti.template(),
        u_x: ti.template(),
        u_y: ti.template(),
        tM: int,
        tP: int,
        tU: int,
    ):

        for i in ti.ndrange(particles_pos.shape[1]):
            particles_init_imp[tM, i], _ = self.grid_intp.interp_u_MAC_grad(
                u_x,
                u_y,
                particles_pos[tP, i],
                tU,
            )

    @ti.kernel
    def init_particles_imp_grad2D(
        self,
        particles_pos: ti.template(),
        u_x: ti.template(),
        u_y: ti.template(),
        C: ti.template(),
        tM: int,
        tP: int,
        tU: int,
    ):
        for i in ti.ndrange(particles_pos.shape[1]):
            _, C[tM, i] = self.grid_intp.interp_u_MAC_grad(
                u_x,
                u_y,
                particles_pos[tP, i],
                tU,
            )  # value, gradient

    @ti.kernel
    def init_particles_imp_and_grad2D(
        self,
        particles_init_imp: ti.template(),
        particles_pos: ti.template(),
        u_x: ti.template(),
        u_y: ti.template(),
        C: ti.template(),
        tM: int,
        tP: int,
        tU: int,
    ):
        """Kernel fusion of init_particles_imp2D and init_particles_imp_grad2D"""
        for i in ti.ndrange(particles_pos.shape[1]):
            particles_init_imp[tM, i], C[tM, i] = self.grid_intp.interp_u_MAC_grad2D(
                u_x,
                u_y,
                particles_pos[tP, i],
                tU,
            )

    @ti.kernel
    def init_particles_imp_and_grad2D_adjoint(
        self,
        particles_init_imp: ti.template(),
        particles_pos: ti.template(),
        u_x: ti.template(),
        u_y: ti.template(),
        C: ti.template(),
        tM: int,
        tP: int,
        tU: int,
    ):
        for i in ti.ndrange(particles_pos.shape[1]):
            particles_pos.grad[tP, i] += self.grid_intp.interp_u_MAC_grad2D_adjoint(
                particles_init_imp.grad[tM, i],
                C.grad[tM, i],
                u_x,
                u_y,
                particles_pos[tP, i],
                tU,
            )

    # Calculate the maximum speed of the velocity field
    @ti.kernel
    def calc_max_speed2D(
        self,
        ux: ti.template(),
        uy: ti.template(),
        max_speed: ti.template(),
        tU: int,
    ):
        max_speed[tU] = 1.0e-3  # avoid dividing by zero
        if ti.static(self.dim == 2):
            for i, j in ti.ndrange(self.res[0], self.res[1]):
                u = 0.5 * (ux[tU, i, j] + ux[tU, i + 1, j])
                v = 0.5 * (ux[tU, i, j] + uy[tU, i, j + 1])
                speed = ti.sqrt(u**2 + v**2)
                ti.atomic_max(max_speed[tU], speed)

    # RK4 mac grid position only
    @ti.kernel
    def RK4_psi2D(
        self,
        psi_x_out: ti.template(),
        psi_y_out: ti.template(),
        psi_x_in: ti.template(),
        psi_y_in: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        dt: float,
        tU_in: int,
        tU_out: int,
    ):
        # advance the grid psi and T of [i, j] and one particular direction using RK4 method.
        for i, j in ti.ndrange(psi_x_out.shape[1], psi_x_out.shape[2]):
            neg_dt = -1 * dt  # travel back in time
            # first
            u1, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x_in[i, j],
                tU_in,
            )
            # prepare second
            psi_x1 = psi_x_in[i, j] + 0.5 * neg_dt * u1  # advance 0.5 steps
            # second
            u2, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x1,
                tU_in,
            )
            # prepare third
            psi_x2 = psi_x_in[i, j] + 0.5 * neg_dt * u2  # advance 0.5 again
            # third
            u3, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x2,
                tU_in,
            )
            # prepare fourth
            psi_x3 = psi_x_in[i, j] + 1.0 * neg_dt * u3
            # fourth
            u4, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x3,
                tU_in,
            )

            # final advance
            psi_x_out[tU_out, i, j] = psi_x_in[i, j] + neg_dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)

        for i, j in ti.ndrange(psi_y_out.shape[1], psi_y_out.shape[2]):
            neg_dt = -1 * dt  # travel back in time
            # first
            u1, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_y_in[i, j],
                tU_in,
            )
            # prepare second
            psi_x1 = psi_y_in[i, j] + 0.5 * neg_dt * u1  # advance 0.5 steps
            # second
            u2, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x1,
                tU_in,
            )
            # prepare third
            psi_x2 = psi_y_in[i, j] + 0.5 * neg_dt * u2  # advance 0.5 again
            # third
            u3, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x2,
                tU_in,
            )
            # prepare fourth
            psi_x3 = psi_y_in[i, j] + 1.0 * neg_dt * u3
            # fourth
            u4, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x3,
                tU_in,
            )

            # final advance
            psi_y_out[tU_out, i, j] = psi_y_in[i, j] + neg_dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)

    @ti.kernel
    def RK4_psi2D_adjoint(
        self,
        psi_x_out: ti.template(),  # output, (res[0], res[1])
        psi_y_out: ti.template(),  # output, (res[0], res[1])
        psi_x_in: ti.template(),  # constant, (res[0], res[1])
        psi_y_in: ti.template(),  # constant, (res[0], res[1])
        u_x0: ti.template(),
        u_y0: ti.template(),
        dt: float,
        tU_in: int,
        tU_out: int,
    ):
        # kernel fusion: RK4 + Advect u_x
        for i, j in ti.ndrange(u_x0.shape[1], u_x0.shape[2]):
            neg_dt = -1 * dt  # travel back in time
            # * Recover intermediate results.
            # first
            u1, grad_u_at_psi1 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x_in[i, j],
                tU_in,
            )
            # prepare second
            psi_x1 = psi_x_in[i, j] + 0.5 * neg_dt * u1  # advance 0.5 steps
            # second
            u2, grad_u_at_psi2 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x1,
                tU_in,
            )
            # prepare third
            psi_x2 = psi_x_in[i, j] + 0.5 * neg_dt * u2  # advance 0.5 again
            # third
            u3, grad_u_at_psi3 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x2,
                tU_in,
            )
            # prepare fourth
            psi_x3 = psi_x_in[i, j] + 1.0 * neg_dt * u3
            # fourth
            u4, grad_u_at_psi4 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x3,
                tU_in,
            )

            # * Backpropagate the adjoint.
            psi_x_out_adj = psi_x_out.grad[tU_out, i, j]  # adjoint of the output

            # psi_x_out_adj -> u1.adj~u4.adj
            # T_x_out.adj -> dT_x_dt1.adj~dT_x_dt4.adj
            u1_adj, u2_adj, u3_adj, u4_adj = (
                psi_x_out_adj * neg_dt * (1.0 / 6),
                psi_x_out_adj * neg_dt * (2.0 / 6),
                psi_x_out_adj * neg_dt * (2.0 / 6),
                psi_x_out_adj * neg_dt * (1.0 / 6),
            )

            # fourth order adjoint
            psi_x3_adj = self.grid_intp.interp_u_MAC_grad2D_adjoint(
                u4_adj,
                ti.Matrix.zero(ti.f32, 2, 2),
                u_x0,
                u_y0,
                psi_x3,
                tU_in,
            )
            # prepare fourth adjoint
            u3_adj += neg_dt * psi_x3_adj
            # third order adjoint
            psi_x2_adj = self.grid_intp.interp_u_MAC_grad2D_adjoint(
                u3_adj,
                ti.Matrix.zero(ti.f32, 2, 2),
                u_x0,
                u_y0,
                psi_x2,
                tU_in,
            )
            # prepare third adjoint
            u2_adj += 0.5 * neg_dt * psi_x2_adj
            # second order adjoint
            psi_x1_adj = self.grid_intp.interp_u_MAC_grad2D_adjoint(
                u2_adj,
                ti.Matrix.zero(ti.f32, 2, 2),
                u_x0,
                u_y0,
                psi_x1,
                tU_in,
            )
            # prepare second adjoint
            u1_adj += 0.5 * neg_dt * psi_x1_adj
            # first order adjoint
            psi_x0_adj = self.grid_intp.interp_u_MAC_grad2D_adjoint(
                u1_adj,
                ti.Matrix.zero(ti.f32, 2, 2),
                u_x0,
                u_y0,
                psi_x_in[i, j],
                tU_in,
            )

        # kernel fusion: RK4 + Advect u_y
        for i, j in ti.ndrange(u_y0.shape[1], u_y0.shape[2]):
            neg_dt = -1 * dt  # travel back in time
            # * Recover intermediate results.
            # first
            u1, grad_u_at_psi1 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_y_in[i, j],
                tU_in,
            )
            # prepare second
            psi_y1 = psi_y_in[i, j] + 0.5 * neg_dt * u1  # advance 0.5 steps
            # second
            u2, grad_u_at_psi2 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_y1,
                tU_in,
            )
            # prepare third
            psi_y2 = psi_y_in[i, j] + 0.5 * neg_dt * u2  # advance 0.5 again
            # third
            u3, grad_u_at_psi3 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_y2,
                tU_in,
            )
            # prepare fourth
            psi_y3 = psi_y_in[i, j] + 1.0 * neg_dt * u3
            # fourth
            u4, grad_u_at_psi4 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_y3,
                tU_in,
            )

            # * Backpropagate the adjoint.
            psi_y_out_adj = psi_y_out.grad[tU_out, i, j]  # adjoint of the output

            # psi_y_out_adj -> u1.adj~u4.adj
            # T_y_out.adj -> dT_y_dt1.adj~dT_y_dt4.adj
            u1_adj, u2_adj, u3_adj, u4_adj = (
                psi_y_out_adj * neg_dt * (1.0 / 6),
                psi_y_out_adj * neg_dt * (2.0 / 6),
                psi_y_out_adj * neg_dt * (2.0 / 6),
                psi_y_out_adj * neg_dt * (1.0 / 6),
            )

            # fourth order adjoint
            psi_y3_adj = self.grid_intp.interp_u_MAC_grad2D_adjoint(
                u4_adj,
                ti.Matrix.zero(ti.f32, 2, 2),
                u_x0,
                u_y0,
                psi_y3,
                tU_in,
            )
            # prepare fourth adjoint
            u3_adj += neg_dt * psi_y3_adj
            # third order adjoint
            psi_y2_adj = self.grid_intp.interp_u_MAC_grad2D_adjoint(
                u3_adj,
                ti.Matrix.zero(ti.f32, 2, 2),
                u_x0,
                u_y0,
                psi_y2,
                tU_in,
            )
            # prepare third adjoint
            u2_adj += 0.5 * neg_dt * psi_y2_adj
            # second order adjoint
            psi_y1_adj = self.grid_intp.interp_u_MAC_grad2D_adjoint(
                u2_adj,
                ti.Matrix.zero(ti.f32, 2, 2),
                u_x0,
                u_y0,
                psi_y1,
                tU_in,
            )
            # prepare second adjoint
            u1_adj += 0.5 * neg_dt * psi_y1_adj
            # first order adjoint
            psi_y0_adj = self.grid_intp.interp_u_MAC_grad2D_adjoint(
                u1_adj,
                ti.Matrix.zero(ti.f32, 2, 2),
                u_x0,
                u_y0,
                psi_y_in[i, j],
                tU_in,
            )

    # RK4 mac grid position and deformation map
    @ti.kernel
    def RK4_grid2D(
        self,
        psi_x_out: ti.template(),
        T_x_out: ti.template(),
        psi_x_in: ti.template(),  # constant, (1, res[0], res[1])
        T_x_in: ti.template(),  # constant, (1, res[0], res[1])
        u_x0: ti.template(),
        u_y0: ti.template(),
        dt: float,
        tU: int,
    ):
        # advance the grid psi and T of [i, j] and one particular direction using RK4 method.
        for i, j in ti.ndrange(psi_x_out.shape[1], psi_x_out.shape[2]):
            neg_dt = -1 * dt  # travel back in time
            # first
            u1, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x_in[0, i, j],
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
                psi_x1,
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
                psi_x2,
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
                psi_x3,
                tU,
            )
            dT_x_dt4 = grad_u_at_psi @ T_x3  # time derivative of T

            # final advance
            psi_x_out[tU, i, j] = psi_x_in[0, i, j] + neg_dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
            T_x_out[tU, i, j] = T_x_in[0, i, j] + neg_dt * 1.0 / 6 * (dT_x_dt1 + 2 * dT_x_dt2 + 2 * dT_x_dt3 + dT_x_dt4)  # advance full

    @ti.kernel
    def RK4_grid3D(
        self,
        psi_x_out: ti.template(),
        T_x_out: ti.template(),
        psi_x_in: ti.template(),  # constant, (1, res[0], res[1])
        T_x_in: ti.template(),  # constant, (1, res[0], res[1])
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_z0: ti.template(),
        dt: float,
        tU: int,
    ):
        # advance the grid psi and T of [i, j] and one particular direction using RK4 method.
        for i, j, k in ti.ndrange(psi_x_out.shape[1], psi_x_out.shape[2], psi_x_out.shape[3]):
            neg_dt = -1 * dt  # travel back in time
            # first
            u1, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                u_z0,
                psi_x_in[0, i, j, k],
                tU,
            )
            dT_x_dt1 = grad_u_at_psi @ T_x_in[0, i, j, k]  # time derivative of T
            # prepare second
            psi_x1 = psi_x_in[0, i, j, k] + 0.5 * neg_dt * u1  # advance 0.5 steps
            T_x1 = T_x_in[0, i, j, k] + 0.5 * neg_dt * dT_x_dt1
            # second
            u2, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                u_z0,
                psi_x1,
                tU,
            )
            dT_x_dt2 = grad_u_at_psi @ T_x1  # time derivative of T
            # prepare third
            psi_x2 = psi_x_in[0, i, j, k] + 0.5 * neg_dt * u2  # advance 0.5 again
            T_x2 = T_x_in[0, i, j, k] + 0.5 * neg_dt * dT_x_dt2
            # third
            u3, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                u_z0,
                psi_x2,
                tU,
            )
            dT_x_dt3 = grad_u_at_psi @ T_x2  # time derivative of T
            # prepare fourth
            psi_x3 = psi_x_in[0, i, j, k] + 1.0 * neg_dt * u3
            T_x3 = T_x_in[0, i, j, k] + 1.0 * neg_dt * dT_x_dt3  # advance 1.0
            # fourth
            u4, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                u_z0,
                psi_x3,
                tU,
            )
            dT_x_dt4 = grad_u_at_psi @ T_x3  # time derivative of T
            # final advance
            psi_x_out[tU, i, j, k] = psi_x_in[0, i, j, k] + neg_dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
            T_x_out[tU, i, j, k] = T_x_in[0, i, j, k] + neg_dt * 1.0 / 6 * (dT_x_dt1 + 2 * dT_x_dt2 + 2 * dT_x_dt3 + dT_x_dt4)  # advance full

    # RK4 particle position
    @ti.kernel
    def RK4_particle_psi2D(
        self,
        psi: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        dt: float,
        tP: int,
        tU: int,
    ):
        # advance the particles psi and T using RK4 method.
        for i in ti.ndrange(psi.shape[1]):
            # first
            u1, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi[tP, i],
                tU,
            )
            # prepare second
            psi1 = psi[tP, i] + 0.5 * dt * u1  # advance 0.5 steps
            # second
            u2, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi1,
                tU,
            )
            # prepare third
            psi_x2 = psi[tP, i] + 0.5 * dt * u2  # advance 0.5 again
            # third
            u3, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x2,
                tU,
            )
            # prepare fourth
            psi_x3 = psi[tP, i] + 1.0 * dt * u3
            # fourth
            u4, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x3,
                tU,
            )
            # final advance
            psi[tP + 1, i] = psi[tP, i] + dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)

    # RK4 particle position and deformation map
    @ti.kernel
    def RK4_particle2D(
        self,
        psi: ti.template(),
        T: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        dt: float,
        advect_psi: int,
        tP_in: int,
        tP_out: int,
        tU: int,
    ):
        # advance the particles psi and T using RK4 method.
        for i in ti.ndrange(psi.shape[1]):
            # first
            u1, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi[tP_in, i],
                tU,
            )
            dTdt1 = T[tP_in, i] @ grad_u_at_psi
            # prepare second
            psi1 = psi[tP_in, i] + 0.5 * dt * u1  # advance 0.5 steps
            T1 = T[tP_in, i] - 0.5 * dt * dTdt1
            # second
            u2, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi1,
                tU,
            )
            dTdt2 = T1 @ grad_u_at_psi
            # prepare third
            psi_x2 = psi[tP_in, i] + 0.5 * dt * u2  # advance 0.5 again
            T2 = T[tP_in, i] - 0.5 * dt * dTdt2
            # third
            u3, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x2,
                tU,
            )
            dTdt3 = T2 @ grad_u_at_psi
            # prepare fourth
            psi_x3 = psi[tP_in, i] + 1.0 * dt * u3
            T3 = T[tP_in, i] - 1.0 * dt * dTdt3  # advance 1.0
            # fourth
            u4, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x3,
                tU,
            )
            dTdt4 = T3 @ grad_u_at_psi

            # final advance
            if advect_psi:
                psi[tP_out, i] = psi[tP_in, i] + dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
            T[tP_out, i] = T[tP_in, i] - dt * 1.0 / 6 * (dTdt1 + 2 * dTdt2 + 2 * dTdt3 + dTdt4)

    @ti.kernel
    def RK4_particle2D_adjoint(
        self,
        psi: ti.template(),
        T: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        dt: float,
        advect_psi: int,
        tP_in: int,
        tP_out: int,
        tU: int,
    ):
        # advance the particles psi and T using RK4 method.
        for i in ti.ndrange(psi.shape[1]):
            # * Recover the adjoint variables
            # first
            u1, grad_u_at_psi1 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi[tP_in, i],
                tU,
            )
            dTdt1 = T[tP_in, i] @ grad_u_at_psi1
            # prepare second
            psi1 = psi[tP_in, i] + 0.5 * dt * u1  # advance 0.5 steps
            T1 = T[tP_in, i] - 0.5 * dt * dTdt1
            # second
            u2, grad_u_at_psi2 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi1,
                tU,
            )
            dTdt2 = T1 @ grad_u_at_psi2
            # prepare third
            psi_x2 = psi[tP_in, i] + 0.5 * dt * u2  # advance 0.5 again
            T2 = T[tP_in, i] - 0.5 * dt * dTdt2
            # third
            u3, grad_u_at_psi3 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x2,
                tU,
            )
            dTdt3 = T2 @ grad_u_at_psi3
            # prepare fourth
            psi_x3 = psi[tP_in, i] + 1.0 * dt * u3
            T3 = T[tP_in, i] - 1.0 * dt * dTdt3  # advance 1.0
            # fourth
            u4, grad_u_at_psi4 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x3,
                tU,
            )
            dTdt4 = T3 @ grad_u_at_psi4

            # final advance
            if advect_psi:
                psi[tP_out, i] = psi[tP_in, i] + dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
            T[tP_out, i] = T[tP_in, i] - dt * 1.0 / 6 * (dTdt1 + 2 * dTdt2 + 2 * dTdt3 + dTdt4)

            # * Backpropagate the adjoint variables
            # psi.adj -> psi.adj, u1.adj, u2.adj, u3.adj, u4.adj
            psi.grad[tP_in, i] = psi.grad[tP_out, i]
            u1_adj, u2_adj, u3_adj, u4_adj = (
                dt * 1.0 / 6 * psi.grad[tP_out, i],
                dt * 2.0 / 6 * psi.grad[tP_out, i],
                dt * 2.0 / 6 * psi.grad[tP_out, i],
                dt * 1.0 / 6 * psi.grad[tP_out, i],
            )
            # T.adj -> T.adj, dTdt1.adj, dTdt2.adj, dTdt3.adj, dTdt4.adj
            T.grad[tP_in, i] = T.grad[tP_out, i]
            dTdt1_adj, dTdt2_adj, dTdt3_adj, dTdt4_adj = (
                -dt * 1.0 / 6 * T.grad[tP_out, i],
                -dt * 2.0 / 6 * T.grad[tP_out, i],
                -dt * 2.0 / 6 * T.grad[tP_out, i],
                -dt * 1.0 / 6 * T.grad[tP_out, i],
            )

            # fourth
            T3_adj = dTdt4_adj @ grad_u_at_psi4.transpose()
            grad_u_at_psi4_adj = T3.transpose() @ dTdt4_adj
            psi3_adj = self.grid_intp.interp_u_MAC_grad2D_adjoint(
                u4_adj,
                grad_u_at_psi4_adj,
                u_x0,
                u_y0,
                psi_x3,
                tU,
            )
            # prepare fourth
            psi.grad[tP_in, i] += psi3_adj
            u3_adj += dt * psi3_adj
            T.grad[tP_in, i] += T3_adj
            dTdt3_adj -= dt * T3_adj
            # third
            T2_adj = dTdt3_adj @ grad_u_at_psi3.transpose()
            grad_u_at_psi3_adj = T2.transpose() @ dTdt3_adj
            psi2_adj = self.grid_intp.interp_u_MAC_grad2D_adjoint(
                u3_adj,
                grad_u_at_psi3_adj,
                u_x0,
                u_y0,
                psi_x2,
                tU,
            )
            # prepare third
            psi.grad[tP_in, i] += psi2_adj
            u2_adj += 0.5 * dt * psi2_adj
            T.grad[tP_in, i] += T2_adj
            dTdt2_adj -= 0.5 * dt * T2_adj
            # second
            T1_adj = dTdt2_adj @ grad_u_at_psi2.transpose()
            grad_u_at_psi2_adj = T1.transpose() @ dTdt2_adj
            psi1_adj = self.grid_intp.interp_u_MAC_grad2D_adjoint(
                u2_adj,
                grad_u_at_psi2_adj,
                u_x0,
                u_y0,
                psi1,
                tU,
            )
            # prepare second
            psi.grad[tP_in, i] += psi1_adj
            u1_adj += 0.5 * dt * psi1_adj
            T.grad[tP_in, i] += T1_adj
            dTdt1_adj -= 0.5 * dt * T1_adj
            # first
            T.grad[tP_in, i] += dTdt1_adj @ grad_u_at_psi1.transpose()
            grad_u_at_psi1_adj = T[tP_in, i].transpose() @ dTdt1_adj
            psi0_adj = self.grid_intp.interp_u_MAC_grad2D_adjoint(
                u1_adj,
                grad_u_at_psi1_adj,
                u_x0,
                u_y0,
                psi[tP_in, i],
                tU,
            )
            psi.grad[tP_in, i] += psi0_adj  # final adjoint for psi

    @ti.kernel
    def RK4_particle3D(
        self,
        psi: ti.template(),
        T: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_z0: ti.template(),
        dt: float,
        advect_psi: int,
        tU: int,
        tP: int,
    ):
        # advance the particles psi and T using RK4 method.
        for i in ti.ndrange(psi.shape[1]):
            # first
            u1, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                u_z0,
                psi[tP, i],
                tU,
            )
            dTdt1 = T[tP, i] @ grad_u_at_psi
            # prepare second
            psi1 = psi[tP, i] + 0.5 * dt * u1  # advance 0.5 steps
            T1 = T[tP, i] - 0.5 * dt * dTdt1
            # second
            u2, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                u_z0,
                psi1,
                tU,
            )
            dTdt2 = T1 @ grad_u_at_psi
            # prepare third
            psi_x2 = psi[tP, i] + 0.5 * dt * u2  # advance 0.5 again
            T2 = T[tP, i] - 0.5 * dt * dTdt2
            # third
            u3, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                u_z0,
                psi_x2,
                tU,
            )
            dTdt3 = T2 @ grad_u_at_psi
            # prepare fourth
            psi_x3 = psi[tP, i] + 1.0 * dt * u3
            T3 = T[tP, i] - 1.0 * dt * dTdt3  # advance 1.0
            # fourth
            u4, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                u_z0,
                psi_x3,
                tU,
            )
            dTdt4 = T3 @ grad_u_at_psi
            # final advance
            if advect_psi:
                psi[tP + 1, i] = psi[tP, i] + dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
            T[tP + 1, i] = T[tP, i] - dt * 1.0 / 6 * (dTdt1 + 2 * dTdt2 + 2 * dTdt3 + dTdt4)

    # Advection of velocity field
    @ti.kernel
    def advect_u2D(
        self,
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_x1: ti.template(),
        u_y1: ti.template(),
        T_x: ti.template(),
        T_y: ti.template(),
        psi_x: ti.template(),
        psi_y: ti.template(),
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
                psi_x[tU, i, j],
                tU,
            )
            u_x1[tU, i, j] = T_x[tU, i, j].dot(u_at_psi)
        # vertical velocity
        for i, j in ti.ndrange(u_y1.shape[1], u_y1.shape[2]):
            u_at_psi, _ = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_y[tU, i, j],
                tU,
            )
            u_y1[tU, i, j] = T_y[tU, i, j].dot(u_at_psi)

    @ti.kernel
    def advect_u3D(
        self,
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_z0: ti.template(),
        u_x1: ti.template(),
        u_y1: ti.template(),
        u_z1: ti.template(),
        T_x: ti.template(),
        T_y: ti.template(),
        T_z: ti.template(),
        psi_x: ti.template(),
        psi_y: ti.template(),
        psi_z: ti.template(),
        tU: int,
    ):
        """
        u_x0, u_y0, u_z0 are the initial time quantities
        u_x1, u_y1, u_z1 are the current time quantities (to be modified)
        """
        # the u_xy1 actually is m^{mid}
        # this velocity will be taken to solve Poisson equation to force the velocity to be divergence-free
        # horizontal velocity
        for i, j, k in ti.ndrange(u_x1.shape[1], u_x1.shape[2], u_x1.shape[3]):
            u_at_psi, _ = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                u_z0,
                psi_x[tU, i, j, k],
                tU,
            )
            u_x1[tU, i, j, k] = T_x[tU, i, j, k].dot(u_at_psi)
        # vertical velocity
        for i, j, k in ti.ndrange(u_y1.shape[1], u_y1.shape[2], u_y1.shape[3]):
            u_at_psi, _ = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                u_z0,
                psi_y[tU, i, j, k],
                tU,
            )
            u_y1[tU, i, j, k] = T_y[tU, i, j, k].dot(u_at_psi)
        # depth velocity
        for i, j, k in ti.ndrange(u_z1.shape[1], u_z1.shape[2], u_z1.shape[3]):
            u_at_psi, _ = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                u_z0,
                psi_z[tU, i, j, k],
                tU,
            )
            u_z1[tU, i, j, k] = T_z[tU, i, j, k].dot(u_at_psi)

    # RK4 semi-Lagrangian advection methods
    @ti.kernel
    def RK4_advect2D(
        self,
        u_x1: ti.template(),
        u_y1: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        psi_x0: ti.template(),  # constant, (res[0], res[1])
        psi_y0: ti.template(),  # constant, (res[0], res[1])
        T_x0: ti.template(),  # constant, (res[0], res[1])
        T_y0: ti.template(),  # constant, (res[0], res[1])
        dt: float,
        tU_in: int,
        tU_mid: int,
        tU_out: int,
    ):
        """
        MODE1: Leapfrog midpoint RK4 advection method.
        MODE2: Uniform RK4 advection method.
        """
        # kernel fusion: RK4 + Advect u_x
        for i, j in ti.ndrange(u_x0.shape[1], u_x0.shape[2]):
            neg_dt = -1 * dt  # travel back in time
            # first
            u1, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x0[i, j],
                tU_mid,
            )
            dT_x_dt1 = grad_u_at_psi @ T_x0[i, j]  # time derivative of T
            # prepare second
            psi_x1 = psi_x0[i, j] + 0.5 * neg_dt * u1  # advance 0.5 steps
            T_x1 = T_x0[i, j] + 0.5 * neg_dt * dT_x_dt1
            # second
            u2, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x1,
                tU_mid,
            )
            dT_x_dt2 = grad_u_at_psi @ T_x1  # time derivative of T
            # prepare third
            psi_x2 = psi_x0[i, j] + 0.5 * neg_dt * u2  # advance 0.5 again
            T_x2 = T_x0[i, j] + 0.5 * neg_dt * dT_x_dt2
            # third
            u3, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x2,
                tU_mid,
            )
            dT_x_dt3 = grad_u_at_psi @ T_x2  # time derivative of T
            # prepare fourth
            psi_x3 = psi_x0[i, j] + 1.0 * neg_dt * u3
            T_x3 = T_x0[i, j] + 1.0 * neg_dt * dT_x_dt3  # advance 1.0
            # fourth
            u4, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x3,
                tU_mid,
            )
            dT_x_dt4 = grad_u_at_psi @ T_x3  # time derivative of T

            # final advance
            psi_x_out = psi_x0[i, j] + neg_dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
            T_x_out = T_x0[i, j] + neg_dt * 1.0 / 6 * (dT_x_dt1 + 2 * dT_x_dt2 + 2 * dT_x_dt3 + dT_x_dt4)  # advance full

            # final advect the velocity field
            u_x_out, _ = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x_out,
                tU_in,  # Leapfrog origin velocity at tU-1
            )
            u_x1[tU_out, i, j] = T_x_out.dot(u_x_out)

        # kernel fusion: RK4 + Advect u_y
        for i, j in ti.ndrange(u_y0.shape[1], u_y0.shape[2]):
            neg_dt = -1 * dt  # travel back in time
            # first
            u1, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_y0[i, j],
                tU_mid,
            )
            dT_y_dt1 = grad_u_at_psi @ T_y0[i, j]  # time derivative of T
            # prepare second
            psi_y1 = psi_y0[i, j] + 0.5 * neg_dt * u1  # advance 0.5 steps
            T_y1 = T_y0[i, j] + 0.5 * neg_dt * dT_y_dt1
            # second
            u2, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_y1,
                tU_mid,
            )
            dT_y_dt2 = grad_u_at_psi @ T_y1  # time derivative of T
            # prepare third
            psi_y2 = psi_y0[i, j] + 0.5 * neg_dt * u2  # advance 0.5 again
            T_y2 = T_y0[i, j] + 0.5 * neg_dt * dT_y_dt2
            # third
            u3, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_y2,
                tU_mid,
            )
            dT_y_dt3 = grad_u_at_psi @ T_y2  # time derivative of T
            # prepare fourth
            psi_y3 = psi_y0[i, j] + 1.0 * neg_dt * u3
            T_y3 = T_y0[i, j] + 1.0 * neg_dt * dT_y_dt3  # advance 1.0
            # fourth
            u4, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_y3,
                tU_mid,
            )
            dT_y_dt4 = grad_u_at_psi @ T_y3  # time derivative of T

            # final advance
            psi_y_out = psi_y0[i, j] + neg_dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
            T_y_out = T_y0[i, j] + neg_dt * 1.0 / 6 * (dT_y_dt1 + 2 * dT_y_dt2 + 2 * dT_y_dt3 + dT_y_dt4)  # advance full

            # final advect the velocity field
            u_y_out, _ = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_y_out,
                tU_in,  # Leapfrog origin velocity at tU-1
            )
            u_y1[tU_out, i, j] = T_y_out.dot(u_y_out)

    @ti.kernel
    def RK4_advect2D_adjoint(
        self,
        u_x1: ti.template(),
        u_y1: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        psi_x0: ti.template(),  # constant, (res[0], res[1])
        psi_y0: ti.template(),  # constant, (res[0], res[1])
        T_x0: ti.template(),  # constant, (res[0], res[1])
        T_y0: ti.template(),  # constant, (res[0], res[1])
        dt: float,
        tU_in: int,
        tU_mid: int,
        tU_out: int,
    ):
        """
        Leapfrog midpoint RK4 advection method.
        mac_u0(tU-1) -> mac_umid(tU) -> mac_u1(tU+1).
        """
        # kernel fusion: RK4 + Advect u_x
        for i, j in ti.ndrange(u_x0.shape[1], u_x0.shape[2]):
            neg_dt = -1 * dt  # travel back in time
            # * Recover intermediate results.
            # first
            u1, grad_u_at_psi1 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x0[i, j],
                tU_mid,
            )
            dT_x_dt1 = grad_u_at_psi1 @ T_x0[i, j]  # time derivative of T
            # prepare second
            psi_x1 = psi_x0[i, j] + 0.5 * neg_dt * u1  # advance 0.5 steps
            T_x1 = T_x0[i, j] + 0.5 * neg_dt * dT_x_dt1
            # second
            u2, grad_u_at_psi2 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x1,
                tU_mid,
            )
            dT_x_dt2 = grad_u_at_psi2 @ T_x1  # time derivative of T
            # prepare third
            psi_x2 = psi_x0[i, j] + 0.5 * neg_dt * u2  # advance 0.5 again
            T_x2 = T_x0[i, j] + 0.5 * neg_dt * dT_x_dt2
            # third
            u3, grad_u_at_psi3 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x2,
                tU_mid,
            )
            dT_x_dt3 = grad_u_at_psi3 @ T_x2  # time derivative of T
            # prepare fourth
            psi_x3 = psi_x0[i, j] + 1.0 * neg_dt * u3
            T_x3 = T_x0[i, j] + 1.0 * neg_dt * dT_x_dt3  # advance 1.0
            # fourth
            u4, grad_u_at_psi4 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x3,
                tU_mid,
            )
            dT_x_dt4 = grad_u_at_psi4 @ T_x3  # time derivative of T

            # final advance
            psi_x_out = psi_x0[i, j] + neg_dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
            T_x_out = T_x0[i, j] + neg_dt * 1.0 / 6 * (dT_x_dt1 + 2 * dT_x_dt2 + 2 * dT_x_dt3 + dT_x_dt4)  # advance full

            # final advect the velocity field
            u_x_out, _ = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x_out,
                tU_in,  # Leapfrog origin velocity at tU-1
            )
            u_x1[tU_out, i, j] = T_x_out.dot(u_x_out)

            # * Backpropagate the adjoint.
            # u_x1.adj -> u_x_out.adj, T_x_out.adj -> psi_x_out.adj, T_x_out.adj
            T_x_out_adj = u_x1.grad[tU_out, i, j] * u_x_out  # T_x_out.adj = u_x1.adj * u_x_out
            u_x_out_adj = u_x1.grad[tU_out, i, j] * T_x_out  # u_x_out.adj = u_x1.adj * T_x_out

            psi_x_out_adj = self.grid_intp.interp_u_MAC_grad2D_adjoint(
                u_x_out_adj,
                ti.Matrix.zero(ti.f32, 2, 2),
                u_x0,
                u_y0,
                psi_x_out,
                tU_in,
            )

            # psi_x_out_adj -> u1.adj~u4.adj
            # T_x_out.adj -> dT_x_dt1.adj~dT_x_dt4.adj
            u1_adj, u2_adj, u3_adj, u4_adj = (
                psi_x_out_adj * neg_dt * (1.0 / 6),
                psi_x_out_adj * neg_dt * (2.0 / 6),
                psi_x_out_adj * neg_dt * (2.0 / 6),
                psi_x_out_adj * neg_dt * (1.0 / 6),
            )
            dT_x_dt1_adj, dT_x_dt2_adj, dT_x_dt3_adj, dT_x_dt4_adj = (
                T_x_out_adj * neg_dt * (1.0 / 6),
                T_x_out_adj * neg_dt * (2.0 / 6),
                T_x_out_adj * neg_dt * (2.0 / 6),
                T_x_out_adj * neg_dt * (1.0 / 6),
            )

            # fourth order adjoint
            T_x3_adj = grad_u_at_psi4.transpose() @ dT_x_dt4_adj
            grad_u_at_psi4_adj = dT_x_dt4_adj.outer_product(T_x3)
            psi_x3_adj = self.grid_intp.interp_u_MAC_grad2D_adjoint(
                u4_adj,
                grad_u_at_psi4_adj,
                u_x0,
                u_y0,
                psi_x3,
                tU_mid,
            )
            # prepare fourth adjoint
            u3_adj += neg_dt * psi_x3_adj
            dT_x_dt3_adj += neg_dt * T_x3_adj
            # third order adjoint
            T_x2_adj = grad_u_at_psi3.transpose() @ dT_x_dt3_adj
            grad_u_at_psi3_adj = dT_x_dt3_adj.outer_product(T_x2)
            psi_x2_adj = self.grid_intp.interp_u_MAC_grad2D_adjoint(
                u3_adj,
                grad_u_at_psi3_adj,
                u_x0,
                u_y0,
                psi_x2,
                tU_mid,
            )
            # prepare third adjoint
            u2_adj += 0.5 * neg_dt * psi_x2_adj
            dT_x_dt2_adj += 0.5 * neg_dt * T_x2_adj
            # second order adjoint
            T_x1_adj = grad_u_at_psi2.transpose() @ dT_x_dt2_adj
            grad_u_at_psi2_adj = dT_x_dt2_adj.outer_product(T_x1)
            psi_x1_adj = self.grid_intp.interp_u_MAC_grad2D_adjoint(
                u2_adj,
                grad_u_at_psi2_adj,
                u_x0,
                u_y0,
                psi_x1,
                tU_mid,
            )
            # prepare second adjoint
            u1_adj += 0.5 * neg_dt * psi_x1_adj
            dT_x_dt1_adj += 0.5 * neg_dt * T_x1_adj
            # first order adjoint
            grad_u_at_psi1_adj = dT_x_dt1_adj.outer_product(T_x0[i, j])
            psi_x0_adj = self.grid_intp.interp_u_MAC_grad2D_adjoint(
                u1_adj,
                grad_u_at_psi1_adj,
                u_x0,
                u_y0,
                psi_x0[i, j],
                tU_mid,
            )

        # kernel fusion: RK4 + Advect u_y
        for i, j in ti.ndrange(u_y0.shape[1], u_y0.shape[2]):
            neg_dt = -1 * dt  # travel back in time
            # * Recover intermediate results.
            # first
            u1, grad_u_at_psi1 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_y0[i, j],
                tU_mid,
            )
            dT_y_dt1 = grad_u_at_psi1 @ T_y0[i, j]  # time derivative of T
            # prepare second
            psi_y1 = psi_y0[i, j] + 0.5 * neg_dt * u1  # advance 0.5 steps
            T_y1 = T_y0[i, j] + 0.5 * neg_dt * dT_y_dt1
            # second
            u2, grad_u_at_psi2 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_y1,
                tU_mid,
            )
            dT_y_dt2 = grad_u_at_psi2 @ T_y1  # time derivative of T
            # prepare third
            psi_y2 = psi_y0[i, j] + 0.5 * neg_dt * u2  # advance 0.5 again
            T_y2 = T_y0[i, j] + 0.5 * neg_dt * dT_y_dt2
            # third
            u3, grad_u_at_psi3 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_y2,
                tU_mid,
            )
            dT_y_dt3 = grad_u_at_psi3 @ T_y2  # time derivative of T
            # prepare fourth
            psi_y3 = psi_y0[i, j] + 1.0 * neg_dt * u3
            T_y3 = T_y0[i, j] + 1.0 * neg_dt * dT_y_dt3  # advance 1.0
            # fourth
            u4, grad_u_at_psi4 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_y3,
                tU_mid,
            )
            dT_y_dt4 = grad_u_at_psi4 @ T_y3  # time derivative of T

            # final advance
            psi_y_out = psi_y0[i, j] + neg_dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
            T_y_out = T_y0[i, j] + neg_dt * 1.0 / 6 * (dT_y_dt1 + 2 * dT_y_dt2 + 2 * dT_y_dt3 + dT_y_dt4)  # advance full

            # final advect the velocity field
            u_y_out, _ = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_y_out,
                tU_in,  # Leapfrog origin velocity at tU-1
            )
            u_y1[tU_out, i, j] = T_y_out.dot(u_y_out)

            # * Backpropagate the adjoint.
            # u_y1.adj -> u_y_out.adj, T_y_out.adj -> psi_y_out.adj, T_y_out.adj
            T_y_out_adj = u_y1.grad[tU_out, i, j] * u_y_out  # T_y_out.adj = u_y1.adj * u_y_out
            u_y_out_adj = u_y1.grad[tU_out, i, j] * T_y_out  # u_y_out.adj = u_y1.adj * T_y_out
            psi_y_out_adj = self.grid_intp.interp_u_MAC_grad2D_adjoint(
                u_y_out_adj,
                ti.Matrix.zero(ti.f32, 2, 2),
                u_x0,
                u_y0,
                psi_y_out,
                tU_in,
            )
            # psi_y_out_adj -> u1.adj~u4.adj
            # T_y_out.adj -> dT_y_dt1.adj~dT_y_dt4.adj
            u1_adj, u2_adj, u3_adj, u4_adj = (
                psi_y_out_adj * neg_dt * (1.0 / 6),
                psi_y_out_adj * neg_dt * (2.0 / 6),
                psi_y_out_adj * neg_dt * (2.0 / 6),
                psi_y_out_adj * neg_dt * (1.0 / 6),
            )
            dT_y_dt1_adj, dT_y_dt2_adj, dT_y_dt3_adj, dT_y_dt4_adj = (
                T_y_out_adj * neg_dt * (1.0 / 6),
                T_y_out_adj * neg_dt * (2.0 / 6),
                T_y_out_adj * neg_dt * (2.0 / 6),
                T_y_out_adj * neg_dt * (1.0 / 6),
            )
            # fourth order adjoint
            T_y3_adj = grad_u_at_psi4.transpose() @ dT_y_dt4_adj
            grad_u_at_psi4_adj = dT_y_dt4_adj.outer_product(T_y3)
            psi_y3_adj = self.grid_intp.interp_u_MAC_grad2D_adjoint(
                u4_adj,
                grad_u_at_psi4_adj,
                u_x0,
                u_y0,
                psi_y3,
                tU_mid,
            )
            # prepare fourth adjoint
            u3_adj += neg_dt * psi_y3_adj
            dT_y_dt3_adj += neg_dt * T_y3_adj
            # third order adjoint
            T_y2_adj = grad_u_at_psi3.transpose() @ dT_y_dt3_adj
            grad_u_at_psi3_adj = dT_y_dt3_adj.outer_product(T_y2)
            psi_y2_adj = self.grid_intp.interp_u_MAC_grad2D_adjoint(
                u3_adj,
                grad_u_at_psi3_adj,
                u_x0,
                u_y0,
                psi_y2,
                tU_mid,
            )
            # prepare third adjoint
            u2_adj += 0.5 * neg_dt * psi_y2_adj
            dT_y_dt2_adj += 0.5 * neg_dt * T_y2_adj
            # second order adjoint
            T_y1_adj = grad_u_at_psi2.transpose() @ dT_y_dt2_adj
            grad_u_at_psi2_adj = dT_y_dt2_adj.outer_product(T_y1)
            psi_y1_adj = self.grid_intp.interp_u_MAC_grad2D_adjoint(
                u2_adj,
                grad_u_at_psi2_adj,
                u_x0,
                u_y0,
                psi_y1,
                tU_mid,
            )
            # prepare second adjoint
            u1_adj += 0.5 * neg_dt * psi_y1_adj
            dT_y_dt1_adj += 0.5 * neg_dt * T_y1_adj
            # first order adjoint
            grad_u_at_psi1_adj = dT_y_dt1_adj.outer_product(T_y0[i, j])
            psi_y0_adj = self.grid_intp.interp_u_MAC_grad2D_adjoint(
                u1_adj,
                grad_u_at_psi1_adj,
                u_x0,
                u_y0,
                psi_y0[i, j],
                tU_mid,
            )

    # Calculate particle velocity gradient (2D/3D)
    @ti.kernel
    def update_particles_grad(self, grad_m: ti.template(), T: ti.template(), tM: int, tP: int):
        for i in ti.ndrange(grad_m.shape[1]):
            grad_m[tM + 1, i] = T[tP, i].transpose() @ (grad_m[tM, i] @ T[tP, i])

    # Calculate particle velocity (2D/3D)
    @ti.kernel
    def update_particles_imp(self, m: ti.template(), T: ti.template(), tM: int, tP: int):
        for i in ti.ndrange(m.shape[1]):
            m[tM + 1, i] = T[tP, i].transpose() @ m[tM, i]

    # Calculate particle velocity and gradient (2D/3D)
    @ti.kernel
    def update_particles_imp_and_grad(
        self,
        m: ti.template(),
        grad_m: ti.template(),
        T: ti.template(),
        tM: int,
        tP: int,
    ):
        """kernel fusion: update particles impulse and gradient"""
        for i in ti.ndrange(m.shape[1]):
            m[tM + 1, i] = T[tP, i].transpose() @ m[tM, i]
            grad_m[tM + 1, i] = T[tP, i].transpose() @ (grad_m[tM, i] @ T[tP, i])

    @ti.kernel
    def update_particles_imp_and_grad_adjoint(
        self,
        m: ti.template(),
        grad_m: ti.template(),
        T: ti.template(),
        tM: int,
        tP: int,
    ):
        """kernel fusion: update particles impulse and gradient adjoint"""
        for i in ti.ndrange(m.shape[1]):
            m0, grad_m0, T0 = m[tM, i], grad_m[tM, i], T[tP, i]

            # m'.adj -> m.adj, T.adj
            m.grad[tM, i] += T0 @ m.grad[tM + 1, i]
            T.grad[tP, i] += m0.outer_product(m.grad[tM + 1, i])

            # grad_m'.adj -> grad_m.adj, T.adj
            grad_m.grad[tM, i] += T0 @ (grad_m.grad[tM + 1, i] @ T0.transpose())
            T.grad[tP, i] += grad_m0 @ T0 @ grad_m.grad[tM + 1, i].transpose() + grad_m0.transpose() @ T0 @ grad_m.grad[tM + 1, i]

    # Particle to grid interpolation
    @ti.kernel
    def P2G2D(
        self,
        m: ti.template(),
        grad_m: ti.template(),
        x: ti.template(),
        u_x: ti.template(),
        u_y: ti.template(),
        p2g_weight_x: ti.template(),
        p2g_weight_y: ti.template(),
        tM: int,
        tP: int,
        tU: int,
    ):
        """
        Input:
        m: the particle's impulse
        grad_m: the particle's impulse gradient
        x: the particle's position

        Output:
        u_x: the grid's velocity
        u_y: the grid's velocity
        p2g_weight_x: the grid's weight
        p2g_weight_y: the grid's weight
        """
        for i in ti.ndrange(m.shape[1]):
            # horizontal impulse
            self.grid_intp.interp_P2G(u_x, x[tP, i], m[tM, i], grad_m[tM, i], p2g_weight_x, tU, 0.0, 0.5, 0)
            # vertical impulse
            self.grid_intp.interp_P2G(u_y, x[tP, i], m[tM, i], grad_m[tM, i], p2g_weight_y, tU, 0.5, 0.0, 1)

    @ti.kernel
    def P2G2D_adjoint(
        self,
        m: ti.template(),
        grad_m: ti.template(),
        x: ti.template(),
        u_x: ti.template(),
        u_y: ti.template(),
        p2g_weight_x: ti.template(),
        p2g_weight_y: ti.template(),
        tM: int,
        tP: int,
        tU: int,
    ):
        """
        Input: u_x.adj, u_y.adj, p2g_weight.adj
        Output: m.adj(returned), grad_m.adj(returned), x.adj(returned)
        """
        for i in ti.ndrange(m.shape[1]):
            p_adj1, p_adj2, m_adj, grad_m_adj = (
                ti.Vector([0.0, 0.0]),
                ti.Vector([0.0, 0.0]),
                ti.Vector([0.0, 0.0]),
                ti.Matrix([[0.0, 0.0], [0.0, 0.0]]),
            )
            # horizontal impulse
            p_adj1, m_adj[0], grad_m_adj[0, :] = self.grid_intp.interp_P2G2D_adjoint(
                u_x, x[tP, i], m[tM, i], grad_m[tM, i], p2g_weight_x, tU, 0.0, 0.5, 0
            )
            # vertical impulse
            p_adj2, m_adj[1], grad_m_adj[1, :] = self.grid_intp.interp_P2G2D_adjoint(
                u_y, x[tP, i], m[tM, i], grad_m[tM, i], p2g_weight_y, tU, 0.5, 0.0, 1
            )

            # accumulate the adjoint
            m.grad[tM, i] += m_adj
            grad_m.grad[tM, i] += grad_m_adj
            x.grad[tP, i] += p_adj1 + p_adj2

    @ti.kernel
    def P2G3D(
        self,
        m: ti.template(),
        grad_m: ti.template(),
        x: ti.template(),
        u_x: ti.template(),
        u_y: ti.template(),
        u_z: ti.template(),
        p2g_weight_x: ti.template(),
        p2g_weight_y: ti.template(),
        p2g_weight_z: ti.template(),
        tM: int,
        tP: int,
        tU: int,
    ):
        """
        Input:
        m: the particle's impulse
        grad_m: the particle's impulse gradient
        x: the particle's position
        Output:
        u_x: the grid's velocity
        u_y: the grid's velocity
        u_z: the grid's velocity
        p2g_weight_x: the grid's weight
        p2g_weight_y: the grid's weight
        p2g_weight_z: the grid's weight
        """
        for i in ti.ndrange(m.shape[1]):
            # horizontal impulse
            self.grid_intp.interp_P2G(u_x, x[tP, i], m[tM, i], grad_m[tM, i], p2g_weight_x, tU, 0.0, 0.5, 0)
            # vertical impulse
            self.grid_intp.interp_P2G(u_y, x[tP, i], m[tM, i], grad_m[tM, i], p2g_weight_y, tU, 0.5, 0.0, 1)
            # depth impulse
            self.grid_intp.interp_P2G(u_z, x[tP, i], m[tM, i], grad_m[tM, i], p2g_weight_z, tU, 0.5, 0.5, 2)

    # Particle to grid interpolation normalization
    @ti.kernel
    def P2G_normalize2D(
        self,
        u_x: ti.template(),
        u_y: ti.template(),
        p2g_weight_x: ti.template(),
        p2g_weight_y: ti.template(),
        tU: int,
    ):
        # TODO: May have numerical issues with zero weights
        threshold = 1.0
        for i, j in ti.ndrange(u_x.shape[1], u_x.shape[2]):
            if p2g_weight_x[tU, i, j] > 0:
                w = ti.max(p2g_weight_x[tU, i, j], threshold)
                u_x[tU, i, j] /= w

        for i, j in ti.ndrange(u_y.shape[1], u_y.shape[2]):
            if p2g_weight_y[tU, i, j] > 0:
                w = ti.max(p2g_weight_y[tU, i, j], threshold)
                u_y[tU, i, j] /= w

        # ! TRICK: AIR boundary set to zero
        for i in range(self.res[1] + 1):
            u_y[tU, self.res[0] - 2, i] = u_y[tU, self.res[0] - 3, i]
            u_y[tU, self.res[0] - 1, i] = u_y[tU, self.res[0] - 2, i]

        for i in range(self.res[1]):
            u_x[tU, self.res[0] - 1, i] = 0.0
            u_x[tU, self.res[0], i] = 0.0

    @ti.kernel
    def P2G_normalize3D(
        self,
        u_x: ti.template(),
        u_y: ti.template(),
        u_z: ti.template(),
        p2g_weight_x: ti.template(),
        p2g_weight_y: ti.template(),
        p2g_weight_z: ti.template(),
        tU: int,
    ):
        threshold = 1.0
        for i, j, k in ti.ndrange(u_x.shape[1], u_x.shape[2], u_x.shape[3]):
            if p2g_weight_x[tU, i, j, k] > 0:
                u_x[tU, i, j, k] /= p2g_weight_x[tU, i, j, k] + eps

        for i, j, k in ti.ndrange(u_y.shape[1], u_y.shape[2], u_y.shape[3]):
            if p2g_weight_y[tU, i, j, k] > 0:
                u_y[tU, i, j, k] /= p2g_weight_y[tU, i, j, k] + eps

        for i, j, k in ti.ndrange(u_z.shape[1], u_z.shape[2], u_z.shape[3]):
            if p2g_weight_z[tU, i, j, k] > 0:
                u_z[tU, i, j, k] /= p2g_weight_z[tU, i, j, k] + eps

    @ti.kernel
    def P2G_normalize2D_adjoint(
        self,
        u_x: ti.template(),
        u_y: ti.template(),
        p2g_weight_x: ti.template(),
        p2g_weight_y: ti.template(),
        tU: int,
    ):
        """
        u' = u / w
        u.grad = u'.grad / w
        w.grad = u'.grad * (-u / w^2)
        """
        threshold = 1.0
        for i, j in ti.ndrange(u_x.shape[1], u_x.shape[2]):
            if p2g_weight_x[tU, i, j] > 0:
                w = ti.max(p2g_weight_x[tU, i, j], threshold)
                p2g_weight_x.grad[tU, i, j] = u_x.grad[tU, i, j] * (-u_x[tU, i, j] / w**2)
                u_x.grad[tU, i, j] /= w

        for i, j in ti.ndrange(u_y.shape[1], u_y.shape[2]):
            if p2g_weight_y[tU, i, j] > 0:
                w = ti.max(p2g_weight_y[tU, i, j], threshold)
                p2g_weight_y.grad[tU, i, j] = u_y.grad[tU, i, j] * (-u_y[tU, i, j] / w**2)
                u_y.grad[tU, i, j] /= w

    # Scalar interpolation
    @ti.kernel
    def P2G_scalar2D(
        self,
        ps: ti.template(),
        px: ti.template(),
        scalar_field: ti.template(),
        weight_field: ti.template(),
        tP: int,
        tU: int,
    ):
        """
        Input:
        s: the particle's scalar value
        x: the particle's position

        Output:
        scalar_field: the grid's scalar field
        weight_field: the grid's weight field
        """
        for I in ti.ndrange(ps.shape[0]):
            inv_dx = 1.0 / self.dx
            u_dim, v_dim = scalar_field.shape[1], scalar_field.shape[2]  # since the zero-th dimension is time

            u, v = px[tP, I] * inv_dx

            # floor
            iu, iv = ti.floor(u - 1.0), ti.floor(v - 1.0)
            ds, dt = u - iu, v - iv

            w_x = ti.Vector(
                [
                    1.0 / 6.0 * (2.0 - ds) ** 3,
                    2.0 / 3.0 - (ds - 1.0) ** 2 + 0.5 * (ds - 1.0) ** 3,
                    2.0 / 3.0 - (ds - 2.0) ** 2 - 0.5 * (ds - 2.0) ** 3,
                    1.0 / 6.0 * (ds - 1.0) ** 3,
                ]
            )
            w_y = ti.Vector(
                [
                    1.0 / 6.0 * (2.0 - dt) ** 3,
                    2.0 / 3.0 - (dt - 1.0) ** 2 + 0.5 * (dt - 1.0) ** 3,
                    2.0 / 3.0 - (dt - 2.0) ** 2 - 0.5 * (dt - 2.0) ** 3,
                    1.0 / 6.0 * (dt - 1.0) ** 3,
                ]
            )

            # loop over 16 indices
            for i in ti.static(range(0, 4)):
                for j in ti.static(range(0, 4)):
                    ii, jj = int(iu + i + eps), int(iv + j + eps)
                    if 0 <= ii < u_dim and 0 <= jj < v_dim:
                        weight = w_x[i] * w_y[j]
                        weight_field[tU, ii, jj] += weight
                        scalar_field[tU, ii, jj] += ps[I] * weight

    @ti.kernel
    def P2G_normalize_scalar2D(
        self,
        scalar_field: ti.template(),
        weight_field: ti.template(),
        tU: int,
    ):
        """
        Normalize the scalar field by the weight field.
        """
        for i, j in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2]):
            w = ti.max(weight_field[tU, i, j], 1.0)
            scalar_field[tU, i, j] /= w

    @ti.kernel
    def P2G_normalize_scalar2D_adjoint(
        self,
        scalar_field: ti.template(),
        weight_field: ti.template(),
        tU: int,
    ):
        """
        Adjoint normalization of the scalar field.
        """
        threshold = 1.0
        for i, j in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2]):
            if weight_field[tU, i, j] > 0:
                w = ti.max(weight_field[tU, i, j], threshold)
                weight_field.grad[tU, i, j] = scalar_field.grad[tU, i, j].dot(-scalar_field[tU, i, j] / (w**2))
                scalar_field.grad[tU, i, j] /= w

    @ti.kernel
    def G2P_scalar2D(
        self,
        scalar_field: ti.template(),
        ps: ti.template(),
        px: ti.template(),
        tP: int,
        tU: int,
    ):
        for I in ti.ndrange(ps.shape[0]):
            u_dim, v_dim = scalar_field.shape[1], scalar_field.shape[2]  # since the zero-th dimension is time

            inv_dx = 1.0 / self.dx
            u, v = px[tP, I] * inv_dx

            s = ti.max(eps, ti.min(u, u_dim - 2 - eps))
            t = ti.max(eps, ti.min(v, v_dim - 2 - eps))

            # floor
            iu, iv = ti.floor(s - 1.0), ti.floor(t - 1.0)
            ds, dt = s - iu, t - iv

            # 3rd order spline(default)
            w_x = ti.Vector(
                [
                    1.0 / 6.0 * (2.0 - ds) ** 3,
                    2.0 / 3.0 - (ds - 1.0) ** 2 + 0.5 * (ds - 1.0) ** 3,
                    2.0 / 3.0 - (ds - 2.0) ** 2 - 0.5 * (ds - 2.0) ** 3,
                    1.0 / 6.0 * (ds - 1.0) ** 3,
                ]
            )
            w_y = ti.Vector(
                [
                    1.0 / 6.0 * (2.0 - dt) ** 3,
                    2.0 / 3.0 - (dt - 1.0) ** 2 + 0.5 * (dt - 1.0) ** 3,
                    2.0 / 3.0 - (dt - 2.0) ** 2 - 0.5 * (dt - 2.0) ** 3,
                    1.0 / 6.0 * (dt - 1.0) ** 3,
                ]
            )

            interp_res = ti.Vector([0.0, 0.0, 0.0])

            # loop over 16 indices
            for i in ti.static(range(0, 4)):
                for j in ti.static(range(0, 4)):
                    value = sample2D_with_time(scalar_field, iu + i, iv + j, tU)
                    interp_res += value * w_x[i] * w_y[j]

            ps[I] = interp_res

    @ti.kernel
    def advect_scalar2D(
        self,
        scalar_field: ti.template(),
        mac_psi_x: ti.template(),
        mac_psi_y: ti.template(),
        tU: int,
        tS: int,
    ):
        # horizontal velocity
        for i, j in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2]):
            psi_c = 0.25 * (mac_psi_x[tU, i, j] + mac_psi_x[tU, i + 1, j] + mac_psi_y[tU, i, j] + mac_psi_y[tU, i, j + 1])
            self.grid_intp.interp_ctr2D(scalar_field, psi_c, i, j, tS, BL_x=0.5, BL_y=0.5)

    # Smoke boundary condition
    @ti.kernel
    def apply_smoke_boundary2D(self, scalar_field: ti.template(), cell_type: ti.template(), value: ti.template(), tU: int):
        for i, j in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2]):
            if cell_type[i, j] == SOLID:
                scalar_field[tU, i, j] = value

    #######################################################
    ################## FORWARD VERSION ####################
    #######################################################
    # * MAIN FUNCTION: CFL
    def calculate_CFL(self, tU: int, CFL: float):
        self.calc_max_speed2D(
            self.pfm_grid.mac_uprime.data[0],
            self.pfm_grid.mac_uprime.data[1],
            self.max_speed,
            tU=tU,
        )
        return CFL * self.dx / self.max_speed[tU]

    # * MAIN FUNCTION: Advection
    def advection(self, dt: float, tU: int, tP: int):
        """
        From inner step 0 ~ n-1
        Step1: Advect mac_uprime t-0.5 -> mac_u t+0.5, Poisson solve to get mac_uprime t+0.5
        Step2: Advect x, T t -> t+1 by uprime_{t+0.5}
        NOTE: 0, 1 steps are special
        """
        if tU >= 2:
            # 2~n-1 steps, apply Leapfrog RK4 advection
            # mac_uprime t-0.5(t) -> mac_u t+0.5(t+1), apply Leapfrog RK4 advection
            self.RK4_advect2D(
                self.pfm_grid.mac_u.data[0],
                self.pfm_grid.mac_u.data[1],
                self.pfm_grid.mac_uprime.data[0],
                self.pfm_grid.mac_uprime.data[1],
                self.pfm_grid.mac_X0.data[0],
                self.pfm_grid.mac_X0.data[1],
                self.pfm_grid.mac_T0.data[0],
                self.pfm_grid.mac_T0.data[1],
                dt=2 * dt,  # leapfrog dt = 2 * dt
                tU_in=tU - 1,  # i -> i + 1
                tU_mid=tU,
                tU_out=tU + 1,
            )
        else:
            # 0, 1 steps, apply uniform RK4 advection
            # dt = 0.5 * dt for i=0, dt for i=1
            self.RK4_advect2D(
                self.pfm_grid.mac_u.data[0],
                self.pfm_grid.mac_u.data[1],
                self.pfm_grid.mac_uprime.data[0],
                self.pfm_grid.mac_uprime.data[1],
                self.pfm_grid.mac_X0.data[0],
                self.pfm_grid.mac_X0.data[1],
                self.pfm_grid.mac_T0.data[0],
                self.pfm_grid.mac_T0.data[1],
                dt=0.5 * dt * (tU + 1),  # * dt/2 for i=0, dt for i=1
                tU_in=tU,  # i -> i + 1
                tU_mid=tU,
                tU_out=tU + 1,
            )

        # Poisson solve to get mac_uprime t+0.5(t+1)
        copy2D_with_time(self.pfm_grid.mac_u.data[0], self.pfm_grid.mac_uprime.data[0], tU + 1, tU + 1)
        copy2D_with_time(self.pfm_grid.mac_u.data[1], self.pfm_grid.mac_uprime.data[1], tU + 1, tU + 1)
        self.solver.Poisson(
            self.pfm_grid.mac_uprime,
            self.pfm_grid.mac_p,
            t=tU + 1,
        )

        # x, T: tP(t) -> tP+1(t+1)
        self.RK4_particle2D(
            self.pfm_particle.x,
            self.pfm_particle.T,
            self.pfm_grid.mac_uprime.data[0],
            self.pfm_grid.mac_uprime.data[1],
            dt,
            advect_psi=1,
            tP_in=tP,
            tP_out=tP + 1,
            tU=tU + 1,
        )

        # ? debug: RK4 x_viz
        # self.RK4_particle_psi2D(
        #     self.pfm_particle.x_viz,
        #     self.pfm_grid.mac_uprime.data[0],
        #     self.pfm_grid.mac_uprime.data[1],
        #     dt,
        #     tP=0,
        #     tU=tU + 1,
        # )
        # self.pfm_particle.x_viz[0, 0] = self.pfm_particle.x_viz[1, 0]

        # ? RK4 smoke
        # mac_uprime t+0.5(t+1) -> mac_psi t+1(t)
        self.RK4_psi2D(
            self.pfm_grid.mac_psi.data[0],
            self.pfm_grid.mac_psi.data[1],
            self.pfm_grid.mac_X0.data[0],
            self.pfm_grid.mac_X0.data[1],
            self.pfm_grid.mac_uprime.data[0],
            self.pfm_grid.mac_uprime.data[1],
            dt,
            tU_in=tU + 1,
            tU_out=tU,
        )
        self.advect_scalar2D(
            self.pfm_grid.grid_c,
            self.pfm_grid.mac_psi.data[0],
            self.pfm_grid.mac_psi.data[1],
            tU=tU,
            tS=tU,
        )

        # assure boundary condition
        init_func.square_func_with_time(
            qf=self.pfm_grid.grid_c,
            pf=self.pfm_grid.ctr_X0,
            col=ti.Vector([0.5, 0.0, 0.0]),
            center=ti.Vector([0.1, 0.25]),
            size=ti.Vector([0.2, 0.5]),
            time_step=tU + 1,
        )
        init_func.square_func_with_time(
            qf=self.pfm_grid.grid_c,
            pf=self.pfm_grid.ctr_X0,
            col=ti.Vector([0.0, 0.5, 0.0]),
            center=ti.Vector([0.1, 0.75]),
            size=ti.Vector([0.2, 0.5]),
            time_step=tU + 1,
        )
        self.apply_smoke_boundary2D(
            self.pfm_grid.grid_c,
            self.level_set.cell_type[0],
            value=ti.Vector([0.25, 0.25, 0.0]),
            tU=tU + 1,
        )

    # * MAIN FUNCTION: Grid2Particle
    def G2P(self):
        """
        Step1: init x0(uniform redistributed), T0(I)
        Step2: mac_uprime 0 -> G2P -> m, grad_m 0
        """
        # x0 uniform redistributed
        self.init_particles_pos_uniform2D(
            self.pfm_particle.x,
            self.res[0],
            self.particles_per_cell_axis,
            self.protected_region,
            self.dist_between_neighbor,
            tP=0,
        )

        # T0 identity
        reset_identity2D(self.pfm_particle.T)

        # mac_uprime 0(0) -> G2P -> m, grad_m 0(0)
        self.init_particles_imp_and_grad2D(
            self.pfm_particle.m,
            self.pfm_particle.x,
            self.pfm_grid.mac_uprime.data[0],
            self.pfm_grid.mac_uprime.data[1],
            self.pfm_particle.grad_m,
            tM=0,
            tP=0,
            tU=0,
        )

        # ? Smoke
        # G2P scalar
        # self.G2P_scalar2D(
        #     self.pfm_grid.grid_c,
        #     self.pfm_particle.c,
        #     self.pfm_particle.x,
        #     tP=0,
        #     tU=0,
        # )

    # * MAIN FUNCTION: Particle2Grid
    def P2G(self, N: int):
        """
        Step1: m, grad_m 0, T n -> m, grad_m 1
        Step2: m, grad_m 1, x n -> P2G -> mac_u, mac_p2g n+1, and normalize.
        Step3: Poisson solve to get mac_uprime n+1
        """
        # m, grad_m 0(0), T n(N) -> m, grad_m 1(1)
        self.update_particles_imp_and_grad(
            self.pfm_particle.m,
            self.pfm_particle.grad_m,
            self.pfm_particle.T,
            tM=0,  # 0 -> 1
            tP=N,
        )

        # m, grad_m 1(1), x n(N) -> P2G -> mac_u, mac_p2g n+1(N+1), and normalize.
        self.P2G2D(
            self.pfm_particle.m,
            self.pfm_particle.grad_m,
            self.pfm_particle.x,
            self.pfm_grid.mac_u.data[0],
            self.pfm_grid.mac_u.data[1],
            self.pfm_grid.mac_p2g_weight.data[0],
            self.pfm_grid.mac_p2g_weight.data[1],
            tM=1,
            tP=N,
            tU=N + 1,
        )

        # normalize mac_u, mac_p2g_weight n+1(N+1)
        self.P2G_normalize2D(
            self.pfm_grid.mac_u.data[0],
            self.pfm_grid.mac_u.data[1],
            self.pfm_grid.mac_p2g_weight.data[0],
            self.pfm_grid.mac_p2g_weight.data[1],
            tU=N + 1,
        )

        # Poisson solve to get mac_uprime n+1(N+1)
        copy2D_with_time(self.pfm_grid.mac_u.data[0], self.pfm_grid.mac_uprime.data[0], N + 1, N + 1)
        copy2D_with_time(self.pfm_grid.mac_u.data[1], self.pfm_grid.mac_uprime.data[1], N + 1, N + 1)
        self.solver.Poisson(
            self.pfm_grid.mac_uprime,
            self.pfm_grid.mac_p,
            t=N + 1,
        )

        # ? Smoke
        # self.P2G_scalar2D(
        #     self.pfm_particle.c,
        #     self.pfm_particle.x,
        #     self.pfm_grid.grid_c,
        #     self.pfm_grid.p2g_weight_c,
        #     tP=N,
        #     tU=1,
        # )
        # self.P2G_normalize_scalar2D(
        #     self.pfm_grid.grid_c,
        #     self.pfm_grid.p2g_weight_c,
        #     tU=1,
        # )

        # # assure boundary condition
        # self.apply_smoke_boundary2D(
        #     self.pfm_grid.grid_c,
        #     self.level_set.cell_type[0],
        #     value=ti.Vector([0.25, 0.25, 0.0]),
        #     tU=1,
        # )
        copy2D_with_time(self.pfm_grid.grid_c, self.pfm_grid.grid_c, N, N + 1)

    # * MAIN FUNCTION: save and load checkpoints
    def save_checkpoint(self, tU: int, tC: int):
        """
        mac_uprime tU -> store -> mac_uprime_ckpt tC
        """
        copy2D_with_time(self.pfm_grid.mac_uprime.data[0], self.pfm_grid.mac_uprime_ckpt.data[0], tU, tC)
        copy2D_with_time(self.pfm_grid.mac_uprime.data[1], self.pfm_grid.mac_uprime_ckpt.data[1], tU, tC)

        # ? Smoke
        copy2D_with_time(self.pfm_grid.grid_c, self.pfm_grid.grid_c_ckpt, tU, tC)

    def load_checkpoint(self, tU: int, tC: int):
        """
        mac_uprime_ckpt tC -> load -> mac_uprime tU
        """
        copy2D_with_time(self.pfm_grid.mac_uprime_ckpt.data[0], self.pfm_grid.mac_uprime.data[0], tC, tU)
        copy2D_with_time(self.pfm_grid.mac_uprime_ckpt.data[1], self.pfm_grid.mac_uprime.data[1], tC, tU)

        # mac_u/mac_p2g(0)
        self.pfm_grid.mac_p2g_weight.data[0].fill(0.0)
        self.pfm_grid.mac_p2g_weight.data[1].fill(0.0)
        self.pfm_grid.mac_u.data[0].fill(0.0)
        self.pfm_grid.mac_u.data[1].fill(0.0)

        # ? Smoke
        # grid_c/p2g_weight_c(0)
        self.pfm_grid.p2g_weight_c.fill(0.0)
        self.pfm_grid.grid_c.fill(0.0)

        copy2D_with_time(self.pfm_grid.grid_c_ckpt, self.pfm_grid.grid_c, tC, tU)

    ########################################################
    ################## BACKWARD VERSION ####################
    ########################################################

    # * MAIN FUNCTION: Advection
    def advection_grad(self, dt: float, tU: int, tP: int):
        # ? RK4 Smoke
        self.advect_scalar2D.grad(
            self.pfm_grid.grid_c,
            self.pfm_grid.mac_psi.data[0],
            self.pfm_grid.mac_psi.data[1],
            tU=tU,
            tS=tU,
        )
        self.RK4_psi2D_adjoint(
            self.pfm_grid.mac_psi.data[0],
            self.pfm_grid.mac_psi.data[1],
            self.pfm_grid.mac_X0.data[0],
            self.pfm_grid.mac_X0.data[1],
            self.pfm_grid.mac_uprime.data[0],
            self.pfm_grid.mac_uprime.data[1],
            dt,
            tU_in=tU + 1,
            tU_out=tU,
        )

        # x.grad, T.grad t+1(tP+1) -> x.grad, T.grad t(tP), mac_uprime.grad t+0.5(tU+1)
        # start_time = time.time()
        self.RK4_particle2D_adjoint(
            self.pfm_particle.x,
            self.pfm_particle.T,
            self.pfm_grid.mac_uprime.data[0],
            self.pfm_grid.mac_uprime.data[1],
            dt,
            advect_psi=1,
            tP_in=tP,
            tP_out=tP + 1,
            tU=tU + 1,
        )
        # end_time = time.time()
        # self.time_list["Particle RK4"].append(end_time - start_time)

        # Poisson solve to get mac_u.grad t+0.5(t+1)
        # start_time = time.time()
        self.solver_adjoint.Poisson_adjoint(
            self.pfm_grid.mac_uprime,
            self.pfm_grid.mac_u,
            self.pfm_grid.mac_p,
            t=tU + 1,
            use_update_alpha=True,  # TODO: whether update alpha?
        )
        # end_time = time.time()
        # self.time_list["Pressure Project"].append(end_time - start_time)

        # start_time = time.time()
        if tU >= 2:
            # 2~n-1 steps, apply Leapfrog RK4 advection
            # mac_u.grad t+0.5(t+1) -> mac_uprime.grad t-0.5(t) t-1.5(t-1), apply Leapfrog RK4 advection
            self.RK4_advect2D_adjoint(
                self.pfm_grid.mac_u.data[0],
                self.pfm_grid.mac_u.data[1],
                self.pfm_grid.mac_uprime.data[0],
                self.pfm_grid.mac_uprime.data[1],
                self.pfm_grid.mac_X0.data[0],
                self.pfm_grid.mac_X0.data[1],
                self.pfm_grid.mac_T0.data[0],
                self.pfm_grid.mac_T0.data[1],
                dt=2 * dt,  # leapfrog dt = 2 * dt
                tU_in=tU - 1,  # i -> i + 1
                tU_mid=tU,
                tU_out=tU + 1,
            )
        elif tU == 1 or tU == 0:
            # 0, 1 step, apply uniform RK4 advection
            self.RK4_advect2D_adjoint(
                self.pfm_grid.mac_u.data[0],
                self.pfm_grid.mac_u.data[1],
                self.pfm_grid.mac_uprime.data[0],
                self.pfm_grid.mac_uprime.data[1],
                self.pfm_grid.mac_X0.data[0],
                self.pfm_grid.mac_X0.data[1],
                self.pfm_grid.mac_T0.data[0],
                self.pfm_grid.mac_T0.data[1],
                dt=0.5 * dt * (tU + 1),  # * dt/2 for i=0, dt for i=1
                tU_in=tU,  # i -> i + 1
                tU_mid=tU,
                tU_out=tU + 1,
            )
        # end_time = time.time()
        # self.time_list["Grid RK4"].append(end_time - start_time)

    # * MAIN FUNCTION: Grid2Particle
    def G2P_grad(self):
        # ? Smoke
        # self.G2P_scalar2D.grad(
        #     self.pfm_grid.grid_c,
        #     self.pfm_particle.c,
        #     self.pfm_particle.x,
        #     tP=0,
        #     tU=0,
        # )

        # m.grad, grad_m.grad 0 -> mac_uprime.grad 0
        # start_time = time.time()
        self.init_particles_imp_and_grad2D_adjoint(
            self.pfm_particle.m,
            self.pfm_particle.x,
            self.pfm_grid.mac_uprime.data[0],
            self.pfm_grid.mac_uprime.data[1],
            self.pfm_particle.grad_m,
            tM=0,
            tP=0,
            tU=0,
        )
        # end_time = time.time()
        # self.time_list["G2P"].append(end_time - start_time)

    # * MAIN FUNCTION: Particle2Grid
    def P2G_grad(self, N: int):
        # ? Smoke
        # self.P2G_normalize_scalar2D.grad(
        #     self.pfm_grid.grid_c,
        #     self.pfm_grid.p2g_weight_c,
        #     tU=1,
        # )
        # self.P2G_scalar2D.grad(
        #     self.pfm_particle.c,
        #     self.pfm_particle.x,
        #     self.pfm_grid.grid_c,
        #     self.pfm_grid.p2g_weight_c,
        #     tP=N,
        #     tU=1,
        # )

        copy2D_with_time.grad(self.pfm_grid.grid_c, self.pfm_grid.grid_c, N, N + 1)

        # Poisson solve to get mac_u.grad n+1(N+1)
        # start_time = time.time()
        self.solver_adjoint.Poisson_adjoint(
            self.pfm_grid.mac_uprime,
            self.pfm_grid.mac_u,
            self.pfm_grid.mac_p,
            t=N + 1,
            use_update_alpha=True,  # TODO: whether update alpha?
        )
        # end_time = time.time()
        # self.time_list["Pressure Project"].append(end_time - start_time)

        # normalize mac_u.grad, mac_p2g_weight.grad n+1(N+1)
        self.P2G_normalize2D_adjoint(
            self.pfm_grid.mac_u.data[0],
            self.pfm_grid.mac_u.data[1],
            self.pfm_grid.mac_p2g_weight.data[0],
            self.pfm_grid.mac_p2g_weight.data[1],
            tU=N + 1,
        )

        # mac_u.grad, mac_p2g_weight.grad n+1(N+1) -> m.grad, grad_m.grad 1(1), x.grad n(N)
        # start_time = time.time()
        self.P2G2D_adjoint(
            self.pfm_particle.m,
            self.pfm_particle.grad_m,
            self.pfm_particle.x,
            self.pfm_grid.mac_u.data[0],
            self.pfm_grid.mac_u.data[1],
            self.pfm_grid.mac_p2g_weight.data[0],
            self.pfm_grid.mac_p2g_weight.data[1],
            tM=1,
            tP=N,
            tU=N + 1,
        )
        # end_time = time.time()
        # self.time_list["P2G"].append(end_time - start_time)

        # m.grad, grad_m.grad 1(1) -> m.grad, grad_m.grad 0(0), T n(N)
        self.update_particles_imp_and_grad_adjoint(
            self.pfm_particle.m,
            self.pfm_particle.grad_m,
            self.pfm_particle.T,
            tM=0,  # 0 -> 1
            tP=N,
        )

    # ! SPECIAL FUNCTIONS
    def Overload_grad(self, N: int, dt: float):
        # check if N % 2 == 0
        assert N % 2 == 0, "N must be of the form 2k, where k is an integer."

        truncated_num = N // 2 + 1

        # * x, T advect gradient
        # (tP_in, tP_out, tU, dt)
        idx_list_xT = [(0, N, truncated_num, N)]
        for idx in idx_list_xT:
            self.RK4_particle2D_adjoint(
                self.pfm_particle.x,
                self.pfm_particle.T,
                self.pfm_grid.mac_uprime.data[0],
                self.pfm_grid.mac_uprime.data[1],
                dt * idx[3],
                advect_psi=1,
                tP_in=idx[0],
                tP_out=idx[1],
                tU=idx[2],
            )

        # ? Smoke advect gradient
        for idx in range(N - 1, -1, -1):
            # grid_c.grad idx + 1 -> grid_c.grad idx, mac_uprime.grad idx + 1
            self.advect_scalar2D.grad(
                self.pfm_grid.grid_c,
                self.pfm_grid.mac_psi.data[0],
                self.pfm_grid.mac_psi.data[1],
                tU=idx,
                tS=idx,  # grid_c: idx -> idx + 1
            )
            self.RK4_psi2D_adjoint(
                self.pfm_grid.mac_psi.data[0],
                self.pfm_grid.mac_psi.data[1],
                self.pfm_grid.mac_X0.data[0],
                self.pfm_grid.mac_X0.data[1],
                self.pfm_grid.mac_uprime.data[0],
                self.pfm_grid.mac_uprime.data[1],
                dt,
                tU_in=idx + 1,
                tU_out=idx,
            )

        # * Poisson solve gradient and mac_u advect gradient
        # (tU_in, tU_out, dt, use_Poisson, use_Leapfrog, tU_mid)
        # NOTE: the first two steps need Poisson solve, and the last step needs Poisson solve.
        idx_list_mac_u = [
            *[(i - 2, i, 2, (i >= truncated_num - 1), True, i - 1) for i in range(truncated_num, 2, -1)],
            # first two special steps
            (1, 2, 1, False, False, -1),
            (0, 1, 0.5, True, False, -1),
        ]
        # idx_list_mac_u = [
        #     *[(i - 2, i, 2, True, True, i - 1) for i in range(truncated_num, 2, -1)],
        #     # first two special steps
        #     (1, 2, 1, True, False, -1),
        #     (0, 1, 0.5, True, False, -1),
        # ]
        for idx in idx_list_mac_u:
            # Poisson solve gradient/ Copy mac_uprime
            if idx[3]:
                self.solver_adjoint.Poisson_adjoint(
                    self.pfm_grid.mac_uprime,
                    self.pfm_grid.mac_u,
                    self.pfm_grid.mac_p,
                    t=idx[1],  # tU_out
                    use_update_alpha=True,  # TODO: whether update alpha?
                )
            else:
                copy2D_grad_with_time(self.pfm_grid.mac_uprime.data[0], self.pfm_grid.mac_u.data[0], idx[1], idx[1])
                copy2D_grad_with_time(self.pfm_grid.mac_uprime.data[1], self.pfm_grid.mac_u.data[1], idx[1], idx[1])

            if idx[4]:
                # Leapfrog RK4 advection gradient
                self.RK4_advect2D_adjoint(
                    self.pfm_grid.mac_u.data[0],
                    self.pfm_grid.mac_u.data[1],
                    self.pfm_grid.mac_uprime.data[0],
                    self.pfm_grid.mac_uprime.data[1],
                    self.pfm_grid.mac_X0.data[0],
                    self.pfm_grid.mac_X0.data[1],
                    self.pfm_grid.mac_T0.data[0],
                    self.pfm_grid.mac_T0.data[1],
                    dt * idx[2],
                    tU_in=idx[0],
                    tU_mid=idx[5],  # tU_mid
                    tU_out=idx[1],
                )
            else:
                # Uniform RK4 advection gradient
                self.RK4_advect2D_adjoint(
                    self.pfm_grid.mac_u.data[0],
                    self.pfm_grid.mac_u.data[1],
                    self.pfm_grid.mac_uprime.data[0],
                    self.pfm_grid.mac_uprime.data[1],
                    self.pfm_grid.mac_X0.data[0],
                    self.pfm_grid.mac_X0.data[1],
                    self.pfm_grid.mac_T0.data[0],
                    self.pfm_grid.mac_T0.data[1],
                    dt * idx[2],
                    tU_in=idx[0],
                    tU_mid=idx[0],
                    tU_out=idx[1],
                )

    # * MAIN FUNCTION: save and load checkpoints
    def save_checkpoint_grad(self, tU: int, tC: int):
        copy2D_with_time.grad(self.pfm_grid.mac_uprime.data[0], self.pfm_grid.mac_uprime_ckpt.data[0], tU, tC)
        copy2D_with_time.grad(self.pfm_grid.mac_uprime.data[1], self.pfm_grid.mac_uprime_ckpt.data[1], tU, tC)

        # ? Smoke
        copy2D_with_time.grad(self.pfm_grid.grid_c, self.pfm_grid.grid_c_ckpt, tU, tC)

    def load_checkpoint_grad(self, tU: int, tC: int):
        copy2D_with_time.grad(self.pfm_grid.mac_uprime_ckpt.data[0], self.pfm_grid.mac_uprime.data[0], tC, tU)
        copy2D_with_time.grad(self.pfm_grid.mac_uprime_ckpt.data[1], self.pfm_grid.mac_uprime.data[1], tC, tU)

        # ? Smoke
        copy2D_with_time.grad(self.pfm_grid.grid_c_ckpt, self.pfm_grid.grid_c, tC, tU)

    # * MAIN FUNCTION: clear gradients
    def clear_temporary_grad(self):
        # grid
        self.pfm_grid.mac_uprime.data[0].grad.fill(0.0)
        self.pfm_grid.mac_uprime.data[1].grad.fill(0.0)
        self.pfm_grid.mac_u.data[0].grad.fill(0.0)
        self.pfm_grid.mac_u.data[1].grad.fill(0.0)
        self.pfm_grid.mac_p2g_weight.data[0].grad.fill(0.0)
        self.pfm_grid.mac_p2g_weight.data[1].grad.fill(0.0)

        # particles
        self.pfm_particle.x.grad.fill(0.0)
        self.pfm_particle.T.grad.fill(0.0)
        self.pfm_particle.m.grad.fill(0.0)
        self.pfm_particle.grad_m.grad.fill(0.0)

        # ? smoke
        self.pfm_grid.grid_c.grad.fill(0.0)
        self.pfm_grid.mac_psi.data[0].grad.fill(0.0)
        self.pfm_grid.mac_psi.data[1].grad.fill(0.0)
        self.pfm_grid.p2g_weight_c.grad.fill(0.0)
        self.pfm_particle.c.grad.fill(0.0)

    def clear_global_grad(self):
        # grid
        self.pfm_grid.mac_uprime.data[0].grad.fill(0.0)
        self.pfm_grid.mac_uprime.data[1].grad.fill(0.0)
        self.pfm_grid.mac_uprime_ckpt.data[0].grad.fill(0.0)
        self.pfm_grid.mac_uprime_ckpt.data[1].grad.fill(0.0)
        self.pfm_grid.mac_u.data[0].grad.fill(0.0)
        self.pfm_grid.mac_u.data[1].grad.fill(0.0)
        self.pfm_grid.mac_p2g_weight.data[0].grad.fill(0.0)
        self.pfm_grid.mac_p2g_weight.data[1].grad.fill(0.0)
        self.pfm_grid.grid_u.grad.fill(0.0)
        self.pfm_grid.grid_w.grad.fill(0.0)

        # particles
        self.pfm_particle.x.grad.fill(0.0)
        self.pfm_particle.T.grad.fill(0.0)
        self.pfm_particle.m.grad.fill(0.0)
        self.pfm_particle.grad_m.grad.fill(0.0)

        # levelset
        self.level_set.clear_grad()

        # wind
        self.pfm_wind.clear_grad()

        # ? smoke
        self.pfm_grid.grid_c.grad.fill(0.0)
        self.pfm_grid.grid_c_ckpt.grad.fill(0.0)
        self.pfm_grid.mac_psi.data[0].grad.fill(0.0)
        self.pfm_grid.mac_psi.data[1].grad.fill(0.0)
        self.pfm_grid.p2g_weight_c.grad.fill(0.0)
        self.pfm_particle.c.grad.fill(0.0)


# * HELP FUNCTIONS
def grad_info_extract(grad_field: ti.template(), tU: int):
    """
    field -> numpy_array
    extract the information from numpy_array
    """
    field_np = grad_field.grad.to_numpy()[tU]
    grad_field_info = {
        "min": float(np.min(field_np)),
        "max": float(np.max(field_np)),
        "mean": float(np.mean(field_np)),
        "std": float(np.std(field_np)),
    }
    return grad_field_info


@ti.kernel
def align_grad2D_normal_with_time(
    grad_field: ti.template(),
    mean: float,
    std: float,
    mean_tgt: float,
    std_tgt: float,
    tU: int,
):
    """
    Apply affine transformation to align gradient field at time tU to target mean and std.
    """
    for i, j in ti.ndrange(grad_field.shape[1], grad_field.shape[2]):
        grad_field.grad[tU, i, j] = (grad_field.grad[tU, i, j] - mean) * std_tgt / std + mean_tgt


@ti.kernel
def align_grad2D_minmax_with_time(
    grad_field: ti.template(),
    min_val: float,
    max_val: float,
    min_tgt: float,
    max_tgt: float,
    tU: int,
):
    """
    Rescale grad_field.grad at time tU such that its min and max match target.
    """
    scale = (max_tgt - min_tgt) / (max_val - min_val + 1e-8)  # 避免除零
    for i, j in ti.ndrange(grad_field.shape[1], grad_field.shape[2]):
        v = grad_field.grad[tU, i, j]
        grad_field.grad[tU, i, j] = (v - min_val) * scale + min_tgt
