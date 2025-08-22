import taichi as ti
import numpy as np

from mac_field import MacField
from taichi_utils import *
from mgpcg import *
from level_set_utils import *
from io_utils import *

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

        # Initialize ctr_X0, mac_X0, mac_T0
        center_coords_func2D(self.pfm_grid.ctr_X0, self.dx)
        mac_coords_func2D(self.pfm_grid.mac_X0.data[0], self.pfm_grid.mac_X0.data[1], self.dx)
        reset_mac_identity2D(self.pfm_grid.mac_T0.data[0], self.pfm_grid.mac_T0.data[1])

        # Initialize mac_phi, mac_F, mac_psi, mac_T
        # ! NOTE: BACKWARD form (Eulerian)
        mac_coords_func2D_with_time(self.pfm_grid.mac_phi.data[0], self.pfm_grid.mac_phi.data[1], self.dx, 0)
        reset_mac_identity2D_with_time(self.pfm_grid.mac_F.data[0], self.pfm_grid.mac_F.data[1], 0)
        mac_coords_func2D_with_time(self.pfm_grid.mac_psi.data[0], self.pfm_grid.mac_psi.data[1], self.dx, self.N)
        reset_mac_identity2D_with_time(self.pfm_grid.mac_T.data[0], self.pfm_grid.mac_T.data[1], self.N)

        # ! NOTE: FORWARD form (Lagrangian)
        # center_coords_func2D_with_time(self.pfm_grid.ctr_phi, self.dx * 0.5, self.N)
        # center_coords_func2D_with_time(self.pfm_grid.ctr_psi, self.dx * 0.5, 0)
        # reset_identity2D(self.pfm_grid.ctr_F)
        # reset_identity2D(self.pfm_grid.ctr_T)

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

        # * Initialize the wind
        self.pfm_wind = PfmWind(
            dim=self.dim,
            res=self.res,
            needs_grad=self.use_gradient_descent,
        )

        # * Intialize the auxiliary functions
        # Grid interpolation
        self.grid_intp = GridInterpolator(
            dim=self.dim,
            dx=self.dx,
            mac_alpha=self.level_set.mac_alpha,
            cell_type=self.level_set.cell_type[0],
        )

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

        # CFL related
        self.max_speed = ti.field(float, shape=(self.steps_shape[0],))
        self.curr_dt = ti.field(float, shape=(self.steps_shape[0],))
        self.accumulated_dt = 0.0

        # time list
        self.time_list = {"Grid RK4": [], "Particle RK4": [], "Pressure Project": [], "P2G": [], "G2P": []}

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

    # RK4 mac grid position and deformation map
    @ti.kernel
    def RK4_grid2D(
        self,
        psi_x: ti.template(),
        psi_y: ti.template(),
        T_x: ti.template(),
        T_y: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        dt: float,
        tU_in: int,  # use for input psi_x and T_x
        tU_mid: int,  # use for u_x0 and u_y0
        tU_out: int,  # use for output psi_x and T_x
    ):
        """
        dt = positive => advance psi and T
        dt = negative => advance phi and F
        """
        # advance the grid psi and T of [i, j] and one particular direction using RK4 method.
        for i, j in ti.ndrange(psi_x.shape[1], psi_x.shape[2]):
            neg_dt = -1 * dt  # travel back in time
            # first
            u1, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x[tU_in, i, j],
                tU_mid,
            )
            dT_x_dt1 = grad_u_at_psi @ T_x[tU_in, i, j]  # time derivative of T
            # prepare second
            psi_x1 = psi_x[tU_in, i, j] + 0.5 * neg_dt * u1  # advance 0.5 steps
            T_x1 = T_x[tU_in, i, j] + 0.5 * neg_dt * dT_x_dt1
            # second
            u2, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x1,
                tU_mid,
            )
            dT_x_dt2 = grad_u_at_psi @ T_x1  # time derivative of T
            # prepare third
            psi_x2 = psi_x[tU_in, i, j] + 0.5 * neg_dt * u2  # advance 0.5 again
            T_x2 = T_x[tU_in, i, j] + 0.5 * neg_dt * dT_x_dt2
            # third
            u3, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x2,
                tU_mid,
            )
            dT_x_dt3 = grad_u_at_psi @ T_x2  # time derivative of T
            # prepare fourth
            psi_x3 = psi_x[tU_in, i, j] + 1.0 * neg_dt * u3
            T_x3 = T_x[tU_in, i, j] + 1.0 * neg_dt * dT_x_dt3  # advance 1.0
            # fourth
            u4, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x3,
                tU_mid,
            )
            dT_x_dt4 = grad_u_at_psi @ T_x3  # time derivative of T

            # final advance
            psi_x[tU_out, i, j] = psi_x[tU_in, i, j] + neg_dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
            T_x[tU_out, i, j] = T_x[tU_in, i, j] + neg_dt * 1.0 / 6 * (dT_x_dt1 + 2 * dT_x_dt2 + 2 * dT_x_dt3 + dT_x_dt4)  # advance full

        for i, j in ti.ndrange(psi_y.shape[1], psi_y.shape[2]):
            neg_dt = -1 * dt  # travel back in time
            # first
            u1, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_y[tU_in, i, j],
                tU_mid,
            )
            dT_y_dt1 = grad_u_at_psi @ T_y[tU_in, i, j]  # time derivative of T
            # prepare second
            psi_y1 = psi_y[tU_in, i, j] + 0.5 * neg_dt * u1  # advance 0.5 steps
            T_y1 = T_y[tU_in, i, j] + 0.5 * neg_dt * dT_y_dt1
            # second
            u2, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_y1,
                tU_mid,
            )
            dT_y_dt2 = grad_u_at_psi @ T_y1  # time derivative of T
            # prepare third
            psi_y2 = psi_y[tU_in, i, j] + 0.5 * neg_dt * u2  # advance 0.5 again
            T_y2 = T_y[tU_in, i, j] + 0.5 * neg_dt * dT_y_dt2
            # third
            u3, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_y2,
                tU_mid,
            )
            dT_y_dt3 = grad_u_at_psi @ T_y2  # time derivative of T
            # prepare fourth
            psi_y3 = psi_y[tU_in, i, j] + 1.0 * neg_dt * u3
            T_y3 = T_y[tU_in, i, j] + 1.0 * neg_dt * dT_y_dt3  # advance 1.0
            # fourth
            u4, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_y3,
                tU_mid,
            )
            dT_y_dt4 = grad_u_at_psi @ T_y3  # time derivative of T

            # final advance
            psi_y[tU_out, i, j] = psi_y[tU_in, i, j] + neg_dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
            T_y[tU_out, i, j] = T_y[tU_in, i, j] + neg_dt * 1.0 / 6 * (dT_y_dt1 + 2 * dT_y_dt2 + 2 * dT_y_dt3 + dT_y_dt4)  # advance full

    @ti.kernel
    def RK4_grid2D_adjoint(
        self,
        psi_x: ti.template(),
        psi_y: ti.template(),
        T_x: ti.template(),
        T_y: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        dt: float,
        tU_in: int,
        tU_mid: int,
        tU_out: int,
    ):
        for i, j in ti.ndrange(psi_x.shape[1], psi_x.shape[2]):
            neg_dt = -1 * dt  # travel back in time
            # * Recover intermediate results.
            # first
            u1, grad_u_at_psi1 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x[tU_in, i, j],
                tU_mid,
            )
            dT_x_dt1 = grad_u_at_psi1 @ T_x[tU_in, i, j]  # time derivative of T
            # prepare second
            psi_x1 = psi_x[tU_in, i, j] + 0.5 * neg_dt * u1  # advance 0.5 steps
            T_x1 = T_x[tU_in, i, j] + 0.5 * neg_dt * dT_x_dt1
            # second
            u2, grad_u_at_psi2 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x1,
                tU_mid,
            )
            dT_x_dt2 = grad_u_at_psi2 @ T_x1  # time derivative of T
            # prepare third
            psi_x2 = psi_x[tU_in, i, j] + 0.5 * neg_dt * u2  # advance 0.5 again
            T_x2 = T_x[tU_in, i, j] + 0.5 * neg_dt * dT_x_dt2
            # third
            u3, grad_u_at_psi3 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x2,
                tU_mid,
            )
            dT_x_dt3 = grad_u_at_psi3 @ T_x2  # time derivative of T
            # prepare fourth
            psi_x3 = psi_x[tU_in, i, j] + 1.0 * neg_dt * u3
            T_x3 = T_x[tU_in, i, j] + 1.0 * neg_dt * dT_x_dt3  # advance 1.0
            # fourth
            u4, grad_u_at_psi4 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x3,
                tU_mid,
            )
            dT_x_dt4 = grad_u_at_psi4 @ T_x3  # time derivative of T

            # * Backpropagate the adjoint.
            psi_x_out_adj = psi_x.grad[tU_out, i, j]  # adjoint of the output
            T_x_out_adj = T_x.grad[tU_out, i, j]  # adjoint of the output
            psi_x.grad[tU_in, i, j] += psi_x_out_adj  # accumulate adjoint
            T_x.grad[tU_in, i, j] += T_x_out_adj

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
            psi_x.grad[tU_in, i, j] += psi_x3_adj
            T_x.grad[tU_in, i, j] += T_x3_adj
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
            psi_x.grad[tU_in, i, j] += psi_x2_adj
            T_x.grad[tU_in, i, j] += T_x2_adj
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
            psi_x.grad[tU_in, i, j] += psi_x1_adj
            T_x.grad[tU_in, i, j] += T_x1_adj
            u1_adj += 0.5 * neg_dt * psi_x1_adj
            dT_x_dt1_adj += 0.5 * neg_dt * T_x1_adj
            # first order adjoint
            T_x0_adj = grad_u_at_psi1.transpose() @ dT_x_dt1_adj
            grad_u_at_psi1_adj = dT_x_dt1_adj.outer_product(T_x[tU_in, i, j])
            psi_x0_adj = self.grid_intp.interp_u_MAC_grad2D_adjoint(
                u1_adj,
                grad_u_at_psi1_adj,
                u_x0,
                u_y0,
                psi_x[tU_in, i, j],
                tU_mid,
            )
            psi_x.grad[tU_in, i, j] += psi_x0_adj
            T_x.grad[tU_in, i, j] += T_x0_adj

        for i, j in ti.ndrange(psi_x.shape[1], psi_x.shape[2]):
            neg_dt = -1 * dt  # travel back in time
            # * Recover intermediate results.
            # first
            u1, grad_u_at_psi1 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_y[tU_in, i, j],
                tU_mid,
            )
            dT_y_dt1 = grad_u_at_psi1 @ T_y[tU_in, i, j]  # time derivative of T
            # prepare second
            psi_y1 = psi_y[tU_in, i, j] + 0.5 * neg_dt * u1  # advance 0.5 steps
            T_y1 = T_y[tU_in, i, j] + 0.5 * neg_dt * dT_y_dt1
            # second
            u2, grad_u_at_psi2 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_y1,
                tU_mid,
            )
            dT_y_dt2 = grad_u_at_psi2 @ T_y1  # time derivative of T
            # prepare third
            psi_y2 = psi_y[tU_in, i, j] + 0.5 * neg_dt * u2  # advance 0.5 again
            T_y2 = T_y[tU_in, i, j] + 0.5 * neg_dt * dT_y_dt2
            # third
            u3, grad_u_at_psi3 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_y2,
                tU_mid,
            )
            dT_y_dt3 = grad_u_at_psi3 @ T_y2  # time derivative of T
            # prepare fourth
            psi_y3 = psi_y[tU_in, i, j] + 1.0 * neg_dt * u3
            T_y3 = T_y[tU_in, i, j] + 1.0 * neg_dt * dT_y_dt3  # advance 1.0
            # fourth
            u4, grad_u_at_psi4 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_y3,
                tU_mid,
            )
            dT_y_dt4 = grad_u_at_psi4 @ T_y3  # time derivative of T

            # * Backpropagate the adjoint.
            psi_y_out_adj = psi_y.grad[tU_out, i, j]  # adjoint of the output
            T_y_out_adj = T_y.grad[tU_out, i, j]  # adjoint of the output
            psi_y.grad[tU_in, i, j] += psi_y_out_adj  # accumulate adjoint
            T_y.grad[tU_in, i, j] += T_y_out_adj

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
            psi_y.grad[tU_in, i, j] += psi_y3_adj
            T_y.grad[tU_in, i, j] += T_y3_adj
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
            psi_y.grad[tU_in, i, j] += psi_y2_adj
            T_y.grad[tU_in, i, j] += T_y2_adj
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
            psi_y.grad[tU_in, i, j] += psi_y1_adj
            T_y.grad[tU_in, i, j] += T_y1_adj
            u1_adj += 0.5 * neg_dt * psi_y1_adj
            dT_y_dt1_adj += 0.5 * neg_dt * T_y1_adj
            # first order adjoint
            T_y0_adj = grad_u_at_psi1.transpose() @ dT_y_dt1_adj
            grad_u_at_psi1_adj = dT_y_dt1_adj.outer_product(T_y[tU_in, i, j])
            psi_y0_adj = self.grid_intp.interp_u_MAC_grad2D_adjoint(
                u1_adj,
                grad_u_at_psi1_adj,
                u_x0,
                u_y0,
                psi_y[tU_in, i, j],
                tU_mid,
            )
            psi_y.grad[tU_in, i, j] += psi_y0_adj
            T_y.grad[tU_in, i, j] += T_y0_adj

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
            psi_x0_adj = self.grid_intp.interp_u_MAC_grad2D_adjoint(
                u1_adj,
                grad_u_at_psi1_adj,
                u_x0,
                u_y0,
                psi_y0[i, j],
                tU_mid,
            )

    # RK4 particle position and deformation map
    @ti.kernel
    def RK4_particle2D(
        self,
        psi: ti.template(),
        T: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        dt: float,
        tP_in: int,
        tP_out: int,
        tU: int,
    ):
        # advance the particles psi and T using RK4 method.
        for i, j in ti.ndrange(psi.shape[1], psi.shape[2]):
            # first
            u1, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi[tP_in, i, j],
                tU,
            )
            dTdt1 = T[tP_in, i, j] @ grad_u_at_psi
            # prepare second
            psi1 = psi[tP_in, i, j] + 0.5 * dt * u1  # advance 0.5 steps
            T1 = T[tP_in, i, j] - 0.5 * dt * dTdt1
            # second
            u2, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi1,
                tU,
            )
            dTdt2 = T1 @ grad_u_at_psi
            # prepare third
            psi_x2 = psi[tP_in, i, j] + 0.5 * dt * u2  # advance 0.5 again
            T2 = T[tP_in, i, j] - 0.5 * dt * dTdt2
            # third
            u3, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x2,
                tU,
            )
            dTdt3 = T2 @ grad_u_at_psi
            # prepare fourth
            psi_x3 = psi[tP_in, i, j] + 1.0 * dt * u3
            T3 = T[tP_in, i, j] - 1.0 * dt * dTdt3  # advance 1.0
            # fourth
            u4, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x3,
                tU,
            )
            dTdt4 = T3 @ grad_u_at_psi

            # final advance
            psi[tP_out, i, j] = psi[tP_in, i, j] + dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
            T[tP_out, i, j] = T[tP_in, i, j] - dt * 1.0 / 6 * (dTdt1 + 2 * dTdt2 + 2 * dTdt3 + dTdt4)

    @ti.kernel
    def RK4_particle2D_adjoint(
        self,
        psi: ti.template(),
        T: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        dt: float,
        tP_in: int,
        tP_out: int,
        tU: int,
    ):
        # advance the particles psi and T using RK4 method.
        for i, j in ti.ndrange(psi.shape[1], psi.shape[2]):
            # * Recover the adjoint variables
            # first
            u1, grad_u_at_psi1 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi[tP_in, i, j],
                tU,
            )
            dTdt1 = T[tP_in, i, j] @ grad_u_at_psi1
            # prepare second
            psi1 = psi[tP_in, i, j] + 0.5 * dt * u1  # advance 0.5 steps
            T1 = T[tP_in, i, j] - 0.5 * dt * dTdt1
            # second
            u2, grad_u_at_psi2 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi1,
                tU,
            )
            dTdt2 = T1 @ grad_u_at_psi2
            # prepare third
            psi_x2 = psi[tP_in, i, j] + 0.5 * dt * u2  # advance 0.5 again
            T2 = T[tP_in, i, j] - 0.5 * dt * dTdt2
            # third
            u3, grad_u_at_psi3 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x2,
                tU,
            )
            dTdt3 = T2 @ grad_u_at_psi3
            # prepare fourth
            psi_x3 = psi[tP_in, i, j] + 1.0 * dt * u3
            T3 = T[tP_in, i, j] - 1.0 * dt * dTdt3  # advance 1.0
            # fourth
            u4, grad_u_at_psi4 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x3,
                tU,
            )
            dTdt4 = T3 @ grad_u_at_psi4

            # final advance
            psi[tP_out, i, j] = psi[tP_in, i, j] + dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
            T[tP_out, i, j] = T[tP_in, i, j] - dt * 1.0 / 6 * (dTdt1 + 2 * dTdt2 + 2 * dTdt3 + dTdt4)

            # * Backpropagate the adjoint variables
            # psi.adj -> psi.adj, u1.adj, u2.adj, u3.adj, u4.adj
            psi.grad[tP_in, i, j] = psi.grad[tP_out, i, j]
            u1_adj, u2_adj, u3_adj, u4_adj = (
                dt * 1.0 / 6 * psi.grad[tP_out, i, j],
                dt * 2.0 / 6 * psi.grad[tP_out, i, j],
                dt * 2.0 / 6 * psi.grad[tP_out, i, j],
                dt * 1.0 / 6 * psi.grad[tP_out, i, j],
            )
            # T.adj -> T.adj, dTdt1.adj, dTdt2.adj, dTdt3.adj, dTdt4.adj
            T.grad[tP_in, i, j] = T.grad[tP_out, i, j]
            dTdt1_adj, dTdt2_adj, dTdt3_adj, dTdt4_adj = (
                -dt * 1.0 / 6 * T.grad[tP_out, i, j],
                -dt * 2.0 / 6 * T.grad[tP_out, i, j],
                -dt * 2.0 / 6 * T.grad[tP_out, i, j],
                -dt * 1.0 / 6 * T.grad[tP_out, i, j],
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
            psi.grad[tP_in, i, j] += psi3_adj
            u3_adj += dt * psi3_adj
            T.grad[tP_in, i, j] += T3_adj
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
            psi.grad[tP_in, i, j] += psi2_adj
            u2_adj += 0.5 * dt * psi2_adj
            T.grad[tP_in, i, j] += T2_adj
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
            psi.grad[tP_in, i, j] += psi1_adj
            u1_adj += 0.5 * dt * psi1_adj
            T.grad[tP_in, i, j] += T1_adj
            dTdt1_adj -= 0.5 * dt * T1_adj
            # first
            T.grad[tP_in, i, j] += dTdt1_adj @ grad_u_at_psi1.transpose()
            grad_u_at_psi1_adj = T[tP_in, i, j].transpose() @ dTdt1_adj
            psi0_adj = self.grid_intp.interp_u_MAC_grad2D_adjoint(
                u1_adj,
                grad_u_at_psi1_adj,
                u_x0,
                u_y0,
                psi[tP_in, i, j],
                tU,
            )
            psi.grad[tP_in, i, j] += psi0_adj  # final adjoint for psi

    # BFECC
    # ! NOTE: BACKWARD form (Eulerian)
    @ti.kernel
    def BFECC2D(
        self,
        u_x1: ti.template(),
        u_y1: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_x_hat: ti.template(),
        u_y_hat: ti.template(),
        mac_phi_x: ti.template(),
        mac_phi_y: ti.template(),
        mac_F_x: ti.template(),
        mac_F_y: ti.template(),
        mac_psi_x: ti.template(),
        mac_psi_y: ti.template(),
        mac_T_x: ti.template(),
        mac_T_y: ti.template(),
        N: int,
    ):
        """
        u_hat[0] = T[0]^T * u0[0](interp at psi[0])
        u_hat[1] = F[N]^T * u_hat[0](interp at phi[N])
        u_hat[2] = 0.5*(u_hat[1] - u0[0])
        u1[N+1] = u_hat[0] - T[0]^T * u_hat[2](interp at psi[0])
        clamp(u[N+1], val_min, val_max) and stablize.
        """
        # Step 1: u_hat[0] = T[0]^T * u0[0](interp at psi[0])
        for i, j in ti.ndrange(u_x0.shape[1], u_x0.shape[2]):
            u_x_out, _ = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                mac_psi_x[0, i, j],
                0,  # u0[0]
            )
            u_x_hat[0, i, j] = mac_T_x[0, i, j].dot(u_x_out)
            # u_x1[N + 1, i, j] = mac_T_x[0, i, j].dot(u_x_out)  # ? debug
        for i, j in ti.ndrange(u_y0.shape[1], u_y0.shape[2]):
            u_y_out, _ = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                mac_psi_y[0, i, j],
                0,  # u0[0]
            )
            u_y_hat[0, i, j] = mac_T_y[0, i, j].dot(u_y_out)
            # u_y1[N + 1, i, j] = mac_T_y[0, i, j].dot(u_y_out)  # ? debug

        # Step 2: u_hat[1] = F[N]^T * u_hat[0](interp at phi[N])
        for i, j in ti.ndrange(u_x0.shape[1], u_x0.shape[2]):
            u_x_out, _ = self.grid_intp.interp_u_MAC_grad(
                u_x_hat,
                u_y_hat,
                mac_phi_x[N, i, j],
                0,  # u_hat[0]
            )
            u_x_hat[1, i, j] = mac_F_x[N, i, j].dot(u_x_out)
        for i, j in ti.ndrange(u_y0.shape[1], u_y0.shape[2]):
            u_y_out, _ = self.grid_intp.interp_u_MAC_grad(
                u_x_hat,
                u_y_hat,
                mac_phi_y[N, i, j],
                0,  # u_hat[0]
            )
            u_y_hat[1, i, j] = mac_F_y[N, i, j].dot(u_y_out)

        # Step 3: u_hat[2] = 0.5*(u_hat[1] - u0[0])
        for i, j in ti.ndrange(u_x0.shape[1], u_x0.shape[2]):
            u_x_hat[2, i, j] = 0.5 * (u_x_hat[1, i, j] - u_x0[0, i, j])
        for i, j in ti.ndrange(u_y0.shape[1], u_y0.shape[2]):
            u_y_hat[2, i, j] = 0.5 * (u_y_hat[1, i, j] - u_y0[0, i, j])

        # Step 4: u1[N+1] = u_hat[0] - T[0]^T * u_hat[2](interp at psi[0])
        for i, j in ti.ndrange(u_x0.shape[1], u_x0.shape[2]):
            u_x_out, _ = self.grid_intp.interp_u_MAC_grad(
                u_x_hat,
                u_y_hat,
                mac_psi_x[0, i, j],
                2,  # u_hat[2]
            )
            u_x1[N + 1, i, j] = u_x_hat[0, i, j] - mac_T_x[0, i, j].dot(u_x_out)
        for i, j in ti.ndrange(u_y0.shape[1], u_y0.shape[2]):
            u_y_out, _ = self.grid_intp.interp_u_MAC_grad(
                u_x_hat,
                u_y_hat,
                mac_psi_y[0, i, j],
                2,  # u_hat[2]
            )
            u_y1[N + 1, i, j] = u_y_hat[0, i, j] - mac_T_y[0, i, j].dot(u_y_out)

    # ! NOTE: FORWARD form (Lagrangian)
    @ti.kernel
    def BFECC_foward2D(
        self,
        u_x1: ti.template(),
        u_y1: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_x_hat: ti.template(),
        u_y_hat: ti.template(),
        ctr_phi: ti.template(),
        ctr_F: ti.template(),
        ctr_psi: ti.template(),
        ctr_T: ti.template(),
        mac_p2g_weight_x: ti.template(),
        mac_p2g_weight_y: ti.template(),
        N: int,
    ):
        """
        u_hat[0](interp at psi[N]) = T[N]^T * u0[0](interp at psi[0])
        u_hat[1](interp at phi[0]) = F[0]^T * u_hat[0](interp at phi[N])
        u_hat[2] = 0.5*(u_hat[1] - u0[0])
        u1[N+1](interp at psi[N]) = u_hat[0] - T[N]^T * u_hat[2](interp at psi[0])
        clamp(u[N+1], val_min, val_max) and stablize.
        """
        # Step 1: u_hat[0](interp at psi[N]) = T[N]^T * u0[0](interp at psi[0]), accumulate on p2g_w[0]
        for i, j in ti.ndrange(ctr_psi.shape[1], ctr_psi.shape[2]):
            m_in, grad_m_in = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, ctr_psi[0, i, j], 0)

            # update impulse
            m = ctr_T[N, i, j].transpose() @ m_in
            grad_m = ctr_T[N, i, j].transpose() @ (grad_m_in @ ctr_T[N, i, j])

            # self.grid_intp.interp_mac_P2G2D(u_x_hat, ctr_psi[N, i, j], m, grad_m, mac_p2g_weight_x, 0, 0, 0.0, 0.5, 0)
            # self.grid_intp.interp_mac_P2G2D(u_y_hat, ctr_psi[N, i, j], m, grad_m, mac_p2g_weight_y, 0, 0, 0.5, 0.0, 1)

            # ? no BFECC
            self.grid_intp.interp_mac_P2G2D(u_x1, ctr_psi[N, i, j], m, grad_m, mac_p2g_weight_x, N + 1, 0, 0.0, 0.5, 0)
            self.grid_intp.interp_mac_P2G2D(u_y1, ctr_psi[N, i, j], m, grad_m, mac_p2g_weight_y, N + 1, 0, 0.5, 0.0, 1)

        for i, j in ti.ndrange(u_x_hat.shape[1], u_x_hat.shape[2]):
            if mac_p2g_weight_x[0, i, j] > 0:
                # u_x_hat[0, i, j] /= ti.max(mac_p2g_weight_x[0, i, j], 1.0)
                u_x1[N + 1, i, j] /= ti.max(mac_p2g_weight_x[0, i, j], 1.0)  # ? debug: directly write to u1
        for i, j in ti.ndrange(u_y_hat.shape[1], u_y_hat.shape[2]):
            if mac_p2g_weight_y[0, i, j] > 0:
                # u_y_hat[0, i, j] /= ti.max(mac_p2g_weight_y[0, i, j], 1.0)
                u_y1[N + 1, i, j] /= ti.max(mac_p2g_weight_y[0, i, j], 1.0)  # ? debug: directly write to u1

        # # Step 2: u_hat[1](interp at phi[0]) = F[0]^T * u_hat[0](interp at phi[N]), accumulate on p2g_w[1]
        # for i, j in ti.ndrange(ctr_psi.shape[1], ctr_psi.shape[2]):
        #     m_in, grad_m_in = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, ctr_phi[N, i, j], 0)

        #     # update impulse
        #     m = ctr_F[0, i, j].transpose() @ m_in
        #     grad_m = ctr_F[0, i, j].transpose() @ (grad_m_in @ ctr_F[0, i, j])

        #     self.grid_intp.interp_mac_P2G2D(u_x_hat, ctr_phi[0, i, j], m, grad_m, mac_p2g_weight_x, 1, 1, 0.0, 0.5, 0)
        #     self.grid_intp.interp_mac_P2G2D(u_y_hat, ctr_phi[0, i, j], m, grad_m, mac_p2g_weight_y, 1, 1, 0.5, 0.0, 1)

        # for i, j in ti.ndrange(u_x_hat.shape[1], u_x_hat.shape[2]):
        #     if mac_p2g_weight_x[1, i, j] > 0:
        #         u_x_hat[1, i, j] /= ti.max(mac_p2g_weight_x[1, i, j], 1.0)
        # for i, j in ti.ndrange(u_y_hat.shape[1], u_y_hat.shape[2]):
        #     if mac_p2g_weight_y[1, i, j] > 0:
        #         u_y_hat[1, i, j] /= ti.max(mac_p2g_weight_y[1, i, j], 1.0)

        # # Step 3: u_hat[2] = 0.5*(u_hat[1] - u0[0])
        # for i, j in ti.ndrange(u_x0.shape[1], u_x0.shape[2]):
        #     u_x_hat[2, i, j] = 0.5 * (u_x_hat[1, i, j] - u_x0[0, i, j])
        # for i, j in ti.ndrange(u_y0.shape[1], u_y0.shape[2]):
        #     u_y_hat[2, i, j] = 0.5 * (u_y_hat[1, i, j] - u_y0[0, i, j])

        # # Step 4: u1[N+1](interp at psi[N]) = u_hat[0] - T[N]^T * u_hat[2](interp at psi[0]), accumulate on p2g_w[2]
        # for i, j in ti.ndrange(ctr_psi.shape[1], ctr_psi.shape[2]):
        #     m_in, grad_m_in = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, ctr_psi[0, i, j], 2)

        #     # update impulse
        #     m = ctr_T[N, i, j].transpose() @ m_in
        #     grad_m = ctr_T[N, i, j].transpose() @ grad_m_in @ ctr_T[N, i, j]

        #     self.grid_intp.interp_mac_P2G2D(u_x1, ctr_psi[N, i, j], m, grad_m, mac_p2g_weight_x, N + 1, 2, 0.0, 0.5, 0)
        #     self.grid_intp.interp_mac_P2G2D(u_y1, ctr_psi[N, i, j], m, grad_m, mac_p2g_weight_y, N + 1, 2, 0.5, 0.0, 1)

        # for i, j in ti.ndrange(u_x_hat.shape[1], u_x_hat.shape[2]):
        #     if mac_p2g_weight_x[2, i, j] > 0:
        #         u_x1[N + 1, i, j] /= ti.max(mac_p2g_weight_x[2, i, j], 1.0)
        # for i, j in ti.ndrange(u_y_hat.shape[1], u_y_hat.shape[2]):
        #     if mac_p2g_weight_y[2, i, j] > 0:
        #         u_y1[N + 1, i, j] /= ti.max(mac_p2g_weight_y[2, i, j], 1.0)

        # for i, j in ti.ndrange(u_x_hat.shape[1], u_x_hat.shape[2]):
        #     u_x1[N + 1, i, j] = u_x_hat[0, i, j] - u_x1[N + 1, i, j]
        # for i, j in ti.ndrange(u_y_hat.shape[1], u_y_hat.shape[2]):
        #     u_y1[N + 1, i, j] = u_y_hat[0, i, j] - u_y1[N + 1, i, j]

    @ti.kernel
    def BFECC_stablize2D(self, u_x1: ti.template(), u_y1: ti.template(), tU: int):
        # Step 5: clamp(u1[N+1], val_min, val_max)
        for i, j in ti.ndrange(u_x1.shape[1], u_x1.shape[2]):
            u_x1[tU, i, j] = clamp(u_x1[tU, i, j], -1, 1)
        for i, j in ti.ndrange(u_y1.shape[1], u_y1.shape[2]):
            u_y1[tU, i, j] = clamp(u_y1[tU, i, j], -1, 1)

        # ! TRICK: AIR boundary set to zero
        for i in range(self.res[1] + 1):
            u_x1[tU, self.res[0] - 2, i] = u_x1[tU, self.res[0] - 3, i]
            u_y1[tU, self.res[0] - 1, i] = u_y1[tU, self.res[0] - 2, i]

        for i in range(self.res[1]):
            u_x1[tU, self.res[0] - 1, i] = 0.0
            u_x1[tU, self.res[0], i] = 0.0

    # Scalar interpolation
    @ti.kernel
    def advect_scalar2D(
        self,
        scalar_field: ti.template(),
        scalar_X: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        dt: float,
        tU: int,
        tS: int,
    ):
        # horizontal velocity
        for i, j in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2]):
            neg_dt = -1 * dt  # travel back in time
            # first
            u1, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                scalar_X[i, j],
                tU,
            )
            # prepare second
            psi_x1 = scalar_X[i, j] + 0.5 * neg_dt * u1  # advance 0.5 steps
            # second
            u2, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x1,
                tU,
            )
            # prepare third
            psi_x2 = scalar_X[i, j] + 0.5 * neg_dt * u2  # advance 0.5 again
            # third
            u3, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x2,
                tU,
            )
            # prepare fourth
            psi_x3 = scalar_X[i, j] + 1.0 * neg_dt * u3
            # fourth
            u4, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x3,
                tU,
            )

            # final advance
            psi_c = scalar_X[i, j] + neg_dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
            scalar_field[tS + 1, i, j] = self.grid_intp.interp_ctr2D(scalar_field, psi_c, i, j, tS, BL_x=0.5, BL_y=0.5)

    @ti.kernel
    def advect_scalar_BFECC2D(
        self,
        scalar_field: ti.template(),
        scalar_field_forward: ti.template(),
        scalar_field_backward: ti.template(),
        scalar_field_correction: ti.template(),
        scalar_X: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        dt: float,
        tU: int,
        tS: int,
    ):
        """
        Sf[tS] <- S[tS]
        Sb[tS] <- Sf[tS]
        Sc[t1] <- 0.5 * (S[tS] - Sb[tS])
        S[tS+1] <- Sf[tS] + Sc[tS]
        """
        for i, j in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2]):
            neg_dt = -1 * dt  # travel back in time
            # first
            u1, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                scalar_X[i, j],
                tU,
            )
            # prepare second
            psi_x1 = scalar_X[i, j] + 0.5 * neg_dt * u1  # advance 0.5 steps
            # second
            u2, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x1,
                tU,
            )
            # prepare third
            psi_x2 = scalar_X[i, j] + 0.5 * neg_dt * u2  # advance 0.5 again
            # third
            u3, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x2,
                tU,
            )
            # prepare fourth
            psi_x3 = scalar_X[i, j] + 1.0 * neg_dt * u3
            # fourth
            u4, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x3,
                tU,
            )

            # final advance
            psi_c = scalar_X[i, j] + neg_dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
            scalar_field_forward[tS, i, j] = self.grid_intp.interp_ctr2D(scalar_field, psi_c, i, j, tS, BL_x=0.5, BL_y=0.5)

        for i, j in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2]):
            # first
            u1, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                scalar_X[i, j],
                tU,
            )
            # prepare second
            psi_x1 = scalar_X[i, j] + 0.5 * dt * u1  # advance 0.5 steps
            # second
            u2, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x1,
                tU,
            )
            # prepare third
            psi_x2 = scalar_X[i, j] + 0.5 * dt * u2  # advance 0.5 again
            # third
            u3, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x2,
                tU,
            )
            # prepare fourth
            psi_x3 = scalar_X[i, j] + 1.0 * dt * u3
            # fourth
            u4, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x3,
                tU,
            )

            # final advance
            psi_c = scalar_X[i, j] + dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
            scalar_field_backward[tS, i, j] = self.grid_intp.interp_ctr2D(scalar_field_forward, psi_c, i, j, tS, BL_x=0.5, BL_y=0.5)

        for i, j in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2]):
            scalar_field_correction[tS, i, j] = scalar_field[tS, i, j] + 0.5 * (scalar_field[tS, i, j] - scalar_field_backward[tS, i, j])

        for i, j in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2]):
            neg_dt = -1 * dt  # travel back in time
            # first
            u1, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                scalar_X[i, j],
                tU,
            )
            # prepare second
            psi_x1 = scalar_X[i, j] + 0.5 * neg_dt * u1  # advance 0.5 steps
            # second
            u2, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x1,
                tU,
            )
            # prepare third
            psi_x2 = scalar_X[i, j] + 0.5 * neg_dt * u2  # advance 0.5 again
            # third
            u3, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x2,
                tU,
            )
            # prepare fourth
            psi_x3 = scalar_X[i, j] + 1.0 * neg_dt * u3
            # fourth
            u4, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x3,
                tU,
            )

            # final advance
            psi_c = scalar_X[i, j] + neg_dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
            scalar_out = self.grid_intp.interp_ctr2D(scalar_field_correction, psi_c, i, j, tS, BL_x=0.5, BL_y=0.5)
            scalar_field[tS + 1, i, j] = ti.Vector([clamp(scalar_out[0], 0.0, 1.0), clamp(scalar_out[1], 0.0, 1.0), clamp(scalar_out[2], 0.0, 1.0)])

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
    def advection(self, dt: float, tU: int):
        """
        Advect mac_uprime t-0.5 -> mac_u t+0.5, Poisson solve to get mac_uprime t+0.5
        step 0, 1: uniform RK4 advection
        step 2~n-1: Leapfrog RK4 advection
        """
        # 2~n-1 steps, apply Leapfrog RK4 advection
        # mac_uprime tU -> mac_u tU+1, apply Leapfrog RK4 advection
        self.RK4_advect2D(
            self.pfm_grid.mac_u.data[0],
            self.pfm_grid.mac_u.data[1],
            self.pfm_grid.mac_uprime.data[0],
            self.pfm_grid.mac_uprime.data[1],
            self.pfm_grid.mac_X0.data[0],
            self.pfm_grid.mac_X0.data[1],
            self.pfm_grid.mac_T0.data[0],
            self.pfm_grid.mac_T0.data[1],
            dt=2 * dt if tU >= 2 else 0.5 * dt * (tU + 1),  # * dt/2 for i=0, dt for i=1
            tU_in=tU - 1 if tU >= 2 else tU,  # * 0/1 uniform RK4, 2~n-1 Leapfrog RK4
            tU_mid=tU,
            tU_out=tU + 1,
        )

        # Poisson solve to get mac_uprime tU+1
        copy2D_with_time(self.pfm_grid.mac_u.data[0], self.pfm_grid.mac_uprime.data[0], tU + 1, tU + 1)
        copy2D_with_time(self.pfm_grid.mac_u.data[1], self.pfm_grid.mac_uprime.data[1], tU + 1, tU + 1)
        self.solver.Poisson(
            self.pfm_grid.mac_uprime,
            self.pfm_grid.mac_p,
            t=tU + 1,
        )

        # ? debug: advect smoke
        self.advect_scalar_BFECC2D(
            self.pfm_grid.grid_c,
            self.pfm_grid.grid_c_forward,
            self.pfm_grid.grid_c_backward,
            self.pfm_grid.grid_c_correction,
            self.pfm_grid.ctr_X0,
            self.pfm_grid.mac_uprime.data[0],
            self.pfm_grid.mac_uprime.data[1],
            dt=dt if tU >= 1 else 0.5 * dt,  # * dt/2 for i=0, dt for i=1
            tU=tU + 1,
            tS=tU,
        )
        self.apply_smoke_boundary2D(
            self.pfm_grid.grid_c,
            self.level_set.cell_type[0],
            value=ti.Vector([1.0, 1.0, 1.0]),
            tU=tU + 1,
        )

        # ? debug: smoke source
        # init_func.square_func_with_time(
        #     qf=self.pfm_grid.grid_c,
        #     pf=self.pfm_grid.ctr_X0,
        #     col=ti.Vector([0.5, 0.0, 0.0]),
        #     center=ti.Vector([0.05, 0.25]),
        #     size=ti.Vector([0.1, 0.5]),
        #     time_step=tU + 1,
        # )  # 4*1
        # init_func.square_func_with_time(
        #     qf=self.pfm_grid.grid_c,
        #     pf=self.pfm_grid.ctr_X0,
        #     col=ti.Vector([0.0, 0.5, 0.0]),
        #     center=ti.Vector([0.05, 0.75]),
        #     size=ti.Vector([0.1, 0.5]),
        #     time_step=tU + 1,
        # )

    # * MAIN FUNCTION: March Flowmap
    def march_flowmap(self, dt: float, N: int):
        """
        March mac_phi, mac_F.
        March mac_psi, mac_T.
        """
        for i in range(0, N, 1):
            # mac_phi, mac_F i -> mac_phi, mac_F i+1
            self.RK4_grid2D(
                self.pfm_grid.mac_phi.data[0],
                self.pfm_grid.mac_phi.data[1],
                self.pfm_grid.mac_F.data[0],
                self.pfm_grid.mac_F.data[1],
                self.pfm_grid.mac_uprime.data[0],
                self.pfm_grid.mac_uprime.data[1],
                dt=-dt,  # negative dt for mac_phi, mac_F
                tU_in=i,
                tU_out=i + 1,
                tU_mid=i + 1,  # mac_uprime(tU+1)
            )

        for i in range(N - 1, -1, -1):
            # mac_psi, mac_T i+1 -> mac_psi, mac_T i
            self.RK4_grid2D(
                self.pfm_grid.mac_psi.data[0],
                self.pfm_grid.mac_psi.data[1],
                self.pfm_grid.mac_T.data[0],
                self.pfm_grid.mac_T.data[1],
                self.pfm_grid.mac_uprime.data[0],
                self.pfm_grid.mac_uprime.data[1],
                dt=dt,  # positive dt for backtrace
                tU_in=i + 1,
                tU_out=i,
                tU_mid=i + 1,  # mac_uprime(tU+1)
            )

        # ! Forward version, Lagrangian
        # for i in range(0, N, 1):
        #     # ctr_psi, ctr_T i -> ctr_psi, ctr_T i+1
        #     # self.RK4_grid2D(
        #     self.RK4_particle2D(
        #         self.pfm_grid.ctr_psi,
        #         self.pfm_grid.ctr_T,
        #         self.pfm_grid.mac_uprime.data[0],
        #         self.pfm_grid.mac_uprime.data[1],
        #         dt=dt,  # positive dt for backtrace
        #         tP_in=i,
        #         tP_out=i + 1,
        #         tU=i + 1,  # mac_uprime(tU+1)
        #     )

        # for i in range(N - 1, -1, -1):
        #     # ctr_phi, ctr_F i+1 -> ctr_phi, ctr_F i
        #     # self.RK4_grid2D(
        #     self.RK4_particle2D(
        #         self.pfm_grid.ctr_phi,
        #         self.pfm_grid.ctr_F,
        #         self.pfm_grid.mac_uprime.data[0],
        #         self.pfm_grid.mac_uprime.data[1],
        #         dt=-dt,  # negative dt for mac_phi, mac_F
        #         tP_in=i + 1,
        #         tP_out=i,
        #         tU=i + 1,  # mac_uprime(tU+1)
        #     )

    # * MAIN FUNCTION: BFECC error correction
    def BFECC(self, dt: float, N: int):
        """
        BFECC error correction to get mac_u N+1
        Poisson solve to get mac_uprime N+1
        """
        # BFECC to get mac_u N+
        self.BFECC2D(
            self.pfm_grid.mac_u.data[0],
            self.pfm_grid.mac_u.data[1],
            self.pfm_grid.mac_uprime.data[0],
            self.pfm_grid.mac_uprime.data[1],
            self.pfm_grid.mac_u_hat.data[0],
            self.pfm_grid.mac_u_hat.data[1],
            self.pfm_grid.mac_phi.data[0],
            self.pfm_grid.mac_phi.data[1],
            self.pfm_grid.mac_F.data[0],
            self.pfm_grid.mac_F.data[1],
            self.pfm_grid.mac_psi.data[0],
            self.pfm_grid.mac_psi.data[1],
            self.pfm_grid.mac_T.data[0],
            self.pfm_grid.mac_T.data[1],
            N,
        )
        # ! Forward version, Lagrangian
        # self.BFECC_foward2D(
        #     self.pfm_grid.mac_u.data[0],
        #     self.pfm_grid.mac_u.data[1],
        #     self.pfm_grid.mac_uprime.data[0],
        #     self.pfm_grid.mac_uprime.data[1],
        #     self.pfm_grid.mac_u_hat.data[0],
        #     self.pfm_grid.mac_u_hat.data[1],
        #     self.pfm_grid.ctr_phi,
        #     self.pfm_grid.ctr_F,
        #     self.pfm_grid.ctr_psi,
        #     self.pfm_grid.ctr_T,
        #     self.pfm_grid.mac_p2g_weight.data[0],
        #     self.pfm_grid.mac_p2g_weight.data[1],
        #     N,
        # )
        self.BFECC_stablize2D(
            self.pfm_grid.mac_u.data[0],
            self.pfm_grid.mac_u.data[1],
            N + 1,
        )

        # Poisson solve to get mac_uprime N+1
        copy2D_with_time(self.pfm_grid.mac_u.data[0], self.pfm_grid.mac_uprime.data[0], N + 1, N + 1)
        copy2D_with_time(self.pfm_grid.mac_u.data[1], self.pfm_grid.mac_uprime.data[1], N + 1, N + 1)
        self.solver.Poisson(
            self.pfm_grid.mac_uprime,
            self.pfm_grid.mac_p,
            t=N + 1,
        )

        # ? debug: advect smoke
        self.advect_scalar_BFECC2D(
            self.pfm_grid.grid_c,
            self.pfm_grid.grid_c_forward,
            self.pfm_grid.grid_c_backward,
            self.pfm_grid.grid_c_correction,
            self.pfm_grid.ctr_X0,
            self.pfm_grid.mac_uprime.data[0],
            self.pfm_grid.mac_uprime.data[1],
            dt=0.5 * dt,
            tU=N + 1,
            tS=N,
        )
        self.apply_smoke_boundary2D(
            self.pfm_grid.grid_c,
            self.level_set.cell_type[0],
            value=ti.Vector([1.0, 1.0, 1.0]),
            tU=N + 1,
        )

        # ? debug: smoke source
        # init_func.square_func_with_time(
        #     qf=self.pfm_grid.grid_c,
        #     pf=self.pfm_grid.ctr_X0,
        #     col=ti.Vector([0.5, 0.0, 0.0]),
        #     center=ti.Vector([0.05, 0.25]),
        #     size=ti.Vector([0.1, 0.5]),
        #     time_step=N + 1,
        # )  # 4*1
        # init_func.square_func_with_time(
        #     qf=self.pfm_grid.grid_c,
        #     pf=self.pfm_grid.ctr_X0,
        #     col=ti.Vector([0.0, 0.5, 0.0]),
        #     center=ti.Vector([0.05, 0.75]),
        #     size=ti.Vector([0.1, 0.5]),
        #     time_step=N + 1,
        # )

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
        # ? Clear
        # self.pfm_grid.mac_u.data[0].fill(0.0)
        # self.pfm_grid.mac_u.data[1].fill(0.0)
        # self.pfm_grid.mac_uprime.data[0].fill(0.0)
        # self.pfm_grid.mac_uprime.data[1].fill(0.0)
        # self.pfm_grid.mac_u_hat.data[0].fill(0.0)
        # self.pfm_grid.mac_u_hat.data[1].fill(0.0)
        # self.pfm_grid.mac_p2g_weight.data[0].fill(0.0)
        # self.pfm_grid.mac_p2g_weight.data[1].fill(0.0)

        copy2D_with_time(self.pfm_grid.mac_uprime_ckpt.data[0], self.pfm_grid.mac_uprime.data[0], tC, tU)
        copy2D_with_time(self.pfm_grid.mac_uprime_ckpt.data[1], self.pfm_grid.mac_uprime.data[1], tC, tU)

        # ? Smoke
        copy2D_with_time(self.pfm_grid.grid_c_ckpt, self.pfm_grid.grid_c, tC, tU)

    ########################################################
    ################## BACKWARD VERSION ####################
    ########################################################

    # * MAIN FUNCTION: Advection
    def advection_grad(self, dt: float, tU: int):
        # ? debug: advect smoke
        self.apply_smoke_boundary2D.grad(
            self.pfm_grid.grid_c,
            self.level_set.cell_type[0],
            value=ti.Vector([1.0, 1.0, 1.0]),
            tU=tU + 1,
        )
        self.advect_scalar_BFECC2D.grad(
            self.pfm_grid.grid_c,
            self.pfm_grid.grid_c_forward,
            self.pfm_grid.grid_c_backward,
            self.pfm_grid.grid_c_correction,
            self.pfm_grid.ctr_X0,
            self.pfm_grid.mac_uprime.data[0],
            self.pfm_grid.mac_uprime.data[1],
            dt=dt if tU >= 1 else 0.5 * dt,  # * dt/2 for i=0, dt for i=1
            tU=tU + 1,
            tS=tU,
        )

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
        self.RK4_advect2D_adjoint(
            self.pfm_grid.mac_u.data[0],
            self.pfm_grid.mac_u.data[1],
            self.pfm_grid.mac_uprime.data[0],
            self.pfm_grid.mac_uprime.data[1],
            self.pfm_grid.mac_X0.data[0],
            self.pfm_grid.mac_X0.data[1],
            self.pfm_grid.mac_T0.data[0],
            self.pfm_grid.mac_T0.data[1],
            dt=2 * dt if tU >= 2 else 0.5 * dt * (tU + 1),  # * dt/2 for i=0, dt for i=1
            tU_in=tU - 1 if tU >= 2 else tU,  # * 0/1 uniform RK4, 2~n-1 Leapfrog RK4
            tU_mid=tU,
            tU_out=tU + 1,
        )
        # end_time = time.time()
        # self.time_list["Grid RK4"].append(end_time - start_time)

    # * MAIN FUNCTION: March Flowmap
    def march_flowmap_grad(self, dt: float, N: int):
        for i in range(N - 1, -1, -1):
            # mac_phi, mac_F i+1 -> mac_phi, mac_F i
            self.RK4_grid2D_adjoint(
                self.pfm_grid.mac_phi.data[0],
                self.pfm_grid.mac_phi.data[1],
                self.pfm_grid.mac_F.data[0],
                self.pfm_grid.mac_F.data[1],
                self.pfm_grid.mac_uprime.data[0],
                self.pfm_grid.mac_uprime.data[1],
                dt=-dt,  # negative dt for mac_phi, mac_F
                tU_in=i,
                tU_out=i + 1,
                tU_mid=i + 1,  # mac_uprime(tU+1)
            )

        for i in range(0, N, 1):
            # mac_psi, mac_T i -> mac_psi, mac_T i+1
            self.RK4_grid2D_adjoint(
                self.pfm_grid.mac_psi.data[0],
                self.pfm_grid.mac_psi.data[1],
                self.pfm_grid.mac_T.data[0],
                self.pfm_grid.mac_T.data[1],
                self.pfm_grid.mac_uprime.data[0],
                self.pfm_grid.mac_uprime.data[1],
                dt=dt,  # positive dt for backtrace
                tU_in=i + 1,
                tU_out=i,
                tU_mid=i + 1,  # mac_uprime(tU+1)
            )

    # * MAIN FUNCTION: BFECC error correction
    def BFECC_grad(self, dt: float, N: int):
        # ? debug: advect smoke
        self.apply_smoke_boundary2D.grad(
            self.pfm_grid.grid_c,
            self.level_set.cell_type[0],
            value=ti.Vector([1.0, 1.0, 1.0]),
            tU=N + 1,
        )
        self.advect_scalar_BFECC2D.grad(
            self.pfm_grid.grid_c,
            self.pfm_grid.grid_c_forward,
            self.pfm_grid.grid_c_backward,
            self.pfm_grid.grid_c_correction,
            self.pfm_grid.ctr_X0,
            self.pfm_grid.mac_uprime.data[0],
            self.pfm_grid.mac_uprime.data[1],
            dt=0.5 * dt,
            tU=N + 1,
            tS=N,
        )

        # mac_uprime.grad N+1 -> mac_uprime.grad N
        self.solver_adjoint.Poisson_adjoint(
            self.pfm_grid.mac_uprime,
            self.pfm_grid.mac_u,
            self.pfm_grid.mac_p,
            t=N + 1,
            use_update_alpha=True,  # TODO: whether update alpha?
        )

        # BFECC backtrace
        self.BFECC2D.grad(
            self.pfm_grid.mac_u.data[0],
            self.pfm_grid.mac_u.data[1],
            self.pfm_grid.mac_uprime.data[0],
            self.pfm_grid.mac_uprime.data[1],
            self.pfm_grid.mac_u_hat.data[0],
            self.pfm_grid.mac_u_hat.data[1],
            self.pfm_grid.mac_phi.data[0],
            self.pfm_grid.mac_phi.data[1],
            self.pfm_grid.mac_F.data[0],
            self.pfm_grid.mac_F.data[1],
            self.pfm_grid.mac_psi.data[0],
            self.pfm_grid.mac_psi.data[1],
            self.pfm_grid.mac_T.data[0],
            self.pfm_grid.mac_T.data[1],
            N,
        )

    # ! SPECIAL FUNCTIONS
    def Overload_grad(self, dt: float, N: int):
        truncated_num = N // 2 + 1

        # ? debug: smoke advection
        for idx in range(N - 1, -1, -1):
            self.apply_smoke_boundary2D.grad(
                self.pfm_grid.grid_c,
                self.level_set.cell_type[0],
                value=ti.Vector([1.0, 1.0, 1.0]),
                tU=idx + 1,
            )
            if idx + 1 == truncated_num:
                self.advect_scalar_BFECC2D.grad(
                    self.pfm_grid.grid_c,
                    self.pfm_grid.grid_c_forward,
                    self.pfm_grid.grid_c_backward,
                    self.pfm_grid.grid_c_correction,
                    self.pfm_grid.ctr_X0,
                    self.pfm_grid.mac_uprime.data[0],
                    self.pfm_grid.mac_uprime.data[1],
                    dt=dt if idx >= 1 else 0.5 * dt,  # * dt/2 for i=0/N, dt for 1~N-1
                    tU=idx + 1,
                    tS=idx,
                )
            else:
                copy2D_with_time(self.pfm_grid.mac_uprime.data[0], self.pfm_grid.mac_u_constant.data[0], idx + 1, 0)
                copy2D_with_time(self.pfm_grid.mac_uprime.data[1], self.pfm_grid.mac_u_constant.data[1], idx + 1, 0)
                self.advect_scalar_BFECC2D.grad(
                    self.pfm_grid.grid_c,
                    self.pfm_grid.grid_c_forward,
                    self.pfm_grid.grid_c_backward,
                    self.pfm_grid.grid_c_correction,
                    self.pfm_grid.ctr_X0,
                    self.pfm_grid.mac_u_constant.data[0],
                    self.pfm_grid.mac_u_constant.data[1],
                    dt=dt if idx >= 1 else 0.5 * dt,  # * dt/2 for i=0/N, dt for 1~N-1
                    tU=0,
                    tS=idx,
                )

        # * mac_phi, mac_F advect gradient
        # (tU_in, tU_out, tU_mid, dt)
        idx_list_phiF = [(0, N, truncated_num, -N)]
        # idx_list_phiF = [(i, i + 1, i + 1, -1) for i in range(N - 1, -1, -1)]
        for idx in idx_list_phiF:
            self.RK4_grid2D_adjoint(
                self.pfm_grid.mac_phi.data[0],
                self.pfm_grid.mac_phi.data[1],
                self.pfm_grid.mac_F.data[0],
                self.pfm_grid.mac_F.data[1],
                self.pfm_grid.mac_uprime.data[0],
                self.pfm_grid.mac_uprime.data[1],
                dt * idx[3],
                tU_in=idx[0],
                tU_out=idx[1],
                tU_mid=idx[2],
            )

        # * mac_psi, mac_T advect gradient
        # (tU_in, tU_out, tU_mid, dt)
        idx_list_psiT = [(N, 0, truncated_num, N)]
        # idx_list_psiT = [(i + 1, i, i + 1, 1) for i in range(0, N, 1)]
        for idx in idx_list_psiT:
            self.RK4_grid2D_adjoint(
                self.pfm_grid.mac_psi.data[0],
                self.pfm_grid.mac_psi.data[1],
                self.pfm_grid.mac_T.data[0],
                self.pfm_grid.mac_T.data[1],
                self.pfm_grid.mac_uprime.data[0],
                self.pfm_grid.mac_uprime.data[1],
                dt * idx[3],
                tU_in=idx[0],
                tU_out=idx[1],
                tU_mid=idx[2],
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
        self.pfm_grid.mac_u_hat.data[0].grad.fill(0.0)
        self.pfm_grid.mac_u_hat.data[1].grad.fill(0.0)
        self.pfm_grid.mac_psi.data[0].grad.fill(0.0)
        self.pfm_grid.mac_psi.data[1].grad.fill(0.0)
        self.pfm_grid.mac_T.data[0].grad.fill(0.0)
        self.pfm_grid.mac_T.data[1].grad.fill(0.0)
        self.pfm_grid.mac_phi.data[0].grad.fill(0.0)
        self.pfm_grid.mac_phi.data[1].grad.fill(0.0)
        self.pfm_grid.mac_F.data[0].grad.fill(0.0)
        self.pfm_grid.mac_F.data[1].grad.fill(0.0)

        # ? smoke
        self.pfm_grid.grid_c.grad.fill(0.0)
        self.pfm_grid.grid_c_forward.grad.fill(0.0)
        self.pfm_grid.grid_c_backward.grad.fill(0.0)
        self.pfm_grid.grid_c_correction.grad.fill(0.0)

    def clear_global_grad(self):
        # grid
        self.pfm_grid.mac_uprime.data[0].grad.fill(0.0)
        self.pfm_grid.mac_uprime.data[1].grad.fill(0.0)
        self.pfm_grid.mac_u.data[0].grad.fill(0.0)
        self.pfm_grid.mac_u.data[1].grad.fill(0.0)
        self.pfm_grid.mac_u_hat.data[0].grad.fill(0.0)
        self.pfm_grid.mac_u_hat.data[1].grad.fill(0.0)
        self.pfm_grid.mac_psi.data[0].grad.fill(0.0)
        self.pfm_grid.mac_psi.data[1].grad.fill(0.0)
        self.pfm_grid.mac_T.data[0].grad.fill(0.0)
        self.pfm_grid.mac_T.data[1].grad.fill(0.0)
        self.pfm_grid.mac_phi.data[0].grad.fill(0.0)
        self.pfm_grid.mac_phi.data[1].grad.fill(0.0)
        self.pfm_grid.mac_F.data[0].grad.fill(0.0)
        self.pfm_grid.mac_F.data[1].grad.fill(0.0)
        self.pfm_grid.grid_u.grad.fill(0.0)
        self.pfm_grid.grid_w.grad.fill(0.0)

        # levelset
        self.level_set.clear_grad()

        # wind
        self.pfm_wind.clear_grad()

        # ? smoke
        self.pfm_grid.grid_c.grad.fill(0.0)
        self.pfm_grid.grid_c_forward.grad.fill(0.0)
        self.pfm_grid.grid_c_backward.grad.fill(0.0)
        self.pfm_grid.grid_c_correction.grad.fill(0.0)
        self.pfm_grid.grid_c_ckpt.grad.fill(0.0)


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
