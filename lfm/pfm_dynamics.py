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

        # * Time List and Memory Dict
        self.time_list = {
            # forward
            "Forward": [],
            "Advection": [],
            "Pressure": [],
            "Flowmap": [],
            "BFECC": [],
            "Smoke": [],
            # recover
            "Recover": [],
            "Pressure Recover": [],
            # backward
            "Backward": [],
            "Advection Adjoint": [],
            "Pressure Adjoint": [],
            "Flowmap Adjoint": [],
            "BFECC Adjoint": [],
            "Smoke Adjoint": [],
        }
        self.mem_dict = {}
        self.mem_dict["Before Init"], _ = print_gpu_memory("Before Init")

        # * Initialize the grid
        # Create grid
        self.pfm_grid = PfmGrid(
            dim=self.dim,
            res=self.res,
            steps_shape=self.steps_shape,
            needs_grad=self.use_gradient_descent,
        )
        self.dx = self.pfm_grid.dx
        self.reset_grid()
        self.mem_dict = self.pfm_grid.mem_info

        # * Define function dimension
        if self.dim == 2:
            self.boundary_types = ti.Matrix([[SOLID, SOLID], [SOLID, SOLID]], ti.i32)  # for wind
            # self.boundary_types = ti.Matrix([[SOLID, AIR], [SOLID, SOLID]], ti.i32)  # for karman
            level_set_cls = NeuralLevelSet2D
            MGPCG_cls = MGPCG_2
            self.calc_max_speed = self.calc_max_speed2D
            self.RK4_grid = self.RK4_grid2D
            self.RK4_grid_adjoint = self.RK4_grid2D_adjoint
            self.RK4_advect = self.RK4_advect2D
            self.RK4_advect_adjoint = self.RK4_advect2D_adjoint
            self.RK2_advect = self.RK2_advect2D
            self.RK2_advect_adjoint = self.RK2_advect2D_adjoint
            self.BFECC_forward = self.BFECC2D
            self.BFECC_adjoint = self.BFECC2D_adjoint
            self.BFECC_stablize = self.BFECC_stablize2D
            self.mark_valid = self.mark_valid2D
            self.diffuse_velocity = self.diffuse_velocity2D
            self.diffuse_velocity_adjoint = self.diffuse_velocity2D_adjoint
            self.copy_with_time = copy2D_with_time
            self.RK2_scalar_BFECC = self.RK2_scalar_BFECC2D
            self.RK2_scalar_BFECC_adjoint = self.RK2_scalar_BFECC2D_adjoint
            self.apply_smoke_boundary = self.apply_smoke_boundary2D

            if self.use_gathering:
                self.BFECC_adjoint = self.BFECC2D_adjoint_reduced
                self.RK4_grid_adjoint = self.RK4_grid2D_adjoint_reduced
                self.RK2_advect_adjoint = self.RK2_advect2D_adjoint_reduced
                self.RK2_scalar_BFECC_adjoint = self.RK2_scalar_BFECC2D_adjoint_reduced

        elif self.dim == 3:
            self.boundary_types = ti.Matrix([[SOLID, SOLID], [SOLID, SOLID], [SOLID, SOLID]], ti.i32)  # for 3D
            # self.boundary_types = ti.Matrix([[SOLID, SOLID], [SOLID, AIR], [SOLID, SOLID]], ti.i32)  # for 3D
            level_set_cls = NeuralLevelSet3D
            MGPCG_cls = MGPCG_3
            self.calc_max_speed = self.calc_max_speed3D
            self.RK4_grid = self.RK4_grid3D
            self.RK4_grid_adjoint = self.RK4_grid3D_adjoint
            self.RK4_advect = self.RK4_advect3D
            self.RK4_advect_adjoint = self.RK4_advect3D_adjoint
            self.RK2_advect = self.RK2_advect3D
            self.RK2_advect_adjoint = self.RK2_advect3D_adjoint
            self.BFECC_forward = self.BFECC3D
            self.BFECC_adjoint = self.BFECC3D_adjoint
            self.BFECC_stablize = self.BFECC_stablize3D
            self.mark_valid = self.mark_valid3D
            self.diffuse_velocity = self.diffuse_velocity3D
            self.diffuse_velocity_adjoint = self.diffuse_velocity3D_adjoint
            self.copy_with_time = copy3D_with_time
            self.RK2_scalar_BFECC = self.RK2_scalar_BFECC3D
            self.RK2_scalar_BFECC_adjoint = self.RK2_scalar_BFECC3D_adjoint
            self.apply_smoke_boundary = self.apply_smoke_boundary3D

            if self.use_gathering:
                self.BFECC_adjoint = self.BFECC3D_adjoint_reduced
                self.RK4_grid_adjoint = self.RK4_grid3D_adjoint_reduced
                self.RK2_advect_adjoint = self.RK2_advect3D_adjoint_reduced
                self.RK2_scalar_BFECC_adjoint = self.RK2_scalar_BFECC3D_adjoint_reduced

        # * Initialize level set
        self.level_set = level_set_cls(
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
            coarse_scale=self.coarse_scale,
            needs_grad=self.use_gradient_descent,
        )

        # * Intialize the auxiliary functions
        # Grid interpolation
        self.grid_intp = GridInterpolator(
            dim=self.dim,
            dx=self.dx,
            c_dx=self.pfm_grid.c_dx,
            mac_alpha=self.level_set.mac_alpha,
            cell_type=self.level_set.cell_type[0],
            use_update_alpha=self.use_update_alpha,
        )

        # Solver setup
        self.solver = MGPCG_cls(
            boundary_types=self.boundary_types,
            mac_types=self.level_set.mac_types,
            mac_alpha=self.level_set.mac_alpha,
            cell_types=self.level_set.cell_type,
            mac_usolid=self.level_set.mac_usolid,
            N=self.res,
            base_level=3,
            use_update_alpha=self.use_update_alpha,
        )

        # CFL related
        self.max_speed = ti.field(float, shape=(self.steps_shape[0],))
        self.curr_dt = ti.field(float, shape=(self.steps_shape[1],))
        self.accumulated_dt = 0.0

        self.mem_dict["After Init"], _ = print_gpu_memory("After Init")

    # Reset the grid field
    def reset_grid(self):
        if self.dim == 2:
            # Initialize ctr_X0, mac_X0, mac_T0
            center_coords_func2D(self.pfm_grid.ctr_X0, self.dx)
            mac_coords_func2D(*self.pfm_grid.mac_X0.data, self.dx)
            reset_mac_identity2D(*self.pfm_grid.mac_T0.data)

            # Initialize mac_phi, mac_F, mac_psi, mac_T
            mac_coords_func2D_with_time(*self.pfm_grid.mac_phi.data, self.dx, 0)
            reset_mac_identity2D_with_time(*self.pfm_grid.mac_F.data, 0)
            mac_coords_func2D_with_time(*self.pfm_grid.mac_psi.data, self.dx, self.N)
            reset_mac_identity2D_with_time(*self.pfm_grid.mac_T.data, self.N)

            # ? debug: smoke
            center_coords_func2D(self.pfm_grid.ctr_c_X0, self.pfm_grid.c_dx)

        elif self.dim == 3:
            # Initialize ctr_X0, mac_X0, mac_T0
            center_coords_func3D(self.pfm_grid.ctr_X0, self.dx)
            mac_coords_func3D(*self.pfm_grid.mac_X0.data, self.dx)
            reset_mac_identity3D(*self.pfm_grid.mac_T0.data)

            # Initialize mac_phi, mac_F, mac_psi, mac_T
            mac_coords_func3D_with_time(*self.pfm_grid.mac_phi.data, self.dx, 0)
            reset_mac_identity3D_with_time(*self.pfm_grid.mac_F.data, 0)
            mac_coords_func3D_with_time(*self.pfm_grid.mac_psi.data, self.dx, self.N)
            reset_mac_identity3D_with_time(*self.pfm_grid.mac_T.data, self.N)

            # ? debug: smoke
            center_coords_func3D(self.pfm_grid.ctr_c_X0, self.pfm_grid.c_dx)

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
        for i, j in ti.ndrange(self.res[0], self.res[1]):
            u = 0.5 * (ux[tU, i, j] + ux[tU, i + 1, j])
            v = 0.5 * (ux[tU, i, j] + uy[tU, i, j + 1])
            speed = ti.sqrt(u**2 + v**2)
            ti.atomic_max(max_speed[tU], speed)

    @ti.kernel
    def calc_max_speed3D(
        self,
        ux: ti.template(),
        uy: ti.template(),
        uz: ti.template(),
        max_speed: ti.template(),
        tU: int,
    ):
        max_speed[tU] = 1.0e-3
        for i, j, k in ti.ndrange(self.res[0], self.res[1], self.res[2]):
            u = 0.5 * (ux[tU, i, j, k] + ux[tU, i + 1, j, k])
            v = 0.5 * (uy[tU, i, j, k] + uy[tU, i, j + 1, k])
            w = 0.5 * (uz[tU, i, j, k] + uz[tU, i, j, k + 1])
            speed = ti.sqrt(u**2 + v**2 + w**2)
            ti.atomic_max(max_speed[tU], speed)

    # RK4 mac grid position and deformation map
    @ti.kernel
    def RK4_grid2D(
        self,
        psi_x: ti.template(),
        T_x: ti.template(),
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

    @ti.kernel
    def RK4_grid2D_adjoint(
        self,
        psi_x: ti.template(),
        T_x: ti.template(),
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
            psi_x3_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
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
            psi_x2_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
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
            psi_x1_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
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
            psi_x0_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
                u1_adj,
                grad_u_at_psi1_adj,
                u_x0,
                u_y0,
                psi_x[tU_in, i, j],
                tU_mid,
            )
            psi_x.grad[tU_in, i, j] += psi_x0_adj
            T_x.grad[tU_in, i, j] += T_x0_adj

    @ti.kernel
    def RK4_grid2D_adjoint_reduced_forward(
        self,
        psi_x: ti.template(),
        T_x: ti.template(),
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
            psi_x3_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
                u4_adj, grad_u_at_psi4_adj, u_x0, u_y0, psi_x3, tU_mid, use_update_alpha=False, use_update_vf=False
            )
            # ? debug: store intermediate adjoints
            for d in ti.static(range(self.dim)):
                self.pfm_grid.interm_interp_adj1[d][i, j] = u4_adj[d]
                self.pfm_grid.interm_partial_adj1[d][i, j] = grad_u_at_psi4_adj[d, :]
            self.pfm_grid.interm_x1[i, j] = psi_x3
            # prepare fourth adjoint
            psi_x.grad[tU_in, i, j] += psi_x3_adj
            T_x.grad[tU_in, i, j] += T_x3_adj
            u3_adj += neg_dt * psi_x3_adj
            dT_x_dt3_adj += neg_dt * T_x3_adj
            # third order adjoint
            T_x2_adj = grad_u_at_psi3.transpose() @ dT_x_dt3_adj
            grad_u_at_psi3_adj = dT_x_dt3_adj.outer_product(T_x2)
            psi_x2_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
                u3_adj, grad_u_at_psi3_adj, u_x0, u_y0, psi_x2, tU_mid, use_update_alpha=False, use_update_vf=False
            )
            # ? debug: store intermediate adjoints
            for d in ti.static(range(self.dim)):
                self.pfm_grid.interm_interp_adj2[d][i, j] = u3_adj[d]
                self.pfm_grid.interm_partial_adj2[d][i, j] = grad_u_at_psi3_adj[d, :]
            self.pfm_grid.interm_x2[i, j] = psi_x2
            # prepare third adjoint
            psi_x.grad[tU_in, i, j] += psi_x2_adj
            T_x.grad[tU_in, i, j] += T_x2_adj
            u2_adj += 0.5 * neg_dt * psi_x2_adj
            dT_x_dt2_adj += 0.5 * neg_dt * T_x2_adj
            # second order adjoint
            T_x1_adj = grad_u_at_psi2.transpose() @ dT_x_dt2_adj
            grad_u_at_psi2_adj = dT_x_dt2_adj.outer_product(T_x1)
            psi_x1_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
                u2_adj, grad_u_at_psi2_adj, u_x0, u_y0, psi_x1, tU_mid, use_update_alpha=False, use_update_vf=False
            )
            # ? debug: store intermediate adjoints
            for d in ti.static(range(self.dim)):
                self.pfm_grid.interm_interp_adj3[d][i, j] = u2_adj[d]
                self.pfm_grid.interm_partial_adj3[d][i, j] = grad_u_at_psi2_adj[d, :]
            self.pfm_grid.interm_x3[i, j] = psi_x1
            # prepare second adjoint
            psi_x.grad[tU_in, i, j] += psi_x1_adj
            T_x.grad[tU_in, i, j] += T_x1_adj
            u1_adj += 0.5 * neg_dt * psi_x1_adj
            dT_x_dt1_adj += 0.5 * neg_dt * T_x1_adj
            # first order adjoint
            T_x0_adj = grad_u_at_psi1.transpose() @ dT_x_dt1_adj
            grad_u_at_psi1_adj = dT_x_dt1_adj.outer_product(T_x[tU_in, i, j])
            psi_x0_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
                u1_adj, grad_u_at_psi1_adj, u_x0, u_y0, psi_x[tU_in, i, j], tU_mid, use_update_alpha=False, use_update_vf=False
            )
            # ? debug: store intermediate adjoints
            for d in ti.static(range(self.dim)):
                self.pfm_grid.interm_interp_adj4[d][i, j] = u1_adj[d]
                self.pfm_grid.interm_partial_adj4[d][i, j] = grad_u_at_psi1_adj[d, :]
            self.pfm_grid.interm_x4[i, j] = psi_x[tU_in, i, j]
            psi_x.grad[tU_in, i, j] += psi_x0_adj
            T_x.grad[tU_in, i, j] += T_x0_adj

    @ti.kernel
    def RK4_grid2D_adjoint_reduced_vf_alpha(
        self,
        u_x0: ti.template(),
        u_y0: ti.template(),
        tU_mid: int,
    ):
        # ? debug: accumulate intermediate adjoints to vf and alpha
        for i, j in ti.ndrange(u_x0.shape[1], u_x0.shape[2]):
            # adj[0] -> vf[0], alpha[0]
            self.grid_intp.interp_macu_2_grad2D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj1[0],
                self.pfm_grid.interm_partial_adj1[0],
                self.pfm_grid.interm_x1,
                ti.Vector([i, j]),
                u_x0,
                self.level_set.mac_alpha[0].data[0],
                time_step=tU_mid,
                BL_x=0.0,
                BL_y=0.5,
            )
            self.grid_intp.interp_macu_2_grad2D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj2[0],
                self.pfm_grid.interm_partial_adj2[0],
                self.pfm_grid.interm_x2,
                ti.Vector([i, j]),
                u_x0,
                self.level_set.mac_alpha[0].data[0],
                time_step=tU_mid,
                BL_x=0.0,
                BL_y=0.5,
            )
            self.grid_intp.interp_macu_2_grad2D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj3[0],
                self.pfm_grid.interm_partial_adj3[0],
                self.pfm_grid.interm_x3,
                ti.Vector([i, j]),
                u_x0,
                self.level_set.mac_alpha[0].data[0],
                time_step=tU_mid,
                BL_x=0.0,
                BL_y=0.5,
            )
            self.grid_intp.interp_macu_2_grad2D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj4[0],
                self.pfm_grid.interm_partial_adj4[0],
                self.pfm_grid.interm_x4,
                ti.Vector([i, j]),
                u_x0,
                self.level_set.mac_alpha[0].data[0],
                time_step=tU_mid,
                BL_x=0.0,
                BL_y=0.5,
            )
        for i, j in ti.ndrange(u_y0.shape[1], u_y0.shape[2]):
            # adj[1] -> vf[1], alpha[1]
            self.grid_intp.interp_macu_2_grad2D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj1[1],
                self.pfm_grid.interm_partial_adj1[1],
                self.pfm_grid.interm_x1,
                ti.Vector([i, j]),
                u_y0,
                self.level_set.mac_alpha[0].data[1],
                time_step=tU_mid,
                BL_x=0.5,
                BL_y=0.0,
            )
            self.grid_intp.interp_macu_2_grad2D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj2[1],
                self.pfm_grid.interm_partial_adj2[1],
                self.pfm_grid.interm_x2,
                ti.Vector([i, j]),
                u_y0,
                self.level_set.mac_alpha[0].data[1],
                time_step=tU_mid,
                BL_x=0.5,
                BL_y=0.0,
            )
            self.grid_intp.interp_macu_2_grad2D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj3[1],
                self.pfm_grid.interm_partial_adj3[1],
                self.pfm_grid.interm_x3,
                ti.Vector([i, j]),
                u_y0,
                self.level_set.mac_alpha[0].data[1],
                time_step=tU_mid,
                BL_x=0.5,
                BL_y=0.0,
            )
            self.grid_intp.interp_macu_2_grad2D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj4[1],
                self.pfm_grid.interm_partial_adj4[1],
                self.pfm_grid.interm_x4,
                ti.Vector([i, j]),
                u_y0,
                self.level_set.mac_alpha[0].data[1],
                time_step=tU_mid,
                BL_x=0.5,
                BL_y=0.0,
            )

    def RK4_grid2D_adjoint_reduced(
        self,
        psi_x: ti.template(),
        T_x: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        dt: float,
        tU_in: int,
        tU_mid: int,
        tU_out: int,
    ):
        for d in ti.static(range(self.dim)):
            self.pfm_grid.interm_interp_adj1[d].fill(0.0)
            self.pfm_grid.interm_partial_adj1[d].fill(0.0)

            self.pfm_grid.interm_interp_adj2[d].fill(0.0)
            self.pfm_grid.interm_partial_adj2[d].fill(0.0)

            self.pfm_grid.interm_interp_adj3[d].fill(0.0)
            self.pfm_grid.interm_partial_adj3[d].fill(0.0)

            self.pfm_grid.interm_interp_adj4[d].fill(0.0)
            self.pfm_grid.interm_partial_adj4[d].fill(0.0)

        self.RK4_grid2D_adjoint_reduced_forward(psi_x, T_x, u_x0, u_y0, dt, tU_in, tU_mid, tU_out)

        self.RK4_grid2D_adjoint_reduced_vf_alpha(u_x0, u_y0, tU_mid)

    @ti.kernel
    def RK4_grid3D(
        self,
        psi_x: ti.template(),
        T_x: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_z0: ti.template(),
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
        for i, j, k in ti.ndrange(psi_x.shape[1], psi_x.shape[2], psi_x.shape[3]):
            neg_dt = -1 * dt  # travel back in time
            # first
            u1, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                u_z0,
                psi_x[tU_in, i, j, k],
                tU_mid,
            )
            dT_x_dt1 = grad_u_at_psi @ T_x[tU_in, i, j, k]  # time derivative of T
            # prepare second
            psi_x1 = psi_x[tU_in, i, j, k] + 0.5 * neg_dt * u1  # advance 0.5 steps
            T_x1 = T_x[tU_in, i, j, k] + 0.5 * neg_dt * dT_x_dt1
            # second
            u2, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                u_z0,
                psi_x1,
                tU_mid,
            )
            dT_x_dt2 = grad_u_at_psi @ T_x1  # time derivative of T
            # prepare third
            psi_x2 = psi_x[tU_in, i, j, k] + 0.5 * neg_dt * u2  # advance 0.5 again
            T_x2 = T_x[tU_in, i, j, k] + 0.5 * neg_dt * dT_x_dt2
            # third
            u3, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                u_z0,
                psi_x2,
                tU_mid,
            )
            dT_x_dt3 = grad_u_at_psi @ T_x2  # time derivative of T
            # prepare fourth
            psi_x3 = psi_x[tU_in, i, j, k] + 1.0 * neg_dt * u3
            T_x3 = T_x[tU_in, i, j, k] + 1.0 * neg_dt * dT_x_dt3  # advance 1.0
            # fourth
            u4, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                u_z0,
                psi_x3,
                tU_mid,
            )
            dT_x_dt4 = grad_u_at_psi @ T_x3  # time derivative of T

            # final advance
            psi_x[tU_out, i, j, k] = psi_x[tU_in, i, j, k] + neg_dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
            T_x[tU_out, i, j, k] = T_x[tU_in, i, j, k] + neg_dt * 1.0 / 6 * (dT_x_dt1 + 2 * dT_x_dt2 + 2 * dT_x_dt3 + dT_x_dt4)  # advance full

    @ti.kernel
    def RK4_grid3D_adjoint(
        self,
        psi_x: ti.template(),
        T_x: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_z0: ti.template(),
        dt: float,
        tU_in: int,
        tU_mid: int,
        tU_out: int,
    ):
        for i, j, k in ti.ndrange(psi_x.shape[1], psi_x.shape[2], psi_x.shape[3]):
            neg_dt = -1 * dt  # travel back in time
            # * Recover intermediate results.
            # first
            u1, grad_u_at_psi1 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                u_z0,
                psi_x[tU_in, i, j, k],
                tU_mid,
            )
            dT_x_dt1 = grad_u_at_psi1 @ T_x[tU_in, i, j, k]  # time derivative of T
            # prepare second
            psi_x1 = psi_x[tU_in, i, j, k] + 0.5 * neg_dt * u1  # advance 0.5 steps
            T_x1 = T_x[tU_in, i, j, k] + 0.5 * neg_dt * dT_x_dt1
            # second
            u2, grad_u_at_psi2 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                u_z0,
                psi_x1,
                tU_mid,
            )
            dT_x_dt2 = grad_u_at_psi2 @ T_x1  # time derivative of T
            # prepare third
            psi_x2 = psi_x[tU_in, i, j, k] + 0.5 * neg_dt * u2  # advance 0.5 again
            T_x2 = T_x[tU_in, i, j, k] + 0.5 * neg_dt * dT_x_dt2
            # third
            u3, grad_u_at_psi3 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                u_z0,
                psi_x2,
                tU_mid,
            )
            dT_x_dt3 = grad_u_at_psi3 @ T_x2  # time derivative of T
            # prepare fourth
            psi_x3 = psi_x[tU_in, i, j, k] + 1.0 * neg_dt * u3
            T_x3 = T_x[tU_in, i, j, k] + 1.0 * neg_dt * dT_x_dt3  # advance 1.0
            # fourth
            u4, grad_u_at_psi4 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                u_z0,
                psi_x3,
                tU_mid,
            )
            dT_x_dt4 = grad_u_at_psi4 @ T_x3  # time derivative of T

            # * Backpropagate the adjoint.
            psi_x_out_adj = psi_x.grad[tU_out, i, j, k]  # adjoint of the output
            T_x_out_adj = T_x.grad[tU_out, i, j, k]  # adjoint of the output
            psi_x.grad[tU_in, i, j, k] += psi_x_out_adj  # accumulate adjoint
            T_x.grad[tU_in, i, j, k] += T_x_out_adj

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
            psi_x3_adj = self.grid_intp.interp_u_MAC_grad_adjoint(u4_adj, grad_u_at_psi4_adj, u_x0, u_y0, u_z0, psi_x3, tU_mid)
            # prepare fourth adjoint
            psi_x.grad[tU_in, i, j, k] += psi_x3_adj
            T_x.grad[tU_in, i, j, k] += T_x3_adj
            u3_adj += neg_dt * psi_x3_adj
            dT_x_dt3_adj += neg_dt * T_x3_adj
            # third order adjoint
            T_x2_adj = grad_u_at_psi3.transpose() @ dT_x_dt3_adj
            grad_u_at_psi3_adj = dT_x_dt3_adj.outer_product(T_x2)
            psi_x2_adj = self.grid_intp.interp_u_MAC_grad_adjoint(u3_adj, grad_u_at_psi3_adj, u_x0, u_y0, u_z0, psi_x2, tU_mid)
            # prepare third adjoint
            psi_x.grad[tU_in, i, j, k] += psi_x2_adj
            T_x.grad[tU_in, i, j, k] += T_x2_adj
            u2_adj += 0.5 * neg_dt * psi_x2_adj
            dT_x_dt2_adj += 0.5 * neg_dt * T_x2_adj
            # second order adjoint
            T_x1_adj = grad_u_at_psi2.transpose() @ dT_x_dt2_adj
            grad_u_at_psi2_adj = dT_x_dt2_adj.outer_product(T_x1)
            psi_x1_adj = self.grid_intp.interp_u_MAC_grad_adjoint(u2_adj, grad_u_at_psi2_adj, u_x0, u_y0, u_z0, psi_x1, tU_mid)
            # prepare second adjoint
            psi_x.grad[tU_in, i, j, k] += psi_x1_adj
            T_x.grad[tU_in, i, j, k] += T_x1_adj
            u1_adj += 0.5 * neg_dt * psi_x1_adj
            dT_x_dt1_adj += 0.5 * neg_dt * T_x1_adj
            # first order adjoint
            T_x0_adj = grad_u_at_psi1.transpose() @ dT_x_dt1_adj
            grad_u_at_psi1_adj = dT_x_dt1_adj.outer_product(T_x[tU_in, i, j, k])
            psi_x0_adj = self.grid_intp.interp_u_MAC_grad_adjoint(u1_adj, grad_u_at_psi1_adj, u_x0, u_y0, u_z0, psi_x[tU_in, i, j, k], tU_mid)
            psi_x.grad[tU_in, i, j, k] += psi_x0_adj
            T_x.grad[tU_in, i, j, k] += T_x0_adj

    @ti.kernel
    def RK4_grid3D_adjoint_reduced_forward(
        self,
        psi_x: ti.template(),
        T_x: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_z0: ti.template(),
        dt: float,
        tU_in: int,
        tU_mid: int,
        tU_out: int,
    ):
        for i, j, k in ti.ndrange(psi_x.shape[1], psi_x.shape[2], psi_x.shape[3]):
            neg_dt = -1 * dt  # travel back in time
            # * Recover intermediate results.
            # first
            u1, grad_u_at_psi1 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                u_z0,
                psi_x[tU_in, i, j, k],
                tU_mid,
            )
            dT_x_dt1 = grad_u_at_psi1 @ T_x[tU_in, i, j, k]  # time derivative of T
            # prepare second
            psi_x1 = psi_x[tU_in, i, j, k] + 0.5 * neg_dt * u1  # advance 0.5 steps
            T_x1 = T_x[tU_in, i, j, k] + 0.5 * neg_dt * dT_x_dt1
            # second
            u2, grad_u_at_psi2 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                u_z0,
                psi_x1,
                tU_mid,
            )
            dT_x_dt2 = grad_u_at_psi2 @ T_x1  # time derivative of T
            # prepare third
            psi_x2 = psi_x[tU_in, i, j, k] + 0.5 * neg_dt * u2  # advance 0.5 again
            T_x2 = T_x[tU_in, i, j, k] + 0.5 * neg_dt * dT_x_dt2
            # third
            u3, grad_u_at_psi3 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                u_z0,
                psi_x2,
                tU_mid,
            )
            dT_x_dt3 = grad_u_at_psi3 @ T_x2  # time derivative of T
            # prepare fourth
            psi_x3 = psi_x[tU_in, i, j, k] + 1.0 * neg_dt * u3
            T_x3 = T_x[tU_in, i, j, k] + 1.0 * neg_dt * dT_x_dt3  # advance 1.0
            # fourth
            u4, grad_u_at_psi4 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                u_z0,
                psi_x3,
                tU_mid,
            )
            dT_x_dt4 = grad_u_at_psi4 @ T_x3  # time derivative of T

            # * Backpropagate the adjoint.
            psi_x_out_adj = psi_x.grad[tU_out, i, j, k]  # adjoint of the output
            T_x_out_adj = T_x.grad[tU_out, i, j, k]  # adjoint of the output
            psi_x.grad[tU_in, i, j, k] += psi_x_out_adj  # accumulate adjoint
            T_x.grad[tU_in, i, j, k] += T_x_out_adj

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
            psi_x3_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
                u4_adj, grad_u_at_psi4_adj, u_x0, u_y0, u_z0, psi_x3, tU_mid, use_update_alpha=False, use_update_vf=False
            )
            # ? debug: store intermediate adjoints
            for d in ti.static(range(self.dim)):
                self.pfm_grid.interm_interp_adj1[d][i, j, k] = u4_adj[d]
                self.pfm_grid.interm_partial_adj1[d][i, j, k] = grad_u_at_psi4_adj[d, :]
            self.pfm_grid.interm_x1[i, j, k] = psi_x3
            # prepare fourth adjoint
            psi_x.grad[tU_in, i, j, k] += psi_x3_adj
            T_x.grad[tU_in, i, j, k] += T_x3_adj
            u3_adj += neg_dt * psi_x3_adj
            dT_x_dt3_adj += neg_dt * T_x3_adj
            # third order adjoint
            T_x2_adj = grad_u_at_psi3.transpose() @ dT_x_dt3_adj
            grad_u_at_psi3_adj = dT_x_dt3_adj.outer_product(T_x2)
            psi_x2_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
                u3_adj, grad_u_at_psi3_adj, u_x0, u_y0, u_z0, psi_x2, tU_mid, use_update_alpha=False, use_update_vf=False
            )
            # ? debug: store intermediate adjoints
            for d in ti.static(range(self.dim)):
                self.pfm_grid.interm_interp_adj2[d][i, j, k] = u3_adj[d]
                self.pfm_grid.interm_partial_adj2[d][i, j, k] = grad_u_at_psi3_adj[d, :]
            self.pfm_grid.interm_x2[i, j, k] = psi_x2
            # prepare third adjoint
            psi_x.grad[tU_in, i, j, k] += psi_x2_adj
            T_x.grad[tU_in, i, j, k] += T_x2_adj
            u2_adj += 0.5 * neg_dt * psi_x2_adj
            dT_x_dt2_adj += 0.5 * neg_dt * T_x2_adj
            # second order adjoint
            T_x1_adj = grad_u_at_psi2.transpose() @ dT_x_dt2_adj
            grad_u_at_psi2_adj = dT_x_dt2_adj.outer_product(T_x1)
            psi_x1_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
                u2_adj, grad_u_at_psi2_adj, u_x0, u_y0, u_z0, psi_x1, tU_mid, use_update_alpha=False, use_update_vf=False
            )
            # ? debug: store intermediate adjoints
            for d in ti.static(range(self.dim)):
                self.pfm_grid.interm_interp_adj3[d][i, j, k] = u2_adj[d]
                self.pfm_grid.interm_partial_adj3[d][i, j, k] = grad_u_at_psi2_adj[d, :]
            self.pfm_grid.interm_x3[i, j, k] = psi_x1
            # prepare second adjoint
            psi_x.grad[tU_in, i, j, k] += psi_x1_adj
            T_x.grad[tU_in, i, j, k] += T_x1_adj
            u1_adj += 0.5 * neg_dt * psi_x1_adj
            dT_x_dt1_adj += 0.5 * neg_dt * T_x1_adj
            # first order adjoint
            T_x0_adj = grad_u_at_psi1.transpose() @ dT_x_dt1_adj
            grad_u_at_psi1_adj = dT_x_dt1_adj.outer_product(T_x[tU_in, i, j, k])
            psi_x0_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
                u1_adj, grad_u_at_psi1_adj, u_x0, u_y0, u_z0, psi_x[tU_in, i, j, k], tU_mid, use_update_alpha=False, use_update_vf=False
            )
            # ? debug: store intermediate adjoints
            for d in ti.static(range(self.dim)):
                self.pfm_grid.interm_interp_adj4[d][i, j, k] = u1_adj[d]
                self.pfm_grid.interm_partial_adj4[d][i, j, k] = grad_u_at_psi1_adj[d, :]
            self.pfm_grid.interm_x4[i, j, k] = psi_x[tU_in, i, j, k]
            psi_x.grad[tU_in, i, j, k] += psi_x0_adj
            T_x.grad[tU_in, i, j, k] += T_x0_adj

    @ti.kernel
    def RK4_grid3D_adjoint_reduced_vf_alpha(
        self,
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_z0: ti.template(),
        tU_mid: int,
    ):
        # ? debug: accumulate intermediate adjoints to vf and alpha
        for i, j, k in ti.ndrange(u_x0.shape[1], u_x0.shape[2], u_x0.shape[3]):
            # adj[0] -> vf[0], alpha[0]
            self.grid_intp.interp_macu_3_grad3D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj1[0],
                self.pfm_grid.interm_partial_adj1[0],
                self.pfm_grid.interm_x1,
                ti.Vector([i, j, k]),
                u_x0,
                self.level_set.mac_alpha[0].data[0],
                time_step=tU_mid,
                BL_x=0.0,
                BL_y=0.5,
                BL_z=0.5,
            )
            self.grid_intp.interp_macu_3_grad3D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj2[0],
                self.pfm_grid.interm_partial_adj2[0],
                self.pfm_grid.interm_x2,
                ti.Vector([i, j, k]),
                u_x0,
                self.level_set.mac_alpha[0].data[0],
                time_step=tU_mid,
                BL_x=0.0,
                BL_y=0.5,
                BL_z=0.5,
            )
            self.grid_intp.interp_macu_3_grad3D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj3[0],
                self.pfm_grid.interm_partial_adj3[0],
                self.pfm_grid.interm_x3,
                ti.Vector([i, j, k]),
                u_x0,
                self.level_set.mac_alpha[0].data[0],
                time_step=tU_mid,
                BL_x=0.0,
                BL_y=0.5,
                BL_z=0.5,
            )
            self.grid_intp.interp_macu_3_grad3D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj4[0],
                self.pfm_grid.interm_partial_adj4[0],
                self.pfm_grid.interm_x4,
                ti.Vector([i, j, k]),
                u_x0,
                self.level_set.mac_alpha[0].data[0],
                time_step=tU_mid,
                BL_x=0.0,
                BL_y=0.5,
                BL_z=0.5,
            )
        for i, j, k in ti.ndrange(u_y0.shape[1], u_y0.shape[2], u_y0.shape[3]):
            # adj[1] -> vf[1], alpha[1]
            self.grid_intp.interp_macu_3_grad3D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj1[1],
                self.pfm_grid.interm_partial_adj1[1],
                self.pfm_grid.interm_x1,
                ti.Vector([i, j, k]),
                u_y0,
                self.level_set.mac_alpha[0].data[1],
                time_step=tU_mid,
                BL_x=0.5,
                BL_y=0.0,
                BL_z=0.5,
            )
            self.grid_intp.interp_macu_3_grad3D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj2[1],
                self.pfm_grid.interm_partial_adj2[1],
                self.pfm_grid.interm_x2,
                ti.Vector([i, j, k]),
                u_y0,
                self.level_set.mac_alpha[0].data[1],
                time_step=tU_mid,
                BL_x=0.5,
                BL_y=0.0,
                BL_z=0.5,
            )
            self.grid_intp.interp_macu_3_grad3D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj3[1],
                self.pfm_grid.interm_partial_adj3[1],
                self.pfm_grid.interm_x3,
                ti.Vector([i, j, k]),
                u_y0,
                self.level_set.mac_alpha[0].data[1],
                time_step=tU_mid,
                BL_x=0.5,
                BL_y=0.0,
                BL_z=0.5,
            )
            self.grid_intp.interp_macu_3_grad3D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj4[1],
                self.pfm_grid.interm_partial_adj4[1],
                self.pfm_grid.interm_x4,
                ti.Vector([i, j, k]),
                u_y0,
                self.level_set.mac_alpha[0].data[1],
                time_step=tU_mid,
                BL_x=0.5,
                BL_y=0.0,
                BL_z=0.5,
            )
        for i, j, k in ti.ndrange(u_z0.shape[1], u_z0.shape[2], u_z0.shape[3]):
            # adj[2] -> vf[2], alpha[2]
            self.grid_intp.interp_macu_3_grad3D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj1[2],
                self.pfm_grid.interm_partial_adj1[2],
                self.pfm_grid.interm_x1,
                ti.Vector([i, j, k]),
                u_z0,
                self.level_set.mac_alpha[0].data[2],
                time_step=tU_mid,
                BL_x=0.5,
                BL_y=0.5,
                BL_z=0.0,
            )
            self.grid_intp.interp_macu_3_grad3D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj2[2],
                self.pfm_grid.interm_partial_adj2[2],
                self.pfm_grid.interm_x2,
                ti.Vector([i, j, k]),
                u_z0,
                self.level_set.mac_alpha[0].data[2],
                time_step=tU_mid,
                BL_x=0.5,
                BL_y=0.5,
                BL_z=0.0,
            )
            self.grid_intp.interp_macu_3_grad3D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj3[2],
                self.pfm_grid.interm_partial_adj3[2],
                self.pfm_grid.interm_x3,
                ti.Vector([i, j, k]),
                u_z0,
                self.level_set.mac_alpha[0].data[2],
                time_step=tU_mid,
                BL_x=0.5,
                BL_y=0.5,
                BL_z=0.0,
            )
            self.grid_intp.interp_macu_3_grad3D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj4[2],
                self.pfm_grid.interm_partial_adj4[2],
                self.pfm_grid.interm_x4,
                ti.Vector([i, j, k]),
                u_z0,
                self.level_set.mac_alpha[0].data[2],
                time_step=tU_mid,
                BL_x=0.5,
                BL_y=0.5,
                BL_z=0.0,
            )

    def RK4_grid3D_adjoint_reduced(
        self,
        psi_x: ti.template(),
        T_x: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_z0: ti.template(),
        dt: float,
        tU_in: int,
        tU_mid: int,
        tU_out: int,
    ):
        for d in ti.static(range(self.dim)):
            self.pfm_grid.interm_interp_adj1[d].fill(0.0)
            self.pfm_grid.interm_partial_adj1[d].fill(0.0)

            self.pfm_grid.interm_interp_adj2[d].fill(0.0)
            self.pfm_grid.interm_partial_adj2[d].fill(0.0)

            self.pfm_grid.interm_interp_adj3[d].fill(0.0)
            self.pfm_grid.interm_partial_adj3[d].fill(0.0)

            self.pfm_grid.interm_interp_adj4[d].fill(0.0)
            self.pfm_grid.interm_partial_adj4[d].fill(0.0)

        self.RK4_grid3D_adjoint_reduced_forward(psi_x, T_x, u_x0, u_y0, u_z0, dt, tU_in, tU_mid, tU_out)

        self.RK4_grid3D_adjoint_reduced_vf_alpha(u_x0, u_y0, u_z0, tU_mid)

    # RK4 semi-Lagrangian advection methods
    @ti.kernel
    def RK4_advect2D(
        self,
        u_x1: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        psi_x0: ti.template(),  # constant, (res[0], res[1])
        T_x0: ti.template(),  # constant, (res[0], res[1])
        dt: float,
        tU_in: int,
        tU_mid: int,
        tU_out: int,
    ):
        # kernel fusion: RK4 + Advect u_x
        for i, j in ti.ndrange(u_x1.shape[1], u_x1.shape[2]):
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

    @ti.kernel
    def RK4_advect2D_adjoint(
        self,
        u_x1: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        psi_x0: ti.template(),  # constant, (res[0], res[1])
        T_x0: ti.template(),  # constant, (res[0], res[1])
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
        for i, j in ti.ndrange(u_x1.shape[1], u_x1.shape[2]):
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

            # * Backpropagate the adjoint.
            # u_x1.adj -> u_x_out.adj, T_x_out.adj -> psi_x_out.adj, T_x_out.adj
            T_x_out_adj = u_x1.grad[tU_out, i, j] * u_x_out  # T_x_out.adj = u_x1.adj * u_x_out
            u_x_out_adj = u_x1.grad[tU_out, i, j] * T_x_out  # u_x_out.adj = u_x1.adj * T_x_out

            psi_x_out_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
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
            psi_x3_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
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
            psi_x2_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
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
            psi_x1_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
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
            psi_x0_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
                u1_adj,
                grad_u_at_psi1_adj,
                u_x0,
                u_y0,
                psi_x0[i, j],
                tU_mid,
            )

    @ti.kernel
    def RK4_advect3D(
        self,
        u_x1: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_z0: ti.template(),
        psi_x0: ti.template(),  # constant, (res[0], res[1])
        T_x0: ti.template(),  # constant, (res[0], res[1])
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
        for i, j, k in ti.ndrange(u_x1.shape[1], u_x1.shape[2], u_x1.shape[3]):
            neg_dt = -1 * dt  # travel back in time
            # first
            u1, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                u_z0,
                psi_x0[i, j, k],
                tU_mid,
            )
            dT_x_dt1 = grad_u_at_psi @ T_x0[i, j, k]  # time derivative of T
            # prepare second
            psi_x1 = psi_x0[i, j, k] + 0.5 * neg_dt * u1  # advance 0.5 steps
            T_x1 = T_x0[i, j, k] + 0.5 * neg_dt * dT_x_dt1
            # second
            u2, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                u_z0,
                psi_x1,
                tU_mid,
            )
            dT_x_dt2 = grad_u_at_psi @ T_x1  # time derivative of T
            # prepare third
            psi_x2 = psi_x0[i, j, k] + 0.5 * neg_dt * u2  # advance 0.5 again
            T_x2 = T_x0[i, j, k] + 0.5 * neg_dt * dT_x_dt2
            # third
            u3, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                u_z0,
                psi_x2,
                tU_mid,
            )
            dT_x_dt3 = grad_u_at_psi @ T_x2  # time derivative of T
            # prepare fourth
            psi_x3 = psi_x0[i, j, k] + 1.0 * neg_dt * u3
            T_x3 = T_x0[i, j, k] + 1.0 * neg_dt * dT_x_dt3  # advance 1.0
            # fourth
            u4, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                u_z0,
                psi_x3,
                tU_mid,
            )
            dT_x_dt4 = grad_u_at_psi @ T_x3  # time derivative of T

            # final advance
            psi_x_out = psi_x0[i, j, k] + neg_dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
            T_x_out = T_x0[i, j, k] + neg_dt * 1.0 / 6 * (dT_x_dt1 + 2 * dT_x_dt2 + 2 * dT_x_dt3 + dT_x_dt4)  # advance full

            # final advect the velocity field
            u_x_out, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                u_z0,
                psi_x_out,
                tU_in,  # Leapfrog origin velocity at tU-1
            )
            u_x1[tU_out, i, j, k] = T_x_out.dot(u_x_out)

    @ti.kernel
    def RK4_advect3D_adjoint(
        self,
        u_x1: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_z0: ti.template(),
        psi_x0: ti.template(),  # constant, (res[0], res[1])
        T_x0: ti.template(),  # constant, (res[0], res[1])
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
        for i, j, k in ti.ndrange(u_x1.shape[1], u_x1.shape[2], u_x1.shape[3]):
            neg_dt = -1 * dt  # travel back in time
            # * Recover intermediate results.
            # first
            u1, grad_u_at_psi1 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                u_z0,
                psi_x0[i, j, k],
                tU_mid,
            )
            dT_x_dt1 = grad_u_at_psi1 @ T_x0[i, j, k]  # time derivative of T
            # prepare second
            psi_x1 = psi_x0[i, j, k] + 0.5 * neg_dt * u1  # advance 0.5 steps
            T_x1 = T_x0[i, j, k] + 0.5 * neg_dt * dT_x_dt1
            # second
            u2, grad_u_at_psi2 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                u_z0,
                psi_x1,
                tU_mid,
            )
            dT_x_dt2 = grad_u_at_psi2 @ T_x1  # time derivative of T
            # prepare third
            psi_x2 = psi_x0[i, j, k] + 0.5 * neg_dt * u2  # advance 0.5 again
            T_x2 = T_x0[i, j, k] + 0.5 * neg_dt * dT_x_dt2
            # third
            u3, grad_u_at_psi3 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                u_z0,
                psi_x2,
                tU_mid,
            )
            dT_x_dt3 = grad_u_at_psi3 @ T_x2  # time derivative of T
            # prepare fourth
            psi_x3 = psi_x0[i, j, k] + 1.0 * neg_dt * u3
            T_x3 = T_x0[i, j, k] + 1.0 * neg_dt * dT_x_dt3  # advance 1.0
            # fourth
            u4, grad_u_at_psi4 = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                u_z0,
                psi_x3,
                tU_mid,
            )
            dT_x_dt4 = grad_u_at_psi4 @ T_x3  # time derivative of T

            # final advance
            psi_x_out = psi_x0[i, j, k] + neg_dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
            T_x_out = T_x0[i, j, k] + neg_dt * 1.0 / 6 * (dT_x_dt1 + 2 * dT_x_dt2 + 2 * dT_x_dt3 + dT_x_dt4)  # advance full

            # final advect the velocity field
            u_x_out, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                u_z0,
                psi_x_out,
                tU_in,  # Leapfrog origin velocity at tU-1
            )

            # * Backpropagate the adjoint.
            # u_x1.adj -> u_x_out.adj, T_x_out.adj -> psi_x_out.adj, T_x_out.adj
            T_x_out_adj = u_x1.grad[tU_out, i, j, k] * u_x_out  # T_x_out.adj = u_x1.adj * u_x_out
            u_x_out_adj = u_x1.grad[tU_out, i, j, k] * T_x_out  # u_x_out.adj = u_x1.adj * T_x_out

            psi_x_out_adj = self.grid_intp.interp_u_MAC_grad_adjoint(u_x_out_adj, ti.Matrix.zero(ti.f32, 3, 3), u_x0, u_y0, u_z0, psi_x_out, tU_in)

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
            psi_x3_adj = self.grid_intp.interp_u_MAC_grad_adjoint(u4_adj, grad_u_at_psi4_adj, u_x0, u_y0, u_z0, psi_x3, tU_mid)

            # prepare fourth adjoint
            u3_adj += neg_dt * psi_x3_adj
            dT_x_dt3_adj += neg_dt * T_x3_adj
            # third order adjoint
            T_x2_adj = grad_u_at_psi3.transpose() @ dT_x_dt3_adj
            grad_u_at_psi3_adj = dT_x_dt3_adj.outer_product(T_x2)
            psi_x2_adj = self.grid_intp.interp_u_MAC_grad_adjoint(u3_adj, grad_u_at_psi3_adj, u_x0, u_y0, u_z0, psi_x2, tU_mid)

            # prepare third adjoint
            u2_adj += 0.5 * neg_dt * psi_x2_adj
            dT_x_dt2_adj += 0.5 * neg_dt * T_x2_adj
            # second order adjoint
            T_x1_adj = grad_u_at_psi2.transpose() @ dT_x_dt2_adj
            grad_u_at_psi2_adj = dT_x_dt2_adj.outer_product(T_x1)
            psi_x1_adj = self.grid_intp.interp_u_MAC_grad_adjoint(u2_adj, grad_u_at_psi2_adj, u_x0, u_y0, u_z0, psi_x1, tU_mid)

            # prepare second adjoint
            u1_adj += 0.5 * neg_dt * psi_x1_adj
            dT_x_dt1_adj += 0.5 * neg_dt * T_x1_adj
            # first order adjoint
            grad_u_at_psi1_adj = dT_x_dt1_adj.outer_product(T_x0[i, j, k])
            psi_x0_adj = self.grid_intp.interp_u_MAC_grad_adjoint(u1_adj, grad_u_at_psi1_adj, u_x0, u_y0, u_z0, psi_x0[i, j, k], tU_mid)

    # RK2 semi-lagrangian advection methods
    @ti.kernel
    def RK2_advect2D(
        self,
        u_x1: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        psi_x0: ti.template(),
        T_x0: ti.template(),
        dt: float,
        tU_in: int,
        tU_mid: int,
        tU_out: int,
    ):
        for i, j in ti.ndrange(u_x1.shape[1], u_x1.shape[2]):
            neg_dt = -1 * dt  # travel back in time

            # first step: k1
            u1, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x0[i, j],
                tU_mid,
            )
            dT_x_dt1 = grad_u_at_psi @ T_x0[i, j]

            # midpoint step: k2
            psi_mid = psi_x0[i, j] + 0.5 * neg_dt * u1
            T_mid = T_x0[i, j] + 0.5 * neg_dt * dT_x_dt1

            u2, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_mid,
                tU_mid,
            )
            dT_x_dt2 = grad_u_at_psi @ T_mid

            # final advance
            psi_x_out = psi_x0[i, j] + neg_dt * u2
            T_x_out = T_x0[i, j] + neg_dt * dT_x_dt2

            # advect velocity
            u_x_out, _ = self.grid_intp.interp_u_MAC_grad(
                u_x0,
                u_y0,
                psi_x_out,
                tU_in,  # Leapfrog origin velocity at tU-1
            )
            u_x1[tU_out, i, j] = T_x_out.dot(u_x_out)

    @ti.kernel
    def RK2_advect2D_adjoint(
        self,
        u_x1: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        psi_x0: ti.template(),  # constant, (res[0], res[1])
        T_x0: ti.template(),  # constant, (res[0], res[1])
        dt: float,
        tU_in: int,
        tU_mid: int,
        tU_out: int,
    ):
        """
        Leapfrog midpoint RK2 advection method.
        mac_u0(tU-1) -> mac_umid(tU) -> mac_u1(tU+1)
        """
        for i, j in ti.ndrange(u_x1.shape[1], u_x1.shape[2]):
            neg_dt = -1 * dt  # backward in time

            # * Recover intermediate results.
            # first step k1
            u1, grad_u_at_psi1 = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x0[i, j], tU_mid)
            dT_x_dt1 = grad_u_at_psi1 @ T_x0[i, j]

            # midpoint step k2
            psi_mid = psi_x0[i, j] + 0.5 * neg_dt * u1
            T_mid = T_x0[i, j] + 0.5 * neg_dt * dT_x_dt1

            u2, grad_u_at_psi2 = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_mid, tU_mid)
            dT_x_dt2 = grad_u_at_psi2 @ T_mid

            # final advance
            psi_x_out = psi_x0[i, j] + neg_dt * u2
            T_x_out = T_x0[i, j] + neg_dt * dT_x_dt2

            # advect velocity
            u_x_out, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x_out, tU_in)

            # * Backpropagate the adjoint.
            T_x_out_adj = u_x1.grad[tU_out, i, j] * u_x_out
            u_x_out_adj = u_x1.grad[tU_out, i, j] * T_x_out

            psi_x_out_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
                u_x_out_adj,
                ti.Matrix.zero(ti.f32, 2, 2),
                u_x0,
                u_y0,
                psi_x_out,
                tU_in,
            )

            # RK2 adjoint propagation
            u2_adj = neg_dt * psi_x_out_adj
            dT_x_dt2_adj = neg_dt * T_x_out_adj

            # midpoint step adjoint
            T_mid_adj = grad_u_at_psi2.transpose() @ dT_x_dt2_adj
            grad_u_at_psi2_adj = dT_x_dt2_adj.outer_product(T_mid)
            psi_mid_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
                u2_adj,
                grad_u_at_psi2_adj,
                u_x0,
                u_y0,
                psi_mid,
                tU_mid,
            )

            u1_adj = 0.5 * neg_dt * psi_mid_adj
            dT_x_dt1_adj = 0.5 * neg_dt * T_mid_adj

            # first step adjoint
            grad_u_at_psi1_adj = dT_x_dt1_adj.outer_product(T_x0[i, j])
            psi_x0_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
                u1_adj,
                grad_u_at_psi1_adj,
                u_x0,
                u_y0,
                psi_x0[i, j],
                tU_mid,
            )

    @ti.kernel
    def RK2_advect2D_adjoint_reduced_forward(
        self,
        u_x1: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        psi_x0: ti.template(),
        T_x0: ti.template(),
        dt: float,
        tU_in: int,
        tU_mid: int,
        tU_out: int,
    ):
        """
        Leapfrog midpoint RK2 adjoint for 3D fields.
        """
        for i, j in ti.ndrange(u_x1.shape[1], u_x1.shape[2]):
            neg_dt = -1 * dt

            # * Recover intermediate results.
            u1, grad_u_at_psi1 = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x0[i, j], tU_mid)
            dT_x_dt1 = grad_u_at_psi1 @ T_x0[i, j]

            psi_mid = psi_x0[i, j] + 0.5 * neg_dt * u1
            T_mid = T_x0[i, j] + 0.5 * neg_dt * dT_x_dt1

            u2, grad_u_at_psi2 = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_mid, tU_mid)
            dT_x_dt2 = grad_u_at_psi2 @ T_mid

            psi_x_out = psi_x0[i, j] + neg_dt * u2
            T_x_out = T_x0[i, j] + neg_dt * dT_x_dt2

            u_x_out, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x_out, tU_in)

            # * Backpropagate the adjoint.
            T_x_out_adj = u_x1.grad[tU_out, i, j] * u_x_out
            u_x_out_adj = u_x1.grad[tU_out, i, j] * T_x_out

            psi_x_out_adj = self.grid_intp.interp_u_MAC_grad2D_adjoint(
                u_x_out_adj,
                ti.Matrix.zero(ti.f32, 2, 2),
                u_x0,
                u_y0,
                psi_x_out,
                tU_in,
                use_update_alpha=False,
                use_update_vf=False,
            )

            # ? debug: store intermediate adjoints
            for d in ti.static(range(self.dim)):
                self.pfm_grid.interm_interp_adj1[d][i, j] = u_x_out_adj[d]
                self.pfm_grid.interm_partial_adj1[d][i, j] = ti.Vector.zero(ti.f32, 2)
            self.pfm_grid.interm_x1[i, j] = psi_x_out

            # RK2 adjoint propagation
            u2_adj = neg_dt * psi_x_out_adj
            dT_x_dt2_adj = neg_dt * T_x_out_adj

            # midpoint step adjoint
            T_mid_adj = grad_u_at_psi2.transpose() @ dT_x_dt2_adj
            grad_u_at_psi2_adj = dT_x_dt2_adj.outer_product(T_mid)
            psi_mid_adj = self.grid_intp.interp_u_MAC_grad2D_adjoint(
                u2_adj,
                grad_u_at_psi2_adj,
                u_x0,
                u_y0,
                psi_mid,
                tU_mid,
                use_update_alpha=False,
                use_update_vf=False,
            )

            # ? debug: store intermediate adjoints
            for d in ti.static(range(self.dim)):
                self.pfm_grid.interm_interp_adj2[d][i, j] = u2_adj[d]
                self.pfm_grid.interm_partial_adj2[d][i, j] = grad_u_at_psi2_adj[d, :]
            self.pfm_grid.interm_x2[i, j] = psi_mid

            u1_adj = 0.5 * neg_dt * psi_mid_adj
            dT_x_dt1_adj = 0.5 * neg_dt * T_mid_adj

            # first step adjoint
            grad_u_at_psi1_adj = dT_x_dt1_adj.outer_product(T_x0[i, j])
            psi_x0_adj = self.grid_intp.interp_u_MAC_grad2D_adjoint(
                u1_adj,
                grad_u_at_psi1_adj,
                u_x0,
                u_y0,
                psi_x0[i, j],
                tU_mid,
                use_update_alpha=False,
                use_update_vf=False,
            )

            # ? debug: store intermediate adjoints
            for d in ti.static(range(self.dim)):
                self.pfm_grid.interm_interp_adj3[d][i, j] = u1_adj[d]
                self.pfm_grid.interm_partial_adj3[d][i, j] = grad_u_at_psi1_adj[d, :]
            self.pfm_grid.interm_x3[i, j] = psi_x0[i, j]

    @ti.kernel
    def RK2_advect2D_adjoint_reduced_vf_alpha(
        self,
        u_x0: ti.template(),
        u_y0: ti.template(),
        tU_in: int,
        tU_mid: int,
    ):
        # ? debug: accumulate intermediate adjoints to vf and alpha
        for i, j in ti.ndrange(u_x0.shape[1], u_x0.shape[2]):
            # adj[0] -> vf[0], alpha[0]
            self.grid_intp.interp_macu_2_grad2D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj1[0],
                self.pfm_grid.interm_partial_adj1[0],
                self.pfm_grid.interm_x1,
                ti.Vector([i, j]),
                u_x0,
                self.level_set.mac_alpha[0].data[0],
                time_step=tU_in,
                BL_x=0.0,
                BL_y=0.5,
            )
            self.grid_intp.interp_macu_2_grad2D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj2[0],
                self.pfm_grid.interm_partial_adj2[0],
                self.pfm_grid.interm_x2,
                ti.Vector([i, j]),
                u_x0,
                self.level_set.mac_alpha[0].data[0],
                time_step=tU_mid,
                BL_x=0.0,
                BL_y=0.5,
            )
            self.grid_intp.interp_macu_2_grad2D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj3[0],
                self.pfm_grid.interm_partial_adj3[0],
                self.pfm_grid.interm_x3,
                ti.Vector([i, j]),
                u_x0,
                self.level_set.mac_alpha[0].data[0],
                time_step=tU_mid,
                BL_x=0.0,
                BL_y=0.5,
            )
        for i, j in ti.ndrange(u_y0.shape[1], u_y0.shape[2]):
            # adj[1] -> vf[1], alpha[1]
            self.grid_intp.interp_macu_2_grad2D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj1[1],
                self.pfm_grid.interm_partial_adj1[1],
                self.pfm_grid.interm_x1,
                ti.Vector([i, j]),
                u_y0,
                self.level_set.mac_alpha[0].data[1],
                time_step=tU_in,
                BL_x=0.5,
                BL_y=0.0,
            )
            self.grid_intp.interp_macu_2_grad2D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj2[1],
                self.pfm_grid.interm_partial_adj2[1],
                self.pfm_grid.interm_x2,
                ti.Vector([i, j]),
                u_y0,
                self.level_set.mac_alpha[0].data[1],
                time_step=tU_mid,
                BL_x=0.5,
                BL_y=0.0,
            )
            self.grid_intp.interp_macu_2_grad2D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj3[1],
                self.pfm_grid.interm_partial_adj3[1],
                self.pfm_grid.interm_x3,
                ti.Vector([i, j]),
                u_y0,
                self.level_set.mac_alpha[0].data[1],
                time_step=tU_mid,
                BL_x=0.5,
                BL_y=0.0,
            )

    def RK2_advect2D_adjoint_reduced(
        self,
        u_x1: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        psi_x0: ti.template(),
        T_x0: ti.template(),
        dt: float,
        tU_in: int,
        tU_mid: int,
        tU_out: int,
    ):
        for d in ti.static(range(self.dim)):
            self.pfm_grid.interm_interp_adj1[d].fill(0.0)
            self.pfm_grid.interm_partial_adj1[d].fill(0.0)

            self.pfm_grid.interm_interp_adj2[d].fill(0.0)
            self.pfm_grid.interm_partial_adj2[d].fill(0.0)

            self.pfm_grid.interm_interp_adj3[d].fill(0.0)
            self.pfm_grid.interm_partial_adj3[d].fill(0.0)

        self.RK2_advect2D_adjoint_reduced_forward(u_x1, u_x0, u_y0, psi_x0, T_x0, dt, tU_in, tU_mid, tU_out)

        self.RK2_advect2D_adjoint_reduced_vf_alpha(u_x0, u_y0, tU_in, tU_mid)

    @ti.kernel
    def RK2_advect3D(
        self,
        u_x1: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_z0: ti.template(),
        psi_x0: ti.template(),
        T_x0: ti.template(),
        dt: float,
        tU_in: int,
        tU_mid: int,
        tU_out: int,
    ):
        """
        Leapfrog midpoint RK2 advection method for 3D fields.
        mac_u0(tU-1) -> mac_umid(tU) -> mac_u1(tU+1)
        """
        for i, j, k in ti.ndrange(u_x1.shape[1], u_x1.shape[2], u_x1.shape[3]):
            neg_dt = -1 * dt

            # --- Forward RK2 ---
            u1, grad_u_at_psi1 = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_x0[i, j, k], tU_mid)
            dT_x_dt1 = grad_u_at_psi1 @ T_x0[i, j, k]

            # midpoint step
            psi_mid = psi_x0[i, j, k] + 0.5 * neg_dt * u1
            T_mid = T_x0[i, j, k] + 0.5 * neg_dt * dT_x_dt1

            u2, grad_u_at_psi2 = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_mid, tU_mid)
            dT_x_dt2 = grad_u_at_psi2 @ T_mid

            # final advect
            psi_x_out = psi_x0[i, j, k] + neg_dt * u2
            T_x_out = T_x0[i, j, k] + neg_dt * dT_x_dt2

            u_x_out, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_x_out, tU_in)
            u_x1[tU_out, i, j, k] = T_x_out.dot(u_x_out)

    @ti.kernel
    def RK2_advect3D_adjoint(
        self,
        u_x1: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_z0: ti.template(),
        psi_x0: ti.template(),
        T_x0: ti.template(),
        dt: float,
        tU_in: int,
        tU_mid: int,
        tU_out: int,
    ):
        """
        Leapfrog midpoint RK2 adjoint for 3D fields.
        """
        for i, j, k in ti.ndrange(u_x1.shape[1], u_x1.shape[2], u_x1.shape[3]):
            neg_dt = -1 * dt

            # * Recover intermediate results.
            u1, grad_u_at_psi1 = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_x0[i, j, k], tU_mid)
            dT_x_dt1 = grad_u_at_psi1 @ T_x0[i, j, k]

            psi_mid = psi_x0[i, j, k] + 0.5 * neg_dt * u1
            T_mid = T_x0[i, j, k] + 0.5 * neg_dt * dT_x_dt1

            u2, grad_u_at_psi2 = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_mid, tU_mid)
            dT_x_dt2 = grad_u_at_psi2 @ T_mid

            psi_x_out = psi_x0[i, j, k] + neg_dt * u2
            T_x_out = T_x0[i, j, k] + neg_dt * dT_x_dt2

            u_x_out, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_x_out, tU_in)

            # * Backpropagate the adjoint.
            T_x_out_adj = u_x1.grad[tU_out, i, j, k] * u_x_out
            u_x_out_adj = u_x1.grad[tU_out, i, j, k] * T_x_out

            psi_x_out_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
                u_x_out_adj,
                ti.Matrix.zero(ti.f32, 3, 3),
                u_x0,
                u_y0,
                u_z0,
                psi_x_out,
                tU_in,
            )

            # RK2 adjoint propagation
            u2_adj = neg_dt * psi_x_out_adj
            dT_x_dt2_adj = neg_dt * T_x_out_adj

            # midpoint step adjoint
            T_mid_adj = grad_u_at_psi2.transpose() @ dT_x_dt2_adj
            grad_u_at_psi2_adj = dT_x_dt2_adj.outer_product(T_mid)
            psi_mid_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
                u2_adj,
                grad_u_at_psi2_adj,
                u_x0,
                u_y0,
                u_z0,
                psi_mid,
                tU_mid,
            )

            u1_adj = 0.5 * neg_dt * psi_mid_adj
            dT_x_dt1_adj = 0.5 * neg_dt * T_mid_adj

            # first step adjoint
            grad_u_at_psi1_adj = dT_x_dt1_adj.outer_product(T_x0[i, j, k])
            psi_x0_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
                u1_adj,
                grad_u_at_psi1_adj,
                u_x0,
                u_y0,
                u_z0,
                psi_x0[i, j, k],
                tU_mid,
            )

    @ti.kernel
    def RK2_advect3D_adjoint_reduced_forward(
        self,
        u_x1: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_z0: ti.template(),
        psi_x0: ti.template(),
        T_x0: ti.template(),
        dt: float,
        tU_in: int,
        tU_mid: int,
        tU_out: int,
    ):
        """
        Leapfrog midpoint RK2 adjoint for 3D fields.
        """
        for i, j, k in ti.ndrange(u_x1.shape[1], u_x1.shape[2], u_x1.shape[3]):
            neg_dt = -1 * dt

            # * Recover intermediate results.
            u1, grad_u_at_psi1 = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_x0[i, j, k], tU_mid)
            dT_x_dt1 = grad_u_at_psi1 @ T_x0[i, j, k]

            psi_mid = psi_x0[i, j, k] + 0.5 * neg_dt * u1
            T_mid = T_x0[i, j, k] + 0.5 * neg_dt * dT_x_dt1

            u2, grad_u_at_psi2 = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_mid, tU_mid)
            dT_x_dt2 = grad_u_at_psi2 @ T_mid

            psi_x_out = psi_x0[i, j, k] + neg_dt * u2
            T_x_out = T_x0[i, j, k] + neg_dt * dT_x_dt2

            u_x_out, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_x_out, tU_in)

            # * Backpropagate the adjoint.
            T_x_out_adj = u_x1.grad[tU_out, i, j, k] * u_x_out
            u_x_out_adj = u_x1.grad[tU_out, i, j, k] * T_x_out

            psi_x_out_adj = self.grid_intp.interp_u_MAC_grad3D_adjoint(
                u_x_out_adj,
                ti.Matrix.zero(ti.f32, 3, 3),
                u_x0,
                u_y0,
                u_z0,
                psi_x_out,
                tU_in,
                use_update_alpha=False,
                use_update_vf=False,
            )

            # ? debug: store intermediate adjoints
            for d in ti.static(range(self.dim)):
                self.pfm_grid.interm_interp_adj1[d][i, j, k] = u_x_out_adj[d]
                self.pfm_grid.interm_partial_adj1[d][i, j, k] = ti.Vector.zero(ti.f32, 3)
            self.pfm_grid.interm_x1[i, j, k] = psi_x_out

            # RK2 adjoint propagation
            u2_adj = neg_dt * psi_x_out_adj
            dT_x_dt2_adj = neg_dt * T_x_out_adj

            # midpoint step adjoint
            T_mid_adj = grad_u_at_psi2.transpose() @ dT_x_dt2_adj
            grad_u_at_psi2_adj = dT_x_dt2_adj.outer_product(T_mid)
            psi_mid_adj = self.grid_intp.interp_u_MAC_grad3D_adjoint(
                u2_adj,
                grad_u_at_psi2_adj,
                u_x0,
                u_y0,
                u_z0,
                psi_mid,
                tU_mid,
                use_update_alpha=False,
                use_update_vf=False,
            )

            # ? debug: store intermediate adjoints
            for d in ti.static(range(self.dim)):
                self.pfm_grid.interm_interp_adj2[d][i, j, k] = u2_adj[d]
                self.pfm_grid.interm_partial_adj2[d][i, j, k] = grad_u_at_psi2_adj[d, :]
            self.pfm_grid.interm_x2[i, j, k] = psi_mid

            u1_adj = 0.5 * neg_dt * psi_mid_adj
            dT_x_dt1_adj = 0.5 * neg_dt * T_mid_adj

            # first step adjoint
            grad_u_at_psi1_adj = dT_x_dt1_adj.outer_product(T_x0[i, j, k])
            psi_x0_adj = self.grid_intp.interp_u_MAC_grad3D_adjoint(
                u1_adj,
                grad_u_at_psi1_adj,
                u_x0,
                u_y0,
                u_z0,
                psi_x0[i, j, k],
                tU_mid,
                use_update_alpha=False,
                use_update_vf=False,
            )

            # ? debug: store intermediate adjoints
            for d in ti.static(range(self.dim)):
                self.pfm_grid.interm_interp_adj3[d][i, j, k] = u1_adj[d]
                self.pfm_grid.interm_partial_adj3[d][i, j, k] = grad_u_at_psi1_adj[d, :]
            self.pfm_grid.interm_x3[i, j, k] = psi_x0[i, j, k]

    @ti.kernel
    def RK2_advect3D_adjoint_reduced_vf_alpha(
        self,
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_z0: ti.template(),
        tU_in: int,
        tU_mid: int,
    ):
        # ? debug: accumulate intermediate adjoints to vf and alpha
        for i, j, k in ti.ndrange(u_x0.shape[1], u_x0.shape[2], u_x0.shape[3]):
            # adj[0] -> vf[0], alpha[0]
            self.grid_intp.interp_macu_3_grad3D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj1[0],
                self.pfm_grid.interm_partial_adj1[0],
                self.pfm_grid.interm_x1,
                ti.Vector([i, j, k]),
                u_x0,
                self.level_set.mac_alpha[0].data[0],
                time_step=tU_in,
                BL_x=0.0,
                BL_y=0.5,
                BL_z=0.5,
            )
            self.grid_intp.interp_macu_3_grad3D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj2[0],
                self.pfm_grid.interm_partial_adj2[0],
                self.pfm_grid.interm_x2,
                ti.Vector([i, j, k]),
                u_x0,
                self.level_set.mac_alpha[0].data[0],
                time_step=tU_mid,
                BL_x=0.0,
                BL_y=0.5,
                BL_z=0.5,
            )
            self.grid_intp.interp_macu_3_grad3D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj3[0],
                self.pfm_grid.interm_partial_adj3[0],
                self.pfm_grid.interm_x3,
                ti.Vector([i, j, k]),
                u_x0,
                self.level_set.mac_alpha[0].data[0],
                time_step=tU_mid,
                BL_x=0.0,
                BL_y=0.5,
                BL_z=0.5,
            )
        for i, j, k in ti.ndrange(u_y0.shape[1], u_y0.shape[2], u_y0.shape[3]):
            # adj[1] -> vf[1], alpha[1]
            self.grid_intp.interp_macu_3_grad3D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj1[1],
                self.pfm_grid.interm_partial_adj1[1],
                self.pfm_grid.interm_x1,
                ti.Vector([i, j, k]),
                u_y0,
                self.level_set.mac_alpha[0].data[1],
                time_step=tU_in,
                BL_x=0.5,
                BL_y=0.0,
                BL_z=0.5,
            )
            self.grid_intp.interp_macu_3_grad3D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj2[1],
                self.pfm_grid.interm_partial_adj2[1],
                self.pfm_grid.interm_x2,
                ti.Vector([i, j, k]),
                u_y0,
                self.level_set.mac_alpha[0].data[1],
                time_step=tU_mid,
                BL_x=0.5,
                BL_y=0.0,
                BL_z=0.5,
            )
            self.grid_intp.interp_macu_3_grad3D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj3[1],
                self.pfm_grid.interm_partial_adj3[1],
                self.pfm_grid.interm_x3,
                ti.Vector([i, j, k]),
                u_y0,
                self.level_set.mac_alpha[0].data[1],
                time_step=tU_mid,
                BL_x=0.5,
                BL_y=0.0,
                BL_z=0.5,
            )
        for i, j, k in ti.ndrange(u_z0.shape[1], u_z0.shape[2], u_z0.shape[3]):
            # adj[2] -> vf[2], alpha[2]
            self.grid_intp.interp_macu_3_grad3D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj1[2],
                self.pfm_grid.interm_partial_adj1[2],
                self.pfm_grid.interm_x1,
                ti.Vector([i, j, k]),
                u_z0,
                self.level_set.mac_alpha[0].data[2],
                time_step=tU_in,
                BL_x=0.5,
                BL_y=0.5,
                BL_z=0.0,
            )
            self.grid_intp.interp_macu_3_grad3D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj2[2],
                self.pfm_grid.interm_partial_adj2[2],
                self.pfm_grid.interm_x2,
                ti.Vector([i, j, k]),
                u_z0,
                self.level_set.mac_alpha[0].data[2],
                time_step=tU_mid,
                BL_x=0.5,
                BL_y=0.5,
                BL_z=0.0,
            )
            self.grid_intp.interp_macu_3_grad3D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj3[2],
                self.pfm_grid.interm_partial_adj3[2],
                self.pfm_grid.interm_x3,
                ti.Vector([i, j, k]),
                u_z0,
                self.level_set.mac_alpha[0].data[2],
                time_step=tU_mid,
                BL_x=0.5,
                BL_y=0.5,
                BL_z=0.0,
            )

    def RK2_advect3D_adjoint_reduced(
        self,
        u_x1: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_z0: ti.template(),
        psi_x0: ti.template(),
        T_x0: ti.template(),
        dt: float,
        tU_in: int,
        tU_mid: int,
        tU_out: int,
    ):
        for d in ti.static(range(self.dim)):
            self.pfm_grid.interm_interp_adj1[d].fill(0.0)
            self.pfm_grid.interm_partial_adj1[d].fill(0.0)

            self.pfm_grid.interm_interp_adj2[d].fill(0.0)
            self.pfm_grid.interm_partial_adj2[d].fill(0.0)

            self.pfm_grid.interm_interp_adj3[d].fill(0.0)
            self.pfm_grid.interm_partial_adj3[d].fill(0.0)

        self.RK2_advect3D_adjoint_reduced_forward(u_x1, u_x0, u_y0, u_z0, psi_x0, T_x0, dt, tU_in, tU_mid, tU_out)

        self.RK2_advect3D_adjoint_reduced_vf_alpha(u_x0, u_y0, u_z0, tU_in, tU_mid)

    # BFECC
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
        Choice: clamp(u[N+1], val_min, val_max) and stablize.
        """
        # Step 1: u_hat[0] = T[0]^T * u0[0](interp at psi[0])
        for i, j in ti.ndrange(u_x0.shape[1], u_x0.shape[2]):
            u_x_out, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, mac_psi_x[0, i, j], 0)
            u_x_hat[0, i, j] = mac_T_x[0, i, j].dot(u_x_out)
            # u_x1[N + 1, i, j] = mac_T_x[0, i, j].dot(u_x_out)  # ? debug
        for i, j in ti.ndrange(u_y0.shape[1], u_y0.shape[2]):
            u_y_out, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, mac_psi_y[0, i, j], 0)
            u_y_hat[0, i, j] = mac_T_y[0, i, j].dot(u_y_out)
            # u_y1[N + 1, i, j] = mac_T_y[0, i, j].dot(u_y_out)  # ? debug

        # Step 2: u_hat[1] = F[N]^T * u_hat[0](interp at phi[N])
        for i, j in ti.ndrange(u_x0.shape[1], u_x0.shape[2]):
            u_x_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, mac_phi_x[N, i, j], 0)
            u_x_hat[1, i, j] = mac_F_x[N, i, j].dot(u_x_out)
        for i, j in ti.ndrange(u_y0.shape[1], u_y0.shape[2]):
            u_y_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, mac_phi_y[N, i, j], 0)
            u_y_hat[1, i, j] = mac_F_y[N, i, j].dot(u_y_out)

        # Step 3: u_hat[2] = 0.5*(u_hat[1] - u0[0])
        for i, j in ti.ndrange(u_x0.shape[1], u_x0.shape[2]):
            u_x_hat[2, i, j] = 0.5 * (u_x_hat[1, i, j] - u_x0[0, i, j])
        for i, j in ti.ndrange(u_y0.shape[1], u_y0.shape[2]):
            u_y_hat[2, i, j] = 0.5 * (u_y_hat[1, i, j] - u_y0[0, i, j])

        # Step 4: u1[N+1] = u_hat[0] - T[0]^T * u_hat[2](interp at psi[0])
        for i, j in ti.ndrange(u_x0.shape[1], u_x0.shape[2]):
            u_x_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, mac_psi_x[0, i, j], 2)
            u_x1[N + 1, i, j] = u_x_hat[0, i, j] - mac_T_x[0, i, j].dot(u_x_out)
        for i, j in ti.ndrange(u_y0.shape[1], u_y0.shape[2]):
            u_y_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, mac_psi_y[0, i, j], 2)
            u_y1[N + 1, i, j] = u_y_hat[0, i, j] - mac_T_y[0, i, j].dot(u_y_out)

    @ti.kernel
    def BFECC2D_adjoint(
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
        # === Step 4: u1[N+1] = u_hat[0] - T[0]^T * u_hat[2] ===
        for i, j in ti.ndrange(u_x0.shape[1], u_x0.shape[2]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, mac_psi_x[0, i, j], 2)
            u_x_hat.grad[0, i, j] += u_x1.grad[N + 1, i, j]
            mac_T_x.grad[0, i, j] += -u_x1.grad[N + 1, i, j] * u_out
            u_out_adj = -u_x1.grad[N + 1, i, j] * mac_T_x[0, i, j]
            mac_psi_x.grad[0, i, j] += self.grid_intp.interp_u_MAC_grad_adjoint(
                u_out_adj, ti.Matrix.zero(ti.f32, 2, 2), u_x_hat, u_y_hat, mac_psi_x[0, i, j], 2
            )

        for i, j in ti.ndrange(u_y0.shape[1], u_y0.shape[2]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, mac_psi_y[0, i, j], 2)
            u_y_hat.grad[0, i, j] += u_y1.grad[N + 1, i, j]
            mac_T_y.grad[0, i, j] += -u_y1.grad[N + 1, i, j] * u_out
            u_out_adj = -u_y1.grad[N + 1, i, j] * mac_T_y[0, i, j]
            mac_psi_y.grad[0, i, j] += self.grid_intp.interp_u_MAC_grad_adjoint(
                u_out_adj, ti.Matrix.zero(ti.f32, 2, 2), u_x_hat, u_y_hat, mac_psi_y[0, i, j], 2
            )

        # === Step 3: u_hat[2] = 0.5 * (u_hat[1] - u0[0]) ===
        for i, j in ti.ndrange(u_x0.shape[1], u_x0.shape[2]):
            u_x_hat.grad[1, i, j] += 0.5 * u_x_hat.grad[2, i, j]
            u_x0.grad[0, i, j] += -0.5 * u_x_hat.grad[2, i, j]
        for i, j in ti.ndrange(u_y0.shape[1], u_y0.shape[2]):
            u_y_hat.grad[1, i, j] += 0.5 * u_y_hat.grad[2, i, j]
            u_y0.grad[0, i, j] += -0.5 * u_y_hat.grad[2, i, j]

        # === Step 2: u_hat[1] = F[N]^T * u_hat[0](interp at phi[N]) ===
        for i, j in ti.ndrange(u_x0.shape[1], u_x0.shape[2]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, mac_phi_x[N, i, j], 0)
            mac_F_x.grad[N, i, j] += u_x_hat.grad[1, i, j] * u_out
            u_out_adj = u_x_hat.grad[1, i, j] * mac_F_x[N, i, j]
            mac_phi_x.grad[N, i, j] += self.grid_intp.interp_u_MAC_grad_adjoint(
                u_out_adj, ti.Matrix.zero(ti.f32, 2, 2), u_x_hat, u_y_hat, mac_phi_x[N, i, j], 0
            )

        for i, j in ti.ndrange(u_y0.shape[1], u_y0.shape[2]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, mac_phi_y[N, i, j], 0)
            mac_F_y.grad[N, i, j] += u_y_hat.grad[1, i, j] * u_out
            u_out_adj = u_y_hat.grad[1, i, j] * mac_F_y[N, i, j]
            mac_phi_y.grad[N, i, j] += self.grid_intp.interp_u_MAC_grad_adjoint(
                u_out_adj, ti.Matrix.zero(ti.f32, 2, 2), u_x_hat, u_y_hat, mac_phi_y[N, i, j], 0
            )

        # === Step 1: u_hat[0] = T[0]^T * u0[0](interp at psi[0]) ===
        for i, j in ti.ndrange(u_x0.shape[1], u_x0.shape[2]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, mac_psi_x[0, i, j], 0)
            mac_T_x.grad[0, i, j] += u_x_hat.grad[0, i, j] * u_out
            u_out_adj = u_x_hat.grad[0, i, j] * mac_T_x[0, i, j]
            mac_psi_x.grad[0, i, j] += self.grid_intp.interp_u_MAC_grad_adjoint(
                u_out_adj, ti.Matrix.zero(ti.f32, 2, 2), u_x0, u_y0, mac_psi_x[0, i, j], 0
            )

        for i, j in ti.ndrange(u_y0.shape[1], u_y0.shape[2]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, mac_psi_y[0, i, j], 0)
            mac_T_y.grad[0, i, j] += u_y_hat.grad[0, i, j] * u_out
            u_out_adj = u_y_hat.grad[0, i, j] * mac_T_y[0, i, j]
            mac_psi_y.grad[0, i, j] += self.grid_intp.interp_u_MAC_grad_adjoint(
                u_out_adj, ti.Matrix.zero(ti.f32, 2, 2), u_x0, u_y0, mac_psi_y[0, i, j], 0
            )

    @ti.kernel
    def BFECC2D_adjoint_reduced_final(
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
        # Step 4: u1[N+1] = u_hat[0] - T[0]^T * u_hat[2](interp at psi[0])
        for i, j in ti.ndrange(u_x0.shape[1], u_x0.shape[2]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, mac_psi_x[0, i, j], 2)
            u_x_hat.grad[0, i, j] += u_x1.grad[N + 1, i, j]
            mac_T_x.grad[0, i, j] += -u_x1.grad[N + 1, i, j] * u_out
            u_out_adj = -u_x1.grad[N + 1, i, j] * mac_T_x[0, i, j]
            mac_psi_x.grad[0, i, j] += self.grid_intp.interp_u_MAC_grad_adjoint(
                u_out_adj,
                ti.Matrix.zero(ti.f32, 2, 2),
                u_x_hat,
                u_y_hat,
                mac_psi_x[0, i, j],
                2,
                use_update_alpha=False,
                use_update_vf=False,
            )
            # ? debug: store intermediate adjoints
            for d in ti.static(range(self.dim)):
                self.pfm_grid.interm_interp_adj1[d][i, j] = u_out_adj[d]
                self.pfm_grid.interm_partial_adj1[d][i, j] = ti.Vector.zero(ti.f32, 2)
            self.pfm_grid.interm_x1[i, j] = mac_psi_x[0, i, j]

        for i, j in ti.ndrange(u_y0.shape[1], u_y0.shape[2]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, mac_psi_y[0, i, j], 2)
            u_y_hat.grad[0, i, j] += u_y1.grad[N + 1, i, j]
            mac_T_y.grad[0, i, j] += -u_y1.grad[N + 1, i, j] * u_out
            u_out_adj = -u_y1.grad[N + 1, i, j] * mac_T_y[0, i, j]
            mac_psi_y.grad[0, i, j] += self.grid_intp.interp_u_MAC_grad_adjoint(
                u_out_adj,
                ti.Matrix.zero(ti.f32, 2, 2),
                u_x_hat,
                u_y_hat,
                mac_psi_y[0, i, j],
                2,
                use_update_alpha=False,
                use_update_vf=False,
            )
            # ? debug: store intermediate adjoints
            for d in ti.static(range(self.dim)):
                self.pfm_grid.interm_interp_adj2[d][i, j] = u_out_adj[d]
                self.pfm_grid.interm_partial_adj2[d][i, j] = ti.Vector.zero(ti.f32, 2)
            self.pfm_grid.interm_x2[i, j] = mac_psi_y[0, i, j]

    @ti.kernel
    def BFECC2D_adjoint_reduced_backward(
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
        # Step 3: u_hat[2] = 0.5*(u_hat[1] - u0[0])
        for i, j in ti.ndrange(u_x0.shape[1], u_x0.shape[2]):
            u_x_hat.grad[1, i, j] += 0.5 * u_x_hat.grad[2, i, j]
            u_x0.grad[0, i, j] += -0.5 * u_x_hat.grad[2, i, j]
        for i, j in ti.ndrange(u_y0.shape[1], u_y0.shape[2]):
            u_y_hat.grad[1, i, j] += 0.5 * u_y_hat.grad[2, i, j]
            u_y0.grad[0, i, j] += -0.5 * u_y_hat.grad[2, i, j]

        # Step 2: u_hat[1] = F[N]^T * u_hat[0](interp at phi[N])
        for i, j in ti.ndrange(u_x0.shape[1], u_x0.shape[2]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, mac_phi_x[N, i, j], 0)
            mac_F_x.grad[N, i, j] += u_x_hat.grad[1, i, j] * u_out
            u_out_adj = u_x_hat.grad[1, i, j] * mac_F_x[N, i, j]
            mac_phi_x.grad[N, i, j] += self.grid_intp.interp_u_MAC_grad_adjoint(
                u_out_adj,
                ti.Matrix.zero(ti.f32, 2, 2),
                u_x_hat,
                u_y_hat,
                mac_phi_x[N, i, j],
                0,
                use_update_alpha=False,
                use_update_vf=False,
            )
            # ? debug: store intermediate adjoints
            for d in ti.static(range(self.dim)):
                self.pfm_grid.interm_interp_adj1[d][i, j] = u_out_adj[d]
                self.pfm_grid.interm_partial_adj1[d][i, j] = ti.Vector.zero(ti.f32, 2)
            self.pfm_grid.interm_x1[i, j] = mac_phi_x[0, i, j]

        for i, j in ti.ndrange(u_y0.shape[1], u_y0.shape[2]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, mac_phi_y[N, i, j], 0)
            mac_F_y.grad[N, i, j] += u_y_hat.grad[1, i, j] * u_out
            u_out_adj = u_y_hat.grad[1, i, j] * mac_F_y[N, i, j]
            mac_phi_y.grad[N, i, j] += self.grid_intp.interp_u_MAC_grad_adjoint(
                u_out_adj,
                ti.Matrix.zero(ti.f32, 2, 2),
                u_x_hat,
                u_y_hat,
                mac_phi_y[N, i, j],
                0,
                use_update_alpha=False,
                use_update_vf=False,
            )
            # ? debug: store intermediate adjoints
            for d in ti.static(range(self.dim)):
                self.pfm_grid.interm_interp_adj2[d][i, j] = u_out_adj[d]
                self.pfm_grid.interm_partial_adj2[d][i, j] = ti.Vector.zero(ti.f32, 2)
            self.pfm_grid.interm_x2[i, j] = mac_phi_y[0, i, j]

    @ti.kernel
    def BFECC2D_adjoint_reduced_forward(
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
        # Step 1: u_hat[0] = T[0]^T * u0[0](interp at psi[0])
        for i, j in ti.ndrange(u_x0.shape[1], u_x0.shape[2]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, mac_psi_x[0, i, j], 0)
            mac_T_x.grad[0, i, j] += u_x_hat.grad[0, i, j] * u_out
            u_out_adj = u_x_hat.grad[0, i, j] * mac_T_x[0, i, j]
            mac_psi_x.grad[0, i, j] += self.grid_intp.interp_u_MAC_grad_adjoint(
                u_out_adj,
                ti.Matrix.zero(ti.f32, 2, 2),
                u_x0,
                u_y0,
                mac_psi_x[0, i, j],
                0,
                use_update_alpha=False,
                use_update_vf=False,
            )
            # ? debug: store intermediate adjoints
            for d in ti.static(range(self.dim)):
                self.pfm_grid.interm_interp_adj1[d][i, j] = u_out_adj[d]
                self.pfm_grid.interm_partial_adj1[d][i, j] = ti.Vector.zero(ti.f32, 2)
            self.pfm_grid.interm_x1[i, j] = mac_psi_x[0, i, j]

        for i, j in ti.ndrange(u_y0.shape[1], u_y0.shape[2]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, mac_psi_y[0, i, j], 0)
            mac_T_y.grad[0, i, j] += u_y_hat.grad[0, i, j] * u_out
            u_out_adj = u_y_hat.grad[0, i, j] * mac_T_y[0, i, j]
            mac_psi_y.grad[0, i, j] += self.grid_intp.interp_u_MAC_grad_adjoint(
                u_out_adj,
                ti.Matrix.zero(ti.f32, 2, 2),
                u_x0,
                u_y0,
                mac_psi_y[0, i, j],
                0,
                use_update_alpha=False,
                use_update_vf=False,
            )
            # ? debug: store intermediate adjoints
            for d in ti.static(range(self.dim)):
                self.pfm_grid.interm_interp_adj2[d][i, j] = u_out_adj[d]
                self.pfm_grid.interm_partial_adj2[d][i, j] = ti.Vector.zero(ti.f32, 2)
            self.pfm_grid.interm_x2[i, j] = mac_psi_y[0, i, j]

    @ti.kernel
    def BFECC2D_adjoint_reduced_vf_alpha(
        self,
        u_x0: ti.template(),
        u_y0: ti.template(),
        tU_mid: int,
    ):
        # ? debug: accumulate intermediate adjoints to vf and alpha
        for i, j in ti.ndrange(u_x0.shape[1], u_x0.shape[2]):
            # adj[0] -> vf[0], alpha[0]
            self.grid_intp.interp_macu_2_grad2D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj1[0],
                self.pfm_grid.interm_partial_adj1[0],
                self.pfm_grid.interm_x1,
                ti.Vector([i, j]),
                u_x0,
                self.level_set.mac_alpha[0].data[0],
                time_step=tU_mid,
                BL_x=0.0,
                BL_y=0.5,
            )
            self.grid_intp.interp_macu_2_grad2D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj2[0],
                self.pfm_grid.interm_partial_adj2[0],
                self.pfm_grid.interm_x2,
                ti.Vector([i, j]),
                u_x0,
                self.level_set.mac_alpha[0].data[0],
                time_step=tU_mid,
                BL_x=0.0,
                BL_y=0.5,
            )
        for i, j in ti.ndrange(u_y0.shape[1], u_y0.shape[2]):
            # adj[1] -> vf[1], alpha[1]
            self.grid_intp.interp_macu_2_grad2D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj1[1],
                self.pfm_grid.interm_partial_adj1[1],
                self.pfm_grid.interm_x1,
                ti.Vector([i, j]),
                u_y0,
                self.level_set.mac_alpha[0].data[1],
                time_step=tU_mid,
                BL_x=0.5,
                BL_y=0.0,
            )
            self.grid_intp.interp_macu_2_grad2D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj2[1],
                self.pfm_grid.interm_partial_adj2[1],
                self.pfm_grid.interm_x2,
                ti.Vector([i, j]),
                u_y0,
                self.level_set.mac_alpha[0].data[1],
                time_step=tU_mid,
                BL_x=0.5,
                BL_y=0.0,
            )

    def BFECC2D_adjoint_reduced(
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
        for d in ti.static(range(self.dim)):
            self.pfm_grid.interm_interp_adj1[d].fill(0.0)
            self.pfm_grid.interm_partial_adj1[d].fill(0.0)

            self.pfm_grid.interm_interp_adj2[d].fill(0.0)
            self.pfm_grid.interm_partial_adj2[d].fill(0.0)

            self.pfm_grid.interm_interp_adj3[d].fill(0.0)
            self.pfm_grid.interm_partial_adj3[d].fill(0.0)

        args = {
            "u_x1": u_x1,
            "u_y1": u_y1,
            "u_x0": u_x0,
            "u_y0": u_y0,
            "u_x_hat": u_x_hat,
            "u_y_hat": u_y_hat,
            "mac_phi_x": mac_phi_x,
            "mac_phi_y": mac_phi_y,
            "mac_F_x": mac_F_x,
            "mac_F_y": mac_F_y,
            "mac_psi_x": mac_psi_x,
            "mac_psi_y": mac_psi_y,
            "mac_T_x": mac_T_x,
            "mac_T_y": mac_T_y,
            "N": N,
        }

        self.BFECC2D_adjoint_reduced_final(**args)
        self.BFECC2D_adjoint_reduced_vf_alpha(u_x_hat, u_y_hat, tU_mid=2)
        self.BFECC2D_adjoint_reduced_backward(**args)
        self.BFECC2D_adjoint_reduced_vf_alpha(u_x_hat, u_y_hat, tU_mid=0)
        self.BFECC2D_adjoint_reduced_forward(**args)
        self.BFECC2D_adjoint_reduced_vf_alpha(u_x0, u_y0, tU_mid=0)

    @ti.kernel
    def BFECC_stablize2D(self, u_x1: ti.template(), u_y1: ti.template(), tU: int):
        # Step 5: clamp(u1[N+1], val_min, val_max)
        # for i, j in ti.ndrange(u_x1.shape[1], u_x1.shape[2]):
        #     u_x1[tU, i, j] = clamp(u_x1[tU, i, j], -1, 1)
        # for i, j in ti.ndrange(u_y1.shape[1], u_y1.shape[2]):
        #     u_y1[tU, i, j] = clamp(u_y1[tU, i, j], -1, 1)

        # ! TRICK: AIR boundary set to zero
        for i in range(self.res[1] + 1):
            u_y1[tU, self.res[0] - 2, i] = u_y1[tU, self.res[0] - 3, i]
            u_y1[tU, self.res[0] - 1, i] = u_y1[tU, self.res[0] - 2, i]

        for i in range(self.res[1]):
            u_x1[tU, self.res[0] - 1, i] = 0.0
            u_x1[tU, self.res[0], i] = 0.0

    @ti.kernel
    def BFECC3D(
        self,
        u_x1: ti.template(),
        u_y1: ti.template(),
        u_z1: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_z0: ti.template(),
        u_x_hat: ti.template(),
        u_y_hat: ti.template(),
        u_z_hat: ti.template(),
        mac_phi_x: ti.template(),
        mac_phi_y: ti.template(),
        mac_phi_z: ti.template(),
        mac_F_x: ti.template(),
        mac_F_y: ti.template(),
        mac_F_z: ti.template(),
        mac_psi_x: ti.template(),
        mac_psi_y: ti.template(),
        mac_psi_z: ti.template(),
        mac_T_x: ti.template(),
        mac_T_y: ti.template(),
        mac_T_z: ti.template(),
        N: int,
    ):
        """
        3D BFECC update:
        u_hat[0] = T[0]^T * u0[0](interp at psi[0])
        u_hat[1] = F[N]^T * u_hat[0](interp at phi[N])
        u_hat[2] = 0.5*(u_hat[1] - u0[0])
        u1[N+1] = u_hat[0] - T[0]^T * u_hat[2](interp at psi[0])
        Choice: clamp(u[N+1], val_min, val_max) and stabilize
        """
        # Step 1: u_hat[0] = T[0]^T * u0[0](interp at psi[0])
        for i, j, k in ti.ndrange(u_x0.shape[1], u_x0.shape[2], u_x0.shape[3]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, mac_psi_x[0, i, j, k], 0)
            u_x_hat[0, i, j, k] = mac_T_x[0, i, j, k].dot(u_out)
        for i, j, k in ti.ndrange(u_y0.shape[1], u_y0.shape[2], u_y0.shape[3]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, mac_psi_y[0, i, j, k], 0)
            u_y_hat[0, i, j, k] = mac_T_y[0, i, j, k].dot(u_out)
        for i, j, k in ti.ndrange(u_z0.shape[1], u_z0.shape[2], u_z0.shape[3]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, mac_psi_z[0, i, j, k], 0)
            u_z_hat[0, i, j, k] = mac_T_z[0, i, j, k].dot(u_out)

        # Step 2: u_hat[1] = F[N]^T * u_hat[0](interp at phi[N])
        for i, j, k in ti.ndrange(u_x0.shape[1], u_x0.shape[2], u_x0.shape[3]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, u_z_hat, mac_phi_x[N, i, j, k], 0)
            u_x_hat[1, i, j, k] = mac_F_x[N, i, j, k].dot(u_out)
        for i, j, k in ti.ndrange(u_y0.shape[1], u_y0.shape[2], u_y0.shape[3]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, u_z_hat, mac_phi_y[N, i, j, k], 0)
            u_y_hat[1, i, j, k] = mac_F_y[N, i, j, k].dot(u_out)
        for i, j, k in ti.ndrange(u_z0.shape[1], u_z0.shape[2], u_z0.shape[3]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, u_z_hat, mac_phi_z[N, i, j, k], 0)
            u_z_hat[1, i, j, k] = mac_F_z[N, i, j, k].dot(u_out)

        # Step 3: u_hat[2] = 0.5*(u_hat[1] - u0[0])
        for i, j, k in ti.ndrange(u_x0.shape[1], u_x0.shape[2], u_x0.shape[3]):
            u_x_hat[2, i, j, k] = 0.5 * (u_x_hat[1, i, j, k] - u_x0[0, i, j, k])
        for i, j, k in ti.ndrange(u_y0.shape[1], u_y0.shape[2], u_y0.shape[3]):
            u_y_hat[2, i, j, k] = 0.5 * (u_y_hat[1, i, j, k] - u_y0[0, i, j, k])
        for i, j, k in ti.ndrange(u_z0.shape[1], u_z0.shape[2], u_z0.shape[3]):
            u_z_hat[2, i, j, k] = 0.5 * (u_z_hat[1, i, j, k] - u_z0[0, i, j, k])

        # Step 4: u1[N+1] = u_hat[0] - T[0]^T * u_hat[2](interp at psi[0])
        for i, j, k in ti.ndrange(u_x0.shape[1], u_x0.shape[2], u_x0.shape[3]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, u_z_hat, mac_psi_x[0, i, j, k], 2)
            u_x1[N + 1, i, j, k] = u_x_hat[0, i, j, k] - mac_T_x[0, i, j, k].dot(u_out)
        for i, j, k in ti.ndrange(u_y0.shape[1], u_y0.shape[2], u_y0.shape[3]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, u_z_hat, mac_psi_y[0, i, j, k], 2)
            u_y1[N + 1, i, j, k] = u_y_hat[0, i, j, k] - mac_T_y[0, i, j, k].dot(u_out)
        for i, j, k in ti.ndrange(u_z0.shape[1], u_z0.shape[2], u_z0.shape[3]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, u_z_hat, mac_psi_z[0, i, j, k], 2)
            u_z1[N + 1, i, j, k] = u_z_hat[0, i, j, k] - mac_T_z[0, i, j, k].dot(u_out)

    @ti.kernel
    def BFECC3D_adjoint(
        self,
        u_x1: ti.template(),
        u_y1: ti.template(),
        u_z1: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_z0: ti.template(),
        u_x_hat: ti.template(),
        u_y_hat: ti.template(),
        u_z_hat: ti.template(),
        mac_phi_x: ti.template(),
        mac_phi_y: ti.template(),
        mac_phi_z: ti.template(),
        mac_F_x: ti.template(),
        mac_F_y: ti.template(),
        mac_F_z: ti.template(),
        mac_psi_x: ti.template(),
        mac_psi_y: ti.template(),
        mac_psi_z: ti.template(),
        mac_T_x: ti.template(),
        mac_T_y: ti.template(),
        mac_T_z: ti.template(),
        N: int,
    ):
        # Step 4: u1[N+1] = u_hat[0] - T[0]^T * u_hat[2](interp at psi[0])
        for i, j, k in ti.ndrange(u_x0.shape[1], u_x0.shape[2], u_x0.shape[3]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, u_z_hat, mac_psi_x[0, i, j, k], 2)
            u_x_hat.grad[0, i, j, k] += u_x1.grad[N + 1, i, j, k]
            mac_T_x.grad[0, i, j, k] += -u_x1.grad[N + 1, i, j, k] * u_out
            u_out_adj = -u_x1.grad[N + 1, i, j, k] * mac_T_x[0, i, j, k]
            mac_psi_x.grad[0, i, j, k] += self.grid_intp.interp_u_MAC_grad_adjoint(
                u_out_adj, ti.Matrix.zero(ti.f32, 3, 3), u_x_hat, u_y_hat, u_z_hat, mac_psi_x[0, i, j, k], 2
            )
        for i, j, k in ti.ndrange(u_y0.shape[1], u_y0.shape[2], u_y0.shape[3]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, u_z_hat, mac_psi_y[0, i, j, k], 2)
            u_y_hat.grad[0, i, j, k] += u_y1.grad[N + 1, i, j, k]
            mac_T_y.grad[0, i, j, k] += -u_y1.grad[N + 1, i, j, k] * u_out
            u_out_adj = -u_y1.grad[N + 1, i, j, k] * mac_T_y[0, i, j, k]
            mac_psi_y.grad[0, i, j, k] += self.grid_intp.interp_u_MAC_grad_adjoint(
                u_out_adj, ti.Matrix.zero(ti.f32, 3, 3), u_x_hat, u_y_hat, u_z_hat, mac_psi_y[0, i, j, k], 2
            )
        for i, j, k in ti.ndrange(u_z0.shape[1], u_z0.shape[2], u_z0.shape[3]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, u_z_hat, mac_psi_z[0, i, j, k], 2)
            u_z_hat.grad[0, i, j, k] += u_z1.grad[N + 1, i, j, k]
            mac_T_z.grad[0, i, j, k] += -u_z1.grad[N + 1, i, j, k] * u_out
            u_out_adj = -u_z1.grad[N + 1, i, j, k] * mac_T_z[0, i, j, k]
            mac_psi_z.grad[0, i, j, k] += self.grid_intp.interp_u_MAC_grad_adjoint(
                u_out_adj, ti.Matrix.zero(ti.f32, 3, 3), u_x_hat, u_y_hat, u_z_hat, mac_psi_z[0, i, j, k], 2
            )

        # Step 3: u_hat[2] = 0.5*(u_hat[1] - u0[0])
        for i, j, k in ti.ndrange(u_x0.shape[1], u_x0.shape[2], u_x0.shape[3]):
            u_x_hat.grad[1, i, j, k] += 0.5 * u_x_hat.grad[2, i, j, k]
            u_x0.grad[0, i, j, k] += -0.5 * u_x_hat.grad[2, i, j, k]
        for i, j, k in ti.ndrange(u_y0.shape[1], u_y0.shape[2], u_y0.shape[3]):
            u_y_hat.grad[1, i, j, k] += 0.5 * u_y_hat.grad[2, i, j, k]
            u_y0.grad[0, i, j, k] += -0.5 * u_y_hat.grad[2, i, j, k]
        for i, j, k in ti.ndrange(u_z0.shape[1], u_z0.shape[2], u_z0.shape[3]):
            u_z_hat.grad[1, i, j, k] += 0.5 * u_z_hat.grad[2, i, j, k]
            u_z0.grad[0, i, j, k] += -0.5 * u_z_hat.grad[2, i, j, k]

        # Step 2: u_hat[1] = F[N]^T * u_hat[0](interp at phi[N])
        for i, j, k in ti.ndrange(u_x0.shape[1], u_x0.shape[2], u_x0.shape[3]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, u_z_hat, mac_phi_x[N, i, j, k], 0)
            mac_F_x.grad[N, i, j, k] += u_x_hat.grad[1, i, j, k] * u_out
            u_out_adj = u_x_hat.grad[1, i, j, k] * mac_F_x[N, i, j, k]
            mac_phi_x.grad[N, i, j, k] += self.grid_intp.interp_u_MAC_grad_adjoint(
                u_out_adj, ti.Matrix.zero(ti.f32, 3, 3), u_x_hat, u_y_hat, u_z_hat, mac_phi_x[N, i, j, k], 0
            )
        for i, j, k in ti.ndrange(u_y0.shape[1], u_y0.shape[2], u_y0.shape[3]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, u_z_hat, mac_phi_y[N, i, j, k], 0)
            mac_F_y.grad[N, i, j, k] += u_y_hat.grad[1, i, j, k] * u_out
            u_out_adj = u_y_hat.grad[1, i, j, k] * mac_F_y[N, i, j, k]
            mac_phi_y.grad[N, i, j, k] += self.grid_intp.interp_u_MAC_grad_adjoint(
                u_out_adj, ti.Matrix.zero(ti.f32, 3, 3), u_x_hat, u_y_hat, u_z_hat, mac_phi_y[N, i, j, k], 0
            )
        for i, j, k in ti.ndrange(u_z0.shape[1], u_z0.shape[2], u_z0.shape[3]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, u_z_hat, mac_phi_z[N, i, j, k], 0)
            mac_F_z.grad[N, i, j, k] += u_z_hat.grad[1, i, j, k] * u_out
            u_out_adj = u_z_hat.grad[1, i, j, k] * mac_F_z[N, i, j, k]
            mac_phi_z.grad[N, i, j, k] += self.grid_intp.interp_u_MAC_grad_adjoint(
                u_out_adj, ti.Matrix.zero(ti.f32, 3, 3), u_x_hat, u_y_hat, u_z_hat, mac_phi_z[N, i, j, k], 0
            )

        # Step 1: u_hat[0] = T[0]^T * u0[0](interp at psi[0])
        for i, j, k in ti.ndrange(u_x0.shape[1], u_x0.shape[2], u_x0.shape[3]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, mac_psi_x[0, i, j, k], 0)
            mac_T_x.grad[0, i, j, k] += u_x_hat.grad[0, i, j, k] * u_out
            u_out_adj = u_x_hat.grad[0, i, j, k] * mac_T_x[0, i, j, k]
            mac_psi_x.grad[0, i, j, k] += self.grid_intp.interp_u_MAC_grad_adjoint(
                u_out_adj, ti.Matrix.zero(ti.f32, 3, 3), u_x0, u_y0, u_z0, mac_psi_x[0, i, j, k], 0
            )
        for i, j, k in ti.ndrange(u_y0.shape[1], u_y0.shape[2], u_y0.shape[3]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, mac_psi_y[0, i, j, k], 0)
            mac_T_y.grad[0, i, j, k] += u_y_hat.grad[0, i, j, k] * u_out
            u_out_adj = u_y_hat.grad[0, i, j, k] * mac_T_y[0, i, j, k]
            mac_psi_y.grad[0, i, j, k] += self.grid_intp.interp_u_MAC_grad_adjoint(
                u_out_adj, ti.Matrix.zero(ti.f32, 3, 3), u_x0, u_y0, u_z0, mac_psi_y[0, i, j, k], 0
            )
        for i, j, k in ti.ndrange(u_z0.shape[1], u_z0.shape[2], u_z0.shape[3]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, mac_psi_z[0, i, j, k], 0)
            mac_T_z.grad[0, i, j, k] += u_z_hat.grad[0, i, j, k] * u_out
            u_out_adj = u_z_hat.grad[0, i, j, k] * mac_T_z[0, i, j, k]
            mac_psi_z.grad[0, i, j, k] += self.grid_intp.interp_u_MAC_grad_adjoint(
                u_out_adj, ti.Matrix.zero(ti.f32, 3, 3), u_x0, u_y0, u_z0, mac_psi_z[0, i, j, k], 0
            )

    @ti.kernel
    def BFECC3D_adjoint_reduced_final(
        self,
        u_x1: ti.template(),
        u_y1: ti.template(),
        u_z1: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_z0: ti.template(),
        u_x_hat: ti.template(),
        u_y_hat: ti.template(),
        u_z_hat: ti.template(),
        mac_phi_x: ti.template(),
        mac_phi_y: ti.template(),
        mac_phi_z: ti.template(),
        mac_F_x: ti.template(),
        mac_F_y: ti.template(),
        mac_F_z: ti.template(),
        mac_psi_x: ti.template(),
        mac_psi_y: ti.template(),
        mac_psi_z: ti.template(),
        mac_T_x: ti.template(),
        mac_T_y: ti.template(),
        mac_T_z: ti.template(),
        N: int,
    ):
        # Step 4: u1[N+1] = u_hat[0] - T[0]^T * u_hat[2](interp at psi[0])
        for i, j, k in ti.ndrange(u_x0.shape[1], u_x0.shape[2], u_x0.shape[3]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, u_z_hat, mac_psi_x[0, i, j, k], 2)
            u_x_hat.grad[0, i, j, k] += u_x1.grad[N + 1, i, j, k]
            mac_T_x.grad[0, i, j, k] += -u_x1.grad[N + 1, i, j, k] * u_out
            u_out_adj = -u_x1.grad[N + 1, i, j, k] * mac_T_x[0, i, j, k]
            mac_psi_x.grad[0, i, j, k] += self.grid_intp.interp_u_MAC_grad_adjoint(
                u_out_adj,
                ti.Matrix.zero(ti.f32, 3, 3),
                u_x_hat,
                u_y_hat,
                u_z_hat,
                mac_psi_x[0, i, j, k],
                2,
                use_update_alpha=False,
                use_update_vf=False,
            )
            # ? debug: store intermediate adjoints
            for d in ti.static(range(self.dim)):
                self.pfm_grid.interm_interp_adj1[d][i, j, k] = u_out_adj[d]
                self.pfm_grid.interm_partial_adj1[d][i, j, k] = ti.Vector.zero(ti.f32, 3)
            self.pfm_grid.interm_x1[i, j, k] = mac_psi_x[0, i, j, k]

        for i, j, k in ti.ndrange(u_y0.shape[1], u_y0.shape[2], u_y0.shape[3]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, u_z_hat, mac_psi_y[0, i, j, k], 2)
            u_y_hat.grad[0, i, j, k] += u_y1.grad[N + 1, i, j, k]
            mac_T_y.grad[0, i, j, k] += -u_y1.grad[N + 1, i, j, k] * u_out
            u_out_adj = -u_y1.grad[N + 1, i, j, k] * mac_T_y[0, i, j, k]
            mac_psi_y.grad[0, i, j, k] += self.grid_intp.interp_u_MAC_grad_adjoint(
                u_out_adj,
                ti.Matrix.zero(ti.f32, 3, 3),
                u_x_hat,
                u_y_hat,
                u_z_hat,
                mac_psi_y[0, i, j, k],
                2,
                use_update_alpha=False,
                use_update_vf=False,
            )
            # ? debug: store intermediate adjoints
            for d in ti.static(range(self.dim)):
                self.pfm_grid.interm_interp_adj2[d][i, j, k] = u_out_adj[d]
                self.pfm_grid.interm_partial_adj2[d][i, j, k] = ti.Vector.zero(ti.f32, 3)
            self.pfm_grid.interm_x2[i, j, k] = mac_psi_y[0, i, j, k]

        for i, j, k in ti.ndrange(u_z0.shape[1], u_z0.shape[2], u_z0.shape[3]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, u_z_hat, mac_psi_z[0, i, j, k], 2)
            u_z_hat.grad[0, i, j, k] += u_z1.grad[N + 1, i, j, k]
            mac_T_z.grad[0, i, j, k] += -u_z1.grad[N + 1, i, j, k] * u_out
            u_out_adj = -u_z1.grad[N + 1, i, j, k] * mac_T_z[0, i, j, k]
            mac_psi_z.grad[0, i, j, k] += self.grid_intp.interp_u_MAC_grad_adjoint(
                u_out_adj,
                ti.Matrix.zero(ti.f32, 3, 3),
                u_x_hat,
                u_y_hat,
                u_z_hat,
                mac_psi_z[0, i, j, k],
                2,
                use_update_alpha=False,
                use_update_vf=False,
            )
            # ? debug: store intermediate adjoints
            for d in ti.static(range(self.dim)):
                self.pfm_grid.interm_interp_adj3[d][i, j, k] = u_out_adj[d]
                self.pfm_grid.interm_partial_adj3[d][i, j, k] = ti.Vector.zero(ti.f32, 3)
            self.pfm_grid.interm_x3[i, j, k] = mac_psi_z[0, i, j, k]

    @ti.kernel
    def BFECC3D_adjoint_reduced_backward(
        self,
        u_x1: ti.template(),
        u_y1: ti.template(),
        u_z1: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_z0: ti.template(),
        u_x_hat: ti.template(),
        u_y_hat: ti.template(),
        u_z_hat: ti.template(),
        mac_phi_x: ti.template(),
        mac_phi_y: ti.template(),
        mac_phi_z: ti.template(),
        mac_F_x: ti.template(),
        mac_F_y: ti.template(),
        mac_F_z: ti.template(),
        mac_psi_x: ti.template(),
        mac_psi_y: ti.template(),
        mac_psi_z: ti.template(),
        mac_T_x: ti.template(),
        mac_T_y: ti.template(),
        mac_T_z: ti.template(),
        N: int,
    ):
        # Step 3: u_hat[2] = 0.5*(u_hat[1] - u0[0])
        for i, j, k in ti.ndrange(u_x0.shape[1], u_x0.shape[2], u_x0.shape[3]):
            u_x_hat.grad[1, i, j, k] += 0.5 * u_x_hat.grad[2, i, j, k]
            u_x0.grad[0, i, j, k] += -0.5 * u_x_hat.grad[2, i, j, k]
        for i, j, k in ti.ndrange(u_y0.shape[1], u_y0.shape[2], u_y0.shape[3]):
            u_y_hat.grad[1, i, j, k] += 0.5 * u_y_hat.grad[2, i, j, k]
            u_y0.grad[0, i, j, k] += -0.5 * u_y_hat.grad[2, i, j, k]
        for i, j, k in ti.ndrange(u_z0.shape[1], u_z0.shape[2], u_z0.shape[3]):
            u_z_hat.grad[1, i, j, k] += 0.5 * u_z_hat.grad[2, i, j, k]
            u_z0.grad[0, i, j, k] += -0.5 * u_z_hat.grad[2, i, j, k]

        # Step 2: u_hat[1] = F[N]^T * u_hat[0](interp at phi[N])
        for i, j, k in ti.ndrange(u_x0.shape[1], u_x0.shape[2], u_x0.shape[3]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, u_z_hat, mac_phi_x[N, i, j, k], 0)
            mac_F_x.grad[N, i, j, k] += u_x_hat.grad[1, i, j, k] * u_out
            u_out_adj = u_x_hat.grad[1, i, j, k] * mac_F_x[N, i, j, k]
            mac_phi_x.grad[N, i, j, k] += self.grid_intp.interp_u_MAC_grad_adjoint(
                u_out_adj,
                ti.Matrix.zero(ti.f32, 3, 3),
                u_x_hat,
                u_y_hat,
                u_z_hat,
                mac_phi_x[N, i, j, k],
                0,
                use_update_alpha=False,
                use_update_vf=False,
            )
            # ? debug: store intermediate adjoints
            for d in ti.static(range(self.dim)):
                self.pfm_grid.interm_interp_adj1[d][i, j, k] = u_out_adj[d]
                self.pfm_grid.interm_partial_adj1[d][i, j, k] = ti.Vector.zero(ti.f32, 3)
            self.pfm_grid.interm_x1[i, j, k] = mac_phi_x[0, i, j, k]

        for i, j, k in ti.ndrange(u_y0.shape[1], u_y0.shape[2], u_y0.shape[3]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, u_z_hat, mac_phi_y[N, i, j, k], 0)
            mac_F_y.grad[N, i, j, k] += u_y_hat.grad[1, i, j, k] * u_out
            u_out_adj = u_y_hat.grad[1, i, j, k] * mac_F_y[N, i, j, k]
            mac_phi_y.grad[N, i, j, k] += self.grid_intp.interp_u_MAC_grad_adjoint(
                u_out_adj,
                ti.Matrix.zero(ti.f32, 3, 3),
                u_x_hat,
                u_y_hat,
                u_z_hat,
                mac_phi_y[N, i, j, k],
                0,
                use_update_alpha=False,
                use_update_vf=False,
            )
            # ? debug: store intermediate adjoints
            for d in ti.static(range(self.dim)):
                self.pfm_grid.interm_interp_adj2[d][i, j, k] = u_out_adj[d]
                self.pfm_grid.interm_partial_adj2[d][i, j, k] = ti.Vector.zero(ti.f32, 3)
            self.pfm_grid.interm_x2[i, j, k] = mac_phi_y[0, i, j, k]

        for i, j, k in ti.ndrange(u_z0.shape[1], u_z0.shape[2], u_z0.shape[3]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, u_z_hat, mac_phi_z[N, i, j, k], 0)
            mac_F_z.grad[N, i, j, k] += u_z_hat.grad[1, i, j, k] * u_out
            u_out_adj = u_z_hat.grad[1, i, j, k] * mac_F_z[N, i, j, k]
            mac_phi_z.grad[N, i, j, k] += self.grid_intp.interp_u_MAC_grad_adjoint(
                u_out_adj,
                ti.Matrix.zero(ti.f32, 3, 3),
                u_x_hat,
                u_y_hat,
                u_z_hat,
                mac_phi_z[N, i, j, k],
                0,
                use_update_alpha=False,
                use_update_vf=False,
            )
            # ? debug: store intermediate adjoints
            for d in ti.static(range(self.dim)):
                self.pfm_grid.interm_interp_adj3[d][i, j, k] = u_out_adj[d]
                self.pfm_grid.interm_partial_adj3[d][i, j, k] = ti.Vector.zero(ti.f32, 3)
            self.pfm_grid.interm_x3[i, j, k] = mac_phi_z[0, i, j, k]

    @ti.kernel
    def BFECC3D_adjoint_reduced_forward(
        self,
        u_x1: ti.template(),
        u_y1: ti.template(),
        u_z1: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_z0: ti.template(),
        u_x_hat: ti.template(),
        u_y_hat: ti.template(),
        u_z_hat: ti.template(),
        mac_phi_x: ti.template(),
        mac_phi_y: ti.template(),
        mac_phi_z: ti.template(),
        mac_F_x: ti.template(),
        mac_F_y: ti.template(),
        mac_F_z: ti.template(),
        mac_psi_x: ti.template(),
        mac_psi_y: ti.template(),
        mac_psi_z: ti.template(),
        mac_T_x: ti.template(),
        mac_T_y: ti.template(),
        mac_T_z: ti.template(),
        N: int,
    ):
        # Step 1: u_hat[0] = T[0]^T * u0[0](interp at psi[0])
        for i, j, k in ti.ndrange(u_x0.shape[1], u_x0.shape[2], u_x0.shape[3]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, mac_psi_x[0, i, j, k], 0)
            mac_T_x.grad[0, i, j, k] += u_x_hat.grad[0, i, j, k] * u_out
            u_out_adj = u_x_hat.grad[0, i, j, k] * mac_T_x[0, i, j, k]
            mac_psi_x.grad[0, i, j, k] += self.grid_intp.interp_u_MAC_grad_adjoint(
                u_out_adj,
                ti.Matrix.zero(ti.f32, 3, 3),
                u_x0,
                u_y0,
                u_z0,
                mac_psi_x[0, i, j, k],
                0,
                use_update_alpha=False,
                use_update_vf=False,
            )
            # ? debug: store intermediate adjoints
            for d in ti.static(range(self.dim)):
                self.pfm_grid.interm_interp_adj1[d][i, j, k] = u_out_adj[d]
                self.pfm_grid.interm_partial_adj1[d][i, j, k] = ti.Vector.zero(ti.f32, 3)
            self.pfm_grid.interm_x1[i, j, k] = mac_psi_x[0, i, j, k]

        for i, j, k in ti.ndrange(u_y0.shape[1], u_y0.shape[2], u_y0.shape[3]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, mac_psi_y[0, i, j, k], 0)
            mac_T_y.grad[0, i, j, k] += u_y_hat.grad[0, i, j, k] * u_out
            u_out_adj = u_y_hat.grad[0, i, j, k] * mac_T_y[0, i, j, k]
            mac_psi_y.grad[0, i, j, k] += self.grid_intp.interp_u_MAC_grad_adjoint(
                u_out_adj,
                ti.Matrix.zero(ti.f32, 3, 3),
                u_x0,
                u_y0,
                u_z0,
                mac_psi_y[0, i, j, k],
                0,
                use_update_alpha=False,
                use_update_vf=False,
            )
            # ? debug: store intermediate adjoints
            for d in ti.static(range(self.dim)):
                self.pfm_grid.interm_interp_adj2[d][i, j, k] = u_out_adj[d]
                self.pfm_grid.interm_partial_adj2[d][i, j, k] = ti.Vector.zero(ti.f32, 3)
            self.pfm_grid.interm_x2[i, j, k] = mac_psi_y[0, i, j, k]

        for i, j, k in ti.ndrange(u_z0.shape[1], u_z0.shape[2], u_z0.shape[3]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, mac_psi_z[0, i, j, k], 0)
            mac_T_z.grad[0, i, j, k] += u_z_hat.grad[0, i, j, k] * u_out
            u_out_adj = u_z_hat.grad[0, i, j, k] * mac_T_z[0, i, j, k]
            mac_psi_z.grad[0, i, j, k] += self.grid_intp.interp_u_MAC_grad_adjoint(
                u_out_adj,
                ti.Matrix.zero(ti.f32, 3, 3),
                u_x0,
                u_y0,
                u_z0,
                mac_psi_z[0, i, j, k],
                0,
                use_update_alpha=False,
                use_update_vf=False,
            )
            # ? debug: store intermediate adjoints
            for d in ti.static(range(self.dim)):
                self.pfm_grid.interm_interp_adj3[d][i, j, k] = u_out_adj[d]
                self.pfm_grid.interm_partial_adj3[d][i, j, k] = ti.Vector.zero(ti.f32, 3)
            self.pfm_grid.interm_x3[i, j, k] = mac_psi_z[0, i, j, k]

    @ti.kernel
    def BFECC3D_adjoint_reduced_vf_alpha(
        self,
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_z0: ti.template(),
        tU_mid: int,
    ):
        # ? debug: accumulate intermediate adjoints to vf and alpha
        for i, j, k in ti.ndrange(u_x0.shape[1], u_x0.shape[2], u_x0.shape[3]):
            # adj[0] -> vf[0], alpha[0]
            self.grid_intp.interp_macu_3_grad3D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj1[0],
                self.pfm_grid.interm_partial_adj1[0],
                self.pfm_grid.interm_x1,
                ti.Vector([i, j, k]),
                u_x0,
                self.level_set.mac_alpha[0].data[0],
                time_step=tU_mid,
                BL_x=0.0,
                BL_y=0.5,
                BL_z=0.5,
            )
            self.grid_intp.interp_macu_3_grad3D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj2[0],
                self.pfm_grid.interm_partial_adj2[0],
                self.pfm_grid.interm_x2,
                ti.Vector([i, j, k]),
                u_x0,
                self.level_set.mac_alpha[0].data[0],
                time_step=tU_mid,
                BL_x=0.0,
                BL_y=0.5,
                BL_z=0.5,
            )
            self.grid_intp.interp_macu_3_grad3D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj3[0],
                self.pfm_grid.interm_partial_adj3[0],
                self.pfm_grid.interm_x3,
                ti.Vector([i, j, k]),
                u_x0,
                self.level_set.mac_alpha[0].data[0],
                time_step=tU_mid,
                BL_x=0.0,
                BL_y=0.5,
                BL_z=0.5,
            )
        for i, j, k in ti.ndrange(u_y0.shape[1], u_y0.shape[2], u_y0.shape[3]):
            # adj[1] -> vf[1], alpha[1]
            self.grid_intp.interp_macu_3_grad3D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj1[1],
                self.pfm_grid.interm_partial_adj1[1],
                self.pfm_grid.interm_x1,
                ti.Vector([i, j, k]),
                u_y0,
                self.level_set.mac_alpha[0].data[1],
                time_step=tU_mid,
                BL_x=0.5,
                BL_y=0.0,
                BL_z=0.5,
            )
            self.grid_intp.interp_macu_3_grad3D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj2[1],
                self.pfm_grid.interm_partial_adj2[1],
                self.pfm_grid.interm_x2,
                ti.Vector([i, j, k]),
                u_y0,
                self.level_set.mac_alpha[0].data[1],
                time_step=tU_mid,
                BL_x=0.5,
                BL_y=0.0,
                BL_z=0.5,
            )
            self.grid_intp.interp_macu_3_grad3D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj3[1],
                self.pfm_grid.interm_partial_adj3[1],
                self.pfm_grid.interm_x3,
                ti.Vector([i, j, k]),
                u_y0,
                self.level_set.mac_alpha[0].data[1],
                time_step=tU_mid,
                BL_x=0.5,
                BL_y=0.0,
                BL_z=0.5,
            )
        for i, j, k in ti.ndrange(u_z0.shape[1], u_z0.shape[2], u_z0.shape[3]):
            # adj[2] -> vf[2], alpha[2]
            self.grid_intp.interp_macu_3_grad3D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj1[2],
                self.pfm_grid.interm_partial_adj1[2],
                self.pfm_grid.interm_x1,
                ti.Vector([i, j, k]),
                u_z0,
                self.level_set.mac_alpha[0].data[2],
                time_step=tU_mid,
                BL_x=0.5,
                BL_y=0.5,
                BL_z=0.0,
            )
            self.grid_intp.interp_macu_3_grad3D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj2[2],
                self.pfm_grid.interm_partial_adj2[2],
                self.pfm_grid.interm_x2,
                ti.Vector([i, j, k]),
                u_z0,
                self.level_set.mac_alpha[0].data[2],
                time_step=tU_mid,
                BL_x=0.5,
                BL_y=0.5,
                BL_z=0.0,
            )
            self.grid_intp.interp_macu_3_grad3D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj3[2],
                self.pfm_grid.interm_partial_adj3[2],
                self.pfm_grid.interm_x3,
                ti.Vector([i, j, k]),
                u_z0,
                self.level_set.mac_alpha[0].data[2],
                time_step=tU_mid,
                BL_x=0.5,
                BL_y=0.5,
                BL_z=0.0,
            )

    def BFECC3D_adjoint_reduced(
        self,
        u_x1: ti.template(),
        u_y1: ti.template(),
        u_z1: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_z0: ti.template(),
        u_x_hat: ti.template(),
        u_y_hat: ti.template(),
        u_z_hat: ti.template(),
        mac_phi_x: ti.template(),
        mac_phi_y: ti.template(),
        mac_phi_z: ti.template(),
        mac_F_x: ti.template(),
        mac_F_y: ti.template(),
        mac_F_z: ti.template(),
        mac_psi_x: ti.template(),
        mac_psi_y: ti.template(),
        mac_psi_z: ti.template(),
        mac_T_x: ti.template(),
        mac_T_y: ti.template(),
        mac_T_z: ti.template(),
        N: int,
    ):
        for d in ti.static(range(self.dim)):
            self.pfm_grid.interm_interp_adj1[d].fill(0.0)
            self.pfm_grid.interm_partial_adj1[d].fill(0.0)

            self.pfm_grid.interm_interp_adj2[d].fill(0.0)
            self.pfm_grid.interm_partial_adj2[d].fill(0.0)

            self.pfm_grid.interm_interp_adj3[d].fill(0.0)
            self.pfm_grid.interm_partial_adj3[d].fill(0.0)

        args = {
            "u_x1": u_x1,
            "u_y1": u_y1,
            "u_z1": u_z1,
            "u_x0": u_x0,
            "u_y0": u_y0,
            "u_z0": u_z0,
            "u_x_hat": u_x_hat,
            "u_y_hat": u_y_hat,
            "u_z_hat": u_z_hat,
            "mac_phi_x": mac_phi_x,
            "mac_phi_y": mac_phi_y,
            "mac_phi_z": mac_phi_z,
            "mac_F_x": mac_F_x,
            "mac_F_y": mac_F_y,
            "mac_F_z": mac_F_z,
            "mac_psi_x": mac_psi_x,
            "mac_psi_y": mac_psi_y,
            "mac_psi_z": mac_psi_z,
            "mac_T_x": mac_T_x,
            "mac_T_y": mac_T_y,
            "mac_T_z": mac_T_z,
            "N": N,
        }

        self.BFECC3D_adjoint_reduced_final(**args)
        self.BFECC3D_adjoint_reduced_vf_alpha(u_x_hat, u_y_hat, u_z_hat, tU_mid=2)
        self.BFECC3D_adjoint_reduced_backward(**args)
        self.BFECC3D_adjoint_reduced_vf_alpha(u_x_hat, u_y_hat, u_z_hat, tU_mid=0)
        self.BFECC3D_adjoint_reduced_forward(**args)
        self.BFECC3D_adjoint_reduced_vf_alpha(u_x0, u_y0, u_z0, tU_mid=0)

    @ti.kernel
    def BFECC_stablize3D(self, u_x1: ti.template(), u_y1: ti.template(), u_z1: ti.template(), tU: int):
        # Step 5: clamp(u1[tU], val_min, val_max)
        # threshold = 1.0
        # for i, j, k in ti.ndrange(u_x1.shape[1], u_x1.shape[2], u_x1.shape[3]):
        #     u_x1[tU, i, j, k] = clamp(u_x1[tU, i, j, k], -threshold, threshold)
        # for i, j, k in ti.ndrange(u_y1.shape[1], u_y1.shape[2], u_y1.shape[3]):
        #     u_y1[tU, i, j, k] = clamp(u_y1[tU, i, j, k], -threshold, threshold)
        # for i, j, k in ti.ndrange(u_z1.shape[1], u_z1.shape[2], u_z1.shape[3]):
        #     u_z1[tU, i, j, k] = clamp(u_z1[tU, i, j, k], -threshold, threshold)

        # ! TRICK: AIR boundary set to zero
        # for i, k in ti.ndrange(self.res[1] + 1, self.res[2]):
        #     u_y1[tU, self.res[0] - 2, i, k] = u_y1[tU, self.res[0] - 3, i, k]
        #     u_y1[tU, self.res[0] - 1, i, k] = u_y1[tU, self.res[0] - 2, i, k]
        # for i, j in ti.ndrange(self.res[1], self.res[2] + 1):
        #     u_z1[tU, self.res[0] - 2, i, j] = u_z1[tU, self.res[0] - 3, i, j]
        #     u_z1[tU, self.res[0] - 1, i, j] = u_z1[tU, self.res[0] - 2, i, j]

        # for j, k in ti.ndrange(self.res[1], self.res[2]):
        #     u_x1[tU, self.res[0] - 1, j, k] = 0.0
        #     u_x1[tU, self.res[0], j, k] = 0.0

        for i, k in ti.ndrange(self.res[0], self.res[2]):
            u_y1[tU, i, self.res[1] - 1, k] = 0.0
            u_y1[tU, i, self.res[1], k] = 0.0

    # Velocity extraplation
    @ti.kernel
    def mark_valid2D(
        self,
        is_valid: ti.template(),
        mac_alpha: ti.template(),
    ):
        for i, j in ti.ndrange(mac_alpha.shape[0], mac_alpha.shape[1]):
            # if mac_alpha[i, j] > eps:
            if mac_alpha[i, j] > 1.0 - eps:
                is_valid[i, j] = level_set_utils.FLUID
            else:
                is_valid[i, j] = level_set_utils.SOLID

    @ti.kernel
    def mark_valid3D(
        self,
        is_valid: ti.template(),
        mac_alpha: ti.template(),
    ):
        for i, j, k in ti.ndrange(mac_alpha.shape[0], mac_alpha.shape[1], mac_alpha.shape[2]):
            # if mac_alpha[i, j, k] > eps:
            if mac_alpha[i, j, k] > 1.0 - eps:
                is_valid[i, j, k] = level_set_utils.FLUID
            else:
                is_valid[i, j, k] = level_set_utils.SOLID

    @ti.func
    def diffuse_weight(self, alpha: float):
        """
        input: alpha in [0, 1]
        output: w(alpha), w(0)=1, w(1)=0
        """
        # return (1.0 - alpha) ** 4
        return 1.0 - alpha

    @ti.kernel
    def diffuse_velocity2D(
        self,
        is_valid: ti.template(),
        u_x: ti.template(),
        alpha_x: ti.template(),
        damping_ratio: float,
        level: int,
        tU: int,
        use_update_velocity: int,
    ):
        """
        Coloring method to extrapolate velocity in 2D
        use -1, -2, ..., -L to mark extrapolated invalid region in different levels
        the larger alpha is, the earlier it gets extraplated
        """
        for i, j in ti.ndrange(u_x.shape[1], u_x.shape[2]):
            if is_valid[i, j] != level_set_utils.FLUID and is_valid[i, j] >= 0:  # not fluid and not extraplated
                count = 0
                sum_u = 0.0
                # level=-1: extraplate semi-fluid mac grid
                if level == -1 and alpha_x[i, j] > eps:
                    for di, dj in ti.ndrange((-1, 2), (-1, 2)):
                        ni, nj = i + di, j + dj
                        if 0 <= ni < u_x.shape[1] and 0 <= nj < u_x.shape[2]:
                            if is_valid[ni, nj] == level_set_utils.FLUID:  # neighbor is fluid
                                count += 1
                                sum_u += u_x[tU, ni, nj]

                # level < -1: extraplate fully-solid mac grid
                if level < -1:
                    for di, dj in ti.ndrange((-1, 2), (-1, 2)):
                        ni, nj = i + di, j + dj
                        if 0 <= ni < u_x.shape[1] and 0 <= nj < u_x.shape[2]:
                            # neighbor is fluid or already extrapolated in a previous level
                            if is_valid[ni, nj] == level_set_utils.FLUID or level < is_valid[ni, nj] < 0:
                                count += 1
                                sum_u += u_x[tU, ni, nj]

                if count > 0:
                    if use_update_velocity == 1:
                        w_extrap = self.diffuse_weight(alpha_x[i, j])
                        damping_factor = ti.exp(-damping_ratio * (1.0 - alpha_x[i, j]))
                        u_x[tU, i, j] = (
                            w_extrap * sum_u / count + (1 - w_extrap) * u_x[tU, i, j]
                        ) * damping_factor  # blend with original value and apply damping
                    is_valid[i, j] = level

    @ti.kernel
    def diffuse_velocity2D_fastmarching(
        self,
        is_valid: ti.template(),
        u_x: ti.template(),
        alpha_x: ti.template(),
        radius: float,
        tU: int,
    ):
        """
        Apply soft fast marching method to extrapolate velocity in 3D.
        """
        for i, j in ti.ndrange(u_x.shape[1], u_x.shape[2]):
            if is_valid[i, j] != level_set_utils.FLUID:
                R = int(radius)
                min_d = 1e6
                min_u = 1e6
                for di, dj in ti.ndrange((-R, R + 1), (-R, R + 1)):
                    ni, nj = i + di, j + dj
                    dist2 = di * di + dj * dj + eps
                    if 0 <= ni < u_x.shape[1] and 0 <= nj < u_x.shape[2]:
                        if dist2 < min_d and is_valid[ni, nj] == level_set_utils.FLUID:
                            min_d = dist2
                            min_u = u_x[tU, ni, nj]

                if min_d < 1e6:
                    u_x[tU, i, j] = min_u

    @ti.kernel
    def diffuse_velocity2D_adjoint(
        self,
        is_valid: ti.template(),
        u_x: ti.template(),
        alpha_x: ti.template(),
        damping_ratio: float,
        level: int,
        tU: int,
    ):
        """
        Coloring method has better differentiability.
        extraplated velocity backpropagate level by level.
        """
        for i, j in ti.ndrange(u_x.shape[1], u_x.shape[2]):
            if is_valid[i, j] == level:  # extraplated at this level
                # recover the former u_x
                count = 0
                sum_u = 0.0
                for di, dj in ti.ndrange((-1, 2), (-1, 2)):
                    ni, nj = i + di, j + dj
                    if 0 <= ni < u_x.shape[1] and 0 <= nj < u_x.shape[2]:
                        if is_valid[ni, nj] == level_set_utils.FLUID or level < is_valid[ni, nj] < 0:  # fluid or extraplated
                            count += 1
                            sum_u += u_x[tU, ni, nj]

                damping_factor = ti.exp(-damping_ratio * (1.0 - alpha_x[i, j]))
                u_x[tU, i, j] = (u_x[tU, i, j] / damping_factor - (1 - alpha_x[i, j]) * sum_u / count) / (alpha_x[i, j] + eps)

                # backpropagate
                sum_u_adj = u_x.grad[tU, i, j] * (1 - alpha_x[i, j]) / count * damping_factor
                damping_factor_adj = u_x.grad[tU, i, j] * ((1 - alpha_x[i, j]) * sum_u / count + alpha_x[i, j] * u_x[tU, i, j])

                alpha_x.grad[i, j] += (
                    u_x.grad[tU, i, j] * (u_x[tU, i, j] - sum_u / count) * damping_factor + damping_ratio * damping_factor * damping_factor_adj
                )
                u_x.grad[tU, i, j] *= alpha_x[i, j] * damping_factor

                for di, dj in ti.ndrange((-1, 2), (-1, 2)):
                    ni, nj = i + di, j + dj
                    if 0 <= ni < u_x.shape[1] and 0 <= nj < u_x.shape[2]:
                        if is_valid[ni, nj] == level_set_utils.FLUID or level < is_valid[ni, nj] < 0:  # fluid or extraplated
                            u_x.grad[tU, ni, nj] += sum_u_adj

    @ti.kernel
    def diffuse_velocity3D(
        self,
        is_valid: ti.template(),
        u_x: ti.template(),
        alpha_x: ti.template(),
        damping_ratio: float,
        level: int,
        tU: int,
        use_update_velocity: int,
    ):
        """
        Coloring method to extrapolate velocity in 3D
        use -1, -2, ..., -L to mark extraplated invalid region in different levels
        the larger alpha is, the earlier it gets extraplated
        """
        for i, j, k in ti.ndrange(u_x.shape[1], u_x.shape[2], u_x.shape[3]):
            if is_valid[i, j, k] != level_set_utils.FLUID and is_valid[i, j, k] >= 0:  # not fluid and not extraplated
                count = 0
                sum_u = 0.0
                # level=-1: extraplate semi-fluid mac grid
                if level == -1 and alpha_x[i, j, k] > eps:
                    for di, dj, dk in ti.ndrange((-1, 2), (-1, 2), (-1, 2)):
                        ni, nj, nk = i + di, j + dj, k + dk
                        if 0 <= ni < u_x.shape[1] and 0 <= nj < u_x.shape[2] and 0 <= nk < u_x.shape[3]:
                            if is_valid[ni, nj, nk] == level_set_utils.FLUID:  # neighbor is fluid
                                count += 1
                                sum_u += u_x[tU, ni, nj, nk]

                # level < -1: extraplate fully-solid mac grid
                if level < -1:
                    for di, dj, dk in ti.ndrange((-1, 2), (-1, 2), (-1, 2)):
                        ni, nj, nk = i + di, j + dj, k + dk
                        if 0 <= ni < u_x.shape[1] and 0 <= nj < u_x.shape[2] and 0 <= nk < u_x.shape[3]:
                            if is_valid[ni, nj, nk] == level_set_utils.FLUID or level < is_valid[ni, nj, nk] < 0:  # fluid or extraplated
                                count += 1
                                sum_u += u_x[tU, ni, nj, nk]

                if count > 0:
                    # ? debug
                    # if i == 10 and 0 < j < 95 and 0 < k < 95 and u_x.shape[2] == 97:
                    #     print("diffuse_velocity3D", level, i, j, k, count, sum_u / count, alpha_x[i, j, k])

                    if use_update_velocity == 1:
                        w_extrap = self.diffuse_weight(alpha_x[i, j, k])
                        damping_factor = ti.exp(-damping_ratio * (1.0 - alpha_x[i, j, k]))
                        u_x[tU, i, j, k] = (
                            w_extrap * sum_u / count + (1 - w_extrap) * u_x[tU, i, j, k]
                        ) * damping_factor  # blend with original value and apply damping
                    is_valid[i, j, k] = level

    @ti.kernel
    def diffuse_velocity3D_fastmarching(
        self,
        is_valid: ti.template(),
        u_x: ti.template(),
        alpha_x: ti.template(),
        radius: float,
        tU: int,
    ):
        """
        Apply soft fast marching method to extrapolate velocity in 3D.
        """
        for i, j, k in ti.ndrange(u_x.shape[1], u_x.shape[2], u_x.shape[3]):
            if is_valid[i, j, k] != level_set_utils.FLUID:
                R = int(radius)
                min_d = 1e6
                min_u = 1e6
                for di, dj, dk in ti.ndrange((-R, R + 1), (-R, R + 1), (-R, R + 1)):
                    ni, nj, nk = i + di, j + dj, k + dk
                    dist2 = di * di + dj * dj + dk * dk + eps
                    if 0 <= ni < u_x.shape[1] and 0 <= nj < u_x.shape[2] and 0 <= nk < u_x.shape[3]:
                        if dist2 < min_d and is_valid[ni, nj, nk] == level_set_utils.FLUID:
                            min_d = dist2
                            min_u = u_x[tU, ni, nj, nk]

                if min_d < 1e6:
                    u_x[tU, i, j, k] = min_u

    @ti.kernel
    def diffuse_velocity3D_weighting(
        self,
        is_valid: ti.template(),
        u_x: ti.template(),
        alpha_x: ti.template(),
        grad_phi_x: ti.template(),
        level: int,
        tU: int,
    ):
        for i, j, k in ti.ndrange(u_x.shape[1], u_x.shape[2], u_x.shape[3]):
            if is_valid[i, j, k] != level_set_utils.FLUID and is_valid[i, j, k] >= 0:  # not fluid and not extraplated
                sum_w = 0.0
                sum_u = 0.0
                # level=-1: extraplate semi-fluid mac grid
                if level == -1 and alpha_x[i, j, k] > eps:
                    for di, dj, dk in ti.ndrange((-1, 2), (-1, 2), (-1, 2)):
                        ni, nj, nk = i + di, j + dj, k + dk
                        if 0 <= ni < u_x.shape[1] and 0 <= nj < u_x.shape[2] and 0 <= nk < u_x.shape[3]:
                            if is_valid[ni, nj, nk] == level_set_utils.FLUID:  # neighbor is fluid
                                cos_sim = (ti.Vector([di, dj, dk]).normalized()).dot(grad_phi_x[i, j, k])
                                weight = max(cos_sim**3, 0.0)
                                sum_w += weight
                                sum_u += u_x[tU, ni, nj, nk] * weight

                # level < -1: extraplate fully-solid mac grid
                if level < -1:
                    for di, dj, dk in ti.ndrange((-1, 2), (-1, 2), (-1, 2)):
                        ni, nj, nk = i + di, j + dj, k + dk

                        if 0 <= ni < u_x.shape[1] and 0 <= nj < u_x.shape[2] and 0 <= nk < u_x.shape[3]:
                            if is_valid[ni, nj, nk] == level_set_utils.FLUID or level < is_valid[ni, nj, nk] < 0:  # fluid or extraplated
                                cos_sim = (ti.Vector([di, dj, dk]).normalized()).dot(grad_phi_x[i, j, k])
                                weight = max(cos_sim**3, 0.0)
                                sum_w += weight
                                sum_u += u_x[tU, ni, nj, nk] * weight

                if sum_w > eps:
                    w_extrap = self.diffuse_weight(alpha_x[i, j, k])
                    u_x[tU, i, j, k] = w_extrap * sum_u / sum_w + (1 - w_extrap) * u_x[tU, i, j, k]  # blend with original value
                    is_valid[i, j, k] = level

    @ti.func
    def mls_interp_3D(self, u_x, alpha_x, is_valid, center, level, tU):
        # linear bases [1, x, y, z]
        # solve (P^T W P) a = P^T W f
        ATA = ti.Matrix.zero(ti.f32, 4, 4)
        ATb = ti.Vector.zero(ti.f32, 4)

        for di, dj, dk in ti.ndrange((-2, 3), (-2, 3), (-2, 3)):
            ni, nj, nk = center[0] + di, center[1] + dj, center[2] + dk
            if 0 <= ni < u_x.shape[1] and 0 <= nj < u_x.shape[2] and 0 <= nk < u_x.shape[3]:
                if alpha_x[ni, nj, nk] > eps or level < is_valid[ni, nj, nk] < 0:  # fluid or extraplated
                    # ? debug
                    alpha_w = alpha_x[ni, nj, nk] if level == -1 else 1.0

                    r = ti.sqrt(di * di + dj * dj + dk * dk)
                    w = ti.exp(-(r * r) / (16.0 + eps)) * alpha_w
                    P_i = ti.Vector([1.0, di, dj, dk])

                    for a in ti.static(range(4)):
                        for b in ti.static(range(4)):
                            ATA[a, b] += w * P_i[a] * P_i[b]
                        ATb[a] += w * P_i[a] * u_x[tU, ni, nj, nk]

        ATA = ATA + ti.Matrix.identity(ti.f32, 4) * eps
        coeff = ATA.inverse() @ ATb

        u_interp = coeff[0]
        return u_interp

    @ti.kernel
    def diffuse_velocity3D_mls(
        self,
        is_valid: ti.template(),
        u_x1: ti.template(),
        u_x: ti.template(),
        alpha_x: ti.template(),
        level: int,
        tU: int,
        use_update_velocity: int,
    ):
        """
        Coloring method to extrapolate velocity in 3D
        use -1, -2, ..., -L to mark extraplated invalid region in different levels
        the larger alpha is, the earlier it gets extraplated
        """
        for i, j, k in ti.ndrange(u_x.shape[1], u_x.shape[2], u_x.shape[3]):
            if is_valid[i, j, k] != level_set_utils.FLUID:
                count = 0
                # level=-1: extraplate semi-fluid mac grid
                # level<-1: extraplate fully-solid mac grid
                if (level == -1 and alpha_x[i, j, k] > eps) or (level < -1):
                    for di, dj, dk in ti.ndrange((-1, 2), (-1, 2), (-1, 2)):
                        ni, nj, nk = i + di, j + dj, k + dk
                        if 0 <= ni < u_x.shape[1] and 0 <= nj < u_x.shape[2] and 0 <= nk < u_x.shape[3]:
                            if is_valid[ni, nj, nk] == level_set_utils.FLUID or level < is_valid[ni, nj, nk] < 0:  # fluid or extraplated
                                count += 1

                if count > 0:
                    # ? debug
                    # if i == 10 and 0 < j < 95 and 0 < k < 95 and u_x.shape[2] == 97:
                    #     print("diffuse_velocity3D", level, i, j, k, count, sum_u / count, alpha_x[i, j, k])

                    if use_update_velocity == 1:
                        u_x1[i, j, k] = self.mls_interp_3D(u_x, alpha_x, is_valid, ti.Vector([i, j, k]), level, tU)
                    is_valid[i, j, k] = level

            elif level == -1:
                # keep fluid velocity unchanged
                u_x1[i, j, k] = u_x[tU, i, j, k]

    @ti.kernel
    def diffuse_velocity3D_adjoint(
        self,
        is_valid: ti.template(),
        u_x: ti.template(),
        alpha_x: ti.template(),
        damping_ratio: float,
        level: int,
        tU: int,
    ):
        """
        Coloring method has better differentiability.
        extraplated velocity backpropagate level by level.
        """
        for i, j, k in ti.ndrange(u_x.shape[1], u_x.shape[2], u_x.shape[3]):
            if is_valid[i, j, k] == level:  # extraplated at this level
                # recover
                count = 0
                sum_u = 0.0
                damping_factor = ti.exp(-damping_ratio * (1.0 - alpha_x[i, j, k]))
                for di, dj, dk in ti.ndrange((-1, 2), (-1, 2), (-1, 2)):
                    ni, nj, nk = i + di, j + dj, k + dk
                    if 0 <= ni < u_x.shape[1] and 0 <= nj < u_x.shape[2] and 0 <= nk < u_x.shape[3]:
                        if is_valid[ni, nj, nk] == level_set_utils.FLUID or level < is_valid[ni, nj, nk] < 0:  # fluid or extraplated
                            count += 1
                            sum_u += u_x[tU, ni, nj, nk]
                u_x[tU, i, j, k] = (u_x[tU, i, j, k] / damping_factor - (1 - alpha_x[i, j, k]) * sum_u / count) / (alpha_x[i, j, k] + eps)

                # backpropagate
                sum_u_adj = u_x.grad[tU, i, j, k] * (1 - alpha_x[i, j, k]) / count * damping_factor
                alpha_x.grad[i, j, k] += u_x.grad[tU, i, j, k] * (u_x[tU, i, j, k] - sum_u / count) * damping_factor
                u_x.grad[tU, i, j, k] *= alpha_x[i, j, k] * damping_factor

                for di, dj, dk in ti.ndrange((-1, 2), (-1, 2), (-1, 2)):
                    ni, nj, nk = i + di, j + dj, k + dk
                    if 0 <= ni < u_x.shape[1] and 0 <= nj < u_x.shape[2] and 0 <= nk < u_x.shape[3]:
                        if is_valid[ni, nj, nk] == level_set_utils.FLUID or level < is_valid[ni, nj, nk] < 0:  # fluid or extraplated
                            u_x.grad[tU, ni, nj, nk] += sum_u_adj

    def extrap_velocity(self, mac_u_extrap: MacField, tU: int, num_iters: int = 5):
        """
        extrapolate velocity from valid to invalid region
        mac_u_extrap: MacField
        """
        if self.use_extrapolation:
            for d in range(self.dim):
                # mark invalid and valid region
                self.mark_valid(self.pfm_grid.is_valid.data[d], self.level_set.mac_alpha[0].data[d])

                # extraplation loop
                for level in range(num_iters):
                    self.diffuse_velocity(
                        self.pfm_grid.is_valid.data[d],
                        mac_u_extrap.data[d],
                        self.level_set.mac_alpha[0].data[d],
                        damping_ratio=2.0,
                        level=-level - 1,
                        tU=tU,
                        use_update_velocity=1,
                    )

                # self.diffuse_velocity2D_fastmarching(
                #     self.pfm_grid.is_valid.data[d],
                #     mac_u_extrap.data[d],
                #     self.level_set.mac_alpha[0].data[d],
                #     radius=4.1,
                #     tU=tU,
                # )

                # for level in range(num_iters):
                #     self.diffuse_velocity3D_weighting(
                #         self.pfm_grid.is_valid.data[d],
                #         mac_u_extrap.data[d],
                #         self.level_set.mac_alpha[0].data[d],
                #         self.level_set.mac_grad_phi.data[d],
                #         -level - 1,
                #         tU,
                #     )

    def extrap_velocity_adjoint(self, mac_u_extrap: MacField, tU: int, num_iters: int = 5):
        if self.use_extrapolation:
            for d in range(self.dim):
                # mark invalid and valid region
                self.mark_valid(self.pfm_grid.is_valid.data[d], self.level_set.mac_alpha[0].data[d])

                # extraplation loop
                for level in range(num_iters):
                    self.diffuse_velocity(
                        self.pfm_grid.is_valid.data[d],
                        mac_u_extrap.data[d],
                        self.level_set.mac_alpha[0].data[d],
                        damping_ratio=2.0,
                        level=-level - 1,
                        tU=tU,
                        use_update_velocity=0,  # only recover is_valid
                    )

                # backpropagate
                for level in reversed(range(num_iters)):
                    self.diffuse_velocity_adjoint(
                        self.pfm_grid.is_valid.data[d],
                        mac_u_extrap.data[d],
                        self.level_set.mac_alpha[0].data[d],
                        damping_ratio=2.0,
                        level=-level - 1,
                        tU=tU,
                    )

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
            u1, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, scalar_X[i, j], tU)
            # prepare second
            psi_x1 = scalar_X[i, j] + 0.5 * neg_dt * u1  # advance 0.5 steps
            # second
            u2, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x1, tU)
            # prepare third
            psi_x2 = scalar_X[i, j] + 0.5 * neg_dt * u2  # advance 0.5 again
            # third
            u3, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x2, tU)
            # prepare fourth
            psi_x3 = scalar_X[i, j] + 1.0 * neg_dt * u3
            # fourth
            u4, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x3, tU)

            # final advance
            psi_c = scalar_X[i, j] + neg_dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
            scalar_field[tS + 1, i, j] = self.grid_intp.interp_ctr2D(scalar_field, psi_c, tS, BL_x=0.5, BL_y=0.5)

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
            u1, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, scalar_X[i, j], tU)
            # prepare second
            psi_x1 = scalar_X[i, j] + 0.5 * neg_dt * u1  # advance 0.5 steps
            # second
            u2, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x1, tU)
            # prepare third
            psi_x2 = scalar_X[i, j] + 0.5 * neg_dt * u2  # advance 0.5 again
            # third
            u3, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x2, tU)
            # prepare fourth
            psi_x3 = scalar_X[i, j] + 1.0 * neg_dt * u3
            # fourth
            u4, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x3, tU)

            # final advance
            psi_c = scalar_X[i, j] + neg_dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
            scalar_field_forward[tS, i, j] = self.grid_intp.interp_ctr(scalar_field, psi_c, tS)

        for i, j in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2]):
            # first
            u1, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, scalar_X[i, j], tU)
            # prepare second
            psi_x1 = scalar_X[i, j] + 0.5 * dt * u1  # advance 0.5 steps
            # second
            u2, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x1, tU)
            # prepare third
            psi_x2 = scalar_X[i, j] + 0.5 * dt * u2  # advance 0.5 again
            # third
            u3, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x2, tU)
            # prepare fourth
            psi_x3 = scalar_X[i, j] + 1.0 * dt * u3
            # fourth
            u4, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x3, tU)

            # final advance
            psi_c = scalar_X[i, j] + dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
            scalar_field_backward[tS, i, j] = self.grid_intp.interp_ctr(scalar_field_forward, psi_c, tS)

        for i, j in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2]):
            scalar_field_correction[tS, i, j] = scalar_field[tS, i, j] + 0.5 * (scalar_field[tS, i, j] - scalar_field_backward[tS, i, j])

        for i, j in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2]):
            neg_dt = -1 * dt  # travel back in time
            # first
            u1, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, scalar_X[i, j], tU)
            # prepare second
            psi_x1 = scalar_X[i, j] + 0.5 * neg_dt * u1  # advance 0.5 steps
            # second
            u2, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x1, tU)
            # prepare third
            psi_x2 = scalar_X[i, j] + 0.5 * neg_dt * u2  # advance 0.5 again
            # third
            u3, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x2, tU)
            # prepare fourth
            psi_x3 = scalar_X[i, j] + 1.0 * neg_dt * u3
            # fourth
            u4, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x3, tU)

            # final advance
            psi_c = scalar_X[i, j] + neg_dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
            scalar_out = self.grid_intp.interp_ctr(scalar_field_correction, psi_c, tS)
            scalar_field[tS + 1, i, j] = ti.Vector(
                [
                    clamp(scalar_out[0], 0.0, 1.0),
                    clamp(scalar_out[1], 0.0, 1.0),
                    clamp(scalar_out[2], 0.0, 1.0),
                ]
            )

    @ti.kernel
    def RK2_scalar_BFECC2D(
        self,
        scalar_field: ti.template(),
        scalar_field_hat: ti.template(),
        scalar_X: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        dt: float,
        tU: int,
        tS: int,
    ):
        """
        BFECC advection using RK2 (midpoint) for 2D scalar (or RGB) field
        """
        # --- Forward advection ---
        for i, j in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2]):
            u0, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, scalar_X[i, j], tU)
            psi_mid = scalar_X[i, j] + 0.5 * (-dt) * u0
            u_mid, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_mid, tU)
            psi_c = scalar_X[i, j] + (-dt) * u_mid
            scalar_field_hat[0, i, j] = self.grid_intp.interp_ctr(scalar_field, psi_c, tS)

        # --- Backward advection ---
        for i, j in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2]):
            u0, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, scalar_X[i, j], tU)
            psi_mid = scalar_X[i, j] + 0.5 * dt * u0
            u_mid, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_mid, tU)
            psi_c = scalar_X[i, j] + dt * u_mid
            scalar_field_hat[1, i, j] = self.grid_intp.interp_ctr(scalar_field_hat, psi_c, 0)

        # --- BFECC correction ---
        for i, j in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2]):
            scalar_field_hat[2, i, j] = scalar_field[tS, i, j] + 0.5 * (scalar_field[tS, i, j] - scalar_field_hat[1, i, j])

        # --- Final update ---
        for i, j in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2]):
            # RK2 backward step on corrected field
            u0, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, scalar_X[i, j], tU)
            psi_mid = scalar_X[i, j] + 0.5 * (-dt) * u0
            u_mid, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_mid, tU)
            psi_c = scalar_X[i, j] + (-dt) * u_mid
            scalar_out = self.grid_intp.interp_ctr(scalar_field_hat, psi_c, 2)

            # Clamp for RGB channels
            scalar_field[tS + 1, i, j] = ti.Vector(
                [
                    clamp(scalar_out[0], 0.0, 1.0),
                    clamp(scalar_out[1], 0.0, 1.0),
                    clamp(scalar_out[2], 0.0, 1.0),
                ]
            )

    @ti.kernel
    def RK2_scalar_BFECC2D_adjoint(
        self,
        scalar_field: ti.template(),
        scalar_field_hat: ti.template(),
        scalar_X: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        dt: float,
        tU: int,
        tS: int,
        use_update: int,
    ):
        """
        BFECC advection using RK2 (midpoint) for 2D scalar (or RGB) field
        """
        # --- Final update ---
        for i, j in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2]):
            # RK2 backward step on corrected field
            u0, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, scalar_X[i, j], tU)
            psi_mid = scalar_X[i, j] + 0.5 * (-dt) * u0
            u_mid, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_mid, tU)
            psi_c = scalar_X[i, j] + (-dt) * u_mid
            scalar_out = self.grid_intp.interp_ctr(scalar_field_hat, psi_c, 2)

            # backpropagation
            scalar_out_adj = ti.Vector(
                [
                    scalar_field.grad[tS + 1, i, j][0] if 0.0 <= scalar_out[0] <= 1.0 else 0.0,
                    scalar_field.grad[tS + 1, i, j][1] if 0.0 <= scalar_out[1] <= 1.0 else 0.0,
                    scalar_field.grad[tS + 1, i, j][2] if 0.0 <= scalar_out[2] <= 1.0 else 0.0,
                ]
            )

            psi_c_adj = self.grid_intp.interp_ctr_adjoint(scalar_out_adj, scalar_field_hat, psi_c, 2)
            u_mid_adj = psi_c_adj * (-dt)

            psi_mid_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
                u_mid_adj, ti.Matrix.zero(ti.f32, 2, 2), u_x0, u_y0, psi_mid, tU, use_update, use_update
            )
            u0_adj = psi_mid_adj * 0.5 * (-dt)

            scalar_X_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
                u0_adj, ti.Matrix.zero(ti.f32, 2, 2), u_x0, u_y0, scalar_X[i, j], tU, use_update, use_update
            )

        # --- BFECC correction ---
        for i, j in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2]):
            scalar_field.grad[tS, i, j] += scalar_field_hat.grad[2, i, j] * 1.5
            scalar_field_hat.grad[1, i, j] += scalar_field_hat.grad[2, i, j] * (-0.5)

        # --- Backward advection ---
        for i, j in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2]):
            u0, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, scalar_X[i, j], tU)
            psi_mid = scalar_X[i, j] + 0.5 * dt * u0
            u_mid, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_mid, tU)
            psi_c = scalar_X[i, j] + dt * u_mid

            # backpropagation
            scalar_out_adj = scalar_field_hat.grad[1, i, j]
            psi_c_adj = self.grid_intp.interp_ctr_adjoint(scalar_out_adj, scalar_field_hat, psi_c, 0)
            u_mid_adj = psi_c_adj * dt

            psi_mid_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
                u_mid_adj, ti.Matrix.zero(ti.f32, 2, 2), u_x0, u_y0, psi_mid, tU, use_update, use_update
            )
            u0_adj = psi_mid_adj * 0.5 * dt

            scalar_X_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
                u0_adj, ti.Matrix.zero(ti.f32, 2, 2), u_x0, u_y0, scalar_X[i, j], tU, use_update, use_update
            )

        # --- Forward advection ---
        for i, j in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2]):
            u0, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, scalar_X[i, j], tU)
            psi_mid = scalar_X[i, j] + 0.5 * (-dt) * u0
            u_mid, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_mid, tU)
            psi_c = scalar_X[i, j] + (-dt) * u_mid

            # backpropagation
            scalar_out_adj = scalar_field_hat.grad[0, i, j]
            psi_c_adj = self.grid_intp.interp_ctr_adjoint(scalar_out_adj, scalar_field, psi_c, tS)
            u_mid_adj = psi_c_adj * (-dt)

            psi_mid_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
                u_mid_adj, ti.Matrix.zero(ti.f32, 2, 2), u_x0, u_y0, psi_mid, tU, use_update, use_update
            )
            u0_adj = psi_mid_adj * 0.5 * (-dt)

            scalar_X_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
                u0_adj, ti.Matrix.zero(ti.f32, 2, 2), u_x0, u_y0, scalar_X[i, j], tU, use_update, use_update
            )

    @ti.kernel
    def RK2_scalar_BFECC2D_adjoint_reduced_final(
        self,
        scalar_field: ti.template(),
        scalar_field_hat: ti.template(),
        scalar_X: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        dt: float,
        tU: int,
        tS: int,
    ):
        """
        BFECC advection using RK2 (midpoint) for 2D scalar (or RGB) field
        """
        # --- Final update ---
        for i, j in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2]):
            # RK2 backward step on corrected field
            u0, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, scalar_X[i, j], tU)
            psi_mid = scalar_X[i, j] + 0.5 * (-dt) * u0
            u_mid, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_mid, tU)
            psi_c = scalar_X[i, j] + (-dt) * u_mid
            scalar_out = self.grid_intp.interp_ctr(scalar_field_hat, psi_c, 2)

            # backpropagation
            scalar_out_adj = ti.Vector(
                [
                    scalar_field.grad[tS + 1, i, j][0] if 0.0 <= scalar_out[0] <= 1.0 else 0.0,
                    scalar_field.grad[tS + 1, i, j][1] if 0.0 <= scalar_out[1] <= 1.0 else 0.0,
                    scalar_field.grad[tS + 1, i, j][2] if 0.0 <= scalar_out[2] <= 1.0 else 0.0,
                ]
            )

            psi_c_adj = self.grid_intp.interp_ctr_adjoint(
                scalar_out_adj,
                scalar_field_hat,
                psi_c,
                2,
                use_update_ctr=False,
            )

            # ? debug: store intermediate adjoint values
            self.pfm_grid.interm_x1[i, j] = psi_c
            self.pfm_grid.interm_scalar_adj1[i, j] = scalar_out_adj

            u_mid_adj = psi_c_adj * (-dt)
            psi_mid_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
                u_mid_adj,
                ti.Matrix.zero(ti.f32, 2, 2),
                u_x0,
                u_y0,
                psi_mid,
                tU,
                use_update_vf=False,
                use_update_alpha=False,
            )
            # ? debug: store intermediate adjoint values
            self.pfm_grid.interm_x2[i, j] = psi_mid
            for d in ti.static(range(self.dim)):
                self.pfm_grid.interm_interp_adj2[d][i, j] = u_mid_adj[d]
                self.pfm_grid.interm_partial_adj2[d][i, j] = ti.Vector([0.0, 0.0])

            u0_adj = psi_mid_adj * 0.5 * (-dt)
            scalar_X_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
                u0_adj,
                ti.Matrix.zero(ti.f32, 2, 2),
                u_x0,
                u_y0,
                scalar_X[i, j],
                tU,
                use_update_vf=False,
                use_update_alpha=False,
            )
            # ? debug: store intermediate adjoint values
            self.pfm_grid.interm_x3[i, j] = scalar_X[i, j]
            for d in ti.static(range(self.dim)):
                self.pfm_grid.interm_interp_adj3[d][i, j] = u0_adj[d]
                self.pfm_grid.interm_partial_adj3[d][i, j] = ti.Vector([0.0, 0.0])

        # ? debug: accumulate intermediate adjoints to scalar
        for i, j in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2]):
            self.grid_intp.interp_ctr2D_adjoint_scalar(
                self.pfm_grid.interm_scalar_adj1,
                self.pfm_grid.interm_x1,
                ti.Vector([i, j]),
                scalar_field_hat,
                2,
                scale=self.pfm_grid.c_sample_factor,
            )

    @ti.kernel
    def RK2_scalar_BFECC2D_adjoint_reduced_backward(
        self,
        scalar_field: ti.template(),
        scalar_field_hat: ti.template(),
        scalar_X: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        dt: float,
        tU: int,
        tS: int,
    ):
        """
        BFECC advection using RK2 (midpoint) for 2D scalar (or RGB) field
        """
        # --- BFECC correction ---
        for i, j in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2]):
            scalar_field.grad[tS, i, j] += scalar_field_hat.grad[2, i, j] * 1.5
            scalar_field_hat.grad[1, i, j] += scalar_field_hat.grad[2, i, j] * (-0.5)

        # --- Backward advection ---
        for i, j in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2]):
            u0, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, scalar_X[i, j], tU)
            psi_mid = scalar_X[i, j] + 0.5 * dt * u0
            u_mid, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_mid, tU)
            psi_c = scalar_X[i, j] + dt * u_mid

            # backpropagation
            scalar_out_adj = scalar_field_hat.grad[1, i, j]
            psi_c_adj = self.grid_intp.interp_ctr_adjoint(
                scalar_out_adj,
                scalar_field_hat,
                psi_c,
                0,
                use_update_ctr=False,
            )
            # ? debug: store intermediate adjoint values
            self.pfm_grid.interm_x1[i, j] = psi_c
            self.pfm_grid.interm_scalar_adj1[i, j] = scalar_out_adj

            u_mid_adj = psi_c_adj * dt
            psi_mid_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
                u_mid_adj,
                ti.Matrix.zero(ti.f32, 2, 2),
                u_x0,
                u_y0,
                psi_mid,
                tU,
                use_update_vf=False,
                use_update_alpha=False,
            )
            # ? debug: store intermediate adjoint values
            self.pfm_grid.interm_x2[i, j] = psi_mid
            for d in ti.static(range(self.dim)):
                self.pfm_grid.interm_interp_adj2[d][i, j] = u_mid_adj[d]
                self.pfm_grid.interm_partial_adj2[d][i, j] = ti.Vector([0.0, 0.0])

            u0_adj = psi_mid_adj * 0.5 * dt
            scalar_X_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
                u0_adj,
                ti.Matrix.zero(ti.f32, 2, 2),
                u_x0,
                u_y0,
                scalar_X[i, j],
                tU,
                use_update_vf=False,
                use_update_alpha=False,
            )
            # ? debug: store intermediate adjoint values
            self.pfm_grid.interm_x3[i, j] = scalar_X[i, j]
            for d in ti.static(range(self.dim)):
                self.pfm_grid.interm_interp_adj3[d][i, j] = u0_adj[d]
                self.pfm_grid.interm_partial_adj3[d][i, j] = ti.Vector([0.0, 0.0])

        # ? debug: accumulate intermediate adjoints to scalar
        for i, j in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2]):
            self.grid_intp.interp_ctr2D_adjoint_scalar(
                self.pfm_grid.interm_scalar_adj1,
                self.pfm_grid.interm_x1,
                ti.Vector([i, j]),
                scalar_field_hat,
                0,
                scale=self.pfm_grid.c_sample_factor,
            )

    @ti.kernel
    def RK2_scalar_BFECC2D_adjoint_reduced_forward(
        self,
        scalar_field: ti.template(),
        scalar_field_hat: ti.template(),
        scalar_X: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        dt: float,
        tU: int,
        tS: int,
    ):
        """
        BFECC advection using RK2 (midpoint) for 2D scalar (or RGB) field
        """
        # --- Forward advection ---
        for i, j in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2]):
            u0, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, scalar_X[i, j], tU)
            psi_mid = scalar_X[i, j] + 0.5 * (-dt) * u0
            u_mid, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_mid, tU)
            psi_c = scalar_X[i, j] + (-dt) * u_mid

            # backpropagation
            scalar_out_adj = scalar_field_hat.grad[0, i, j]
            psi_c_adj = self.grid_intp.interp_ctr_adjoint(
                scalar_out_adj,
                scalar_field,
                psi_c,
                tS,
                use_update_ctr=False,
            )
            # ? debug: store intermediate adjoint values
            self.pfm_grid.interm_x1[i, j] = psi_c
            self.pfm_grid.interm_scalar_adj1[i, j] = scalar_out_adj

            u_mid_adj = psi_c_adj * (-dt)
            psi_mid_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
                u_mid_adj,
                ti.Matrix.zero(ti.f32, 2, 2),
                u_x0,
                u_y0,
                psi_mid,
                tU,
                use_update_vf=False,
                use_update_alpha=False,
            )
            # ? debug: store intermediate adjoint values
            self.pfm_grid.interm_x2[i, j] = psi_mid
            for d in ti.static(range(self.dim)):
                self.pfm_grid.interm_interp_adj2[d][i, j] = u_mid_adj[d]
                self.pfm_grid.interm_partial_adj2[d][i, j] = ti.Vector([0.0, 0.0])

            u0_adj = psi_mid_adj * 0.5 * (-dt)
            scalar_X_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
                u0_adj,
                ti.Matrix.zero(ti.f32, 2, 2),
                u_x0,
                u_y0,
                scalar_X[i, j],
                tU,
                use_update_vf=False,
                use_update_alpha=False,
            )
            # ? debug: store intermediate adjoint values
            self.pfm_grid.interm_x3[i, j] = scalar_X[i, j]
            for d in ti.static(range(self.dim)):
                self.pfm_grid.interm_interp_adj3[d][i, j] = u0_adj[d]
                self.pfm_grid.interm_partial_adj3[d][i, j] = ti.Vector([0.0, 0.0])

        # ? debug: accumulate intermediate adjoints to scalar
        for i, j in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2]):
            self.grid_intp.interp_ctr2D_adjoint_scalar(
                self.pfm_grid.interm_scalar_adj1,
                self.pfm_grid.interm_x1,
                ti.Vector([i, j]),
                scalar_field,
                tS,
                scale=self.pfm_grid.c_sample_factor,
            )

    @ti.kernel
    def RK2_scalar_BFECC2D_adjoint_reduced_vf_alpha(
        self,
        u_x0: ti.template(),
        u_y0: ti.template(),
        tU: int,
    ):
        """
        BFECC advection using RK2 (midpoint) for 2D scalar (or RGB) field
        """
        # ! Scale for different grid resolutions
        c_scale = self.pfm_grid.c_sample_factor
        # ? debug: accumulate intermediate adjoints to vf and alpha
        for i, j in ti.ndrange(u_x0.shape[1], u_x0.shape[2]):
            # adj[0] -> vf[0], alpha[0]
            self.grid_intp.interp_macu_2_grad2D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj2[0],
                self.pfm_grid.interm_partial_adj2[0],
                self.pfm_grid.interm_x2,
                ti.Vector([i, j]),
                u_x0,
                self.level_set.mac_alpha[0].data[0],
                time_step=tU,
                BL_x=0.0,
                BL_y=0.5,
                scale=c_scale,
            )
            self.grid_intp.interp_macu_2_grad2D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj3[0],
                self.pfm_grid.interm_partial_adj3[0],
                self.pfm_grid.interm_x3,
                ti.Vector([i, j]),
                u_x0,
                self.level_set.mac_alpha[0].data[0],
                time_step=tU,
                BL_x=0.0,
                BL_y=0.5,
                scale=c_scale,
            )
        for i, j in ti.ndrange(u_y0.shape[1], u_y0.shape[2]):
            # adj[1] -> vf[1], alpha[1]
            self.grid_intp.interp_macu_2_grad2D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj2[1],
                self.pfm_grid.interm_partial_adj2[1],
                self.pfm_grid.interm_x2,
                ti.Vector([i, j]),
                u_y0,
                self.level_set.mac_alpha[0].data[1],
                time_step=tU,
                BL_x=0.5,
                BL_y=0.0,
                scale=c_scale,
            )
            self.grid_intp.interp_macu_2_grad2D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj3[1],
                self.pfm_grid.interm_partial_adj3[1],
                self.pfm_grid.interm_x3,
                ti.Vector([i, j]),
                u_y0,
                self.level_set.mac_alpha[0].data[1],
                time_step=tU,
                BL_x=0.5,
                BL_y=0.0,
                scale=c_scale,
            )

    def RK2_scalar_BFECC2D_adjoint_reduced(
        self,
        scalar_field: ti.template(),
        scalar_field_hat: ti.template(),
        scalar_X: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        dt: float,
        tU: int,
        tS: int,
        use_update: int,
    ):
        self.RK2_scalar_BFECC2D_adjoint_reduced_final(scalar_field, scalar_field_hat, scalar_X, u_x0, u_y0, dt, tU, tS)
        if use_update:
            self.RK2_scalar_BFECC2D_adjoint_reduced_vf_alpha(u_x0, u_y0, tU)
        self.RK2_scalar_BFECC2D_adjoint_reduced_backward(scalar_field, scalar_field_hat, scalar_X, u_x0, u_y0, dt, tU, tS)
        if use_update:
            self.RK2_scalar_BFECC2D_adjoint_reduced_vf_alpha(u_x0, u_y0, tU)
        self.RK2_scalar_BFECC2D_adjoint_reduced_forward(scalar_field, scalar_field_hat, scalar_X, u_x0, u_y0, dt, tU, tS)
        if use_update:
            self.RK2_scalar_BFECC2D_adjoint_reduced_vf_alpha(u_x0, u_y0, tU)

    @ti.kernel
    def advect_scalar3D(
        self,
        scalar_field: ti.template(),
        scalar_X: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_z0: ti.template(),
        dt: float,
        tU: int,
        tS: int,
    ):
        for i, j, k in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2], scalar_field.shape[3]):
            neg_dt = -dt
            # RK4 step 1
            u1, grad_u = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, scalar_X[i, j, k], tU)
            psi1 = scalar_X[i, j, k] + 0.5 * neg_dt * u1
            # RK4 step 2
            u2, grad_u = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, psi1, tU)
            psi2 = scalar_X[i, j, k] + 0.5 * neg_dt * u2
            # RK4 step 3
            u3, grad_u = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, psi2, tU)
            psi3 = scalar_X[i, j, k] + neg_dt * u3
            # RK4 step 4
            u4, grad_u = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, psi3, tU)

            psi_c = scalar_X[i, j, k] + neg_dt * (u1 + 2 * u2 + 2 * u3 + u4) / 6
            scalar_field[tS + 1, i, j, k] = self.grid_intp.interp_ctr3D(scalar_field, psi_c, k, tS)

    @ti.kernel
    def advect_scalar_BFECC3D(
        self,
        scalar_field: ti.template(),
        scalar_field_forward: ti.template(),
        scalar_field_backward: ti.template(),
        scalar_field_correction: ti.template(),
        scalar_X: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_z0: ti.template(),
        dt: float,
        tU: int,
        tS: int,
    ):
        # Forward RK4 advection
        for i, j, k in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2], scalar_field.shape[3]):
            neg_dt = -dt
            u1, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, scalar_X[i, j, k], tU)
            psi1 = scalar_X[i, j, k] + 0.5 * neg_dt * u1
            u2, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, psi1, tU)
            psi2 = scalar_X[i, j, k] + 0.5 * neg_dt * u2
            u3, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, psi2, tU)
            psi3 = scalar_X[i, j, k] + neg_dt * u3
            u4, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, psi3, tU)
            psi_c = scalar_X[i, j, k] + neg_dt * (u1 + 2 * u2 + 2 * u3 + u4) / 6
            scalar_field_forward[tS, i, j, k] = self.grid_intp.interp_ctr(scalar_field, psi_c, tS)

        # Backward RK4
        for i, j, k in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2], scalar_field.shape[3]):
            u1, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, scalar_X[i, j, k], tU)
            psi1 = scalar_X[i, j, k] + 0.5 * dt * u1
            u2, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, psi1, tU)
            psi2 = scalar_X[i, j, k] + 0.5 * dt * u2
            u3, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, psi2, tU)
            psi3 = scalar_X[i, j, k] + dt * u3
            u4, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, psi3, tU)
            psi_c = scalar_X[i, j, k] + dt * (u1 + 2 * u2 + 2 * u3 + u4) / 6
            scalar_field_backward[tS, i, j, k] = self.grid_intp.interp_ctr(scalar_field_forward, psi_c, tS)

        # Correction step
        for i, j, k in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2], scalar_field.shape[3]):
            scalar_field_correction[tS, i, j, k] = scalar_field[tS, i, j, k] + 0.5 * (scalar_field[tS, i, j, k] - scalar_field_backward[tS, i, j, k])

        # Final forward advection + clamp
        for i, j, k in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2], scalar_field.shape[3]):
            neg_dt = -dt
            u1, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, scalar_X[i, j, k], tU)
            psi1 = scalar_X[i, j, k] + 0.5 * neg_dt * u1
            u2, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, psi1, tU)
            psi2 = scalar_X[i, j, k] + 0.5 * neg_dt * u2
            u3, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, psi2, tU)
            psi3 = scalar_X[i, j, k] + neg_dt * u3
            u4, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, psi3, tU)
            psi_c = scalar_X[i, j, k] + neg_dt * (u1 + 2 * u2 + 2 * u3 + u4) / 6
            scalar_out = self.grid_intp.interp_ctr(scalar_field_correction, psi_c, tS)
            scalar_field[tS + 1, i, j, k] = ti.Vector(
                [
                    clamp(scalar_out[0], 0.0, 1.0),
                    clamp(scalar_out[1], 0.0, 1.0),
                    clamp(scalar_out[2], 0.0, 1.0),
                ]
            )

    @ti.kernel
    def RK2_scalar_BFECC3D(
        self,
        scalar_field: ti.template(),
        scalar_field_hat: ti.template(),
        scalar_X: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_z0: ti.template(),
        dt: float,
        tU: int,
        tS: int,
    ):
        """
        BFECC advection using RK2 (midpoint) for 2D scalar (or RGB) field
        """
        # --- Forward advection ---
        for i, j, k in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2], scalar_field.shape[3]):
            u0, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, scalar_X[i, j, k], tU)
            psi_mid = scalar_X[i, j, k] + 0.5 * (-dt) * u0
            u_mid, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_mid, tU)
            psi_c = scalar_X[i, j, k] + (-dt) * u_mid
            scalar_field_hat[0, i, j, k] = self.grid_intp.interp_ctr(scalar_field, psi_c, tS)

        # --- Backward advection ---
        for i, j, k in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2], scalar_field.shape[3]):
            u0, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, scalar_X[i, j, k], tU)
            psi_mid = scalar_X[i, j, k] + 0.5 * dt * u0
            u_mid, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_mid, tU)
            psi_c = scalar_X[i, j, k] + dt * u_mid
            scalar_field_hat[1, i, j, k] = self.grid_intp.interp_ctr(scalar_field_hat, psi_c, 0)

        # --- BFECC correction ---
        for i, j, k in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2], scalar_field.shape[3]):
            scalar_field_hat[2, i, j, k] = scalar_field[tS, i, j, k] + 0.5 * (scalar_field[tS, i, j, k] - scalar_field_hat[1, i, j, k])

        # --- Final update ---
        for i, j, k in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2], scalar_field.shape[3]):
            # RK2 backward step on corrected field
            u0, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, scalar_X[i, j, k], tU)
            psi_mid = scalar_X[i, j, k] + 0.5 * (-dt) * u0
            u_mid, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_mid, tU)
            psi_c = scalar_X[i, j, k] + (-dt) * u_mid
            scalar_out = self.grid_intp.interp_ctr(scalar_field_hat, psi_c, 2)

            # Clamp for RGB channels
            scalar_field[tS + 1, i, j, k] = ti.Vector(
                [
                    clamp(scalar_out[0], 0.0, 1.0),
                    clamp(scalar_out[1], 0.0, 1.0),
                    clamp(scalar_out[2], 0.0, 1.0),
                ]
            )

    @ti.kernel
    def RK2_scalar_BFECC3D_adjoint(
        self,
        scalar_field: ti.template(),
        scalar_field_hat: ti.template(),
        scalar_X: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_z0: ti.template(),
        dt: float,
        tU: int,
        tS: int,
        use_update: int,
    ):
        """
        BFECC advection using RK2 (midpoint) for 2D scalar (or RGB) field
        """
        # --- Final update ---
        for i, j, k in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2], scalar_field.shape[3]):
            # RK2 backward step on corrected field
            u0, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, scalar_X[i, j, k], tU)
            psi_mid = scalar_X[i, j, k] + 0.5 * (-dt) * u0
            u_mid, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_mid, tU)
            psi_c = scalar_X[i, j, k] + (-dt) * u_mid
            scalar_out = self.grid_intp.interp_ctr(scalar_field_hat, psi_c, 2)

            # backpropagation
            scalar_out_adj = ti.Vector(
                [
                    scalar_field.grad[tS + 1, i, j, k][0] if 0.0 <= scalar_out[0] <= 1.0 else 0.0,
                    scalar_field.grad[tS + 1, i, j, k][1] if 0.0 <= scalar_out[1] <= 1.0 else 0.0,
                    scalar_field.grad[tS + 1, i, j, k][2] if 0.0 <= scalar_out[2] <= 1.0 else 0.0,
                ]
            )

            psi_c_adj = self.grid_intp.interp_ctr_adjoint(scalar_out_adj, scalar_field_hat, psi_c, 2)
            u_mid_adj = psi_c_adj * (-dt)

            psi_mid_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
                u_mid_adj, ti.Matrix.zero(ti.f32, 3, 3), u_x0, u_y0, u_z0, psi_mid, tU, use_update, use_update
            )
            u0_adj = psi_mid_adj * 0.5 * (-dt)

            scalar_X_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
                u0_adj, ti.Matrix.zero(ti.f32, 3, 3), u_x0, u_y0, u_z0, scalar_X[i, j, k], tU, use_update, use_update
            )

        # --- BFECC correction ---
        for i, j, k in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2], scalar_field.shape[3]):
            scalar_field.grad[tS, i, j, k] += scalar_field_hat.grad[2, i, j, k] * 1.5
            scalar_field_hat.grad[1, i, j, k] += scalar_field_hat.grad[2, i, j, k] * (-0.5)

        # --- Backward advection ---
        for i, j, k in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2], scalar_field.shape[3]):
            u0, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, scalar_X[i, j, k], tU)
            psi_mid = scalar_X[i, j, k] + 0.5 * dt * u0
            u_mid, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_mid, tU)
            psi_c = scalar_X[i, j, k] + dt * u_mid

            # backpropagation
            scalar_out_adj = scalar_field_hat.grad[1, i, j, k]
            psi_c_adj = self.grid_intp.interp_ctr_adjoint(scalar_out_adj, scalar_field_hat, psi_c, 0)
            u_mid_adj = psi_c_adj * dt

            psi_mid_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
                u_mid_adj, ti.Matrix.zero(ti.f32, 3, 3), u_x0, u_y0, u_z0, psi_mid, tU, use_update, use_update
            )
            u0_adj = psi_mid_adj * 0.5 * dt

            scalar_X_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
                u0_adj, ti.Matrix.zero(ti.f32, 3, 3), u_x0, u_y0, u_z0, scalar_X[i, j, k], tU, use_update, use_update
            )

        # --- Forward advection ---
        for i, j, k in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2], scalar_field.shape[3]):
            u0, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, scalar_X[i, j, k], tU)
            psi_mid = scalar_X[i, j, k] + 0.5 * (-dt) * u0
            u_mid, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_mid, tU)
            psi_c = scalar_X[i, j, k] + (-dt) * u_mid

            # backpropagation
            scalar_out_adj = scalar_field_hat.grad[0, i, j, k]
            psi_c_adj = self.grid_intp.interp_ctr_adjoint(scalar_out_adj, scalar_field, psi_c, tS)
            u_mid_adj = psi_c_adj * (-dt)

            psi_mid_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
                u_mid_adj, ti.Matrix.zero(ti.f32, 3, 3), u_x0, u_y0, u_z0, psi_mid, tU, use_update, use_update
            )
            u0_adj = psi_mid_adj * 0.5 * (-dt)

            scalar_X_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
                u0_adj, ti.Matrix.zero(ti.f32, 3, 3), u_x0, u_y0, u_z0, scalar_X[i, j, k], tU, use_update, use_update
            )

    @ti.kernel
    def RK2_scalar_BFECC3D_adjoint_reduced_final(
        self,
        scalar_field: ti.template(),
        scalar_field_hat: ti.template(),
        scalar_X: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_z0: ti.template(),
        dt: float,
        tU: int,
        tS: int,
    ):
        """
        BFECC advection using RK2 (midpoint) for 2D scalar (or RGB) field
        """
        # --- Final update ---
        for i, j, k in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2], scalar_field.shape[3]):
            # RK2 backward step on corrected field
            u0, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, scalar_X[i, j, k], tU)
            psi_mid = scalar_X[i, j, k] + 0.5 * (-dt) * u0
            u_mid, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_mid, tU)
            psi_c = scalar_X[i, j, k] + (-dt) * u_mid
            scalar_out = self.grid_intp.interp_ctr(scalar_field_hat, psi_c, 2)

            # backpropagation
            scalar_out_adj = ti.Vector(
                [
                    scalar_field.grad[tS + 1, i, j, k][0] if 0.0 <= scalar_out[0] <= 1.0 else 0.0,
                    scalar_field.grad[tS + 1, i, j, k][1] if 0.0 <= scalar_out[1] <= 1.0 else 0.0,
                    scalar_field.grad[tS + 1, i, j, k][2] if 0.0 <= scalar_out[2] <= 1.0 else 0.0,
                ]
            )

            psi_c_adj = self.grid_intp.interp_ctr_adjoint(
                scalar_out_adj,
                scalar_field_hat,
                psi_c,
                2,
                use_update_ctr=False,
            )

            # ? debug: store intermediate adjoint values
            self.pfm_grid.interm_x1[i, j, k] = psi_c
            self.pfm_grid.interm_scalar_adj1[i, j, k] = scalar_out_adj

            u_mid_adj = psi_c_adj * (-dt)
            psi_mid_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
                u_mid_adj,
                ti.Matrix.zero(ti.f32, 3, 3),
                u_x0,
                u_y0,
                u_z0,
                psi_mid,
                tU,
                use_update_vf=False,
                use_update_alpha=False,
            )
            # ? debug: store intermediate adjoint values
            self.pfm_grid.interm_x2[i, j, k] = psi_mid
            for d in ti.static(range(3)):
                self.pfm_grid.interm_interp_adj2[d][i, j, k] = u_mid_adj[d]
                self.pfm_grid.interm_partial_adj2[d][i, j, k] = ti.Vector([0.0, 0.0, 0.0])

            u0_adj = psi_mid_adj * 0.5 * (-dt)
            scalar_X_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
                u0_adj,
                ti.Matrix.zero(ti.f32, 3, 3),
                u_x0,
                u_y0,
                u_z0,
                scalar_X[i, j, k],
                tU,
                use_update_vf=False,
                use_update_alpha=False,
            )
            # ? debug: store intermediate adjoint values
            self.pfm_grid.interm_x3[i, j, k] = scalar_X[i, j, k]
            for d in ti.static(range(3)):
                self.pfm_grid.interm_interp_adj3[d][i, j, k] = u0_adj[d]
                self.pfm_grid.interm_partial_adj3[d][i, j, k] = ti.Vector([0.0, 0.0, 0.0])

        # ? debug: accumulate intermediate adjoints to scalar
        for i, j, k in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2], scalar_field.shape[3]):
            self.grid_intp.interp_ctr3D_adjoint_scalar(
                self.pfm_grid.interm_scalar_adj1,
                self.pfm_grid.interm_x1,
                ti.Vector([i, j, k]),
                scalar_field_hat,
                2,
                scale=self.pfm_grid.c_sample_factor,
            )

    @ti.kernel
    def RK2_scalar_BFECC3D_adjoint_reduced_backward(
        self,
        scalar_field: ti.template(),
        scalar_field_hat: ti.template(),
        scalar_X: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_z0: ti.template(),
        dt: float,
        tU: int,
        tS: int,
    ):
        """
        BFECC advection using RK2 (midpoint) for 2D scalar (or RGB) field
        """
        # --- BFECC correction ---
        for i, j, k in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2], scalar_field.shape[3]):
            scalar_field.grad[tS, i, j, k] += scalar_field_hat.grad[2, i, j, k] * 1.5
            scalar_field_hat.grad[1, i, j, k] += scalar_field_hat.grad[2, i, j, k] * (-0.5)

        # --- Backward advection ---
        for i, j, k in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2], scalar_field.shape[3]):
            u0, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, scalar_X[i, j, k], tU)
            psi_mid = scalar_X[i, j, k] + 0.5 * dt * u0
            u_mid, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_mid, tU)
            psi_c = scalar_X[i, j, k] + dt * u_mid

            # backpropagation
            scalar_out_adj = scalar_field_hat.grad[1, i, j, k]
            psi_c_adj = self.grid_intp.interp_ctr_adjoint(
                scalar_out_adj,
                scalar_field_hat,
                psi_c,
                0,
                use_update_ctr=False,
            )
            # ? debug: store intermediate adjoint values
            self.pfm_grid.interm_x1[i, j, k] = psi_c
            self.pfm_grid.interm_scalar_adj1[i, j, k] = scalar_out_adj

            u_mid_adj = psi_c_adj * dt
            psi_mid_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
                u_mid_adj,
                ti.Matrix.zero(ti.f32, 3, 3),
                u_x0,
                u_y0,
                u_z0,
                psi_mid,
                tU,
                use_update_vf=False,
                use_update_alpha=False,
            )
            # ? debug: store intermediate adjoint values
            self.pfm_grid.interm_x2[i, j, k] = psi_mid
            for d in ti.static(range(3)):
                self.pfm_grid.interm_interp_adj2[d][i, j, k] = u_mid_adj[d]
                self.pfm_grid.interm_partial_adj2[d][i, j, k] = ti.Vector([0.0, 0.0, 0.0])

            u0_adj = psi_mid_adj * 0.5 * dt
            scalar_X_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
                u0_adj,
                ti.Matrix.zero(ti.f32, 3, 3),
                u_x0,
                u_y0,
                u_z0,
                scalar_X[i, j, k],
                tU,
                use_update_vf=False,
                use_update_alpha=False,
            )
            # ? debug: store intermediate adjoint values
            self.pfm_grid.interm_x3[i, j, k] = scalar_X[i, j, k]
            for d in ti.static(range(3)):
                self.pfm_grid.interm_interp_adj3[d][i, j, k] = u0_adj[d]
                self.pfm_grid.interm_partial_adj3[d][i, j, k] = ti.Vector([0.0, 0.0, 0.0])

        # ? debug: accumulate intermediate adjoints to scalar
        for i, j, k in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2], scalar_field.shape[3]):
            self.grid_intp.interp_ctr3D_adjoint_scalar(
                self.pfm_grid.interm_scalar_adj1,
                self.pfm_grid.interm_x1,
                ti.Vector([i, j, k]),
                scalar_field_hat,
                0,
                scale=self.pfm_grid.c_sample_factor,
            )

    @ti.kernel
    def RK2_scalar_BFECC3D_adjoint_reduced_forward(
        self,
        scalar_field: ti.template(),
        scalar_field_hat: ti.template(),
        scalar_X: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_z0: ti.template(),
        dt: float,
        tU: int,
        tS: int,
    ):
        """
        BFECC advection using RK2 (midpoint) for 2D scalar (or RGB) field
        """
        # --- Forward advection ---
        for i, j, k in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2], scalar_field.shape[3]):
            u0, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, scalar_X[i, j, k], tU)
            psi_mid = scalar_X[i, j, k] + 0.5 * (-dt) * u0
            u_mid, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_mid, tU)
            psi_c = scalar_X[i, j, k] + (-dt) * u_mid

            # backpropagation
            scalar_out_adj = scalar_field_hat.grad[0, i, j, k]
            psi_c_adj = self.grid_intp.interp_ctr_adjoint(
                scalar_out_adj,
                scalar_field,
                psi_c,
                tS,
                use_update_ctr=False,
            )
            # ? debug: store intermediate adjoint values
            self.pfm_grid.interm_x1[i, j, k] = psi_c
            self.pfm_grid.interm_scalar_adj1[i, j, k] = scalar_out_adj

            u_mid_adj = psi_c_adj * (-dt)
            psi_mid_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
                u_mid_adj,
                ti.Matrix.zero(ti.f32, 3, 3),
                u_x0,
                u_y0,
                u_z0,
                psi_mid,
                tU,
                use_update_vf=False,
                use_update_alpha=False,
            )
            # ? debug: store intermediate adjoint values
            self.pfm_grid.interm_x2[i, j, k] = psi_mid
            for d in ti.static(range(3)):
                self.pfm_grid.interm_interp_adj2[d][i, j, k] = u_mid_adj[d]
                self.pfm_grid.interm_partial_adj2[d][i, j, k] = ti.Vector([0.0, 0.0, 0.0])

            u0_adj = psi_mid_adj * 0.5 * (-dt)
            scalar_X_adj = self.grid_intp.interp_u_MAC_grad_adjoint(
                u0_adj,
                ti.Matrix.zero(ti.f32, 3, 3),
                u_x0,
                u_y0,
                u_z0,
                scalar_X[i, j, k],
                tU,
                use_update_vf=False,
                use_update_alpha=False,
            )
            # ? debug: store intermediate adjoint values
            self.pfm_grid.interm_x3[i, j, k] = scalar_X[i, j, k]
            for d in ti.static(range(3)):
                self.pfm_grid.interm_interp_adj3[d][i, j, k] = u0_adj[d]
                self.pfm_grid.interm_partial_adj3[d][i, j, k] = ti.Vector([0.0, 0.0, 0.0])

        # ? debug: accumulate intermediate adjoints to scalar
        for i, j, k in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2], scalar_field.shape[3]):
            self.grid_intp.interp_ctr3D_adjoint_scalar(
                self.pfm_grid.interm_scalar_adj1,
                self.pfm_grid.interm_x1,
                ti.Vector([i, j, k]),
                scalar_field,
                tS,
                scale=self.pfm_grid.c_sample_factor,
            )

    @ti.kernel
    def RK2_scalar_BFECC3D_adjoint_reduced_vf_alpha(
        self,
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_z0: ti.template(),
        tU: int,
    ):
        """
        BFECC advection using RK2 (midpoint) for 2D scalar (or RGB) field
        """
        # ! Scale for different grid resolutions
        c_scale = self.pfm_grid.c_sample_factor
        # ? debug: accumulate intermediate adjoints to vf and alpha
        for i, j, k in ti.ndrange(u_x0.shape[1], u_x0.shape[2], u_x0.shape[3]):
            # adj[0] -> vf[0], alpha[0]
            self.grid_intp.interp_macu_3_grad3D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj2[0],
                self.pfm_grid.interm_partial_adj2[0],
                self.pfm_grid.interm_x2,
                ti.Vector([i, j, k]),
                u_x0,
                self.level_set.mac_alpha[0].data[0],
                time_step=tU,
                BL_x=0.0,
                BL_y=0.5,
                BL_z=0.5,
                scale=c_scale,
            )
            self.grid_intp.interp_macu_3_grad3D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj3[0],
                self.pfm_grid.interm_partial_adj3[0],
                self.pfm_grid.interm_x3,
                ti.Vector([i, j, k]),
                u_x0,
                self.level_set.mac_alpha[0].data[0],
                time_step=tU,
                BL_x=0.0,
                BL_y=0.5,
                BL_z=0.5,
                scale=c_scale,
            )
        for i, j, k in ti.ndrange(u_y0.shape[1], u_y0.shape[2], u_y0.shape[3]):
            # adj[1] -> vf[1], alpha[1]
            self.grid_intp.interp_macu_3_grad3D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj2[1],
                self.pfm_grid.interm_partial_adj2[1],
                self.pfm_grid.interm_x2,
                ti.Vector([i, j, k]),
                u_y0,
                self.level_set.mac_alpha[0].data[1],
                time_step=tU,
                BL_x=0.5,
                BL_y=0.0,
                BL_z=0.5,
                scale=c_scale,
            )
            self.grid_intp.interp_macu_3_grad3D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj3[1],
                self.pfm_grid.interm_partial_adj3[1],
                self.pfm_grid.interm_x3,
                ti.Vector([i, j, k]),
                u_y0,
                self.level_set.mac_alpha[0].data[1],
                time_step=tU,
                BL_x=0.5,
                BL_y=0.0,
                BL_z=0.5,
                scale=c_scale,
            )
        for i, j, k in ti.ndrange(u_z0.shape[1], u_z0.shape[2], u_z0.shape[3]):
            # adj[2] -> vf[2], alpha[2]
            self.grid_intp.interp_macu_3_grad3D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj2[2],
                self.pfm_grid.interm_partial_adj2[2],
                self.pfm_grid.interm_x2,
                ti.Vector([i, j, k]),
                u_z0,
                self.level_set.mac_alpha[0].data[2],
                time_step=tU,
                BL_x=0.5,
                BL_y=0.5,
                BL_z=0.0,
                scale=c_scale,
            )
            self.grid_intp.interp_macu_3_grad3D_adjoint_vf_alpha(
                self.pfm_grid.interm_interp_adj3[2],
                self.pfm_grid.interm_partial_adj3[2],
                self.pfm_grid.interm_x3,
                ti.Vector([i, j, k]),
                u_z0,
                self.level_set.mac_alpha[0].data[2],
                time_step=tU,
                BL_x=0.5,
                BL_y=0.5,
                BL_z=0.0,
                scale=c_scale,
            )

    def RK2_scalar_BFECC3D_adjoint_reduced(
        self,
        scalar_field: ti.template(),
        scalar_field_hat: ti.template(),
        scalar_X: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_z0: ti.template(),
        dt: float,
        tU: int,
        tS: int,
        use_update: int,
    ):
        self.RK2_scalar_BFECC3D_adjoint_reduced_final(scalar_field, scalar_field_hat, scalar_X, u_x0, u_y0, u_z0, dt, tU, tS)
        if use_update:
            self.RK2_scalar_BFECC3D_adjoint_reduced_vf_alpha(u_x0, u_y0, u_z0, tU)
        self.RK2_scalar_BFECC3D_adjoint_reduced_backward(scalar_field, scalar_field_hat, scalar_X, u_x0, u_y0, u_z0, dt, tU, tS)
        if use_update:
            self.RK2_scalar_BFECC3D_adjoint_reduced_vf_alpha(u_x0, u_y0, u_z0, tU)
        self.RK2_scalar_BFECC3D_adjoint_reduced_forward(scalar_field, scalar_field_hat, scalar_X, u_x0, u_y0, u_z0, dt, tU, tS)
        if use_update:
            self.RK2_scalar_BFECC3D_adjoint_reduced_vf_alpha(u_x0, u_y0, u_z0, tU)

    # Smoke boundary condition
    @ti.kernel
    def apply_smoke_boundary2D(self, scalar_field: ti.template(), cell_type: ti.template(), value: ti.template(), tU: int):
        for i, j in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2]):
            if cell_type[i, j] == SOLID:
                scalar_field[tU, i, j] = value

    @ti.kernel
    def apply_smoke_boundary3D(self, scalar_field: ti.template(), cell_type: ti.template(), value: ti.template(), tU: int):
        for i, j, k in ti.ndrange(scalar_field.shape[1], scalar_field.shape[2], scalar_field.shape[3]):
            if cell_type[i, j, k] == SOLID:
                scalar_field[tU, i, j, k] = value

    #######################################################
    ################## FORWARD VERSION ####################
    #######################################################
    # * MAIN FUNCTION: CFL
    def calculate_CFL(self, tU: int, CFL: float):
        self.calc_max_speed(
            *self.pfm_grid.mac_uprime.data,
            self.max_speed,
            tU=tU,
        )

        return CFL * self.dx / self.max_speed[tU]

    # * MAIN FUNCTION: Advection
    def advection(self, dt: float, tU: int, use_fast_recover: bool = False):
        """
        Advect mac_uprime t-0.5 -> mac_u t+0.5, Poisson solve to get mac_uprime t+0.5
        step 0, 1: uniform RK4 advection
        step 2~n-1: Leapfrog RK4 advection
        """
        # 2~n-1 steps, apply Leapfrog RK4 advection
        # mac_uprime tU -> mac_u tU+1, apply Leapfrog RK4 advection
        start_time = time.time()
        for d in range(self.dim):
            self.RK2_advect(
                self.pfm_grid.mac_u.data[d],
                *self.pfm_grid.mac_uprime.data,
                self.pfm_grid.mac_X0.data[d],
                self.pfm_grid.mac_T0.data[d],
                dt=2 * dt if tU >= 2 else 0.5 * dt * (tU + 1),  # * dt/2 for i=0, dt for i=1
                tU_in=tU - 1 if tU >= 2 else tU,  # * 0/1 uniform RK4, 2~n-1 Leapfrog RK4
                tU_mid=tU,
                tU_out=tU + 1,
            )
        ti.sync()
        end_time = time.time()
        self.time_list["Advection"].append(end_time - start_time)

        # Poisson solve to get mac_uprime tU+1
        start_time = time.time()
        for d in range(self.dim):
            self.copy_with_time(self.pfm_grid.mac_u.data[d], self.pfm_grid.mac_uprime.data[d], tU + 1, tU + 1)
        self.solver.Poisson(
            self.pfm_grid.mac_uprime,
            self.pfm_grid.grid_p,
            t=tU + 1,
            z_ckpt=self.pfm_grid.coarsest_z,
            use_fast_recover=use_fast_recover,
        )
        self.extrap_velocity(self.pfm_grid.mac_uprime, tU + 1)
        ti.sync()
        end_time = time.time()
        if not use_fast_recover:
            self.time_list["Pressure"].append(end_time - start_time)
        else:
            self.time_list["Pressure Recover"].append(end_time - start_time)

        # ? debug: advect smoke
        start_time = time.time()
        self.RK2_scalar_BFECC(
            self.pfm_grid.grid_c,
            self.pfm_grid.grid_c_hat,
            self.pfm_grid.ctr_c_X0,
            *self.pfm_grid.mac_uprime.data,
            dt=dt if tU >= 1 else 0.5 * dt,  # * dt/2 for i=0, dt for i=1
            tU=tU + 1,
            tS=tU,
        )
        # self.apply_smoke_boundary(
        #     self.pfm_grid.grid_c,
        #     self.level_set.cell_type[0],
        #     value=ti.Vector([1.0, 1.0, 1.0]),
        #     tU=tU + 1,
        # )
        ti.sync()
        end_time = time.time()
        self.time_list["Smoke"].append(end_time - start_time)

    # * MAIN FUNCTION: March Flowmap
    def march_flowmap(self, dt: float, N: int):
        """
        March mac_phi, mac_F.
        March mac_psi, mac_T.
        """
        start_time = time.time()
        for i in range(0, N, 1):
            # mac_phi, mac_F i -> mac_phi, mac_F i+1
            for d in range(self.dim):
                self.RK4_grid(
                    self.pfm_grid.mac_phi.data[d],
                    self.pfm_grid.mac_F.data[d],
                    *self.pfm_grid.mac_uprime.data,
                    dt=-dt,  # negative dt for mac_phi, mac_F
                    tU_in=i,
                    tU_out=i + 1,
                    tU_mid=i + 1,  # mac_uprime(tU+1)
                )

        for i in range(N - 1, -1, -1):
            # mac_psi, mac_T i+1 -> mac_psi, mac_T i
            for d in range(self.dim):
                self.RK4_grid(
                    self.pfm_grid.mac_psi.data[d],
                    self.pfm_grid.mac_T.data[d],
                    *self.pfm_grid.mac_uprime.data,
                    dt=dt,  # positive dt for backtrace
                    tU_in=i + 1,
                    tU_out=i,
                    tU_mid=i + 1,  # mac_uprime(tU+1)
                )

        ti.sync()
        end_time = time.time()
        self.time_list["Flowmap"].append((end_time - start_time) / N)

    # * MAIN FUNCTION: BFECC error correction
    def BFECC(self, dt: float, N: int, use_fast_recover: bool = False):
        """
        BFECC error correction to get mac_u N+1
        Poisson solve to get mac_uprime N+1
        """
        # BFECC to get mac_u N+1
        start_time = time.time()
        self.BFECC_forward(
            *self.pfm_grid.mac_u.data,
            *self.pfm_grid.mac_uprime.data,
            *self.pfm_grid.mac_u_hat.data,
            *self.pfm_grid.mac_phi.data,
            *self.pfm_grid.mac_F.data,
            *self.pfm_grid.mac_psi.data,
            *self.pfm_grid.mac_T.data,
            N,
        )
        self.BFECC_stablize(
            *self.pfm_grid.mac_u.data,
            N + 1,
        )
        ti.sync()
        end_time = time.time()
        self.time_list["BFECC"].append(end_time - start_time)

        # Poisson solve to get mac_uprime N+1
        start_time = time.time()
        for d in range(self.dim):
            self.copy_with_time(self.pfm_grid.mac_u.data[d], self.pfm_grid.mac_uprime.data[d], N + 1, N + 1)
        self.solver.Poisson(
            self.pfm_grid.mac_uprime,
            self.pfm_grid.grid_p,
            t=N + 1,
            z_ckpt=self.pfm_grid.coarsest_z,
            use_fast_recover=use_fast_recover,
        )
        self.extrap_velocity(self.pfm_grid.mac_uprime, N + 1)
        ti.sync()
        end_time = time.time()
        if not use_fast_recover:
            self.time_list["Pressure"].append(end_time - start_time)
        else:
            self.time_list["Pressure Recover"].append(end_time - start_time)

        # ? debug: advect smoke
        start_time = time.time()
        self.RK2_scalar_BFECC(
            self.pfm_grid.grid_c,
            self.pfm_grid.grid_c_hat,
            self.pfm_grid.ctr_c_X0,
            *self.pfm_grid.mac_uprime.data,
            dt=0.5 * dt,
            tU=N + 1,
            tS=N,
        )
        # self.apply_smoke_boundary(
        #     self.pfm_grid.grid_c,
        #     self.level_set.cell_type[0],
        #     value=ti.Vector([1.0, 1.0, 1.0]),
        #     tU=N + 1,
        # )
        ti.sync()
        end_time = time.time()
        self.time_list["Smoke"].append(end_time - start_time)

    # * MAIN FUNCTION: save and load checkpoints
    def save_checkpoint(self, tU: int, tC: int):
        """
        mac_uprime tU -> store -> mac_uprime_ckpt tC
        """
        for d in range(self.dim):
            self.copy_with_time(self.pfm_grid.mac_uprime.data[d], self.pfm_grid.mac_uprime_ckpt.data[d], tU, tC)

        # ? Smoke
        self.copy_with_time(self.pfm_grid.grid_c, self.pfm_grid.grid_c_ckpt, tU, tC)

        # ? coarsest_z
        if self.dim == 2:
            copy4D_with_dst_time(self.pfm_grid.coarsest_z, self.pfm_grid.coarsest_z_ckpt, tC - 1)  # 2D + 2D
        elif self.dim == 3:
            copy5D_with_dst_time(self.pfm_grid.coarsest_z, self.pfm_grid.coarsest_z_ckpt, tC - 1)  # 3D + 2D

    def load_checkpoint(self, tU: int, tC: int, use_fast_recover: bool = False):
        """
        mac_uprime_ckpt tC -> load -> mac_uprime tU
        """
        for d in range(self.dim):
            self.copy_with_time(self.pfm_grid.mac_uprime_ckpt.data[d], self.pfm_grid.mac_uprime.data[d], tC, tU)

        # ? Smoke
        self.copy_with_time(self.pfm_grid.grid_c_ckpt, self.pfm_grid.grid_c, tC, tU)

        # ? coarsest_z
        if use_fast_recover:
            if self.dim == 2:
                copy4D_with_src_time(self.pfm_grid.coarsest_z_ckpt, self.pfm_grid.coarsest_z, tC)  # 2D + 2D
            elif self.dim == 3:
                copy5D_with_src_time(self.pfm_grid.coarsest_z_ckpt, self.pfm_grid.coarsest_z, tC)  # 3D + 2D

    ########################################################
    ################## BACKWARD VERSION ####################
    ########################################################

    # * MAIN FUNCTION: Advection
    def advection_grad(self, dt: float, tU: int):
        # ? debug: advect smoke
        start_time = time.time()
        # Recover grid_c_hat
        self.pfm_grid.grid_c_hat.fill(0.0)
        self.pfm_grid.grid_c_hat.grad.fill(0.0)
        self.RK2_scalar_BFECC(
            self.pfm_grid.grid_c,
            self.pfm_grid.grid_c_hat,
            self.pfm_grid.ctr_c_X0,
            *self.pfm_grid.mac_uprime.data,
            dt=dt if tU >= 1 else 0.5 * dt,  # * dt/2 for i=0, dt for i=1
            tU=tU + 1,
            tS=tU,
        )
        # self.apply_smoke_boundary.grad(
        #     self.pfm_grid.grid_c,
        #     self.level_set.cell_type[0],
        #     value=ti.Vector([1.0, 1.0, 1.0]),
        #     tU=tU + 1,
        # )
        self.RK2_scalar_BFECC_adjoint(
            self.pfm_grid.grid_c,
            self.pfm_grid.grid_c_hat,
            self.pfm_grid.ctr_c_X0,
            *self.pfm_grid.mac_uprime.data,
            dt=dt if tU >= 1 else 0.5 * dt,  # * dt/2 for i=0, dt for i=1
            tU=tU + 1,
            tS=tU,
            use_update=1,
        )
        ti.sync()
        end_time = time.time()
        self.time_list["Smoke Adjoint"].append(end_time - start_time)

        # Poisson solve to get mac_u.grad t+0.5(t+1)
        start_time = time.time()
        self.extrap_velocity_adjoint(self.pfm_grid.mac_uprime, tU + 1)  # NOTE: ignore
        self.solver.Poisson_adjoint(
            self.pfm_grid.mac_uprime,
            self.pfm_grid.mac_u,
            self.pfm_grid.grid_p,
            t=tU + 1,
            use_update_alpha=True,  # TODO: whether update alpha?
        )
        ti.sync()
        end_time = time.time()
        self.time_list["Pressure Adjoint"].append(end_time - start_time)

        start_time = time.time()
        for d in range(self.dim):
            self.RK2_advect_adjoint(
                self.pfm_grid.mac_u.data[d],
                *self.pfm_grid.mac_uprime.data,
                self.pfm_grid.mac_X0.data[d],
                self.pfm_grid.mac_T0.data[d],
                dt=2 * dt if tU >= 2 else 0.5 * dt * (tU + 1),  # * dt/2 for i=0, dt for i=1
                tU_in=tU - 1 if tU >= 2 else tU,  # * 0/1 uniform RK4, 2~n-1 Leapfrog RK4
                tU_mid=tU,
                tU_out=tU + 1,
            )
        ti.sync()
        end_time = time.time()
        self.time_list["Advection Adjoint"].append(end_time - start_time)

    # * MAIN FUNCTION: March Flowmap
    def march_flowmap_grad(self, dt: float, N: int):
        start_time = time.time()
        for i in range(N - 1, -1, -1):
            # mac_phi, mac_F i+1 -> mac_phi, mac_F i
            for d in range(self.dim):
                self.RK4_grid_adjoint(
                    self.pfm_grid.mac_phi.data[d],
                    self.pfm_grid.mac_F.data[d],
                    *self.pfm_grid.mac_uprime.data,
                    dt=-dt,  # negative dt for mac_phi, mac_F
                    tU_in=i,
                    tU_out=i + 1,
                    tU_mid=i + 1,  # mac_uprime(tU+1)
                )

        for i in range(0, N, 1):
            # mac_psi, mac_T i -> mac_psi, mac_T i+1
            for d in range(self.dim):
                self.RK4_grid_adjoint(
                    self.pfm_grid.mac_psi.data[d],
                    self.pfm_grid.mac_T.data[d],
                    *self.pfm_grid.mac_uprime.data,
                    dt=dt,  # positive dt for backtrace
                    tU_in=i + 1,
                    tU_out=i,
                    tU_mid=i + 1,  # mac_uprime(tU+1)
                )

        ti.sync()
        end_time = time.time()
        self.time_list["Flowmap Adjoint"].append((end_time - start_time) / N)

    # * MAIN FUNCTION: BFECC error correction
    def BFECC_grad(self, dt: float, N: int):
        # ? debug: advect smoke
        start_time = time.time()
        # Recover grid_c_hat
        self.pfm_grid.grid_c_hat.fill(0.0)
        self.pfm_grid.grid_c_hat.grad.fill(0.0)
        self.RK2_scalar_BFECC(
            self.pfm_grid.grid_c,
            self.pfm_grid.grid_c_hat,
            self.pfm_grid.ctr_c_X0,
            *self.pfm_grid.mac_uprime.data,
            dt=0.5 * dt,
            tU=N + 1,
            tS=N,
        )
        # self.apply_smoke_boundary.grad(
        #     self.pfm_grid.grid_c,
        #     self.level_set.cell_type[0],
        #     value=ti.Vector([1.0, 1.0, 1.0]),
        #     tU=N + 1,
        # )
        self.RK2_scalar_BFECC_adjoint(
            self.pfm_grid.grid_c,
            self.pfm_grid.grid_c_hat,
            self.pfm_grid.ctr_c_X0,
            *self.pfm_grid.mac_uprime.data,
            dt=0.5 * dt,
            tU=N + 1,
            tS=N,
            use_update=1,
        )
        ti.sync()
        end_time = time.time()
        self.time_list["Smoke Adjoint"].append(end_time - start_time)

        # mac_uprime.grad N+1 -> mac_u.grad N+1
        start_time = time.time()
        self.extrap_velocity_adjoint(self.pfm_grid.mac_uprime, N + 1)  # NOTE: ignore
        self.solver.Poisson_adjoint(
            self.pfm_grid.mac_uprime,
            self.pfm_grid.mac_u,
            self.pfm_grid.grid_p,
            t=N + 1,
            use_update_alpha=False,  # NOTE: the gradient does not need to update alpha
        )
        ti.sync()
        end_time = time.time()
        self.time_list["Pressure Adjoint"].append(end_time - start_time)

        # BFECC backtrace
        start_time = time.time()
        self.BFECC_adjoint(
            *self.pfm_grid.mac_u.data,
            *self.pfm_grid.mac_uprime.data,
            *self.pfm_grid.mac_u_hat.data,
            *self.pfm_grid.mac_phi.data,
            *self.pfm_grid.mac_F.data,
            *self.pfm_grid.mac_psi.data,
            *self.pfm_grid.mac_T.data,
            N,
        )
        ti.sync()
        end_time = time.time()
        self.time_list["BFECC Adjoint"].append(end_time - start_time)

    # ! SPECIAL FUNCTIONS
    def Overload_grad(self, dt: float, N: int):
        truncated_num = N // 2 + 1
        # truncated_num = N

        # ? debug: smoke advection
        start_time = time.time()
        for idx in range(N - 1, -1, -1):
            # recover grid_c_hat
            self.pfm_grid.grid_c_hat.fill(0.0)
            self.pfm_grid.grid_c_hat.grad.fill(0.0)
            self.RK2_scalar_BFECC(
                self.pfm_grid.grid_c,
                self.pfm_grid.grid_c_hat,
                self.pfm_grid.ctr_c_X0,
                *self.pfm_grid.mac_uprime.data,
                dt=dt if idx >= 1 else 0.5 * dt,  # dt/2 for i=0/N, dt for 1~N-1
                tU=idx + 1,
                tS=idx,
            )
            # self.apply_smoke_boundary2D.grad(
            #     self.pfm_grid.grid_c,
            #     self.level_set.cell_type[0],
            #     value=ti.Vector([1.0, 1.0, 1.0]),
            #     tU=idx + 1,
            # )
            if idx + 1 == truncated_num:
                self.RK2_scalar_BFECC_adjoint(
                    self.pfm_grid.grid_c,
                    self.pfm_grid.grid_c_hat,
                    self.pfm_grid.ctr_c_X0,
                    *self.pfm_grid.mac_uprime.data,
                    dt=dt if idx >= 1 else 0.5 * dt,  # dt/2 for i=0/N, dt for 1~N-1
                    tU=idx + 1,
                    tS=idx,
                    use_update=1,
                )
            else:
                self.RK2_scalar_BFECC_adjoint(
                    self.pfm_grid.grid_c,
                    self.pfm_grid.grid_c_hat,
                    self.pfm_grid.ctr_c_X0,
                    *self.pfm_grid.mac_uprime.data,
                    dt=dt if idx >= 1 else 0.5 * dt,  # dt/2 for i=0/N, dt for 1~N-1
                    tU=idx + 1,
                    tS=idx,
                    use_update=0,
                )
        ti.sync()
        end_time = time.time()
        self.time_list["Smoke Adjoint"].append((end_time - start_time) / N)

        # * mac_phi, mac_F advect gradient
        start_time = time.time()
        # (tU_in, tU_out, tU_mid, dt)
        idx_list_phiF = [(0, N, truncated_num, -N)]
        # idx_list_phiF = [(i, i + 1, i + 1, -1) for i in range(N - 1, -1, -1)]
        for idx in idx_list_phiF:
            for d in range(self.dim):
                self.RK4_grid_adjoint(
                    self.pfm_grid.mac_phi.data[d],
                    self.pfm_grid.mac_F.data[d],
                    *self.pfm_grid.mac_uprime.data,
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
            for d in range(self.dim):
                self.RK4_grid_adjoint(
                    self.pfm_grid.mac_psi.data[d],
                    self.pfm_grid.mac_T.data[d],
                    *self.pfm_grid.mac_uprime.data,
                    dt * idx[3],
                    tU_in=idx[0],
                    tU_out=idx[1],
                    tU_mid=idx[2],
                )

        ti.sync()
        end_time = time.time()
        self.time_list["Flowmap Adjoint"].append((end_time - start_time) / len(idx_list_phiF))

        # * Poisson solve gradient and mac_u advect gradient
        # (tU_in, tU_out, dt, use_Poisson, use_Leapfrog, tU_mid)
        # NOTE: the first two steps need Poisson solve, and the last step needs Poisson solve.
        # idx_list_mac_u = [
        #     *[(i - 2, i, 2, (i >= truncated_num - 1), True, i - 1) for i in range(truncated_num, 2, -1)],
        #     # first two special steps
        #     (1, 2, 1, False, False, -1),
        #     (0, 1, 0.5, True, False, -1),
        # ]
        idx_list_mac_u = [
            *[(i - 2, i, 2, True, True, i - 1) for i in range(truncated_num, 2, -1)],
            # first two special steps
            (1, 2, 1, True, False, -1),
            (0, 1, 0.5, True, False, -1),
        ]
        for idx in idx_list_mac_u:
            # Poisson solve gradient/ Copy mac_uprime
            if idx[3]:
                start_time = time.time()
                self.extrap_velocity_adjoint(self.pfm_grid.mac_uprime, idx[1])  # NOTE: ignore
                self.solver.Poisson_adjoint(
                    self.pfm_grid.mac_uprime,
                    self.pfm_grid.mac_u,
                    self.pfm_grid.grid_p,
                    t=idx[1],  # tU_out
                    use_update_alpha=True,  # TODO: whether update alpha?
                )
                ti.sync()
                end_time = time.time()
                self.time_list["Pressure Adjoint"].append(end_time - start_time)
            else:
                for d in range(self.dim):
                    self.copy_with_time.grad(self.pfm_grid.mac_u.data[d], self.pfm_grid.mac_uprime.data[d], idx[1], idx[1])

            # Leapfrog RK4 advection gradient
            start_time = time.time()
            for d in range(self.dim):
                self.RK2_advect_adjoint(
                    self.pfm_grid.mac_u.data[d],
                    *self.pfm_grid.mac_uprime.data,
                    self.pfm_grid.mac_X0.data[d],
                    self.pfm_grid.mac_T0.data[d],
                    dt * idx[2],
                    tU_in=idx[0],
                    tU_mid=idx[5] if idx[4] else idx[0],
                    tU_out=idx[1],
                )
            ti.sync()
            end_time = time.time()
            self.time_list["Advection Adjoint"].append(end_time - start_time)

    # * MAIN FUNCTION: save and load checkpoints
    def save_checkpoint_grad(self, tU: int, tC: int):
        for d in range(self.dim):
            self.copy_with_time.grad(self.pfm_grid.mac_uprime.data[d], self.pfm_grid.mac_uprime_ckpt.data[d], tU, tC)

        # ? Smoke
        self.copy_with_time.grad(self.pfm_grid.grid_c, self.pfm_grid.grid_c_ckpt, tU, tC)

    def load_checkpoint_grad(self, tU: int, tC: int):
        for d in range(self.dim):
            self.copy_with_time.grad(self.pfm_grid.mac_uprime_ckpt.data[d], self.pfm_grid.mac_uprime.data[d], tC, tU)

        # ? Smoke
        self.copy_with_time.grad(self.pfm_grid.grid_c_ckpt, self.pfm_grid.grid_c, tC, tU)

    # * MAIN FUNCTION: clear gradients
    def clear_temporary_grad(self):
        # grid
        for d in range(self.dim):
            self.pfm_grid.mac_uprime.data[d].grad.fill(0.0)
            self.pfm_grid.mac_u.data[d].grad.fill(0.0)
            self.pfm_grid.mac_u_hat.data[d].grad.fill(0.0)
            self.pfm_grid.mac_psi.data[d].grad.fill(0.0)
            self.pfm_grid.mac_T.data[d].grad.fill(0.0)
            self.pfm_grid.mac_phi.data[d].grad.fill(0.0)
            self.pfm_grid.mac_F.data[d].grad.fill(0.0)
        self.pfm_grid.grid_p.grad.fill(0.0)
        # ? smoke
        self.pfm_grid.grid_c.grad.fill(0.0)
        self.pfm_grid.grid_c_hat.grad.fill(0.0)

    def clear_global_grad(self):
        # grid
        for d in range(self.dim):
            self.pfm_grid.mac_uprime.data[d].grad.fill(0.0)
            self.pfm_grid.mac_u.data[d].grad.fill(0.0)
            self.pfm_grid.mac_u_hat.data[d].grad.fill(0.0)
            self.pfm_grid.mac_psi.data[d].grad.fill(0.0)
            self.pfm_grid.mac_T.data[d].grad.fill(0.0)
            self.pfm_grid.mac_phi.data[d].grad.fill(0.0)
            self.pfm_grid.mac_F.data[d].grad.fill(0.0)
        self.pfm_grid.grid_p.grad.fill(0.0)
        self.pfm_grid.grid_u.grad.fill(0.0)
        self.pfm_grid.grid_w.grad.fill(0.0)

        # levelset
        self.level_set.clear_grad()

        # wind
        self.pfm_wind.clear_grad()

        # ? smoke
        self.pfm_grid.grid_c.grad.fill(0.0)
        self.pfm_grid.grid_c_hat.grad.fill(0.0)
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
