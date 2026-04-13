import taichi as ti
import numpy as np

from mac_field import MacField
from taichi_utils import *
from mgpcg import *
from level_set_utils import *
from io_utils import *

from dsf_grid import DsfGrid
from intp import GridInterpolator
from level_set import NeuralLevelSet2D, NeuralLevelSet3D
from dsf_wind import DsfWind


@ti.data_oriented
class DsfDynamics:
    def __init__(self, config):
        """
        boundary_type:
        - "no inlet"
        - "inlet"

        velocity_type:
        - "zero"
        - "constant"
        - "coarse_grid_control + 2x2 checkerboard"
        - "coarse_grid_control + 4x4 checkerboard"

        shape_type:
        - "dirichlet"
        - "neumann"
        - "polar"
        - "amplifier"
        """
        # Load all config values automatically
        for key, value in config.items():
            setattr(self, key, value)
        self.mem_dict = {}  # for memory usage tracking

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
        mem_before_init, _ = print_gpu_memory("Before Init")

        # * Initialize the grid
        # Create grid
        self.dsf_grid = DsfGrid(
            dim=self.dim,
            res=self.res,
            steps_shape=self.steps_shape,
            needs_grad=self.use_gradient_descent,
        )
        self.mac_u_adj_init = 0
        self.mac_u_adj_prev = 1
        self.mac_u_adj_curr = 2
        self.mac_u_adj_out = 3
        self.dx = self.dsf_grid.dx
        self.reset_grid()
        self.reset_flow_map()
        self.mem_dict["Before Init"] = mem_before_init

        # * Define function dimension
        if self.dim == 2:
            if self.boundary_type == "no inlet":
                self.boundary_types = ti.Matrix([[SOLID, SOLID], [SOLID, SOLID]], ti.i32)  # for wind
            elif self.boundary_type == "inlet":
                self.boundary_types = ti.Matrix([[SOLID, SOLID], [SOLID, AIR]], ti.i32)  # for karman
            else:
                assert False, f"Invalid boundary type: {self.boundary_type}"
            level_set_cls = NeuralLevelSet2D
            MGPCG_cls = MGPCG_2
            self.calc_max_speed = self.calc_max_speed2D
            self.RK4_grid = self.RK4_grid2D
            self.RK4_grid_adjoint = self.RK4_grid2D_adjoint
            self.RK2_advect = self.RK2_advect2D
            self.RK2_advect_adjoint = self.RK2_advect2D_adjoint
            self.BFECC_forward = self.BFECC2D
            self.BFECC_adjoint = self.BFECC2D_adjoint
            self.BFECC_stablize = self.BFECC_stablize2D
            self.copy_with_time = copy2D_with_time
            self.copy_with_src_time = copy2D_with_src_time
            self.copy_with_dst_time = copy2D_with_dst_time
            self.copy_with_src_grad = copy2D_with_src_grad
            self.copy_with_dst_grad = copy2D_with_dst_grad
            self.fill_with_time = fill2D_with_time
            self.RK2_scalar_BFECC = self.RK2_scalar_BFECC2D
            self.RK2_scalar_BFECC_adjoint = self.RK2_scalar_BFECC2D_adjoint
            self.apply_smoke_boundary = self.apply_smoke_boundary2D

        elif self.dim == 3:
            if self.boundary_type == "no inlet":
                self.boundary_types = ti.Matrix([[SOLID, SOLID], [SOLID, SOLID], [SOLID, SOLID]], ti.i32)
            elif self.boundary_type == "inlet":
                self.boundary_types = ti.Matrix([[SOLID, SOLID], [SOLID, AIR], [SOLID, SOLID]], ti.i32)
            else:
                assert False, f"Invalid boundary type: {self.boundary_type}"
            level_set_cls = NeuralLevelSet3D
            MGPCG_cls = MGPCG_3
            self.calc_max_speed = self.calc_max_speed3D
            self.RK4_grid = self.RK4_grid3D
            self.RK4_grid_adjoint = self.RK4_grid3D_adjoint
            self.RK2_advect = self.RK2_advect3D
            self.RK2_advect_adjoint = self.RK2_advect3D_adjoint
            self.BFECC_forward = self.BFECC3D
            self.BFECC_adjoint = self.BFECC3D_adjoint
            self.BFECC_stablize = self.BFECC_stablize3D
            self.copy_with_time = copy3D_with_time
            self.copy_with_src_time = copy3D_with_src_time
            self.copy_with_dst_time = copy3D_with_dst_time
            self.copy_with_src_grad = copy3D_with_src_grad
            self.copy_with_dst_grad = copy3D_with_dst_grad
            self.fill_with_time = fill3D_with_time
            self.RK2_scalar_BFECC = self.RK2_scalar_BFECC3D
            self.RK2_scalar_BFECC_adjoint = self.RK2_scalar_BFECC3D_adjoint
            self.apply_smoke_boundary = self.apply_smoke_boundary3D

        # * Initialize level set
        self.level_set = level_set_cls(
            dim=self.dim,
            res=self.res,
            dx=self.dx,
            boundary_types=self.boundary_types,
            shape_type=self.shape_type,
            base_level=3,
            needs_grad=self.use_gradient_descent,
        )

        # * Initialize the wind
        self.dsf_wind = DsfWind(
            dim=self.dim,
            res=self.res,
            velocity_type=self.velocity_type,
            coarse_scale=self.coarse_scale,
            needs_grad=self.use_gradient_descent,
        )

        # * Intialize the auxiliary functions
        # Grid interpolation
        self.grid_intp = GridInterpolator(
            dim=self.dim,
            dx=self.dx,
            c_dx=self.dx,  # ! c_dx=self.dsf_grid.c_dx since assuming no passive field.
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

    # * Grid Field Reset
    def reset_grid(self):
        if self.dim == 2:
            # Initialize ctr_X0, mac_X0, mac_T0
            center_coords_func2D(self.dsf_grid.ctr_X0, self.dx)
            mac_coords_func2D(*self.dsf_grid.mac_X0.data, self.dx)
            reset_mac_identity2D(*self.dsf_grid.mac_T0.data)

        elif self.dim == 3:
            # Initialize ctr_X0, mac_X0, mac_T0
            center_coords_func3D(self.dsf_grid.ctr_X0, self.dx)
            mac_coords_func3D(*self.dsf_grid.mac_X0.data, self.dx)
            reset_mac_identity3D(*self.dsf_grid.mac_T0.data)

    def reset_flow_map(self):
        if self.dim == 2:
            # Initialize mac_phi, mac_F, mac_psi, mac_T
            mac_coords_func2D_with_time(*self.dsf_grid.mac_phi.data, self.dx, 0)
            reset_mac_identity2D_with_time(*self.dsf_grid.mac_F.data, 0)
            mac_coords_func2D_with_time(*self.dsf_grid.mac_psi.data, self.dx, 0)
            reset_mac_identity2D_with_time(*self.dsf_grid.mac_T.data, 0)

        elif self.dim == 3:
            # Initialize mac_phi, mac_F, mac_psi, mac_T
            mac_coords_func3D_with_time(*self.dsf_grid.mac_phi.data, self.dx, 0)
            reset_mac_identity3D_with_time(*self.dsf_grid.mac_F.data, 0)
            mac_coords_func3D_with_time(*self.dsf_grid.mac_psi.data, self.dx, 0)
            reset_mac_identity3D_with_time(*self.dsf_grid.mac_T.data, 0)

    # * Maximum Velocity Calculation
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

    # * Flow-Map-Related Variables Evolution (RK4)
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

            # temporary variable
            psi_x_in = psi_x[tU_in, i, j]
            T_x_in = T_x[tU_in, i, j]

            # first
            u1, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x_in, tU_mid)
            dT_x_dt1 = grad_u_at_psi @ T_x_in  # time derivative of T

            # prepare second
            psi_x1 = psi_x_in + 0.5 * neg_dt * u1  # advance 0.5 steps
            T_x1 = T_x_in + 0.5 * neg_dt * dT_x_dt1
            # second
            u2, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x1, tU_mid)
            dT_x_dt2 = grad_u_at_psi @ T_x1  # time derivative of T

            # prepare third
            psi_x2 = psi_x_in + 0.5 * neg_dt * u2  # advance 0.5 again
            T_x2 = T_x_in + 0.5 * neg_dt * dT_x_dt2
            # third
            u3, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x2, tU_mid)
            dT_x_dt3 = grad_u_at_psi @ T_x2  # time derivative of T

            # prepare fourth
            psi_x3 = psi_x_in + 1.0 * neg_dt * u3
            T_x3 = T_x_in + 1.0 * neg_dt * dT_x_dt3  # advance 1.0
            # fourth
            u4, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x3, tU_mid)
            dT_x_dt4 = grad_u_at_psi @ T_x3  # time derivative of T

            # final advance
            psi_x[tU_out, i, j] = psi_x_in + neg_dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
            T_x[tU_out, i, j] = T_x_in + neg_dt * 1.0 / 6 * (dT_x_dt1 + 2 * dT_x_dt2 + 2 * dT_x_dt3 + dT_x_dt4)  # advance full

    @ti.kernel
    def RK4_grid2D_adjoint(
        self,
        psi_x: ti.template(),
        T_x: ti.template(),
        psi_x_adj: ti.template(),
        T_x_adj: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_x0_adj: ti.template(),
        u_y0_adj: ti.template(),
        dt: float,
        tU_in: int,
        tU_mid: int,
        tU_mid_adj: int,
        tU_out: int,
    ):
        for i, j in ti.ndrange(psi_x.shape[1], psi_x.shape[2]):
            neg_dt = -1 * dt  # travel back in time

            # temporary variable
            psi_x_in = psi_x[tU_in, i, j]
            T_x_in = T_x[tU_in, i, j]

            # * Recover intermediate results.
            # first
            u1, grad_u_at_psi1 = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x_in, tU_mid)
            dT_x_dt1 = grad_u_at_psi1 @ T_x_in  # time derivative of T

            # prepare second
            psi_x1 = psi_x_in + 0.5 * neg_dt * u1  # advance 0.5 steps
            T_x1 = T_x_in + 0.5 * neg_dt * dT_x_dt1
            # second
            u2, grad_u_at_psi2 = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x1, tU_mid)
            dT_x_dt2 = grad_u_at_psi2 @ T_x1  # time derivative of T

            # prepare third
            psi_x2 = psi_x_in + 0.5 * neg_dt * u2  # advance 0.5 again
            T_x2 = T_x_in + 0.5 * neg_dt * dT_x_dt2
            # third
            u3, grad_u_at_psi3 = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x2, tU_mid)
            dT_x_dt3 = grad_u_at_psi3 @ T_x2  # time derivative of T

            # prepare fourth
            psi_x3 = psi_x_in + 1.0 * neg_dt * u3
            T_x3 = T_x_in + 1.0 * neg_dt * dT_x_dt3  # advance 1.0
            # fourth
            u4, grad_u_at_psi4 = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, psi_x3, tU_mid)
            dT_x_dt4 = grad_u_at_psi4 @ T_x3  # time derivative of T

            # * Backpropagate the adjoint.
            psi_x_out_adj = psi_x_adj[tU_out, i, j]  # adjoint of the output
            T_x_out_adj = T_x_adj[tU_out, i, j]  # adjoint of the output
            psi_x_adj[tU_in, i, j] += psi_x_out_adj  # accumulate adjoint
            T_x_adj[tU_in, i, j] += T_x_out_adj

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
            psi_x3_adj = self.grid_intp.interp_u_MAC_grad_adjoint_custom(
                u4_adj,
                grad_u_at_psi4_adj,
                u_x0,
                u_y0,
                u_x0_adj,
                u_y0_adj,
                psi_x3,
                tU_mid_adj,
            )
            # prepare fourth adjoint
            psi_x_adj[tU_in, i, j] += psi_x3_adj
            T_x_adj[tU_in, i, j] += T_x3_adj
            u3_adj += neg_dt * psi_x3_adj
            dT_x_dt3_adj += neg_dt * T_x3_adj
            # third order adjoint
            T_x2_adj = grad_u_at_psi3.transpose() @ dT_x_dt3_adj
            grad_u_at_psi3_adj = dT_x_dt3_adj.outer_product(T_x2)
            psi_x2_adj = self.grid_intp.interp_u_MAC_grad_adjoint_custom(
                u3_adj,
                grad_u_at_psi3_adj,
                u_x0,
                u_y0,
                u_x0_adj,
                u_y0_adj,
                psi_x2,
                tU_mid_adj,
            )
            # prepare third adjoint
            psi_x_adj[tU_in, i, j] += psi_x2_adj
            T_x_adj[tU_in, i, j] += T_x2_adj
            u2_adj += 0.5 * neg_dt * psi_x2_adj
            dT_x_dt2_adj += 0.5 * neg_dt * T_x2_adj
            # second order adjoint
            T_x1_adj = grad_u_at_psi2.transpose() @ dT_x_dt2_adj
            grad_u_at_psi2_adj = dT_x_dt2_adj.outer_product(T_x1)
            psi_x1_adj = self.grid_intp.interp_u_MAC_grad_adjoint_custom(
                u2_adj,
                grad_u_at_psi2_adj,
                u_x0,
                u_y0,
                u_x0_adj,
                u_y0_adj,
                psi_x1,
                tU_mid_adj,
            )
            # prepare second adjoint
            psi_x_adj[tU_in, i, j] += psi_x1_adj
            T_x_adj[tU_in, i, j] += T_x1_adj
            u1_adj += 0.5 * neg_dt * psi_x1_adj
            dT_x_dt1_adj += 0.5 * neg_dt * T_x1_adj
            # first order adjoint
            T_x0_adj = grad_u_at_psi1.transpose() @ dT_x_dt1_adj
            grad_u_at_psi1_adj = dT_x_dt1_adj.outer_product(T_x_in)
            psi_x0_adj = self.grid_intp.interp_u_MAC_grad_adjoint_custom(
                u1_adj,
                grad_u_at_psi1_adj,
                u_x0,
                u_y0,
                u_x0_adj,
                u_y0_adj,
                psi_x_in,
                tU_mid_adj,
            )
            psi_x_adj[tU_in, i, j] += psi_x0_adj
            T_x_adj[tU_in, i, j] += T_x0_adj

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

            # temporary variable
            psi_x_in = psi_x[tU_in, i, j, k]
            T_x_in = T_x[tU_in, i, j, k]

            # first
            u1, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_x_in, tU_mid)
            dT_x_dt1 = grad_u_at_psi @ T_x_in  # time derivative of T

            # prepare second
            psi_x1 = psi_x_in + 0.5 * neg_dt * u1  # advance 0.5 steps
            T_x1 = T_x_in + 0.5 * neg_dt * dT_x_dt1
            # second
            u2, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_x1, tU_mid)
            dT_x_dt2 = grad_u_at_psi @ T_x1  # time derivative of T

            # prepare third
            psi_x2 = psi_x_in + 0.5 * neg_dt * u2  # advance 0.5 again
            T_x2 = T_x_in + 0.5 * neg_dt * dT_x_dt2
            # third
            u3, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_x2, tU_mid)
            dT_x_dt3 = grad_u_at_psi @ T_x2  # time derivative of T

            # prepare fourth
            psi_x3 = psi_x_in + 1.0 * neg_dt * u3
            T_x3 = T_x_in + 1.0 * neg_dt * dT_x_dt3  # advance 1.0
            # fourth
            u4, grad_u_at_psi = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_x3, tU_mid)
            dT_x_dt4 = grad_u_at_psi @ T_x3  # time derivative of T

            # final advance
            psi_x[tU_out, i, j, k] = psi_x_in + neg_dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
            T_x[tU_out, i, j, k] = T_x_in + neg_dt * 1.0 / 6 * (dT_x_dt1 + 2 * dT_x_dt2 + 2 * dT_x_dt3 + dT_x_dt4)  # advance full

    @ti.kernel
    def RK4_grid3D_adjoint(
        self,
        psi_x: ti.template(),
        T_x: ti.template(),
        psi_x_adj: ti.template(),
        T_x_adj: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_z0: ti.template(),
        u_x0_adj: ti.template(),
        u_y0_adj: ti.template(),
        u_z0_adj: ti.template(),
        dt: float,
        tU_in: int,
        tU_mid: int,
        tU_mid_adj: int,
        tU_out: int,
    ):
        for i, j, k in ti.ndrange(psi_x.shape[1], psi_x.shape[2], psi_x.shape[3]):
            neg_dt = -1 * dt  # travel back in time
            # * Recover intermediate results.
            # temporary variable
            psi_x_in = psi_x[tU_in, i, j, k]
            T_x_in = T_x[tU_in, i, j, k]

            # first
            u1, grad_u_at_psi1 = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_x_in, tU_mid)
            dT_x_dt1 = grad_u_at_psi1 @ T_x_in  # time derivative of T
            # prepare second
            psi_x1 = psi_x_in + 0.5 * neg_dt * u1  # advance 0.5 steps
            T_x1 = T_x_in + 0.5 * neg_dt * dT_x_dt1
            # second
            u2, grad_u_at_psi2 = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_x1, tU_mid)
            dT_x_dt2 = grad_u_at_psi2 @ T_x1  # time derivative of T
            # prepare third
            psi_x2 = psi_x_in + 0.5 * neg_dt * u2  # advance 0.5 again
            T_x2 = T_x_in + 0.5 * neg_dt * dT_x_dt2
            # third
            u3, grad_u_at_psi3 = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_x2, tU_mid)
            dT_x_dt3 = grad_u_at_psi3 @ T_x2  # time derivative of T
            # prepare fourth
            psi_x3 = psi_x_in + 1.0 * neg_dt * u3
            T_x3 = T_x_in + 1.0 * neg_dt * dT_x_dt3  # advance 1.0
            # fourth
            u4, grad_u_at_psi4 = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_x3, tU_mid)
            dT_x_dt4 = grad_u_at_psi4 @ T_x3  # time derivative of T

            # * Backpropagate the adjoint.
            psi_x_out_adj = psi_x_adj[tU_out, i, j, k]  # adjoint of the output
            T_x_out_adj = T_x_adj[tU_out, i, j, k]  # adjoint of the output
            psi_x_adj[tU_in, i, j, k] += psi_x_out_adj  # accumulate adjoint
            T_x_adj[tU_in, i, j, k] += T_x_out_adj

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
            psi_x3_adj = self.grid_intp.interp_u_MAC_grad_adjoint_custom(
                u4_adj,
                grad_u_at_psi4_adj,
                u_x0,
                u_y0,
                u_z0,
                u_x0_adj,
                u_y0_adj,
                u_z0_adj,
                psi_x3,
                tU_mid_adj,
            )
            # prepare fourth adjoint
            psi_x_adj[tU_in, i, j, k] += psi_x3_adj
            T_x_adj[tU_in, i, j, k] += T_x3_adj
            u3_adj += neg_dt * psi_x3_adj
            dT_x_dt3_adj += neg_dt * T_x3_adj
            # third order adjoint
            T_x2_adj = grad_u_at_psi3.transpose() @ dT_x_dt3_adj
            grad_u_at_psi3_adj = dT_x_dt3_adj.outer_product(T_x2)
            psi_x2_adj = self.grid_intp.interp_u_MAC_grad_adjoint_custom(
                u3_adj,
                grad_u_at_psi3_adj,
                u_x0,
                u_y0,
                u_z0,
                u_x0_adj,
                u_y0_adj,
                u_z0_adj,
                psi_x2,
                tU_mid_adj,
            )
            # prepare third adjoint
            psi_x_adj[tU_in, i, j, k] += psi_x2_adj
            T_x_adj[tU_in, i, j, k] += T_x2_adj
            u2_adj += 0.5 * neg_dt * psi_x2_adj
            dT_x_dt2_adj += 0.5 * neg_dt * T_x2_adj
            # second order adjoint
            T_x1_adj = grad_u_at_psi2.transpose() @ dT_x_dt2_adj
            grad_u_at_psi2_adj = dT_x_dt2_adj.outer_product(T_x1)
            psi_x1_adj = self.grid_intp.interp_u_MAC_grad_adjoint_custom(
                u2_adj,
                grad_u_at_psi2_adj,
                u_x0,
                u_y0,
                u_z0,
                u_x0_adj,
                u_y0_adj,
                u_z0_adj,
                psi_x1,
                tU_mid_adj,
            )
            # prepare second adjoint
            psi_x_adj[tU_in, i, j, k] += psi_x1_adj
            T_x_adj[tU_in, i, j, k] += T_x1_adj
            u1_adj += 0.5 * neg_dt * psi_x1_adj
            dT_x_dt1_adj += 0.5 * neg_dt * T_x1_adj
            # first order adjoint
            T_x0_adj = grad_u_at_psi1.transpose() @ dT_x_dt1_adj
            grad_u_at_psi1_adj = dT_x_dt1_adj.outer_product(T_x_in)
            psi_x0_adj = self.grid_intp.interp_u_MAC_grad_adjoint_custom(
                u1_adj,
                grad_u_at_psi1_adj,
                u_x0,
                u_y0,
                u_z0,
                u_x0_adj,
                u_y0_adj,
                u_z0_adj,
                psi_x_in,
                tU_mid_adj,
            )
            psi_x_adj[tU_in, i, j, k] += psi_x0_adj
            T_x_adj[tU_in, i, j, k] += T_x0_adj

    # * Velocity Advection (RK2, Leapfrog)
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
        u_x1_adj: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_x0_adj: ti.template(),
        u_y0_adj: ti.template(),
        psi_x0: ti.template(),  # constant, (res[0], res[1])
        T_x0: ti.template(),  # constant, (res[0], res[1])
        dt: float,
        tU_in: int,
        tU_mid: int,
        tU_out: int,
        tU_in_adj: int,
        tU_mid_adj: int,
        tU_out_adj: int,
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
            T_x_out_adj = u_x1_adj[tU_out_adj, i, j] * u_x_out
            u_x_out_adj = u_x1_adj[tU_out_adj, i, j] * T_x_out

            psi_x_out_adj = self.grid_intp.interp_u_MAC_grad_adjoint_custom(
                u_x_out_adj,
                ti.Matrix.zero(ti.f32, 2, 2),
                u_x0,
                u_y0,
                u_x0_adj,
                u_y0_adj,
                psi_x_out,
                tU_in_adj,
            )

            # RK2 adjoint propagation
            u2_adj = neg_dt * psi_x_out_adj
            dT_x_dt2_adj = neg_dt * T_x_out_adj

            # midpoint step adjoint
            T_mid_adj = grad_u_at_psi2.transpose() @ dT_x_dt2_adj
            grad_u_at_psi2_adj = dT_x_dt2_adj.outer_product(T_mid)
            psi_mid_adj = self.grid_intp.interp_u_MAC_grad_adjoint_custom(
                u2_adj,
                grad_u_at_psi2_adj,
                u_x0,
                u_y0,
                u_x0_adj,
                u_y0_adj,
                psi_mid,
                tU_mid_adj,
            )

            u1_adj = 0.5 * neg_dt * psi_mid_adj
            dT_x_dt1_adj = 0.5 * neg_dt * T_mid_adj

            # first step adjoint
            grad_u_at_psi1_adj = dT_x_dt1_adj.outer_product(T_x0[i, j])
            psi_x0_adj = self.grid_intp.interp_u_MAC_grad_adjoint_custom(
                u1_adj,
                grad_u_at_psi1_adj,
                u_x0,
                u_y0,
                u_x0_adj,
                u_y0_adj,
                psi_x0[i, j],
                tU_mid_adj,
            )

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
        u_x1_adj: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_z0: ti.template(),
        u_x0_adj: ti.template(),
        u_y0_adj: ti.template(),
        u_z0_adj: ti.template(),
        psi_x0: ti.template(),
        T_x0: ti.template(),
        dt: float,
        tU_in: int,
        tU_mid: int,
        tU_out: int,
        tU_in_adj: int,
        tU_mid_adj: int,
        tU_out_adj: int,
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
            T_x_out_adj = u_x1_adj[tU_out_adj, i, j, k] * u_x_out
            u_x_out_adj = u_x1_adj[tU_out_adj, i, j, k] * T_x_out

            psi_x_out_adj = self.grid_intp.interp_u_MAC_grad_adjoint_custom(
                u_x_out_adj,
                ti.Matrix.zero(ti.f32, 3, 3),
                u_x0,
                u_y0,
                u_z0,
                u_x0_adj,
                u_y0_adj,
                u_z0_adj,
                psi_x_out,
                tU_in_adj,
            )

            # RK2 adjoint propagation
            u2_adj = neg_dt * psi_x_out_adj
            dT_x_dt2_adj = neg_dt * T_x_out_adj

            # midpoint step adjoint
            T_mid_adj = grad_u_at_psi2.transpose() @ dT_x_dt2_adj
            grad_u_at_psi2_adj = dT_x_dt2_adj.outer_product(T_mid)
            psi_mid_adj = self.grid_intp.interp_u_MAC_grad_adjoint_custom(
                u2_adj,
                grad_u_at_psi2_adj,
                u_x0,
                u_y0,
                u_z0,
                u_x0_adj,
                u_y0_adj,
                u_z0_adj,
                psi_mid,
                tU_mid_adj,
            )

            u1_adj = 0.5 * neg_dt * psi_mid_adj
            dT_x_dt1_adj = 0.5 * neg_dt * T_mid_adj

            # first step adjoint
            grad_u_at_psi1_adj = dT_x_dt1_adj.outer_product(T_x0[i, j, k])
            psi_x0_adj = self.grid_intp.interp_u_MAC_grad_adjoint_custom(
                u1_adj,
                grad_u_at_psi1_adj,
                u_x0,
                u_y0,
                u_z0,
                u_x0_adj,
                u_y0_adj,
                u_z0_adj,
                psi_x0[i, j, k],
                tU_mid_adj,
            )

    # * Pullback (BFECC)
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
        u_hat[1] = F[0]^T * u_hat[0](interp at phi[0])
        u_hat[2] = 0.5*(u_hat[1] - u0[0])
        u1[N+1] = u_hat[0] - T[0]^T * u_hat[2](interp at psi[0])
        Choice: clamp(u[N+1], val_min, val_max) and stablize.
        """
        # Step 1: u_hat[0] = T[0]^T * u0[0](interp at psi[0])
        for i, j in ti.ndrange(u_x0.shape[1], u_x0.shape[2]):
            u_x_out, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, mac_psi_x[0, i, j], 0)
            u_x_hat[0, i, j] = mac_T_x[0, i, j].dot(u_x_out)
        for i, j in ti.ndrange(u_y0.shape[1], u_y0.shape[2]):
            u_y_out, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, mac_psi_y[0, i, j], 0)
            u_y_hat[0, i, j] = mac_T_y[0, i, j].dot(u_y_out)

        # Step 2: u_hat[1] = F[0]^T * u_hat[0](interp at phi[0])
        for i, j in ti.ndrange(u_x0.shape[1], u_x0.shape[2]):
            u_x_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, mac_phi_x[0, i, j], 0)
            u_x_hat[1, i, j] = mac_F_x[0, i, j].dot(u_x_out)
        for i, j in ti.ndrange(u_y0.shape[1], u_y0.shape[2]):
            u_y_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, mac_phi_y[0, i, j], 0)
            u_y_hat[1, i, j] = mac_F_y[0, i, j].dot(u_y_out)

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
        u_x1_adj: ti.template(),
        u_y1_adj: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_x0_adj: ti.template(),
        u_y0_adj: ti.template(),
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
        # adjoint fields
        mac_phi_x_adj: ti.template(),
        mac_phi_y_adj: ti.template(),
        mac_F_x_adj: ti.template(),
        mac_F_y_adj: ti.template(),
        mac_psi_x_adj: ti.template(),
        mac_psi_y_adj: ti.template(),
        mac_T_x_adj: ti.template(),
        mac_T_y_adj: ti.template(),
        tU_in_adj: int,
        tU_out_adj: int,
    ):
        # === Step 4: u1[N+1] = u_hat[0] - T[0]^T * u_hat[2] ===
        for i, j in ti.ndrange(u_x0.shape[1], u_x0.shape[2]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, mac_psi_x[0, i, j], 2)
            u_x_hat.grad[0, i, j] += u_x1_adj[tU_out_adj, i, j]
            mac_T_x_adj[0, i, j] += -u_x1_adj[tU_out_adj, i, j] * u_out
            u_out_adj = -u_x1_adj[tU_out_adj, i, j] * mac_T_x[0, i, j]
            mac_psi_x_adj[0, i, j] += self.grid_intp.interp_u_MAC_grad_adjoint_custom(
                u_out_adj, ti.Matrix.zero(ti.f32, 2, 2), u_x_hat, u_y_hat, u_x_hat.grad, u_y_hat.grad, mac_psi_x[0, i, j], 2
            )

        for i, j in ti.ndrange(u_y0.shape[1], u_y0.shape[2]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, mac_psi_y[0, i, j], 2)
            u_y_hat.grad[0, i, j] += u_y1_adj[tU_out_adj, i, j]
            mac_T_y_adj[0, i, j] += -u_y1_adj[tU_out_adj, i, j] * u_out
            u_out_adj = -u_y1_adj[tU_out_adj, i, j] * mac_T_y[0, i, j]
            mac_psi_y_adj[0, i, j] += self.grid_intp.interp_u_MAC_grad_adjoint_custom(
                u_out_adj, ti.Matrix.zero(ti.f32, 2, 2), u_x_hat, u_y_hat, u_x_hat.grad, u_y_hat.grad, mac_psi_y[0, i, j], 2
            )

        # === Step 3: u_hat[2] = 0.5 * (u_hat[1] - u0[0]) ===
        for i, j in ti.ndrange(u_x0.shape[1], u_x0.shape[2]):
            u_x_hat.grad[1, i, j] += 0.5 * u_x_hat.grad[2, i, j]
            u_x0_adj[tU_in_adj, i, j] += -0.5 * u_x_hat.grad[2, i, j]
        for i, j in ti.ndrange(u_y0.shape[1], u_y0.shape[2]):
            u_y_hat.grad[1, i, j] += 0.5 * u_y_hat.grad[2, i, j]
            u_y0_adj[tU_in_adj, i, j] += -0.5 * u_y_hat.grad[2, i, j]

        # === Step 2: u_hat[1] = F[0]^T * u_hat[0](interp at phi[0]) ===
        for i, j in ti.ndrange(u_x0.shape[1], u_x0.shape[2]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, mac_phi_x[0, i, j], 0)
            mac_F_x_adj[0, i, j] += u_x_hat.grad[1, i, j] * u_out
            u_out_adj = u_x_hat.grad[1, i, j] * mac_F_x[0, i, j]
            mac_phi_x_adj[0, i, j] += self.grid_intp.interp_u_MAC_grad_adjoint_custom(
                u_out_adj, ti.Matrix.zero(ti.f32, 2, 2), u_x_hat, u_y_hat, u_x_hat.grad, u_y_hat.grad, mac_phi_x[0, i, j], 0
            )

        for i, j in ti.ndrange(u_y0.shape[1], u_y0.shape[2]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, mac_phi_y[0, i, j], 0)
            mac_F_y_adj[0, i, j] += u_y_hat.grad[1, i, j] * u_out
            u_out_adj = u_y_hat.grad[1, i, j] * mac_F_y[0, i, j]
            mac_phi_y_adj[0, i, j] += self.grid_intp.interp_u_MAC_grad_adjoint_custom(
                u_out_adj, ti.Matrix.zero(ti.f32, 2, 2), u_x_hat, u_y_hat, u_x_hat.grad, u_y_hat.grad, mac_phi_y[0, i, j], 0
            )

        # === Step 1: u_hat[0] = T[0]^T * u0[0](interp at psi[0]) ===
        for i, j in ti.ndrange(u_x0.shape[1], u_x0.shape[2]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, mac_psi_x[0, i, j], 0)
            mac_T_x_adj[0, i, j] += u_x_hat.grad[0, i, j] * u_out
            u_out_adj = u_x_hat.grad[0, i, j] * mac_T_x[0, i, j]
            mac_psi_x_adj[0, i, j] += self.grid_intp.interp_u_MAC_grad_adjoint_custom(
                u_out_adj, ti.Matrix.zero(ti.f32, 2, 2), u_x0, u_y0, u_x0_adj, u_y0_adj, mac_psi_x[0, i, j], 0
            )

        for i, j in ti.ndrange(u_y0.shape[1], u_y0.shape[2]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, mac_psi_y[0, i, j], 0)
            mac_T_y_adj[0, i, j] += u_y_hat.grad[0, i, j] * u_out
            u_out_adj = u_y_hat.grad[0, i, j] * mac_T_y[0, i, j]
            mac_psi_y_adj[0, i, j] += self.grid_intp.interp_u_MAC_grad_adjoint_custom(
                u_out_adj, ti.Matrix.zero(ti.f32, 2, 2), u_x0, u_y0, u_x0_adj, u_y0_adj, mac_psi_y[0, i, j], 0
            )

    @ti.kernel
    def BFECC_stablize2D(self, u_x1: ti.template(), u_y1: ti.template(), tU: int):
        # Step 5: clamp(u1[N+1], val_min, val_max)
        # for i, j in ti.ndrange(u_x1.shape[1], u_x1.shape[2]):
        #     u_x1[tU, i, j] = clamp(u_x1[tU, i, j], -1, 1)
        # for i, j in ti.ndrange(u_y1.shape[1], u_y1.shape[2]):
        #     u_y1[tU, i, j] = clamp(u_y1[tU, i, j], -1, 1)

        # ! TRICK: AIR boundary set to zero
        # for i in range(self.res[1] + 1):
        #     u_y1[tU, self.res[0] - 2, i] = u_y1[tU, self.res[0] - 3, i]
        #     u_y1[tU, self.res[0] - 1, i] = u_y1[tU, self.res[0] - 2, i]

        # for i in range(self.res[1]):
        #     u_x1[tU, self.res[0] - 1, i] = 0.0
        #     u_x1[tU, self.res[0], i] = 0.0
        pass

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
        u_hat[1] = F[0]^T * u_hat[0](interp at phi[0])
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

        # Step 2: u_hat[1] = F[0]^T * u_hat[0](interp at phi[0])
        for i, j, k in ti.ndrange(u_x0.shape[1], u_x0.shape[2], u_x0.shape[3]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, u_z_hat, mac_phi_x[0, i, j, k], 0)
            u_x_hat[1, i, j, k] = mac_F_x[0, i, j, k].dot(u_out)
        for i, j, k in ti.ndrange(u_y0.shape[1], u_y0.shape[2], u_y0.shape[3]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, u_z_hat, mac_phi_y[0, i, j, k], 0)
            u_y_hat[1, i, j, k] = mac_F_y[0, i, j, k].dot(u_out)
        for i, j, k in ti.ndrange(u_z0.shape[1], u_z0.shape[2], u_z0.shape[3]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, u_z_hat, mac_phi_z[0, i, j, k], 0)
            u_z_hat[1, i, j, k] = mac_F_z[0, i, j, k].dot(u_out)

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
        u_x1_adj: ti.template(),
        u_y1_adj: ti.template(),
        u_z1_adj: ti.template(),
        u_x0: ti.template(),
        u_y0: ti.template(),
        u_z0: ti.template(),
        u_x0_adj: ti.template(),
        u_y0_adj: ti.template(),
        u_z0_adj: ti.template(),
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
        # adjoint fields
        mac_phi_x_adj: ti.template(),
        mac_phi_y_adj: ti.template(),
        mac_phi_z_adj: ti.template(),
        mac_F_x_adj: ti.template(),
        mac_F_y_adj: ti.template(),
        mac_F_z_adj: ti.template(),
        mac_psi_x_adj: ti.template(),
        mac_psi_y_adj: ti.template(),
        mac_psi_z_adj: ti.template(),
        mac_T_x_adj: ti.template(),
        mac_T_y_adj: ti.template(),
        mac_T_z_adj: ti.template(),
        tU_in_adj: int,
        tU_out_adj: int,
    ):
        # Step 4: u1[N+1] = u_hat[0] - T[0]^T * u_hat[2](interp at psi[0])
        for i, j, k in ti.ndrange(u_x0.shape[1], u_x0.shape[2], u_x0.shape[3]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, u_z_hat, mac_psi_x[0, i, j, k], 2)
            u_x_hat.grad[0, i, j, k] += u_x1_adj[tU_out_adj, i, j, k]
            mac_T_x_adj[0, i, j, k] += -u_x1_adj[tU_out_adj, i, j, k] * u_out
            u_out_adj = -u_x1_adj[tU_out_adj, i, j, k] * mac_T_x[0, i, j, k]
            mac_psi_x_adj[0, i, j, k] += self.grid_intp.interp_u_MAC_grad_adjoint_custom(
                u_out_adj, ti.Matrix.zero(ti.f32, 3, 3), u_x_hat, u_y_hat, u_z_hat, u_x_hat.grad, u_y_hat.grad, u_z_hat.grad, mac_psi_x[0, i, j, k], 2
            )
        for i, j, k in ti.ndrange(u_y0.shape[1], u_y0.shape[2], u_y0.shape[3]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, u_z_hat, mac_psi_y[0, i, j, k], 2)
            u_y_hat.grad[0, i, j, k] += u_y1_adj[tU_out_adj, i, j, k]
            mac_T_y_adj[0, i, j, k] += -u_y1_adj[tU_out_adj, i, j, k] * u_out
            u_out_adj = -u_y1_adj[tU_out_adj, i, j, k] * mac_T_y[0, i, j, k]
            mac_psi_y_adj[0, i, j, k] += self.grid_intp.interp_u_MAC_grad_adjoint_custom(
                u_out_adj, ti.Matrix.zero(ti.f32, 3, 3), u_x_hat, u_y_hat, u_z_hat, u_x_hat.grad, u_y_hat.grad, u_z_hat.grad, mac_psi_y[0, i, j, k], 2
            )
        for i, j, k in ti.ndrange(u_z0.shape[1], u_z0.shape[2], u_z0.shape[3]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, u_z_hat, mac_psi_z[0, i, j, k], 2)
            u_z_hat.grad[0, i, j, k] += u_z1_adj[tU_out_adj, i, j, k]
            mac_T_z_adj[0, i, j, k] += -u_z1_adj[tU_out_adj, i, j, k] * u_out
            u_out_adj = -u_z1_adj[tU_out_adj, i, j, k] * mac_T_z[0, i, j, k]
            mac_psi_z_adj[0, i, j, k] += self.grid_intp.interp_u_MAC_grad_adjoint_custom(
                u_out_adj, ti.Matrix.zero(ti.f32, 3, 3), u_x_hat, u_y_hat, u_z_hat, u_x_hat.grad, u_y_hat.grad, u_z_hat.grad, mac_psi_z[0, i, j, k], 2
            )

        # Step 3: u_hat[2] = 0.5*(u_hat[1] - u0[0])
        for i, j, k in ti.ndrange(u_x0.shape[1], u_x0.shape[2], u_x0.shape[3]):
            u_x_hat.grad[1, i, j, k] += 0.5 * u_x_hat.grad[2, i, j, k]
            u_x0_adj[tU_in_adj, i, j, k] += -0.5 * u_x_hat.grad[2, i, j, k]
        for i, j, k in ti.ndrange(u_y0.shape[1], u_y0.shape[2], u_y0.shape[3]):
            u_y_hat.grad[1, i, j, k] += 0.5 * u_y_hat.grad[2, i, j, k]
            u_y0_adj[tU_in_adj, i, j, k] += -0.5 * u_y_hat.grad[2, i, j, k]
        for i, j, k in ti.ndrange(u_z0.shape[1], u_z0.shape[2], u_z0.shape[3]):
            u_z_hat.grad[1, i, j, k] += 0.5 * u_z_hat.grad[2, i, j, k]
            u_z0_adj[tU_in_adj, i, j, k] += -0.5 * u_z_hat.grad[2, i, j, k]

        # Step 2: u_hat[1] = F[0]^T * u_hat[0](interp at phi[0])
        for i, j, k in ti.ndrange(u_x0.shape[1], u_x0.shape[2], u_x0.shape[3]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, u_z_hat, mac_phi_x[0, i, j, k], 0)
            mac_F_x_adj[0, i, j, k] += u_x_hat.grad[1, i, j, k] * u_out
            u_out_adj = u_x_hat.grad[1, i, j, k] * mac_F_x[0, i, j, k]
            mac_phi_x_adj[0, i, j, k] += self.grid_intp.interp_u_MAC_grad_adjoint_custom(
                u_out_adj, ti.Matrix.zero(ti.f32, 3, 3), u_x_hat, u_y_hat, u_z_hat, u_x_hat.grad, u_y_hat.grad, u_z_hat.grad, mac_phi_x[0, i, j, k], 0
            )
        for i, j, k in ti.ndrange(u_y0.shape[1], u_y0.shape[2], u_y0.shape[3]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, u_z_hat, mac_phi_y[0, i, j, k], 0)
            mac_F_y_adj[0, i, j, k] += u_y_hat.grad[1, i, j, k] * u_out
            u_out_adj = u_y_hat.grad[1, i, j, k] * mac_F_y[0, i, j, k]
            mac_phi_y_adj[0, i, j, k] += self.grid_intp.interp_u_MAC_grad_adjoint_custom(
                u_out_adj, ti.Matrix.zero(ti.f32, 3, 3), u_x_hat, u_y_hat, u_z_hat, u_x_hat.grad, u_y_hat.grad, u_z_hat.grad, mac_phi_y[0, i, j, k], 0
            )
        for i, j, k in ti.ndrange(u_z0.shape[1], u_z0.shape[2], u_z0.shape[3]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x_hat, u_y_hat, u_z_hat, mac_phi_z[0, i, j, k], 0)
            mac_F_z_adj[0, i, j, k] += u_z_hat.grad[1, i, j, k] * u_out
            u_out_adj = u_z_hat.grad[1, i, j, k] * mac_F_z[0, i, j, k]
            mac_phi_z_adj[0, i, j, k] += self.grid_intp.interp_u_MAC_grad_adjoint_custom(
                u_out_adj, ti.Matrix.zero(ti.f32, 3, 3), u_x_hat, u_y_hat, u_z_hat, u_x_hat.grad, u_y_hat.grad, u_z_hat.grad, mac_phi_z[0, i, j, k], 0
            )

        # Step 1: u_hat[0] = T[0]^T * u0[0](interp at psi[0])
        for i, j, k in ti.ndrange(u_x0.shape[1], u_x0.shape[2], u_x0.shape[3]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, mac_psi_x[0, i, j, k], 0)
            mac_T_x_adj[0, i, j, k] += u_x_hat.grad[0, i, j, k] * u_out
            u_out_adj = u_x_hat.grad[0, i, j, k] * mac_T_x[0, i, j, k]
            mac_psi_x_adj[0, i, j, k] += self.grid_intp.interp_u_MAC_grad_adjoint_custom(
                u_out_adj, ti.Matrix.zero(ti.f32, 3, 3), u_x0, u_y0, u_z0, u_x0_adj, u_y0_adj, u_z0_adj, mac_psi_x[0, i, j, k], 0
            )
        for i, j, k in ti.ndrange(u_y0.shape[1], u_y0.shape[2], u_y0.shape[3]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, mac_psi_y[0, i, j, k], 0)
            mac_T_y_adj[0, i, j, k] += u_y_hat.grad[0, i, j, k] * u_out
            u_out_adj = u_y_hat.grad[0, i, j, k] * mac_T_y[0, i, j, k]
            mac_psi_y_adj[0, i, j, k] += self.grid_intp.interp_u_MAC_grad_adjoint_custom(
                u_out_adj, ti.Matrix.zero(ti.f32, 3, 3), u_x0, u_y0, u_z0, u_x0_adj, u_y0_adj, u_z0_adj, mac_psi_y[0, i, j, k], 0
            )
        for i, j, k in ti.ndrange(u_z0.shape[1], u_z0.shape[2], u_z0.shape[3]):
            u_out, _ = self.grid_intp.interp_u_MAC_grad(u_x0, u_y0, u_z0, mac_psi_z[0, i, j, k], 0)
            mac_T_z_adj[0, i, j, k] += u_z_hat.grad[0, i, j, k] * u_out
            u_out_adj = u_z_hat.grad[0, i, j, k] * mac_T_z[0, i, j, k]
            mac_psi_z_adj[0, i, j, k] += self.grid_intp.interp_u_MAC_grad_adjoint_custom(
                u_out_adj, ti.Matrix.zero(ti.f32, 3, 3), u_x0, u_y0, u_z0, u_x0_adj, u_y0_adj, u_z0_adj, mac_psi_z[0, i, j, k], 0
            )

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

    # * Passive Advection (RK2)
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

    # Shift adjoint velocity fields
    def fill_mac_u_adj(self, slot: int, value: float):
        for d in range(self.dim):
            self.fill_with_time(self.dsf_grid.mac_u_adj.data[d], value, slot)

    def shift_mac_u_adj_leapfrog(self):
        for d in range(self.dim):
            self.copy_with_time(
                self.dsf_grid.mac_u_adj.data[d],
                self.dsf_grid.mac_u_adj.data[d],
                self.mac_u_adj_curr,
                self.mac_u_adj_out,
            )
            self.copy_with_time(
                self.dsf_grid.mac_u_adj.data[d],
                self.dsf_grid.mac_u_adj.data[d],
                self.mac_u_adj_prev,
                self.mac_u_adj_curr,
            )
            self.fill_with_time(self.dsf_grid.mac_u_adj.data[d], 0.0, self.mac_u_adj_prev)

    def shift_mac_u_adj_uniform(self):
        for d in range(self.dim):
            self.copy_with_time(
                self.dsf_grid.mac_u_adj.data[d],
                self.dsf_grid.mac_u_adj.data[d],
                self.mac_u_adj_curr,
                self.mac_u_adj_out,
            )
            self.fill_with_time(self.dsf_grid.mac_u_adj.data[d], 0.0, self.mac_u_adj_curr)


    #######################################################
    ################## FORWARD VERSION ####################
    #######################################################
    # * MAIN FUNCTION: CFL
    def calculate_CFL(self, tU: int, CFL: float):
        self.calc_max_speed(
            *self.dsf_grid.mac_u.data,
            self.max_speed,
            tU=tU,
        )

        return CFL * self.dx / self.max_speed[tU]

    # * MAIN FUNCTION: Advection
    def advection(self, dt: float, tU: int, use_fast_recover: bool = False):
        """
        Advect mac_u t-0.5 -> mac_u* t+0.5, Poisson solve to get mac_u t+0.5
        step 0, 1: uniform RK4 advection
        step 2~n-1: Leapfrog RK4 advection
        """
        # 2~n-1 steps, apply Leapfrog RK4 advection
        # mac_u tU-1, tU -> mac_u* tU+1, apply Leapfrog RK4 advection
        start_time = time.time()
        for d in range(self.dim):
            self.RK2_advect(
                self.dsf_grid.mac_u.data[d],
                *self.dsf_grid.mac_u.data,
                self.dsf_grid.mac_X0.data[d],
                self.dsf_grid.mac_T0.data[d],
                dt=2 * dt if tU >= 2 else 0.5 * dt * (tU + 1),  # * dt/2 for i=0, dt for i=1
                tU_in=tU - 1 if tU >= 2 else tU,  # * 0/1 uniform RK4, 2~n-1 Leapfrog RK4
                tU_mid=tU,
                tU_out=tU + 1,
            )
        ti.sync()
        end_time = time.time()
        self.time_list["Advection"].append(end_time - start_time)

        # Poisson solve to get mac_u tU+1
        start_time = time.time()
        self.solver.Poisson(
            self.dsf_grid.mac_u,
            self.dsf_grid.grid_p,
            t=tU + 1,
            z_ckpt=self.dsf_grid.coarsest_z,
            use_fast_recover=use_fast_recover,
        )
        ti.sync()
        end_time = time.time()
        if not use_fast_recover:
            self.time_list["Pressure"].append(end_time - start_time)
        else:
            self.time_list["Pressure Recover"].append(end_time - start_time)

    # * MAIN FUNCTION: March Flowmap
    def march_flowmap(self, dt: float, N: int):
        """
        March mac_phi, mac_F.
        March mac_psi, mac_T.
        NOTE: flow-map-related variables only need one buffer to evolve.
        """
        start_time = time.time()
        for i in range(0, N, 1):
            # mac_phi, mac_F 0 -> mac_phi, mac_F 0
            for d in range(self.dim):
                self.RK4_grid(
                    self.dsf_grid.mac_phi.data[d],
                    self.dsf_grid.mac_F.data[d],
                    *self.dsf_grid.mac_u.data,
                    dt=-dt,  # negative dt for mac_phi, mac_F
                    tU_in=0,
                    tU_out=0,
                    tU_mid=i + 1,  # mac_u (tU+1)
                )

        for i in range(N - 1, -1, -1):
            # mac_psi, mac_T 0 -> mac_psi, mac_T 0
            for d in range(self.dim):
                self.RK4_grid(
                    self.dsf_grid.mac_psi.data[d],
                    self.dsf_grid.mac_T.data[d],
                    *self.dsf_grid.mac_u.data,
                    dt=dt,  # positive dt for backtrace
                    tU_in=0,
                    tU_out=0,
                    tU_mid=i + 1,  # mac_u (tU+1)
                )

        ti.sync()
        end_time = time.time()
        self.time_list["Flowmap"].append((end_time - start_time) / N)

    # * MAIN FUNCTION: BFECC error correction
    def BFECC(self, dt: float, N: int, use_fast_recover: bool = False):
        """
        BFECC error correction to get mac_u* N+1
        Poisson solve to get mac_u N+1
        """
        # BFECC to get mac_u* N+1
        start_time = time.time()
        self.BFECC_forward(
            *self.dsf_grid.mac_u.data,  # out
            *self.dsf_grid.mac_u.data,  # in
            *self.dsf_grid.mac_u_hat.data,
            *self.dsf_grid.mac_phi.data,
            *self.dsf_grid.mac_F.data,
            *self.dsf_grid.mac_psi.data,
            *self.dsf_grid.mac_T.data,
            N,
        )
        self.BFECC_stablize(
            *self.dsf_grid.mac_u.data,
            N + 1,
        )
        ti.sync()
        end_time = time.time()
        self.time_list["BFECC"].append(end_time - start_time)

        # Poisson solve to get mac_u N+1
        start_time = time.time()
        self.solver.Poisson(
            self.dsf_grid.mac_u,
            self.dsf_grid.grid_p,
            t=N + 1,
            z_ckpt=self.dsf_grid.coarsest_z,
            use_fast_recover=use_fast_recover,
        )
        ti.sync()
        end_time = time.time()
        if not use_fast_recover:
            self.time_list["Pressure"].append(end_time - start_time)
        else:
            self.time_list["Pressure Recover"].append(end_time - start_time)

    # * MAIN FUNCTION: save and load checkpoints
    def save_checkpoint(self, tU: int, tC: int):
        """
        NOTE: This tC is next episode idx.
        - mac_u -> mac_u_ckpt tC.
        - flow map -> flow map ckpt tC-1.
        - coarsest_z -> coarsest_z_ckpt tC-1.
        """
        # save mac_u ckpt
        for d in range(self.dim):
            self.copy_with_time(
                self.dsf_grid.mac_u.data[d],
                self.dsf_grid.mac_u_staging.data[d],
                tU,
                0,
            )
        ti.sync()
        for d in range(self.dim):
            self.dsf_grid.mac_u_ckpt[d][tC] = self.dsf_grid.mac_u_staging.data[d].to_numpy()[0]

        # save flow map ckpt
        for d in range(self.dim):
            mac_phi_np = self.dsf_grid.mac_phi.data[d].to_numpy()
            mac_psi_np = self.dsf_grid.mac_psi.data[d].to_numpy()
            mac_F_np = self.dsf_grid.mac_F.data[d].to_numpy()
            mac_T_np = self.dsf_grid.mac_T.data[d].to_numpy()

            # (1, H, W, D, dim) -> (H, W, D, dim)
            self.dsf_grid.mac_phi_ckpt[d][tC - 1] = mac_phi_np[0]
            self.dsf_grid.mac_psi_ckpt[d][tC - 1] = mac_psi_np[0]
            self.dsf_grid.mac_F_ckpt[d][tC - 1] = mac_F_np[0]
            self.dsf_grid.mac_T_ckpt[d][tC - 1] = mac_T_np[0]

        # ? coarsest_z
        if self.dim == 2:
            copy4D_with_dst_time(self.dsf_grid.coarsest_z, self.dsf_grid.coarsest_z_ckpt, tC - 1)  # 2D + 2D
        elif self.dim == 3:
            copy5D_with_dst_time(self.dsf_grid.coarsest_z, self.dsf_grid.coarsest_z_ckpt, tC - 1)  # 3D + 2D

    def load_checkpoint(self, tU: int, tC: int, use_fast_recover: bool = False):
        """
        mac_u_ckpt tC -> load -> mac_u tU
        """
        self.reset_flow_map()

        # load mac_u ckpt
        for d in range(self.dim):
            self.dsf_grid.mac_u_staging.data[d].from_numpy(np.expand_dims(self.dsf_grid.mac_u_ckpt[d][tC], axis=0))
            self.copy_with_time(
                self.dsf_grid.mac_u_staging.data[d],
                self.dsf_grid.mac_u.data[d],
                0,
                tU,
            )
        ti.sync()

        # ? coarsest_z
        if use_fast_recover:
            # load flow map ckpt (H, W, D, dim) -> (1, H, W, D, dim)
            for d in range(self.dim):
                self.dsf_grid.mac_phi.data[d].from_numpy(np.expand_dims(self.dsf_grid.mac_phi_ckpt[d][tC], axis=0))
                self.dsf_grid.mac_psi.data[d].from_numpy(np.expand_dims(self.dsf_grid.mac_psi_ckpt[d][tC], axis=0))
                self.dsf_grid.mac_F.data[d].from_numpy(np.expand_dims(self.dsf_grid.mac_F_ckpt[d][tC], axis=0))
                self.dsf_grid.mac_T.data[d].from_numpy(np.expand_dims(self.dsf_grid.mac_T_ckpt[d][tC], axis=0))

            if self.dim == 2:
                copy4D_with_src_time(self.dsf_grid.coarsest_z_ckpt, self.dsf_grid.coarsest_z, tC)  # 2D + 2D
            elif self.dim == 3:
                copy5D_with_src_time(self.dsf_grid.coarsest_z_ckpt, self.dsf_grid.coarsest_z, tC)  # 3D + 2D
    ########################################################
    ################## BACKWARD VERSION ####################
    ########################################################

    # * MAIN FUNCTION: Adjoint PASS1 (BFECC)
    def BFECC_grad(self, dt: float, N: int):
        # mac_u_adj[out] -> mac_u*_adj[out]
        start_time = time.time()
        self.solver.Poisson_adjoint(
            self.dsf_grid.mac_u,
            self.dsf_grid.mac_u_adj,
            self.dsf_grid.grid_p,
            t=N + 1,
            adj_t=self.mac_u_adj_out,
            use_update_alpha=False,  # NOTE: the gradient does not need to update alpha
        )
        ti.sync()
        end_time = time.time()
        self.time_list["Pressure Adjoint"].append(end_time - start_time)

        # BFECC backtrace
        start_time = time.time()
        self.BFECC_adjoint(
            *self.dsf_grid.mac_u.data,
            *self.dsf_grid.mac_u_adj.data,
            *self.dsf_grid.mac_u.data,
            *self.dsf_grid.mac_u_adj.data,
            *self.dsf_grid.mac_u_hat.data,
            *self.dsf_grid.mac_phi.data,
            *self.dsf_grid.mac_F.data,
            *self.dsf_grid.mac_psi.data,
            *self.dsf_grid.mac_T.data,
            # adjoint field
            *self.dsf_grid.mac_phi_adj.data,
            *self.dsf_grid.mac_F_adj.data,
            *self.dsf_grid.mac_psi_adj.data,
            *self.dsf_grid.mac_T_adj.data,
            self.mac_u_adj_init,
            self.mac_u_adj_out,
        )
        ti.sync()
        end_time = time.time()
        self.time_list["BFECC Adjoint"].append(end_time - start_time)

    # * MAIN FUNCTION: Surrogate Adjoint PASS2
    def Overload_grad(self, dt: float, N: int):
        # The velocity index selected for L2E gradient backpropagation. We apply midpoint-L2E policy.
        L2E_idx = N // 2

        # * L2L and L2E gradient backpropagation
        start_time = time.time()

        # NOTE: flow-map-related variables only need one buffer to evolve.
        # reset flow map, mac_u_adj before surrogate adjoint
        self.reset_flow_map()
        self.fill_mac_u_adj(self.mac_u_adj_prev, 0.0)
        self.fill_mac_u_adj(self.mac_u_adj_curr, 0.0)
        self.fill_mac_u_adj(self.mac_u_adj_out, 0.0)

        # (tU_in, tU_out, tU_mid, dt)
        idx_list_phiF = [(0, 0, L2E_idx, -N)]
        for idx in idx_list_phiF:
            for d in range(self.dim):
                self.RK4_grid_adjoint(
                    self.dsf_grid.mac_phi.data[d],
                    self.dsf_grid.mac_F.data[d],
                    self.dsf_grid.mac_phi_adj.data[d],
                    self.dsf_grid.mac_F_adj.data[d],
                    *self.dsf_grid.mac_u.data,
                    *self.dsf_grid.mac_u_adj.data,
                    dt * idx[3],
                    tU_in=idx[0],
                    tU_out=idx[1],
                    tU_mid=idx[2],
                    tU_mid_adj=self.mac_u_adj_out,
                )

        # (tU_in, tU_out, tU_mid, dt)
        idx_list_psiT = [(0, 0, L2E_idx, N)]
        for idx in idx_list_psiT:
            for d in range(self.dim):
                self.RK4_grid_adjoint(
                    self.dsf_grid.mac_psi.data[d],
                    self.dsf_grid.mac_T.data[d],
                    self.dsf_grid.mac_psi_adj.data[d],
                    self.dsf_grid.mac_T_adj.data[d],
                    *self.dsf_grid.mac_u.data,
                    *self.dsf_grid.mac_u_adj.data,
                    dt * idx[3],
                    tU_in=idx[0],
                    tU_out=idx[1],
                    tU_mid=idx[2],
                    tU_mid_adj=self.mac_u_adj_out,
                )

        ti.sync()
        end_time = time.time()
        self.time_list["Flowmap Adjoint"].append((end_time - start_time) / len(idx_list_phiF))

        # * E2E gradient backpropagation
        # (tU_in, tU_out, dt_scale, tU_mid, tU_in_adj, tU_mid_adj)
        idx_list_mac_u = [
            *[(i - 2, i, 2, i - 1, self.mac_u_adj_prev, self.mac_u_adj_curr) for i in range(L2E_idx, 2, -1)],
            # first two special steps
            (1, 2, 1, 1, self.mac_u_adj_curr, self.mac_u_adj_curr),
            (0, 1, 0.5, 0, self.mac_u_adj_init, self.mac_u_adj_init),
        ]
        for idx in idx_list_mac_u:
            # Poisson solve gradient
            start_time = time.time()
            self.solver.Poisson_adjoint(
                self.dsf_grid.mac_u,
                self.dsf_grid.mac_u_adj,
                self.dsf_grid.grid_p,
                t=idx[1],
                adj_t=self.mac_u_adj_out,
                use_update_alpha=True,  # TODO: whether update alpha?
            )
            ti.sync()
            end_time = time.time()
            self.time_list["Pressure Adjoint"].append(end_time - start_time)

            # Leapfrog RK4 advection gradient
            start_time = time.time()
            for d in range(self.dim):
                self.RK2_advect_adjoint(
                    self.dsf_grid.mac_u.data[d],
                    self.dsf_grid.mac_u_adj.data[d],
                    *self.dsf_grid.mac_u.data,
                    *self.dsf_grid.mac_u_adj.data,
                    self.dsf_grid.mac_X0.data[d],
                    self.dsf_grid.mac_T0.data[d],
                    dt * idx[2],
                    tU_in=idx[0],
                    tU_mid=idx[3],
                    tU_out=idx[1],
                    tU_in_adj=idx[4],
                    tU_mid_adj=idx[5],
                    tU_out_adj=self.mac_u_adj_out,
                )
            ti.sync()
            end_time = time.time()
            self.time_list["Advection Adjoint"].append(end_time - start_time)

            if idx[1] > 2:
                self.shift_mac_u_adj_leapfrog()
            elif idx[1] == 2:
                self.shift_mac_u_adj_uniform()

    # * MAIN FUNCTION: save and load checkpoints
    def save_checkpoint_grad(self):
        for d in range(self.dim):
            self.copy_with_src_grad(
                self.dsf_grid.mac_u_staging.data[d],
                self.dsf_grid.mac_u_adj.data[d],
                0,
                self.mac_u_adj_out,
            )

    def load_checkpoint_grad(self):
        for d in range(self.dim):
            # clear staging grad before copy
            self.dsf_grid.mac_u_staging.data[d].grad.fill(0.0)
            self.copy_with_dst_grad(
                self.dsf_grid.mac_u_adj.data[d],
                self.dsf_grid.mac_u_staging.data[d],
                self.mac_u_adj_init,
                0,
            )

    # * MAIN FUNCTION: clear gradients
    def clear_temporary_grad(self):
        # grid
        for d in range(self.dim):
            self.dsf_grid.mac_u_adj.data[d].fill(0.0)
            self.dsf_grid.mac_u_hat.data[d].grad.fill(0.0)

            self.dsf_grid.mac_psi_adj.data[d].fill(0.0)
            self.dsf_grid.mac_T_adj.data[d].fill(0.0)
            self.dsf_grid.mac_phi_adj.data[d].fill(0.0)
            self.dsf_grid.mac_F_adj.data[d].fill(0.0)

        self.dsf_grid.grid_p.grad.fill(0.0)

    def clear_global_grad(self):
        # grid
        for d in range(self.dim):
            self.dsf_grid.mac_u_adj.data[d].fill(0.0)
            self.dsf_grid.mac_u_hat.data[d].grad.fill(0.0)

            self.dsf_grid.mac_psi_adj.data[d].fill(0.0)
            self.dsf_grid.mac_T_adj.data[d].fill(0.0)
            self.dsf_grid.mac_phi_adj.data[d].fill(0.0)
            self.dsf_grid.mac_F_adj.data[d].fill(0.0)

            # checkpoint
            self.dsf_grid.mac_u_staging.data[d].grad.fill(0.0)

        self.dsf_grid.grid_p.grad.fill(0.0)
        self.dsf_grid.grid_u.grad.fill(0.0)
        self.dsf_grid.grid_w.grad.fill(0.0)

        # levelset
        self.level_set.clear_grad()

        # wind
        self.dsf_wind.clear_grad()
