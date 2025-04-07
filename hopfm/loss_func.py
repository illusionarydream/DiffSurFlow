import taichi as ti
import numpy as np


@ti.data_oriented
class LossFunc:
    def __init__(self, dim=2):
        self.dim = dim
        self.loss = ti.field(float, shape=(), needs_grad=True)

        # for smoke density
        self.smoke_loss = ti.field(float, shape=(), needs_grad=True)

        # for param normalization
        self.param_sum = ti.field(float, shape=(), needs_grad=True)

        # for smoke density
        self.grid_weight_ctr = ti.Vector.field(self.dim, dtype=float, shape=(), needs_grad=True)
        self.target_weight_ctr = ti.Vector.field(self.dim, dtype=float, shape=())
        self.grid_weight_sum = ti.field(float, shape=())
        self.target_weight_sum = ti.field(float, shape=())

        # for ugoal velocity
        self.ugoal_bc_sum = ti.field(float, shape=(), needs_grad=True)

        # some weights
        self.k_ctr = 1e5
        self.k_smoke = 1
        self.k_param = 1
        self.k_ugoal = 1e2

    def reset(self):
        self.loss[None] = 0.0

        self.smoke_loss.fill(0)
        self.grid_weight_ctr.fill(0)
        self.target_weight_ctr.fill(0)
        self.grid_weight_sum.fill(0)
        self.target_weight_sum.fill(0)
        self.param_sum.fill(0)
        self.ugoal_bc_sum.fill(0)

        self.smoke_loss.grad.fill(0)
        self.grid_weight_ctr.grad.fill(0)
        self.param_sum.grad.fill(0)
        self.ugoal_bc_sum.grad.fill(0)

    @ti.kernel
    def compute_mac_u_MSE(self, grid_ux: ti.template(), grid_uy: ti.template()):
        for i, j in grid_ux:
            self.loss[None] += grid_ux[i, j] ** 2
            # self.loss[None] += (grid_ux[i, j] - 5) ** 2
        for i, j in grid_uy:
            self.loss[None] += grid_uy[i, j] ** 2
            # self.loss[None] += (grid_uy[i, j] - 5) ** 2

    @ti.kernel
    def compute_smoke_MSE(
        self,
        grid_smoke: ti.template(),
        target_smoke: ti.template(),
        time_step: int,
    ):
        """
        Naive MSE loss for smoke density
        """
        for i, j in ti.ndrange(grid_smoke.shape[1], grid_smoke.shape[2]):
            self.smoke_loss[None] += (grid_smoke[time_step, i, j] - target_smoke[i, j]).norm_sqr()

    @ti.kernel
    def compute_smoke_ctr_penalty(
        self,
        grid_smoke: ti.template(),
        target_smoke: ti.template(),
        ctr_pos: ti.template(),
        time_step: int,
    ):
        """
        get the center of mass of smoke field
        """
        for i, j in ti.ndrange(grid_smoke.shape[1], grid_smoke.shape[2]):
            weight = grid_smoke[time_step, i, j].norm_sqr()
            self.grid_weight_ctr[None] += weight * ctr_pos[i, j]
            self.grid_weight_sum[None] += weight

        for i, j in ti.ndrange(target_smoke.shape[0], target_smoke.shape[1]):
            weight = target_smoke[i, j].norm_sqr()
            self.target_weight_ctr[None] += weight * ctr_pos[i, j]
            self.target_weight_sum[None] += weight

    @ti.kernel
    def compute_param_L2(
        self,
        param: ti.template(),
    ):
        """
        L2 loss for parameters
        """
        for I in ti.grouped(param):
            self.param_sum[None] += param[I] ** 2

    @ti.kernel
    def compute_ugoal_MSE(
        self,
        goal_ux: ti.template(),
        goal_uy: ti.template(),
        max_u: ti.template(),
    ):
        for I in ti.grouped(goal_ux):
            if ti.abs(goal_ux[I]) > max_u:
                self.ugoal_bc_sum[None] += (ti.abs(goal_ux[I]) - max_u) ** 2

        for I in ti.grouped(goal_uy):
            if ti.abs(goal_uy[I]) > max_u:
                self.ugoal_bc_sum[None] += (ti.abs(goal_uy[I]) - max_u) ** 2

    @ti.kernel
    def _compute_final_loss(self):
        # ctr penalty
        self.loss[None] += (
            self.smoke_loss[None] * self.k_smoke
            + (self.grid_weight_ctr[None] / self.grid_weight_sum[None] - self.target_weight_ctr[None] / self.target_weight_sum[None]).norm_sqr()
            * self.k_ctr
            + self.param_sum[None] * self.k_param
            + self.ugoal_bc_sum[None] * self.k_ugoal
        )

    def compute_loss(
        self,
        grid_smoke: ti.template(),
        target_smoke: ti.template(),
        ctr_pos: ti.template(),
        param_list: ti.template(),
        goal_ux: ti.template(),
        goal_uy: ti.template(),
        time_step: int,
        verbose=True,
    ):
        """
        MSE loss = MSE(smoke) + ctr penalty
        """
        # MSE(smoke density)
        self.compute_smoke_MSE(grid_smoke, target_smoke, time_step)

        # ctr penalty
        self.compute_smoke_ctr_penalty(
            grid_smoke,
            target_smoke,
            ctr_pos,
            time_step,
        )

        # param L2 loss
        for param in param_list:
            self.compute_param_L2(param)

        # ugoal MSE
        self.compute_ugoal_MSE(goal_ux, goal_uy, 0.3)

        # MSE loss = MSE(smoke) + ctr penalty + param L2 loss
        self._compute_final_loss()

        # print loss info
        if verbose:
            print(
                f"[Loss] smoke loss: {self.smoke_loss[None] * self.k_smoke}, "
                f"ctr penalty: {(self.grid_weight_ctr[None] / self.grid_weight_sum[None] - self.target_weight_ctr[None] / self.target_weight_sum[None]).norm_sqr() * self.k_ctr}, "
                f"param L2 loss: {self.param_sum[None] * self.k_param}, "
                f"ugoal MSE: {self.ugoal_bc_sum[None] * self.k_ugoal}, "
                f"total loss: {self.loss[None]}"
            )
