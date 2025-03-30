import taichi as ti
import numpy as np


@ti.data_oriented
class LossFunc:
    def __init__(self, dim=2):
        self.dim = dim
        self.loss = ti.field(float, shape=(), needs_grad=True)

        # for param normalization
        self.param_sum = ti.field(float, shape=(), needs_grad=True)

        # for smoke density
        self.grid_weight_ctr = ti.Vector.field(self.dim, dtype=float, shape=(), needs_grad=True)
        self.target_weight_ctr = ti.Vector.field(self.dim, dtype=float, shape=())
        self.grid_weight_sum = ti.field(float, shape=())
        self.target_weight_sum = ti.field(float, shape=())

        # some weights
        self.k_ctr = 2e3
        self.k_smoke = 1
        self.k_param = 1e3

    def reset(self):
        self.loss[None] = 0.0

        self.grid_weight_ctr.fill(0)
        self.target_weight_ctr.fill(0)
        self.grid_weight_sum.fill(0)
        self.target_weight_sum.fill(0)
        self.param_sum.fill(0)

        self.grid_weight_ctr.grad.fill(0)
        self.param_sum.grad.fill(0)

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
            self.loss[None] += (grid_smoke[time_step, i, j] - target_smoke[i, j]).norm_sqr()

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

        # ! left bc and right bc should be similar
        for i in ti.ndrange(param.shape[1]):
            self.param_sum[None] += (param[0, i] - param[1, i]) ** 2

    @ti.kernel
    def _compute_final_loss(self):
        # ctr penalty
        self.loss[None] += (
            self.grid_weight_ctr[None] / self.grid_weight_sum[None] - self.target_weight_ctr[None] / self.target_weight_sum[None]
        ).norm_sqr() * self.k_ctr + self.param_sum[None] * self.k_param

    def compute_loss(
        self,
        grid_smoke: ti.template(),
        target_smoke: ti.template(),
        ctr_pos: ti.template(),
        param: ti.template(),
        time_step: int,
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
        self.compute_param_L2(param)

        # MSE loss = MSE(smoke) + ctr penalty + param L2 loss
        self._compute_final_loss()
