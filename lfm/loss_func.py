import taichi as ti
import numpy as np
import os

from taichi_utils import *


@ti.data_oriented
class LossFunc:
    def __init__(self, dim):
        self.dim = dim
        self.loss = ti.field(float, shape=(), needs_grad=True)

        # for param normalization
        self.U_sum = ti.field(float, shape=(), needs_grad=True)
        self.P_sum = ti.field(float, shape=(100), needs_grad=True)
        self.param_sum = ti.field(float, shape=(), needs_grad=True)

        # some weights
        self.k_vort = 1e-5
        self.k_vel = 1e-2
        self.k_param = 0.0

    def reset(self):
        self.loss.fill(0.0)

        self.U_sum.fill(0.0)
        self.P_sum.fill(0.0)
        self.param_sum.fill(0.0)

        self.U_sum.grad.fill(0.0)
        self.P_sum.grad.fill(0.0)
        self.param_sum.grad.fill(0.0)

    # Compute the loss for the smoke field
    @ti.kernel
    def compute_smoke_MSE2D(
        self,
        smoke: ti.template(),
        time_step: ti.i32,
    ):
        # smoke
        for i, j in ti.ndrange(smoke.shape[1], smoke.shape[2]):
            if smoke.shape[1] // 2 <= i < smoke.shape[1] - 10:
                self.U_sum[None] += (smoke[time_step, i, j] - ti.Vector([0.25, 0.25, 0.0])).norm_sqr() * self.k_vel

    @ti.kernel
    def compute_smokeAB_MSE2D(
        self,
        smoke_a: ti.template(),
        smoke_b: ti.template(),
        A_step: ti.i32,
        B_step: ti.i32,
    ):
        # smoke
        for i, j in ti.ndrange(smoke_a.shape[1], smoke_a.shape[2]):
            self.U_sum[None] += (smoke_a[A_step, i, j] - smoke_b[B_step, i, j]).norm_sqr() * self.k_vel

    # Compute the loss for the velocity field
    @ti.kernel
    def compute_U_MSE2D(
        self,
        ux: ti.template(),
        uy: ti.template(),
        ux_alpha: ti.template(),
        uy_alpha: ti.template(),
        time_step: ti.i32,
    ):
        # velocity
        for i, j in ti.ndrange(ux.shape[1], ux.shape[2]):
            # self.U_sum[None] += (ux[time_step, i, j] ** 2 + uy[time_step, i, j] ** 2) * self.k_vel
            # if i >= ux.shape[1] // 2:
            self.U_sum[None] += (((ux[time_step, i, j] - 0.2) * ux_alpha[i, j]) ** 2) * self.k_vel
        # if i >= ux.shape[1] - 10:  # only compute the loss on the right edge
        #     self.U_sum[None] += ((ux[time_step, i, j] - 0.2 * 3) * ux_alpha[i, j]) ** 2 * self.k_vel

        # vorticity
        # for i, j in ti.ndrange(ux.shape[1], ux.shape[2]):
        #     if 5 <= i < ux.shape[1] // 2:
        #         # if 5 <= i < ux.shape[1] - 5 and 5 <= j < ux.shape[2] - 5:
        #         vl = 0.5 * (
        #             sample2D_with_time(ux, i - 1, j, time_step) * sample2D(ux_alpha, i - 1, j)
        #             + sample2D_with_time(uy, i - 1, j + 1, time_step) * sample2D(uy_alpha, i - 1, j + 1)
        #         )
        #         vr = 0.5 * (
        #             sample2D_with_time(ux, i + 1, j, time_step) * sample2D(ux_alpha, i + 1, j)
        #             + sample2D_with_time(uy, i + 1, j + 1, time_step) * sample2D(uy_alpha, i + 1, j + 1)
        #         )
        #         vt = 0.5 * (
        #             sample2D_with_time(ux, i, j + 1, time_step) * sample2D(ux_alpha, i, j + 1)
        #             + sample2D_with_time(uy, i + 1, j + 1, time_step) * sample2D(uy_alpha, i + 1, j + 1)
        #         )
        #         vb = 0.5 * (
        #             sample2D_with_time(ux, i, j - 1, time_step) * sample2D(ux_alpha, i, j - 1)
        #             + sample2D_with_time(uy, i + 1, j - 1, time_step) * sample2D(uy_alpha, i + 1, j - 1)
        #         )
        #         self.U_sum[None] += (vr - vl - vt + vb) ** 2

    @ti.kernel
    def compute_U_MSE3D(
        self,
        ux: ti.template(),
        uy: ti.template(),
        uz: ti.template(),
        ux_alpha: ti.template(),
        uy_alpha: ti.template(),
        uz_alpha: ti.template(),
        time_step: ti.i32,
    ):
        # velocity
        for i, j, k in ti.ndrange(ux.shape[1], ux.shape[2], ux.shape[3]):
            if i <= ux.shape[1] // 2:
                self.U_sum[None] += (((ux[time_step, i, j, k] - 0.2) * ux_alpha[i, j, k]) ** 2) * self.k_vel

    @ti.kernel
    def compute_UV_MSE2D(
        self,
        ux: ti.template(),
        uy: ti.template(),
        vx: ti.template(),
        vy: ti.template(),
        u_step: ti.i32,
        v_step: ti.i32,
    ):
        # velocity
        for i, j in ti.ndrange(ux.shape[1], ux.shape[2]):
            self.U_sum[None] += ((ux[u_step, i, j] - vx[v_step, i, j]) ** 2 + (uy[u_step, i, j] - vy[v_step, i, j]) ** 2) * self.k_vel

    @ti.kernel
    def compute_pressure3D(
        self,
        p: ti.template(),
        ux_alpha: ti.template(),
        uy_alpha: ti.template(),
        uz_alpha: ti.template(),
        P_step: ti.i32,
        loss_idx: ti.i32,
    ):
        # NOTE: only compute the x-axis forces
        for i, j, k in ti.ndrange(ux_alpha.shape[0], ux_alpha.shape[1], ux_alpha.shape[2]):
            if ux_alpha[i, j, k] < 1 - 1e-6:
                pl = sample3D_with_time(p, i - 1, j, k, P_step)
                pr = sample3D_with_time(p, i, j, k, P_step)
                self.P_sum[loss_idx] += (pr - pl) * (1.0 - ux_alpha[i, j, k])

    @ti.kernel
    def compute_pressure_final3D(self, N: int):
        for idx in range(N):
            self.U_sum[None] += self.P_sum[idx] ** 2 * self.k_vel / N

    @ti.kernel
    def compute_param_L2(
        self,
        param: ti.template(),
    ):
        """
        L2 loss for parameters
        """
        for I in ti.grouped(param):
            self.param_sum[None] += param[I] ** 2 * self.k_param

    @ti.kernel
    def _compute_final_loss(self):
        # ctr penalty
        self.loss[None] += self.U_sum[None] + self.param_sum[None]

    def compute_loss(
        self,
        param_list: list,
        verbose=True,
        save_path=None,
    ):
        # U MSE is computed in the forward pass as intermediate loss

        # param L2 loss
        # for param in param_list:
        #     self.compute_param_L2(param)

        # MSE loss = U MSE + param L2 loss
        self._compute_final_loss()

        # print loss info
        if verbose:
            print(f"U_loss: {self.U_sum[None]:<10.4f} | " f"param_loss: {self.param_sum[None]:<10.4f} | " f"total_loss: {self.loss[None]:<10.4f}")

            if save_path is not None:
                loss_file = os.path.join(save_path, "loss_history.txt")
                with open(loss_file, "a") as f:
                    f.write(
                        f"U_loss: {self.U_sum[None]:<10.4f} | "
                        f"param_loss: {self.param_sum[None]:<10.4f} | "
                        f"total_loss: {self.loss[None]:<10.4f}\n"
                    )
                print(f"Loss saved to: {loss_file}")
