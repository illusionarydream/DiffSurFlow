import taichi as ti
import numpy as np
import os

import level_set_utils


@ti.data_oriented
class LossFunc:
    def __init__(self, dim):
        self.dim = dim
        self.loss = ti.field(float, shape=(), needs_grad=True)

        # for param normalization
        self.U_sum = ti.field(float, shape=(), needs_grad=True)
        self.param_sum = ti.field(float, shape=(), needs_grad=True)

        # some weights
        self.k_vort = 1e-5
        self.k_vel = 1e-2
        self.k_param = 0.0

    def reset(self):
        self.loss.fill(0.0)

        self.U_sum.fill(0.0)
        self.param_sum.fill(0.0)

        self.U_sum.grad.fill(0.0)
        self.param_sum.grad.fill(0.0)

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
            self.U_sum[None] += ((ux[time_step, i, j] - 0.2) * ux_alpha[i, j]) ** 2 * self.k_vel
            # if i > 100:
            #     self.U_sum[None] += ((ux[time_step, i, j] - 0.5) * ux_alpha[i, j]) ** 2 * self.k_vel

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
            self.U_sum[None] += ((ux[time_step, i, j, k] - 0.2) * ux_alpha[i, j, k]) ** 2 * self.k_vel

    def compute_U_MSE(
        self,
        mac_u,
        mac_alpha,
        time_step,
    ):
        """
        Compute the MSE loss for the velocity field
        """
        if ti.static(self.dim == 2):
            self.compute_U_MSE2D(
                mac_u.data[0],
                mac_u.data[1],
                mac_alpha.data[0],
                mac_alpha.data[1],
                time_step,
            )
        elif ti.static(self.dim == 3):
            self.compute_U_MSE3D(
                mac_u.data[0],
                mac_u.data[1],
                mac_u.data[2],
                mac_alpha.data[0],
                mac_alpha.data[1],
                mac_alpha.data[2],
                time_step,
            )

    def compute_U_MSE__grad(
        self,
        mac_u,
        mac_alpha,
        time_step,
    ):
        """
        Compute the MSE loss for the velocity field
        """
        if ti.static(self.dim == 2):
            self.compute_U_MSE2D.grad(
                mac_u.data[0],
                mac_u.data[1],
                mac_alpha.data[0],
                mac_alpha.data[1],
                time_step,
            )
        elif ti.static(self.dim == 3):
            self.compute_U_MSE3D.grad(
                mac_u.data[0],
                mac_u.data[1],
                mac_u.data[2],
                mac_alpha.data[0],
                mac_alpha.data[1],
                mac_alpha.data[2],
                time_step,
            )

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
        for param in param_list:
            self.compute_param_L2(param)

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
