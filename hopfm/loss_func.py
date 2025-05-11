import taichi as ti
import numpy as np
import os

import level_set_utils


@ti.data_oriented
class LossFunc:
    def __init__(self, dim=2):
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

    @ti.kernel
    def compute_U_MSE(
        self,
        ux: ti.template(),
        uy: ti.template(),
        grid_w: ti.template(),
        ux_alpha: ti.template(),
        uy_alpha: ti.template(),
        cell_alpha: ti.template(),
        cell_type: ti.template(),
    ):
        # vorticity
        # for I in ti.grouped(grid_w):
        #     margin = 20
        #     if margin <= I[0] < grid_w.shape[0] - margin and margin <= I[1] < grid_w.shape[1] - margin:
        #         self.U_sum[None] += (grid_w[I] * cell_alpha[I]) ** 2 * self.k_vort

        # velocity
        for I in ti.grouped(ux):
            # ! ignore cell_alpha
            # if cell_type[I] == level_set_utils.FLUID:
            #     self.U_sum[None] += (ux[I] - 0.2) ** 2 * self.k_vel
            # ! consider cell_alpha
            self.U_sum[None] += ((ux[I] - 0.0) * ux_alpha[I]) ** 2 * self.k_vel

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
