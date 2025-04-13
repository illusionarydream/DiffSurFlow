import taichi as ti
import numpy as np
import os


@ti.data_oriented
class LossFunc:
    def __init__(self, dim=2):
        self.dim = dim
        self.loss = ti.field(float, shape=(), needs_grad=True)

        # for param normalization
        self.vort_sum = ti.field(float, shape=(), needs_grad=True)
        self.param_sum = ti.field(float, shape=(), needs_grad=True)

        # some weights
        self.k_vort = 1.0
        self.k_param = 0.0

    def reset(self):
        self.loss.fill(0.0)

        self.vort_sum.fill(0.0)
        self.param_sum.fill(0.0)

        self.vort_sum.grad.fill(0.0)
        self.param_sum.grad.fill(0.0)

    @ti.kernel
    def compute_vort_MSE(self, grid_w: ti.template()):
        for i, j in grid_w:
            self.vort_sum[None] += grid_w[i, j] ** 2 * self.k_vort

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
        self.loss[None] += self.vort_sum[None] + self.param_sum[None]

    def compute_loss(
        self,
        grid_w: ti.template(),
        param_list: list,
        verbose=True,
        save_path=None,
    ):
        """
        MSE loss = MSE(smoke) + ctr penalty
        """
        # MSE(vorticity)
        self.compute_vort_MSE(grid_w)

        # param L2 loss
        for param in param_list:
            self.compute_param_L2(param)

        # MSE loss = MSE(vorticity) + param L2 loss
        self._compute_final_loss()

        # print loss info
        if verbose:
            print(
                f"vort_loss: {self.vort_sum[None]:<10.4f} | " f"param_loss: {self.param_sum[None]:<10.4f} | " f"total_loss: {self.loss[None]:<10.4f}"
            )

            if save_path is not None:
                loss_file = os.path.join(save_path, "loss_history.txt")
                with open(loss_file, "a") as f:
                    f.write(
                        f"vort_loss: {self.vort_sum[None]:<10.4f} | "
                        f"param_loss: {self.param_sum[None]:<10.4f} | "
                        f"total_loss: {self.loss[None]:<10.4f}\n"
                    )
                print(f"Loss saved to: {loss_file}")
