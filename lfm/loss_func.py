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
        self.D_sum = ti.field(float, shape=(100), needs_grad=True)
        self.P_sum = ti.field(float, shape=(100), needs_grad=True)
        self.V_sum = ti.Vector.field(dim, dtype=float, shape=(100, 100), needs_grad=True)  # TODO: need to be checked
        self.param_sum = ti.field(float, shape=(), needs_grad=True)

        self.A_sum = ti.field(float, shape=(100), needs_grad=True)
        self.B_sum = ti.field(float, shape=(100), needs_grad=True)
        self.A_ctr_sum = ti.Vector.field(dim, float, shape=(100), needs_grad=True)
        self.B_ctr_sum = ti.Vector.field(dim, float, shape=(100), needs_grad=True)

        # some weights
        self.k_vort = 1e2
        self.k_vel = 1e0
        self.k_param = 1e3

    def reset(self):
        self.loss.fill(0.0)

        self.U_sum.fill(0.0)
        self.P_sum.fill(0.0)
        self.D_sum.fill(0.0)
        self.V_sum.fill(0.0)
        self.A_sum.fill(0.0)
        self.B_sum.fill(0.0)
        self.A_ctr_sum.fill(0.0)
        self.B_ctr_sum.fill(0.0)
        self.param_sum.fill(0.0)

        self.U_sum.grad.fill(0.0)
        self.P_sum.grad.fill(0.0)
        self.D_sum.grad.fill(0.0)
        self.V_sum.grad.fill(0.0)
        self.A_sum.grad.fill(0.0)
        self.B_sum.grad.fill(0.0)
        self.A_ctr_sum.grad.fill(0.0)
        self.B_ctr_sum.grad.fill(0.0)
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
    def compute_smokeAB_MSE2D(self, smoke_a: ti.template(), smoke_b: ti.template(), A_step: ti.i32, B_step: ti.i32, loss_idx: ti.i32):
        # smoke
        for i, j in ti.ndrange(smoke_a.shape[1], smoke_a.shape[2]):
            c_A = smoke_a[A_step, i, j]
            c_B = smoke_b[B_step, i, j]
            # summation
            sum_A = c_A[0] + c_A[1] + c_A[2]
            sum_B = c_B[0] + c_B[1] + c_B[2]

            self.D_sum[loss_idx] += (c_A - c_B).norm_sqr() / (smoke_a.shape[1] * smoke_a.shape[2])

            # A/B sum
            self.A_sum[loss_idx] += sum_A
            self.B_sum[loss_idx] += sum_B

            # A/B center sum
            self.A_ctr_sum[loss_idx] += sum_A * ti.Vector([i, j])
            self.B_ctr_sum[loss_idx] += sum_B * ti.Vector([i, j])

    @ti.kernel
    def compute_smokeAB_MSE3D(
        self,
        smoke_a: ti.template(),
        smoke_b: ti.template(),
        A_step: ti.i32,
        B_step: ti.i32,
        loss_idx: ti.i32,
    ):
        # smoke
        for i, j, k in ti.ndrange(smoke_a.shape[1], smoke_a.shape[2], smoke_a.shape[3]):
            c_A = smoke_a[A_step, i, j, k]
            c_B = smoke_b[B_step, i, j, k]
            # summation
            sum_A = c_A[0] + c_A[1] + c_A[2]
            sum_B = c_B[0] + c_B[1] + c_B[2]

            self.D_sum[loss_idx] += (c_A - c_B).norm_sqr() / (smoke_a.shape[1] * smoke_a.shape[2] * smoke_a.shape[3])

            # A/B sum
            self.A_sum[loss_idx] += sum_A
            self.B_sum[loss_idx] += sum_B

            # A/B center sum
            self.A_ctr_sum[loss_idx] += sum_A * ti.Vector([i, j, k])
            self.B_ctr_sum[loss_idx] += sum_B * ti.Vector([i, j, k])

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
            # self.U_sum[None] += (((ux[time_step, i, j] - 0.2) * ux_alpha[i, j]) ** 2) * self.k_vel
            # self.U_sum[None] += (((ux[time_step, i, j] - 0.0) * ux_alpha[i, j]) ** 2) * self.k_vel
            if i >= ux.shape[1] - 10:  # only compute the loss on the right edge
                self.U_sum[None] += ((ux[time_step, i, j] - 0.2 * 3) * ux_alpha[i, j]) ** 2 * self.k_vel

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
            self.U_sum[None] += (ux[u_step, i, j] - vx[v_step, i, j]) ** 2 * self.k_vel

        for i, j in ti.ndrange(uy.shape[1], uy.shape[2]):
            self.U_sum[None] += (uy[u_step, i, j] - vy[v_step, i, j]) ** 2 * self.k_vel

        # vorticity
        for i, j in ti.ndrange(ux.shape[1] - 2, uy.shape[2] - 2):
            vort_u = uy[u_step, i+1, j+1] - uy[u_step, i, j+1] - ux[u_step, i+1, j+1] + ux[u_step, i+1, j]
            vort_v = vy[v_step, i+1, j+1] - vy[v_step, i, j+1] - vx[v_step, i+1, j+1] + vx[v_step, i+1, j]
            self.D_sum[0] += (vort_u - vort_v) ** 2 * self.k_vort

    @ti.kernel
    def compute_vort_ctr_MSE2D(
        self,
        vort_ctrA: ti.template(),
        vort_ctrB: ti.template(),
        time_step: ti.i32,
    ):
        # vorticity
        for i in range(vort_ctrA.shape[1]):
            self.U_sum[None] += (vort_ctrA[time_step, i] - vort_ctrB[i]).norm_sqr() * self.k_vort
            print("vort_ctrA:", vort_ctrA[time_step, i], "vort_ctrB:", vort_ctrB[i])

    @ti.kernel
    def compute_UV_MSE3D(
        self,
        ux: ti.template(),
        uy: ti.template(),
        uz: ti.template(),
        vx: ti.template(),
        vy: ti.template(),
        vz: ti.template(),
        u_step: ti.i32,
        v_step: ti.i32,
    ):
        # velocity
        for i, j, k in ti.ndrange(ux.shape[1], ux.shape[2], ux.shape[3]):
            dux = ux[u_step, i, j, k] - vx[v_step, i, j, k]
            self.U_sum[None] += dux * dux * self.k_vel

        for i, j, k in ti.ndrange(uy.shape[1], uy.shape[2], uy.shape[3]):
            duy = uy[u_step, i, j, k] - vy[v_step, i, j, k]
            self.U_sum[None] += duy * duy * self.k_vel

        for i, j, k in ti.ndrange(uz.shape[1], uz.shape[2], uz.shape[3]):
            duz = uz[u_step, i, j, k] - vz[v_step, i, j, k]
            self.U_sum[None] += duz * duz * self.k_vel

    @ti.kernel
    def compute_pressure2D(
        self,
        p: ti.template(),
        ux_alpha: ti.template(),
        uy_alpha: ti.template(),
        ux_type: ti.template(),
        uy_type: ti.template(),
        delta_t: ti.f32,
        P_step: ti.i32,
        loss_idx: ti.i32,
    ):
        """
        fluid = 0
        air = 1
        solid = 2

        p_real = p / delta_t, because in MGPCG we ignore the factor delta_t
        """
        # lift force
        # for i, j in ti.ndrange(p.shape[1], p.shape[2]):
        #     if 5 < i < p.shape[2] - 5:
        #         self.D_sum[loss_idx] += p[P_step, i, j] / delta_t * (uy_alpha[i, j] - uy_alpha[i, j + 1])

        # drag force
        for i, j in ti.ndrange(p.shape[1], p.shape[2]):
            if 5 < i < p.shape[1] - 5:
                self.D_sum[loss_idx] += p[P_step, i, j] / delta_t * (ux_alpha[i, j] - ux_alpha[i + 1, j])

    @ti.kernel
    def compute_pressure3D(
        self,
        p: ti.template(),
        ux_alpha: ti.template(),
        uy_alpha: ti.template(),
        uz_alpha: ti.template(),
        ux_type: ti.template(),
        uy_type: ti.template(),
        uz_type: ti.template(),
        cell_index: ti.template(),
        cell_normal: ti.template(),
        delta_t: ti.f32,
        P_step: ti.i32,
        loss_idx: ti.i32,
    ):
        """
        fluid = 0
        air = 1
        solid = 2

        p_real = p / delta_t, because in MGPCG we ignore the factor delta_t
        """
        # NOTE: only compute the x-axis forces
        # for i, j, k in ti.ndrange(ux_alpha.shape[0], ux_alpha.shape[1], ux_alpha.shape[2]):
        #     if ux_alpha[i, j, k] < 1 - 1e-6:
        #         pl = sample3D_with_time(p, i - 1, j, k, P_step)
        #         pr = sample3D_with_time(p, i, j, k, P_step)
        #         self.P_sum[loss_idx] += (pr - pl) * (1.0 - ux_alpha[i, j, k])

        # for i, j, k in ti.ndrange(uz_type.shape[0], uz_type.shape[1], uz_type.shape[2]):
        #     if 0 < k < uz_type.shape[2] - 1 and uz_type[i, j, k] == 2:
        #         sample_start, sample_end = 2, 7
        #         # upper pressure
        #         if uz_type[i, j, k + 1] == 0:
        #             # for dk in range(sample_start, sample_end):
        #             # pu = sample3D_with_time(p, i, j, k + dk, P_step)
        #             # self.P_sum[loss_idx] += pu
        #             self.P_sum[loss_idx] += sample3D_with_time(p, i, j, k, P_step)

        #         # lower pressure
        #         if uz_type[i, j, k - 1] == 0:
        #             # for dk in range(sample_start, sample_end):
        #             #     pb = sample3D_with_time(p, i, j, k - dk, P_step)
        #             #     self.P_sum[loss_idx] -= pb
        #             self.P_sum[loss_idx] -= sample3D_with_time(p, i, j, k - 1, P_step)

        # upper and lower pressure
        # for i, j, k in ti.ndrange(p.shape[1], p.shape[2], p.shape[3]):
        #     if 5 < k < p.shape[3] - 5 and uz_alpha[i, j, k] > uz_alpha[i, j, k + 1]:
        #         self.P_sum[loss_idx] += p[P_step, i, j, k] / delta_t * (uz_alpha[i, j, k] - uz_alpha[i, j, k + 1])
        #     if 5 < k < p.shape[3] - 5 and uz_alpha[i, j, k] < uz_alpha[i, j, k + 1]:
        #         self.D_sum[loss_idx] += p[P_step, i, j, k] / delta_t * (uz_alpha[i, j, k] - uz_alpha[i, j, k + 1])

        # lift force
        # for i, j, k in ti.ndrange(p.shape[1], p.shape[2], p.shape[3]):
        #     if 5 < k < p.shape[3] - 5:
        #         self.P_sum[loss_idx] += p[P_step, i, j, k] / delta_t * (uz_alpha[i, j, k] - uz_alpha[i, j, k + 1])

        # drag force
        # for i, j, k in ti.ndrange(p.shape[1], p.shape[2], p.shape[3]):
        #     if 5 < j < p.shape[2] - 5 and k > 0:
        #         self.D_sum[loss_idx] += p[P_step, i, j, k] / delta_t * (uy_alpha[i, j, k] - uy_alpha[i, j + 1, k])

        # minimize maximum pressure
        # for i, j, k in ti.ndrange(p.shape[1], p.shape[2], p.shape[3]):
        #     if cell_index[i, j, k] >= 0 and k > 0:
        #         sx = ux_alpha[i, j, k] - ux_alpha[i + 1, j, k]
        #         sy = uy_alpha[i, j, k] - uy_alpha[i, j + 1, k]
        #         sz = uz_alpha[i, j, k] - uz_alpha[i, j, k + 1]
        #         dS_square = sx**2 + sy**2 + sz**2

        #         # ? debug
        #         # if i == 54 and j == 27 and k == 1:
        #         #     print(
        #         #         "debug pressure:",
        #         #         p[P_step, i, j, k],
        #         #         ux_alpha[i, j, k],
        #         #         ux_alpha[i + 1, j, k],
        #         #         uy_alpha[i, j, k],
        #         #         uy_alpha[i, j + 1, k],
        #         #         uz_alpha[i, j, k],
        #         #         uz_alpha[i, j, k + 1],
        #         #     )
        #         #     print("sx, sy, sz, dS_square:", sx, sy, sz)

        #         if dS_square > 0.0 and ti.abs(p[P_step, i, j, k]) > 0.0:
        #             self.D_sum[loss_idx] += p[P_step, i, j, k] ** 2 * ti.sqrt(dS_square)
        #             self.P_sum[loss_idx] += ti.sqrt(dS_square)

        #             # ? debug
        #             # print(i, j, k, p[P_step, i, j, k], ti.sqrt(dS_square))

        # minimize pressure force
        for i, j, k in ti.ndrange(p.shape[1], p.shape[2], p.shape[3]):
            if cell_index[i, j, k] >= 0 and k > 0:
                sx = ux_alpha[i, j, k] - ux_alpha[i + 1, j, k]
                sy = uy_alpha[i, j, k] - uy_alpha[i, j + 1, k]
                sz = uz_alpha[i, j, k] - uz_alpha[i, j, k + 1]
                dS_square = sx**2 + sy**2 + sz**2

                if dS_square > eps and ti.abs(p[P_step, i, j, k]) > 0.0:
                    obj_idx = cell_index[i, j, k]
                    self.V_sum[loss_idx, obj_idx] += p[P_step, i, j, k] * ti.sqrt(dS_square) * cell_normal[i, j, k]

    @ti.kernel
    def compute_pressure_final3D(self, N: int):
        for idx in range(N):
            # self.U_sum[None] -= self.P_sum[idx] * self.k_vel / N  # lift force
            # self.U_sum[None] += self.D_sum[idx] * self.k_vel / N  # drag force
            # self.U_sum[None] += (20.0 * self.D_sum[idx] - self.P_sum[idx]) * self.k_vel / N  # lift-to-drag ratio
            # self.U_sum[None] += self.D_sum[idx] / self.P_sum[idx] * self.k_vel / N  # minimize pressure
            for obj_idx in ti.static(range(100)):
                # only x, y components
                f_proj_square = self.V_sum[idx, obj_idx][0] ** 2 + self.V_sum[idx, obj_idx][1] ** 2
                self.U_sum[None] += f_proj_square * self.k_vel / N  # minimize pressure force magnitude

        # ? debug
        ti.loop_config(serialize=True)
        for idx in range(N):
            for obj_idx in ti.static(range(10)):
                print(obj_idx, self.V_sum[idx, obj_idx])

    @ti.kernel
    def compute_param_L2(
        self,
        param: ti.template(),
    ):
        """
        L2 loss for parameters
        """
        # for I in ti.grouped(param):
        #     self.param_sum[None] += param[I] ** 2 * self.k_param

        # t -> 0.12
        # for i in range(param.shape[0] // 4):
        #     # (t, c, m, p)
        #     self.param_sum[None] += (param[4 * i + 0] - 0.12) ** 2 * self.k_param

        param_error = 0.0

        # ? debug: city2
        # mean_val = 0.0
        # for i in ti.static(range(7)):
        #     mean_val += param[i] / 7.0
        # for i in ti.static(range(7)):
        #     param_error += (param[i] - mean_val) ** 2 * self.k_param

        # mean_val = 0.0
        # for i in ti.static(range(9)):
        #     mean_val += param[10 + i] / 9.0
        # for i in ti.static(range(9)):
        #     param_error += (param[10 + i] - mean_val) ** 2 * self.k_param

        # mean_val = 0.0
        # for i in ti.static(range(14)):
        #     mean_val += param[20 + i] / 14.0
        # for i in ti.static(range(14)):
        #     param_error += (param[20 + i] - mean_val) ** 2 * self.k_param

        # mean_val = 0.0
        # for i in ti.static(range(9)):
        #     mean_val += param[34 + i] / 9.0
        # for i in ti.static(range(9)):
        #     param_error += (param[34 + i] - mean_val) ** 2 * self.k_param

        # ? debug: city7
        # mean_val = 0.0
        # for i in ti.static(range(9)):
        #     mean_val += param[11 + i] / 9.0
        # for i in ti.static(range(9)):
        #     param_error += (param[11 + i] - mean_val) ** 2 * self.k_param

        # for i in ti.static(range(11)):
        #     mean_val += param[20 + i] / 11.0
        # for i in ti.static(range(11)):
        #     param_error += (param[20 + i] - mean_val) ** 2 * self.k_param

        self.param_sum[None] = param_error

    @ti.kernel
    def _compute_final_loss(self):
        # ? debug: accumulate D_sum
        # for idx in ti.static(range(100)):
        #     # Difference between A and B
        #     self.U_sum[None] += self.D_sum[idx] * self.k_vel
        #     # ctr_Difference between A and B
        #     ctr_A = self.A_ctr_sum[idx] / (self.A_sum[idx] + eps)
        #     ctr_B = self.B_ctr_sum[idx] / (self.B_sum[idx] + eps)
        #     self.U_sum[None] += (ctr_A - ctr_B).norm_sqr()

        # ctr penalty
        # self.loss[None] += self.U_sum[None] + self.param_sum[None]
        self.loss[None] += self.U_sum[None] + self.D_sum[0] + self.param_sum[None]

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

        # ? debug
        # self.compute_param_L2(param_list[0])

        # MSE loss = U MSE + param L2 loss
        self._compute_final_loss()

        # print loss info
        if verbose:
            loss_string = (
                f"U_loss: {self.U_sum[None]:<10.4f} | "
                f"P_loss: {self.P_sum[0]:<10.4f} | "
                f"D_loss: {self.D_sum[0]:<10.4f} | "
                f"param_loss: {self.param_sum[None]:<10.4f} | "
                f"total_loss: {self.loss[None]:<10.4f}"
            )
            # loss_string = (
            #     f"D_loss: {self.D_sum[0]:<10.4f} | "
            #     f"A_ctr: {self.A_ctr_sum[0] / (self.A_sum[0] + eps)} | "
            #     f"B_ctr: {self.B_ctr_sum[0] / (self.B_sum[0] + eps)} | "
            #     f"param_loss: {self.param_sum[None]:<10.4f} | "
            #     f"total_loss: {self.loss[None]:<10.4f}"
            # )

            print(loss_string)

            if save_path is not None:
                loss_file = os.path.join(save_path, "loss_history.txt")
                with open(loss_file, "a") as f:
                    f.write(loss_string + "\n")
                print(f"Loss saved to: {loss_file}")
