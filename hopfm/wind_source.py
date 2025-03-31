import taichi as ti
import numpy as np
import init_func
from taichi_utils import *
from mac_field import MacField


# TODO: only support 2D case now
@ti.data_oriented
class Wind:
    def __init__(self, dim, res, need_grad=False):
        self.dim = dim
        self.res = res
        self.needs_grad = need_grad
        self.reset()

        # * control parameters
        self.control_quantity_per_dim = 15
        self.control_shape = (2 * dim, self.control_quantity_per_dim)
        self.u_cosine = ti.field(
            float,
            shape=self.control_shape,
            needs_grad=self.needs_grad,
        )

    def reset(self):
        self.wind_u = ti.Vector.field(self.dim, float, shape=self.res, needs_grad=self.needs_grad)
        self.mac_ugoal = MacField(self.dim, self.res, float, float, need_grad=self.needs_grad)
        self.wind_mask = ti.Vector.field(self.dim, float, shape=self.res)
        self.mac_umask = MacField(self.dim, self.res, float, float)

    @ti.kernel
    def clear_grad(self):
        for I in ti.grouped(self.wind_u):
            self.wind_u.grad[I] = ti.Vector.zero(float, self.dim)

        for I in ti.grouped(self.mac_ugoal.data[0]):
            self.mac_ugoal.data[0].grad[I] = 0.0
        for I in ti.grouped(self.mac_ugoal.data[1]):
            self.mac_ugoal.data[1].grad[I] = 0.0

        for I in ti.grouped(self.u_cosine):
            self.u_cosine.grad[I] = 0.0

    # * initialize control parameters
    @ti.kernel
    def init_control_params(self):
        for I in ti.grouped(self.u_cosine):
            self.u_cosine[I] = 0.0

    # * initialize goal wind
    @ti.func
    def get_cosine_value(self, x, boundary_id):
        """
        x in [0, 1]
        Get the cosine value at x
        """
        value = 0.0
        for k in ti.static(range(self.control_quantity_per_dim)):
            value += self.u_cosine[boundary_id, k] * ti.cos(k * x)
        return value

    @ti.kernel
    def init_cosine(self, ctr_X: ti.template(), margin_start: float, margin_end: float):
        # ! only support standard rectangle resolution
        for i, j in self.wind_u:
            interp_velx = 0.0
            interp_vely = 0.0
            maskx = 0.0
            masky = 0.0

            margin_mid = (margin_start + margin_end) / 2
            soft_size = (margin_end - margin_start) / 2
            dist_to_margin_left = ti.abs(ctr_X[i, j].x - margin_mid)
            dist_to_margin_right = ti.abs(ctr_X[i, j].x - (1 - margin_mid))

            if dist_to_margin_left < soft_size:
                maskx = 1 - dist_to_margin_left / soft_size
                interp_velx = self.get_cosine_value(ctr_X[i, j].y, boundary_id=0)
            if dist_to_margin_right < soft_size:
                maskx = 1 - dist_to_margin_right / soft_size
                interp_velx = self.get_cosine_value(ctr_X[i, j].y, boundary_id=1)

            # ! temporary
            # if dist_to_margin_left < soft_size:
            #     masky = 1 - dist_to_margin_left / soft_size
            #     interp_vely = self.get_cosine_value(ctr_X[i, j].x, boundary_id=2)
            # if dist_to_margin_right < soft_size:
            #     masky = 1 - dist_to_margin_right / soft_size
            #     interp_vely = self.get_cosine_value(ctr_X[i, j].x, boundary_id=3)
            self.wind_u[i, j] = ti.Vector([interp_velx, interp_vely])
            self.wind_mask[i, j] = ti.Vector([maskx, masky])

    # * load and save control parameters
    def load_ckpts(self, ckpt_path):
        control_params = np.load(ckpt_path)
        ckpt_control_shape = control_params.shape
        if ckpt_control_shape[1] < self.control_shape[1]:
            control_params = np.pad(
                control_params,
                ((0, self.control_shape[0] - ckpt_control_shape[0]), (0, self.control_shape[1] - ckpt_control_shape[1])),
                mode="constant",
                constant_values=0.0,
            )
        print("[Load] success")
        self.u_cosine.from_numpy(control_params)

    def save_ckpts(self, ckpt_path):
        np.save(ckpt_path, self.u_cosine.to_numpy())
