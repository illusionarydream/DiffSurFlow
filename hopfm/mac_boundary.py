import taichi as ti
import numpy as np


# TODO: only support 2D case now
@ti.data_oriented
class MacBC:
    def __init__(self, dim, res, real, _type, needs_grad=False):
        self.dim = dim
        self.res = res
        self.real = real
        self._type = _type
        self.needs_grad = needs_grad
        self.reset()

        # * control parameters
        # constant velocity
        self.ux_init = ti.field(self.real, shape=(2), needs_grad=self.needs_grad)  # left, right
        self.uy_init = ti.field(self.real, shape=(2), needs_grad=self.needs_grad)  # bottom, top

        # ! temporary for Karman
        self.ux_init[0] = 0.2

        # cosine velocity
        self.control_quantity_per_dim = 15
        self.control_shape = (2 * dim, self.control_quantity_per_dim)
        self.u_cosine = ti.field(
            self.real,
            shape=self.control_shape,
            needs_grad=self.needs_grad,
        )

    # ! now we only support 2D case
    def reset(self):
        print(self._type)
        self.data = [
            ti.field(self.real, shape=(2, self.res[1]), needs_grad=self.needs_grad),  # horizontal
            ti.field(self.real, shape=(self.res[0], 2), needs_grad=self.needs_grad),  # vertical
        ]

    # * initialize control parameters
    @ti.kernel
    def init_control_params(self):
        for I in ti.grouped(self.u_cosine):
            self.u_cosine[I] = 0.0

    @ti.kernel
    def clear_grad(self):
        for I in ti.grouped(self.u_cosine):
            self.u_cosine.grad[I] = 0.0

    # * initialize boundary conditions
    @ti.kernel
    def init_constant(self):
        """
        The boundary condition is initialized with constant values
        """
        for i, j in self.data[0]:
            if i == 0:
                self.data[0][i, j] = self.ux_init[0]
        #     if i == 1:
        #         self.data[0][i, j] = self.ux_init[1]
        # for i, j in self.data[1]:
        #     if j == 0:
        #         self.data[1][i, j] = self.uy_init[0]
        #     if j == 1:
        #         self.data[1][i, j] = self.uy_init[1]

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
    def init_cosine(self):
        """
        The boundary condition is initialized with cosine values
        """
        for i, j in self.data[0]:
            if i == 0:
                self.data[0][i, j] = self.get_cosine_value(j / self.res[1], boundary_id=0)
            if i == 1:
                self.data[0][i, j] = self.get_cosine_value(j / self.res[1], boundary_id=1)
        for i, j in self.data[1]:
            if j == 0:
                self.data[1][i, j] = self.get_cosine_value(i / self.res[0], boundary_id=2)
            if j == 1:
                self.data[1][i, j] = self.get_cosine_value(i / self.res[0], boundary_id=3)

    # * load and save boundary conditions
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
