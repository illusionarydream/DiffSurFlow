import taichi as ti
import numpy as np
import init_func
from mac_field import MacField
from taichi_utils import *
from write_vtk import write_grid_vtk


@ti.data_oriented
class PfmWind:
    def __init__(self, dim, res, velocity_type, coarse_scale=4, needs_grad=False):
        """
        velocity_type:
        - "zero"
        - "constant"
        - "coarse_grid_control + 2x2 checkerboard"
        - "coarse_grid_control + 4x4 checkerboard"
        """
        self.dim = dim
        self.res = tuple(res)
        self.needs_grad = needs_grad
        self.velocity_type = velocity_type

        self.reset()

        # * controller
        if self.velocity_type == "zero" or self.velocity_type == "constant":
            # constant velocity
            self.constant_velocity_control = ti.field(float, shape=(dim,))

        elif self.velocity_type == "coarse_grid_control + 2x2 checkerboard" or self.velocity_type == "coarse_grid_control + 4x4 checkerboard":
            # multi-resolution init/delta velocity
            self.coarse_scale = coarse_scale
            self.coarse_res = [r // self.coarse_scale + 1 for r in res]

            self.coarse_grid_control = ti.Vector.field(
                self.dim,
                float,
                shape=self.coarse_res,
                needs_grad=self.needs_grad,
            )

            self.delta_u_num = 4
            self.grid_delta_u = [
                ti.Vector.field(
                    self.dim,
                    float,
                    shape=self.res,
                    needs_grad=self.needs_grad,
                )
                for _ in range(self.delta_u_num)
            ]
            self.coarse_grid_delta_control = [
                ti.Vector.field(
                    self.dim,
                    float,
                    shape=self.coarse_res,
                    needs_grad=self.needs_grad,
                )
                for _ in range(self.delta_u_num)
            ]

        else:
            assert False, f"Unsupported velocity type: {self.velocity_type}"

    # * reset
    def reset(self):
        self.grid_init_u = ti.Vector.field(self.dim, float, shape=self.res, needs_grad=self.needs_grad)
        self.grid_goal_u = ti.Vector.field(self.dim, float, shape=self.res)

    # * initialization
    def init_control_params(self, ctr_X0):
        # * Control parameters
        if self.velocity_type == "zero":
            # zero velocity control
            pass
        elif self.velocity_type == "constant":
            # constant velocity control
            vel_list = [0.2, 0.0] if self.dim == 2 else [0.0, 0.2, 0.0]
            self.constant_velocity_control.from_numpy(np.array(vel_list, dtype=np.float32))

        # * Goal velocity field
        if self.velocity_type == "coarse_grid_control + 2x2 checkerboard":
            # ? debug: 2x2 checkerboard
            # fmt: off
            np_data = np.array(
                [
                    0.25, 0.25, -0.5, -3.22,  # control 1
                    0.25, 0.75, 0.5, -3.22,  # control 2
                    0.75, 0.25, -0.5, -3.22,  # control 3
                    0.75, 0.75, 0.5, -3.22,   # control 4
                ],
                dtype=np.float32,
            )
            # fmt: on
            vorticity_control_goal = ti.field(float, shape=(16,))
            vorticity_control_goal.from_numpy(np_data)

            init_func.leapfrog_vel_func(
                self.grid_goal_u,
                ctr_X0,
                control=vorticity_control_goal,
                control_num=vorticity_control_goal.shape[0] // 4,
            )

        elif self.velocity_type == "coarse_grid_control + 4x4 checkerboard":
            # ? debug: 4x4 checkerboard
            np_data = init_func.generate_4x4_vortex_lattice()
            vorticity_control_goal = ti.field(float, shape=(64,))
            vorticity_control_goal.from_numpy(np_data)

            init_func.leapfrog_vel_func(
                self.grid_goal_u,
                ctr_X0,
                control=vorticity_control_goal,
                control_num=vorticity_control_goal.shape[0] // 4,
            )

    # * Main Functions
    def init_initial_velocity(self, ctr_X0):
        if self.velocity_type == "zero":
            # zero velocity
            pass

        elif self.velocity_type == "constant":
            # constant velocity initialization
            if self.dim == 2:
                init_func.constant_vel_func2D(self.grid_init_u, self.constant_velocity_control)
            elif self.dim == 3:
                init_func.constant_vel_func3D(self.grid_init_u, self.constant_velocity_control)

        elif self.velocity_type == "coarse_grid_control + 2x2 checkerboard" or self.velocity_type == "coarse_grid_control + 4x4 checkerboard":
            # coarse grid control initialization
            init_func.init_grid_u_from_coarse2D_cubic(
                self.grid_init_u,
                self.coarse_grid_control,
                1 / self.res[-1],  # NOTE: dx = 1 / res[-1] as default
                self.coarse_scale / self.res[-1],
            )
            for i in range(self.delta_u_num):
                init_func.init_grid_u_from_coarse2D(
                    self.grid_delta_u[i],
                    self.coarse_grid_delta_control[i],
                    1 / self.res[-1],
                    self.coarse_scale / self.res[-1],
                )

    def init_initial_velocity_grad(self, ctr_X0):
        if self.velocity_type == "coarse_grid_control + 2x2 checkerboard" or self.velocity_type == "coarse_grid_control + 4x4 checkerboard":
            # coarse grid control initialization
            for i in range(self.delta_u_num):
                init_func.init_grid_u_from_coarse2D.grad(
                    self.grid_delta_u[i],
                    self.coarse_grid_delta_control[i],
                    1 / self.res[-1],
                    self.coarse_scale / self.res[-1],
                )
            init_func.init_grid_u_from_coarse2D_cubic.grad(
                self.grid_init_u,
                self.coarse_grid_control,
                1 / self.res[-1],
                self.coarse_scale / self.res[-1],
            )

    # * gradient
    def clear_grad(self):
        # field
        self.grid_init_u.grad.fill(0.0)

        # controller
        if self.velocity_type == "coarse_grid_control + 2x2 checkerboard" or self.velocity_type == "coarse_grid_control + 4x4 checkerboard":
            # coarse grid control
            self.coarse_grid_control.grad.fill(0.0)
            for i in range(self.delta_u_num):
                self.grid_delta_u[i].grad.fill(0.0)
                self.coarse_grid_delta_control[i].grad.fill(0.0)

    def get_shape(self):
        if self.velocity_type == "coarse_grid_control + 2x2 checkerboard" or self.velocity_type == "coarse_grid_control + 4x4 checkerboard":
            # coarse grid control
            return [self.coarse_grid_control.shape, *[self.coarse_grid_delta_control[i].shape for i in range(self.delta_u_num)]]
        else:
            pass

    def get_parameter(self):
        if self.velocity_type == "coarse_grid_control + 2x2 checkerboard" or self.velocity_type == "coarse_grid_control + 4x4 checkerboard":
            # coarse grid control
            return [self.coarse_grid_control, *[self.coarse_grid_delta_control[i] for i in range(self.delta_u_num)]]
        else:
            pass

    # * load and save control parameters
    def load_ckpts(self, ckpt_path):
        if self.velocity_type == "coarse_grid_control + 2x2 checkerboard" or self.velocity_type == "coarse_grid_control + 4x4 checkerboard":
            # coarse grid control
            ckpt = np.load(ckpt_path)
            self.coarse_grid_control.from_numpy(ckpt["coarse_grid_control"])
            for i in range(self.delta_u_num):
                self.coarse_grid_delta_control[i].from_numpy(ckpt[f"coarse_grid_delta_control_{i}"])
            print("PfmWind control parameters loaded from", ckpt_path)
        else:
            pass

    def load_ckpts_low_res(self, ckpt_path):
        if self.velocity_type == "coarse_grid_control + 2x2 checkerboard" or self.velocity_type == "coarse_grid_control + 4x4 checkerboard":
            # coarse grid control
            ckpt = np.load(ckpt_path)
            print("PfmWind low resolution control parameters loaded from", ckpt_path)

            # ! interpolate to high resolution
            field_low_res = ckpt["coarse_grid_control"]
            field_high_res = init_func.resample_field(field_low_res, self.coarse_grid_control.shape, order=3)
            self.coarse_grid_control.from_numpy(field_high_res)

            for i in range(self.delta_u_num):
                field_low_res = ckpt[f"coarse_grid_delta_control_{i}"]
                field_high_res = init_func.resample_field(field_low_res, self.coarse_grid_delta_control[i].shape)
                self.coarse_grid_delta_control[i].from_numpy(field_high_res)

            print("PfmWind control parameters resampled to high resolution")
        else:
            pass

    def save_ckpts(self, ckpt_path):
        if self.velocity_type == "coarse_grid_control + 2x2 checkerboard" or self.velocity_type == "coarse_grid_control + 4x4 checkerboard":
            # coarse grid control
            ckpt = {
                "coarse_grid_control": self.coarse_grid_control.to_numpy(),
            }
            for i in range(self.delta_u_num):
                ckpt[f"coarse_grid_delta_control_{i}"] = self.coarse_grid_delta_control[i].to_numpy()
            np.savez(ckpt_path, **ckpt)
            print("PfmWind control parameters saved to", ckpt_path)
        else:
            pass
