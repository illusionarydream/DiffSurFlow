import taichi as ti

import level_set_utils
import taichi_utils
from mac_field import MacField
from controller import Polar_Controller, Section_Controller3D

from write_vtk import write_grid_vtk, write_mac_grid_vtk
from functools import reduce
import numpy as np
import math


@ti.data_oriented
class NeuralLevelSet2D:
    # TODO: Now is a very simple one. It should be more appropriate to optimization geometry.
    def __init__(self, dim, res, dx, boundary_types, real=float, base_level=3, needs_grad=False):
        # ! the obstacle should be totally inside the grid
        self.dim = dim
        self.res = res
        self.dx = dx
        self.real = real
        self.boundary_types = boundary_types
        self.needs_grad = needs_grad

        # Multi-layer Grid support
        self.n_mg_levels = int(math.log2(min(res))) - base_level + 1
        print("LevelSet: ", self.dim, self.res, self.boundary_types, self.n_mg_levels)

        self.reset()

        # * Controll
        # ellipse parameters
        self.center = ti.field(dtype=real, shape=(2))
        self.radius = ti.field(dtype=real, shape=(1), needs_grad=needs_grad)
        self.k = ti.field(dtype=real, shape=(1), needs_grad=needs_grad)

        # polar controller
        self.polar_num = 1
        self.polar_centers = ti.field(dtype=real, shape=(2 * self.polar_num), needs_grad=needs_grad)
        self.polar_controllers = [Polar_Controller(DOFs=16, target_radius=0.08, needs_grad=needs_grad) for _ in range(self.polar_num)]

        # amplifier parameters
        self.amplifier_p1_p2_p3y = ti.field(dtype=real, shape=(5), needs_grad=needs_grad)  # p1, p2, p3y

        # plate
        self.plate_num = 4
        self.plate_params = ti.field(dtype=real, shape=(5 * self.plate_num), needs_grad=needs_grad)
        self.constant_plate_params = ti.field(dtype=real, shape=(5 * self.plate_num), needs_grad=False)

    # * Reset
    def reset(self):
        """
        Basic structure:
        phi(i, j) ----- mac_ay(i, j) ----- phi(i+1, j)
        |               |                  |
        mac_ax(i, j) -- cell_type(i, j) -- mac_ax(i+1, j)
        |               |                  |
        phi(i, j+1) --- mac_ay(i, j+1) --- phi(i+1, j+1)
        """
        self.phi = ti.field(
            dtype=self.real,
            shape=tuple(_ + 1 for _ in self.res),
            needs_grad=self.needs_grad,
        )  # (res_x+1, res_y+1)
        self.mac_usolid = MacField(
            self.dim,
            self.res,
            None,
            self.real,
            self.real,
            needs_grad=self.needs_grad,
        )

        # multi-layer grid support
        self.cell_type = []
        self.mac_alpha = []
        self.mac_types = []
        for i in range(self.n_mg_levels):
            res = tuple(_ // (2**i) for _ in self.res)
            self.cell_type.append(ti.field(dtype=ti.i32, shape=res))
            self.mac_alpha.append(
                MacField(
                    self.dim,
                    res,
                    None,
                    self.real,
                    self.real,
                    needs_grad=self.needs_grad if i == 0 else False,
                )
            )  # only level 0 needs grad
            self.mac_types.append(
                MacField(
                    self.dim,
                    res,
                    None,
                    ti.i32,
                    ti.i32,
                )
            )

    # * Initialization
    @ti.kernel
    def init_constant_phi(self, value: ti.template()):
        for I in ti.grouped(self.phi):
            self.phi[I] = value

    @ti.kernel
    def init_ellipse_phi(self, center: ti.template(), radius: ti.template(), k: ti.template()):
        """
        create a ellipse level set, ellipse is solid
        radius: x-axis,
        k: y-axis / x-axis
        """
        for I in ti.grouped(self.phi):
            x = I[0] * self.dx - center[0]
            y = I[1] * self.dx - center[1]
            r0 = radius[0] / k[0]
            r1 = radius[0] * k[0]
            self.phi[I] = ti.min(self.phi[I], (x / r0) ** 2 + (y / r1) ** 2 - 1)

    @ti.kernel
    def init_amplifier_phi(self, control: ti.template()):
        for I in ti.grouped(self.phi):
            x = I[0] * self.dx  # max 1
            y = I[1] * self.dx

            c_b = ti.Vector([0, 0, control[0], control[1], control[2], control[3], 1, control[4]])
            c_t = ti.Vector([0, 1, control[0], 1 - control[1], control[2], 1 - control[3], 1, 1 - control[4]])

            d2b = y - taichi_utils.interp_cubic_bezier(c_b, x)[1]
            d2t = taichi_utils.interp_cubic_bezier(c_t, x)[1] - y

            self.phi[I] = ti.min(self.phi[I], ti.min(d2b, d2t))

    @ti.kernel
    def init_phi(self, center: ti.template()):
        for I in ti.grouped(self.phi):
            for i in ti.static(range(self.polar_num)):
                x, y = I[0] * self.dx - center[2 * i], I[1] * self.dx - center[2 * i + 1]
                theta = ti.atan2(y, x)
                radius = ti.sqrt(x**2 + y**2)
                self.phi[I] = ti.min(
                    self.phi[I],
                    self.polar_controllers[i].get_phi(theta, radius),
                )

    @ti.kernel
    def init_plate_phi(self, control: ti.template()):
        """
        Initialize a single plate level set; phi < 0 means solid.
        control: [cx, cy, k, l, d]
            cx, cy:       center of the plate
            k:           slope of the plate
            l:           plate length
            d:        plate thickness
        """
        for I in ti.grouped(self.phi):
            for i in ti.static(range(self.plate_num)):
                # ? debug
                cx = self.constant_plate_params[5 * i]
                cy = self.constant_plate_params[5 * i + 1]
                l = self.constant_plate_params[5 * i + 3]
                d = self.constant_plate_params[5 * i + 4]

                # cx = control[5 * i]
                # cy = control[5 * i + 1]
                k = control[5 * i + 2]
                # l = control[5 * i + 3]
                # d = control[5 * i + 4]

                ax, ay = cx - 0.5 * l / ti.sqrt(1 + k * k), cy - 0.5 * k * l / ti.sqrt(1 + k * k)
                bx, by = cx + 0.5 * l / ti.sqrt(1 + k * k), cy + 0.5 * k * l / ti.sqrt(1 + k * k)

                # Convert grid index to physical coordinates (cell center)
                x = (I[0] + 0.5) * self.dx
                y = (I[1] + 0.5) * self.dx

                # Distance from the current point to the segment
                dist = level_set_utils.dist_to_seg(ax, ay, bx, by, x, y)

                # Update level set: negative value means inside the plate
                self.phi[I] = ti.min(self.phi[I], dist - d * 0.5)

    # * Initialization from SDF
    @ti.kernel
    def init_mac_type(self):
        """
        mac_types denotes the type of edge.
        Fluid - Fluid: FLUID
        One is Solid: SOLID
        One is Empty: AIR
        """
        for I in ti.grouped(self.mac_types[0].data[0]):
            x = self.phi[I]
            y = self.phi[I + ti.Vector.unit(self.dim, 1)]
            if x > 0 or y > 0:  # any of point is in fluid
                self.mac_types[0].data[0][I] = level_set_utils.FLUID
            else:
                self.mac_types[0].data[0][I] = level_set_utils.SOLID

            # boundary condition
            if I[0] < 1:
                self.mac_types[0].data[0][I] = self.boundary_types[0, 0]
            if I[0] > self.res[0] - 1:
                self.mac_types[0].data[0][I] = self.boundary_types[0, 1]

        for I in ti.grouped(self.mac_types[0].data[1]):
            x = self.phi[I]
            y = self.phi[I + ti.Vector.unit(self.dim, 0)]
            if x > 0 or y > 0:
                self.mac_types[0].data[1][I] = level_set_utils.FLUID
            else:
                self.mac_types[0].data[1][I] = level_set_utils.SOLID

            # boundary condition
            if I[1] < 1:
                self.mac_types[0].data[1][I] = self.boundary_types[1, 0]
            if I[1] > self.res[1] - 1:
                self.mac_types[0].data[1][I] = self.boundary_types[1, 1]

        for l in ti.static(range(1, self.n_mg_levels)):
            for I in ti.grouped(self.mac_types[l].data[0]):
                son0, son1 = ti.Vector([I[0] * 2, I[1] * 2]), ti.Vector([I[0] * 2, I[1] * 2 + 1])
                if self.mac_types[l - 1].data[0][son0] == level_set_utils.FLUID or self.mac_types[l - 1].data[0][son1] == level_set_utils.FLUID:
                    self.mac_types[l].data[0][I] = level_set_utils.FLUID
                elif self.mac_types[l - 1].data[0][son0] == level_set_utils.SOLID or self.mac_types[l - 1].data[0][son1] == level_set_utils.SOLID:
                    self.mac_types[l].data[0][I] = level_set_utils.SOLID
                else:
                    self.mac_types[l].data[0][I] = level_set_utils.AIR

            for I in ti.grouped(self.mac_types[l].data[1]):
                son0, son1 = ti.Vector([I[0] * 2, I[1] * 2]), ti.Vector([I[0] * 2 + 1, I[1] * 2])
                if self.mac_types[l - 1].data[1][son0] == level_set_utils.FLUID or self.mac_types[l - 1].data[1][son1] == level_set_utils.FLUID:
                    self.mac_types[l].data[1][I] = level_set_utils.FLUID
                elif self.mac_types[l - 1].data[1][son0] == level_set_utils.SOLID or self.mac_types[l - 1].data[1][son1] == level_set_utils.SOLID:
                    self.mac_types[l].data[1][I] = level_set_utils.SOLID
                else:
                    self.mac_types[l].data[1][I] = level_set_utils.AIR

    @ti.kernel
    def init_cell_type(self):
        """
        cell_type denotes the type of the cell.
        cell_type = FLUID: 4/8 mac edges has one fluid
        cell_type = SOLID: 4/8 mac edges has one solid
        cell type = AIR: no air cell now
        """
        for l in ti.static(range(0, self.n_mg_levels)):
            for I in ti.grouped(self.cell_type[l]):
                if (
                    self.mac_types[l].data[0][I] == level_set_utils.FLUID
                    or self.mac_types[l].data[1][I] == level_set_utils.FLUID
                    or self.mac_types[l].data[0][I[0] + 1, I[1]] == level_set_utils.FLUID
                    or self.mac_types[l].data[1][I[0], I[1] + 1] == level_set_utils.FLUID
                ):
                    self.cell_type[l][I] = level_set_utils.FLUID
                else:
                    self.cell_type[l][I] = level_set_utils.SOLID

    @ti.kernel
    def init_mac_alpha(self):
        """
        mac_alpha denotes the fluid permeability of the edge.
        mac_alpha = fluid / (fluid + solid)
        """
        for I in ti.grouped(self.mac_alpha[0].data[0]):
            x = self.phi[I]
            y = self.phi[I + ti.Vector.unit(self.dim, 1)]

            if self.mac_types[0].data[0][I] == level_set_utils.SOLID:
                self.mac_alpha[0].data[0][I] = 0
            elif x >= 0 and y >= 0:
                self.mac_alpha[0].data[0][I] = 1
            elif x >= 0 and y < 0:
                self.mac_alpha[0].data[0][I] = x / (x - y)
            elif x < 0 and y >= 0:
                self.mac_alpha[0].data[0][I] = y / (y - x)
            else:
                self.mac_alpha[0].data[0][I] = 0

        for I in ti.grouped(self.mac_alpha[0].data[1]):
            x = self.phi[I]
            y = self.phi[I + ti.Vector.unit(self.dim, 0)]

            if self.mac_types[0].data[1][I] == level_set_utils.SOLID:
                self.mac_alpha[0].data[1][I] = 0
            elif x >= 0 and y >= 0:
                self.mac_alpha[0].data[1][I] = 1
            elif x >= 0 and y < 0:
                self.mac_alpha[0].data[1][I] = x / (x - y)
            elif x < 0 and y >= 0:
                self.mac_alpha[0].data[1][I] = y / (y - x)
            else:
                self.mac_alpha[0].data[1][I] = 0

        for l in ti.static(range(1, self.n_mg_levels)):
            for I in ti.grouped(self.mac_alpha[l].data[0]):
                son0, son1 = ti.Vector([I[0] * 2, I[1] * 2]), ti.Vector([I[0] * 2, I[1] * 2 + 1])
                self.mac_alpha[l].data[0][I] = 0.5 * (self.mac_alpha[l - 1].data[0][son0] + self.mac_alpha[l - 1].data[0][son1])

            for I in ti.grouped(self.mac_alpha[l].data[1]):
                son0, son1 = ti.Vector([I[0] * 2, I[1] * 2]), ti.Vector([I[0] * 2 + 1, I[1] * 2])
                self.mac_alpha[l].data[1][I] = 0.5 * (self.mac_alpha[l - 1].data[1][son0] + self.mac_alpha[l - 1].data[1][son1])

    @ti.kernel
    def init_mac_usolid(self):
        """
        mac_usolid denotes the velocity of the solid boundary.
        """
        for I in ti.grouped(self.mac_usolid.data[0]):
            if I[0] < 1 and self.boundary_types[0, 0] == level_set_utils.SOLID:
                self.mac_usolid.data[0][I] = 0  # TODO: need to be changed
            elif I[0] > self.res[0] - 1 and self.boundary_types[0, 1] == level_set_utils.SOLID:
                self.mac_usolid.data[0][I] = 0
            else:
                self.mac_usolid.data[0][I] = 0

        for I in ti.grouped(self.mac_usolid.data[1]):
            if I[1] < 1 and self.boundary_types[1, 0] == level_set_utils.SOLID:
                self.mac_usolid.data[1][I] = 0
            elif I[1] > self.res[1] - 1 and self.boundary_types[1, 1] == level_set_utils.SOLID:
                self.mac_usolid.data[1][I] = 0
            else:
                self.mac_usolid.data[1][I] = 0

    ############################
    ############################

    def init_control_params(self, radius=0.1, k=1.0):
        # ellipse parameters
        self.radius.fill(radius)
        self.k.fill(k)
        self.center.from_numpy(np.array([0.5, 0.5]).astype(np.float32))

        # polar controller
        for i in range(self.polar_num):
            self.polar_controllers[i].init_weights()

        # self.polar_centers.from_numpy(generate_positions(0.2, 1.0, 0.1, 0.9, 4, 4).astype(np.float32))
        self.polar_centers.from_numpy(np.array([0.25, 0.5]).astype(np.float32))

        # amplifier parameters
        self.amplifier_p1_p2_p3y.from_numpy(np.array([0.3, 0.1, 0.7, 0.1, 0.2]))

        # plate parameters
        # fmt: off
        np_params = np.array(
            [
                0.5, 0.25, 1, 0.4, 0.04,  # plate 1 
                0.5, 0.75, -1, 0.4, 0.04,  # plate 2 
                1.0, 0.25, 1, 0.4, 0.04,  # plate 1 
                1.0, 0.75, -1, 0.4, 0.04,  # plate 2 
            ]
        ).astype(np.float32)
        # fmt: on
        self.plate_params.from_numpy(np_params)
        self.constant_plate_params.from_numpy(np_params)

    # * Main function
    def init_levelset(self):
        self.init_constant_phi(1e12)

        # polar controller init: phi -> polar_controller
        # for i in ti.static(range(self.polar_num)):
        #     self.polar_controllers[i].calculate_area()
        #     self.polar_controllers[i].calculate_ratio()
        # print("Polar controller area: ", [self.polar_controllers[i].area[None] for i in range(self.polar_num)])
        # self.init_phi(self.polar_centers)

        # amplifier init: phi -> amplifier
        # self.init_amplifier_phi(self.amplifier_p1_p2_p3y)

        # ellipse init: phi -> ellipse
        # self.init_ellipse_phi(
        #     center=ti.Vector([0.5, 0.5]),
        #     radius=self.radius,
        #     k=self.k,
        # )

        # plate init: phi -> plate
        # self.init_plate_phi(self.plate_params)

        # mac type init: phi -> mac_type
        self.init_mac_type()

        # mac_alpha init: phi -> mac_alpha
        self.init_mac_alpha()

        # cell type init: mac_type -> cell_type
        self.init_cell_type()

        # mac_usolid init
        self.init_mac_usolid()

    def init_levelset_grad(self):
        # mac_alpha.grad -> phi.grad
        self.init_mac_alpha.grad()

        # phi.grad -> radius.grad
        # self.init_phi.grad(self.polar_centers)
        # for i in ti.static(range(self.polar_num)):
        #     self.polar_controllers[i].calculate_ratio.grad()
        #     self.polar_controllers[i].calculate_area.grad()

        # self.init_amplifier_phi.grad(self.amplifier_p1_p2_p3y)

        # self.init_ellipse_phi.grad(
        #     center=ti.Vector([0.5, 0.5]),
        #     radius=self.radius,
        #     k=self.k,
        # )

        # self.init_plate_phi.grad(self.plate_params)

    # * Gradient
    def clear_grad(self):
        for i in ti.static(range(self.dim)):
            self.mac_alpha[0].data[i].grad.fill(0)
            self.mac_usolid.data[i].grad.fill(0)

        self.phi.grad.fill(0)
        for i in ti.static(range(self.polar_num)):
            self.polar_controllers[i].clear_grad()

        self.plate_params.grad.fill(0)

    def get_shape(self):
        # return [self.radius.shape]
        # return [self.k.shape]
        return sum([self.polar_controllers[i].get_shape() for i in range(self.polar_num)], [])
        # return sum(
        # [self.polar_controllers[i].get_shape() for i in range(self.polar_num)],
        # [self.polar_centers.shape],
        # )
        # return [self.amplifier_p1_p2_p3y.shape]
        # return [self.plate_params.shape]

    def get_parameter(self):
        # return [self.radius]
        # return [self.k]
        return sum([self.polar_controllers[i].get_parameter() for i in range(self.polar_num)], [])
        # return sum(
        # [self.polar_controllers[i] for i in range(self.polar_num)],
        # [self.polar_centers],
        # )
        # return [self.amplifier_p1_p2_p3y]
        # return [self.plate_params]

    # * load and save control parameters
    def load_ckpts(self, ckpt_path):
        # ckpt = np.load(ckpt_path)
        # self.radius.from_numpy(ckpt["radius"])
        # self.k.from_numpy(ckpt["k"])
        # self.polar_centers.from_numpy(ckpt["polar_centers"])
        # self.plate_params.from_numpy(ckpt["plate_params"])
        # print("Neural level set loaded from ", ckpt_path)
        for i in range(self.polar_num):
            self.polar_controllers[i].load_ckpt(ckpt_path.replace(".npz", f"_{i}.npz"))

    def save_ckpts(self, ckpt_path):
        # ckpt = {
        #     "radius": self.radius.to_numpy(),
        #     "k": self.k.to_numpy(),
        #     "polar_centers": self.polar_centers.to_numpy(),
        #     "plate_params": self.plate_params.to_numpy(),
        # }
        # np.savez(ckpt_path, **ckpt)
        # print("Neural level set saved to ", ckpt_path)
        for i in range(self.polar_num):
            self.polar_controllers[i].save_ckpt(ckpt_path.replace(".npz", f"_{i}.npz"))

    def save_levelset(self, base_dir, idx=0):
        # write phi
        write_grid_vtk(
            [self.res[0] + 1, self.res[1] + 1],
            self.dx,
            {
                "phi": self.phi,
            },
            base_dir + "/phi_" + str(idx),
        )

        # write cell_type
        write_grid_vtk(
            self.res,
            self.dx,
            {
                "cell_type0": self.cell_type[0],
            },
            base_dir + "/cell_" + str(idx),
        )

        # write mac_type, mac_alpha, mac_usolid
        write_mac_grid_vtk(
            self.res,
            self.dx,
            [
                {
                    "mac_alpha": self.mac_alpha[0].data[d],
                    "mac_type": self.mac_types[0].data[d],
                    "mac_usolid": self.mac_usolid.data[d],
                }
                for d in range(2)
            ],
            [base_dir + f"/_mac{d}_" + str(idx) for d in range(2)],
        )


@ti.data_oriented
class NeuralLevelSet3D:
    # TODO: Now is a very simple one. It should be more appropriate to optimization geometry.
    def __init__(self, dim, res, dx, boundary_types, real=float, base_level=3, needs_grad=False):
        # ! the obstacle should be totally inside the grid
        self.dim = dim
        self.res = res
        self.dx = dx
        self.real = real
        self.boundary_types = boundary_types
        self.needs_grad = needs_grad

        # super sample phi
        self.super_sample_rate = 1  # NOTE: At least 1

        # Multi-layer Grid support
        self.n_mg_levels = int(math.log2(min(res))) - base_level + 1
        print("LevelSet: ", self.dim, self.res, self.boundary_types, self.n_mg_levels)

        self.reset()

        # * Controll
        # Sphere parameters
        self.center = ti.field(dtype=self.real, shape=(3))
        self.radius = ti.field(dtype=self.real, shape=(1), needs_grad=self.needs_grad)

        # Section controller
        self.controller_num = 3
        # self.section_controllers = [Section_Controller3D(needs_grad=needs_grad) for _ in range(self.controller_num)]
        self.section_controllers = [
            Section_Controller3D(DOFs_section=16, use_mode=1, needs_grad=needs_grad),  # plane body
            Section_Controller3D(DOFs_section=2, use_mode=2, needs_grad=needs_grad),  # left wing
            Section_Controller3D(DOFs_section=2, use_mode=2, needs_grad=needs_grad),  # right wing
        ]

        # Orientation parameters
        self.object_num = 8
        self.obj_centers = ti.field(dtype=self.real, shape=(3 * self.object_num))
        self.obj_scales = ti.field(dtype=self.real, shape=(3 * self.object_num))
        self.obj_offset = ti.field(dtype=self.real, shape=(2 * self.object_num), needs_grad=self.needs_grad)
        self.obj_thetas = ti.field(dtype=self.real, shape=(self.object_num), needs_grad=self.needs_grad)

    # * Reset
    def reset(self):
        # Geometry related fields
        self.phi0 = ti.field(dtype=self.real, shape=(257, 257, 257))
        # (res_x + 1, res_y + 1, res_z + 1)
        self.phi_constant = ti.field(dtype=self.real, shape=tuple(self.super_sample_rate * _ + 1 for _ in self.res))
        self.phi = ti.field(dtype=self.real, shape=tuple(self.super_sample_rate * _ + 1 for _ in self.res), needs_grad=self.needs_grad)
        # (res_x + 1, res_y, res_z), (res_x, res_y + 1, res_z), (res_x, res_y, res_z + 1)
        self.mac_usolid = MacField(self.dim, self.res, None, self.real, self.real, needs_grad=self.needs_grad)
        # (res_x, res_y, res_z)
        self.cell_index = ti.field(dtype=ti.i32, shape=self.res)
        # (res_x, res_y, res_z)
        self.cell_normal = ti.Vector.field(self.dim, dtype=self.real, shape=self.res, needs_grad=self.needs_grad)

        # multi-layer grid support
        self.cell_type = []
        self.mac_alpha = []
        self.mac_types = []
        for i in range(self.n_mg_levels):
            res = tuple(_ // (2**i) for _ in self.res)
            self.cell_type.append(ti.field(dtype=ti.i32, shape=res))
            self.mac_alpha.append(
                MacField(
                    self.dim,
                    res,
                    None,
                    self.real,
                    self.real,
                    needs_grad=self.needs_grad if i == 0 else False,
                )
            )  # only level 0 needs grad
            self.mac_types.append(MacField(self.dim, res, None, ti.i32, ti.i32))

    # * Initialization
    @ti.func
    def query_phi(self, pos, id, phi0):
        """
        Query level set value at position pos (physical coordinate)
        """
        x, y, z = pos[0], pos[1], pos[2]
        min_sdf = 1e12

        # * section controller case: airplane or airfoil
        # for i in ti.static(range(self.controller_num)):
        #     min_sdf = ti.min(
        #         min_sdf,
        #         self.section_controllers[i].get_phi(ti.Vector([x, y, z])),
        #     )

        # * airplane case
        # min_sdf = ti.min(
        #     min_sdf,
        #     self.section_controllers[0].get_phi(ti.Vector([y, x, z])),
        # )  # plane body

        # min_sdf = ti.min(
        #     min_sdf,
        #     self.section_controllers[1].get_phi(ti.Vector([x, y, z])),
        # )  # left wing

        # min_sdf = ti.min(
        #     min_sdf,
        #     self.section_controllers[2].get_phi(ti.Vector([1.0 - x, y, z])),
        # )  # right wing

        # * cylinder sdf
        # min_sdf = ti.sqrt((y - 0.5) * (y - 0.5) + (z - 0.5) * (z - 0.5)) - self.radius[0]

        # * sphere sdf
        # x0, y0, z0 = self.center[0], self.center[1], self.center[2]
        # min_sdf = ti.Vector([x - x0, y - y0, z - z0]).norm() - self.radius[0]

        # * init phi from phi
        # map to offset space
        offset = ti.Vector(
            [
                0.1 * (level_set_utils.sigmoid(self.obj_offset[2 * id]) - 0.5),
                0.1 * (level_set_utils.sigmoid(self.obj_offset[2 * id + 1]) - 0.5),
                0,
            ]
        )
        # map to physical space
        x1_2_c = ti.Vector(
            [
                x - self.obj_centers[3 * id] + offset[0],
                y - self.obj_centers[3 * id + 1] + offset[1],
                z - self.obj_centers[3 * id + 2] + offset[2],
            ]
        )
        # rotation around z
        c_, s_ = ti.cos(-self.obj_thetas[id]), ti.sin(-self.obj_thetas[id])
        xx = x1_2_c[0] * c_ - x1_2_c[1] * s_
        yy = x1_2_c[0] * s_ + x1_2_c[1] * c_
        zz = x1_2_c[2]

        # scale
        x0_2_c = ti.Vector(
            [
                xx / self.obj_scales[3 * id],
                yy / self.obj_scales[3 * id + 1],
                zz / self.obj_scales[3 * id + 2],
            ]
        )

        # map back to phi0 grid index
        shape0 = phi0.shape
        J = ti.Vector([x0_2_c[0] + 0.5, x0_2_c[1] + 0.5, x0_2_c[2] + 0.5]) * (shape0[2] - 1)

        # interpolation (trilinear)
        if 0 <= J[0] < shape0[0] and 0 <= J[1] < shape0[1] and 0 <= J[2] < shape0[2]:
            max_scale = ti.max(
                self.obj_scales[3 * id],
                ti.max(
                    self.obj_scales[3 * id + 1],
                    self.obj_scales[3 * id + 2],
                ),
            )
            min_sdf = ti.min(
                min_sdf,
                level_set_utils.sample_bspline_quintic(phi0, J) * max_scale,  # scale the sdf
                # level_set_utils.sample_bspline(phi0, J) / max_scale,
                # level_set_utils.sample_trilinear(phi0, J) / max_scale,
            )

        return min_sdf

    @ti.kernel
    def init_phi_constant(self, id: int, phi0: ti.template()):
        for I in ti.grouped(self.phi):
            x, y, z = I[0] * self.dx, I[1] * self.dx, I[2] * self.dx

            # super sample
            x = x / self.super_sample_rate
            y = y / self.super_sample_rate
            z = z / self.super_sample_rate

            min_sdf = self.query_phi(ti.Vector([x, y, z]), id, phi0)
            self.phi_constant[I] = ti.min(self.phi_constant[I], min_sdf)

    @ti.kernel
    def init_phi(self, id: int, phi0: ti.template()):
        for I in ti.grouped(self.phi):
            x, y, z = I[0] * self.dx, I[1] * self.dx, I[2] * self.dx

            # super sample
            x = x / self.super_sample_rate
            y = y / self.super_sample_rate
            z = z / self.super_sample_rate

            # min_sdf = 1e12

            # * uniform
            # for id in ti.static(range(self.object_num)):
            #     min_sdf = ti.min(
            #         min_sdf,
            #         self.query_phi(ti.Vector([x, y, z]), id, self.phi0),
            #     )

            # * small city1
            # for id in ti.static(range(7)):
            #     min_sdf = ti.min(
            #         min_sdf,
            #         self.query_phi(ti.Vector([x, y, z]), id, self.phi0),
            #     )self.phi[I]

            # min_sdf = ti.min(min_sdf, self.query_phi(ti.Vector([x, y, z]), 7, self.phi1))
            # min_sdf = ti.min(min_sdf, self.query_phi(ti.Vector([x, y, z]), 8, self.phi2))
            # min_sdf = ti.min(min_sdf, self.query_phi(ti.Vector([x, y, z]), 9, self.phi3))

            # ! WARNING: NO OVERLAP!!!
            min_sdf = self.query_phi(ti.Vector([x, y, z]), id, phi0)
            if min_sdf < 4 * self.dx:
                self.phi[I] = ti.min(self.phi_constant[I], min_sdf)

        for I in ti.grouped(self.cell_index):
            D = self.super_sample_rate
            for i, j, k in ti.ndrange(D + 1, D + 1, D + 1):
                idx = I * D + ti.Vector([i, j, k])
                # ! WARNING: NO OVERLAP!!!
                if self.cell_index[I] == -1 and self.phi[idx] < ti.min(0.0, self.phi_constant[idx]):
                    self.cell_index[I] = id

    @ti.kernel
    def init_cell_normal(self):
        for I in ti.grouped(self.cell_normal):
            D = self.super_sample_rate
            normal = ti.Vector([0.0, 0.0, 0.0])
            for i, j, k in ti.ndrange(D, D, D):
                idx = I * D + ti.Vector([i, j, k])
                phi000, phi001 = self.phi[idx], self.phi[idx + ti.Vector([0, 0, 1])]
                phi010, phi011 = self.phi[idx + ti.Vector([0, 1, 0])], self.phi[idx + ti.Vector([0, 1, 1])]
                phi100, phi101 = self.phi[idx + ti.Vector([1, 0, 0])], self.phi[idx + ti.Vector([1, 0, 1])]
                phi110, phi111 = self.phi[idx + ti.Vector([1, 1, 0])], self.phi[idx + ti.Vector([1, 1, 1])]
                # get grad phi
                dphi_dx = 0.25 * ((phi100 - phi000) + (phi101 - phi001) + (phi110 - phi010) + (phi111 - phi011))
                dphi_dy = 0.25 * ((phi010 - phi000) + (phi011 - phi001) + (phi110 - phi100) + (phi111 - phi101))
                dphi_dz = 0.25 * ((phi001 - phi000) + (phi011 - phi010) + (phi101 - phi100) + (phi111 - phi110))
                grad = ti.Vector([dphi_dx, dphi_dy, dphi_dz])

                normal += grad / (grad.norm() + 1e-6)

            self.cell_normal[I] = normal / (normal.norm() + 1e-6)

    @ti.kernel
    def init_mac_type(self):
        """
        mac_types denotes the type of face.
        1. FLUID: 4 points of the face has one fluid
        2. SOLID: 4 points of the face has one solid
        3. Apply boundary condition
        """

        # horizontal face
        for I in ti.grouped(self.mac_types[0].data[0]):
            flag = False
            I0 = I * self.super_sample_rate
            for j, k in ti.ndrange(self.super_sample_rate + 1, self.super_sample_rate + 1):
                if self.phi[I0[0], I0[1] + j, I0[2] + k] > 0:
                    flag = True
            if flag:
                self.mac_types[0].data[0][I] = level_set_utils.FLUID
            else:
                self.mac_types[0].data[0][I] = level_set_utils.SOLID

            # boundary condition
            if I[0] < 1 and self.mac_types[0].data[0][I] == level_set_utils.FLUID:
                self.mac_types[0].data[0][I] = self.boundary_types[0, 0]
            if I[0] > self.res[0] - 1 and self.mac_types[0].data[0][I] == level_set_utils.FLUID:
                self.mac_types[0].data[0][I] = self.boundary_types[0, 1]

        # vertical face
        for I in ti.grouped(self.mac_types[0].data[1]):
            flag = False
            I0 = I * self.super_sample_rate
            for i, k in ti.ndrange(self.super_sample_rate + 1, self.super_sample_rate + 1):
                if self.phi[I0[0] + i, I0[1], I0[2] + k] > 0:
                    flag = True
            if flag:
                self.mac_types[0].data[1][I] = level_set_utils.FLUID
            else:
                self.mac_types[0].data[1][I] = level_set_utils.SOLID

            # boundary condition
            if I[1] < 1 and self.mac_types[0].data[1][I] == level_set_utils.FLUID:
                self.mac_types[0].data[1][I] = self.boundary_types[1, 0]
            if I[1] > self.res[1] - 1 and self.mac_types[0].data[1][I] == level_set_utils.FLUID:
                self.mac_types[0].data[1][I] = self.boundary_types[1, 1]

        # depth face
        for I in ti.grouped(self.mac_types[0].data[2]):
            flag = False
            I0 = I * self.super_sample_rate
            for i, j in ti.ndrange(self.super_sample_rate + 1, self.super_sample_rate + 1):
                if self.phi[I0[0] + i, I0[1] + j, I0[2]] > 0:
                    flag = True
            if flag:
                self.mac_types[0].data[2][I] = level_set_utils.FLUID
            else:
                self.mac_types[0].data[2][I] = level_set_utils.SOLID
            # boundary condition
            if I[2] < 1 and self.mac_types[0].data[2][I] == level_set_utils.FLUID:
                self.mac_types[0].data[2][I] = self.boundary_types[2, 0]
            if I[2] > self.res[2] - 1 and self.mac_types[0].data[2][I] == level_set_utils.FLUID:
                self.mac_types[0].data[2][I] = self.boundary_types[2, 1]

        for l in ti.static(range(1, self.n_mg_levels)):
            for I in ti.grouped(self.mac_types[l].data[0]):
                type00, type01, type10, type11 = (
                    self.mac_types[l - 1].data[0][I[0] * 2, I[1] * 2, I[2] * 2],
                    self.mac_types[l - 1].data[0][I[0] * 2, I[1] * 2, I[2] * 2 + 1],
                    self.mac_types[l - 1].data[0][I[0] * 2, I[1] * 2 + 1, I[2] * 2],
                    self.mac_types[l - 1].data[0][I[0] * 2, I[1] * 2 + 1, I[2] * 2 + 1],
                )
                if (
                    type00 == level_set_utils.FLUID
                    or type01 == level_set_utils.FLUID
                    or type10 == level_set_utils.FLUID
                    or type11 == level_set_utils.FLUID
                ):
                    self.mac_types[l].data[0][I] = level_set_utils.FLUID
                elif (
                    type00 == level_set_utils.SOLID
                    or type01 == level_set_utils.SOLID
                    or type10 == level_set_utils.SOLID
                    or type11 == level_set_utils.SOLID
                ):
                    self.mac_types[l].data[0][I] = level_set_utils.SOLID
                else:
                    self.mac_types[l].data[0][I] = level_set_utils.AIR

            for I in ti.grouped(self.mac_types[l].data[1]):
                type00, type01, type10, type11 = (
                    self.mac_types[l - 1].data[1][I[0] * 2, I[1] * 2, I[2] * 2],
                    self.mac_types[l - 1].data[1][I[0] * 2 + 1, I[1] * 2, I[2] * 2],
                    self.mac_types[l - 1].data[1][I[0] * 2, I[1] * 2, I[2] * 2 + 1],
                    self.mac_types[l - 1].data[1][I[0] * 2 + 1, I[1] * 2, I[2] * 2 + 1],
                )
                if (
                    type00 == level_set_utils.FLUID
                    or type01 == level_set_utils.FLUID
                    or type10 == level_set_utils.FLUID
                    or type11 == level_set_utils.FLUID
                ):
                    self.mac_types[l].data[1][I] = level_set_utils.FLUID
                elif (
                    type00 == level_set_utils.SOLID
                    or type01 == level_set_utils.SOLID
                    or type10 == level_set_utils.SOLID
                    or type11 == level_set_utils.SOLID
                ):
                    self.mac_types[l].data[1][I] = level_set_utils.SOLID
                else:
                    self.mac_types[l].data[1][I] = level_set_utils.AIR

            for I in ti.grouped(self.mac_types[l].data[2]):
                type00, type01, type10, type11 = (
                    self.mac_types[l - 1].data[2][I[0] * 2, I[1] * 2, I[2] * 2],
                    self.mac_types[l - 1].data[2][I[0] * 2 + 1, I[1] * 2, I[2] * 2],
                    self.mac_types[l - 1].data[2][I[0] * 2, I[1] * 2 + 1, I[2] * 2],
                    self.mac_types[l - 1].data[2][I[0] * 2 + 1, I[1] * 2 + 1, I[2] * 2],
                )
                if (
                    type00 == level_set_utils.FLUID
                    or type01 == level_set_utils.FLUID
                    or type10 == level_set_utils.FLUID
                    or type11 == level_set_utils.FLUID
                ):
                    self.mac_types[l].data[2][I] = level_set_utils.FLUID
                elif (
                    type00 == level_set_utils.SOLID
                    or type01 == level_set_utils.SOLID
                    or type10 == level_set_utils.SOLID
                    or type11 == level_set_utils.SOLID
                ):
                    self.mac_types[l].data[2][I] = level_set_utils.SOLID
                else:
                    self.mac_types[l].data[2][I] = level_set_utils.AIR

    @ti.kernel
    def init_mac_alpha(self):
        """
        mac_alpha denotes the fluid permeability of the edge.
        mac_alpha = 1 - solid coverage
        """
        for I in ti.grouped(self.mac_alpha[0].data[0]):
            if self.mac_types[0].data[0][I] == level_set_utils.SOLID:
                self.mac_alpha[0].data[0][I] = 0
            else:
                I0 = I * self.super_sample_rate
                cell_coverage = 0.0
                for j, k in ti.static(ti.ndrange(self.super_sample_rate, self.super_sample_rate)):
                    phi00, phi01, phi10, phi11 = (
                        self.phi[I0[0], I0[1] + j, I0[2] + k],
                        self.phi[I0[0], I0[1] + j, I0[2] + k + 1],
                        self.phi[I0[0], I0[1] + j + 1, I0[2] + k],
                        self.phi[I0[0], I0[1] + j + 1, I0[2] + k + 1],
                    )
                    cell_coverage += level_set_utils.estimate_cell_coverage(phi00, phi01, phi10, phi11)
                self.mac_alpha[0].data[0][I] = 1.0 - cell_coverage / self.super_sample_rate**2

        for I in ti.grouped(self.mac_alpha[0].data[1]):
            if self.mac_types[0].data[1][I] == level_set_utils.SOLID:
                self.mac_alpha[0].data[1][I] = 0
            else:
                I0 = I * self.super_sample_rate
                cell_coverage = 0.0
                for i, k in ti.static(ti.ndrange(self.super_sample_rate, self.super_sample_rate)):
                    phi00, phi01, phi10, phi11 = (
                        self.phi[I0[0] + i, I0[1], I0[2] + k],
                        self.phi[I0[0] + i + 1, I0[1], I0[2] + k],
                        self.phi[I0[0] + i, I0[1], I0[2] + k + 1],
                        self.phi[I0[0] + i + 1, I0[1], I0[2] + k + 1],
                    )
                    cell_coverage += level_set_utils.estimate_cell_coverage(phi00, phi01, phi10, phi11)
                self.mac_alpha[0].data[1][I] = 1.0 - cell_coverage / self.super_sample_rate**2

        for I in ti.grouped(self.mac_alpha[0].data[2]):
            if self.mac_types[0].data[2][I] == level_set_utils.SOLID:
                self.mac_alpha[0].data[2][I] = 0
            else:
                I0 = I * self.super_sample_rate
                cell_coverage = 0.0
                for i, j in ti.static(ti.ndrange(self.super_sample_rate, self.super_sample_rate)):
                    phi00, phi01, phi10, phi11 = (
                        self.phi[I0[0] + i, I0[1] + j, I0[2]],
                        self.phi[I0[0] + i, I0[1] + j + 1, I0[2]],
                        self.phi[I0[0] + i + 1, I0[1] + j, I0[2]],
                        self.phi[I0[0] + i + 1, I0[1] + j + 1, I0[2]],
                    )
                    cell_coverage += level_set_utils.estimate_cell_coverage(phi00, phi01, phi10, phi11)
                self.mac_alpha[0].data[2][I] = 1.0 - cell_coverage / self.super_sample_rate**2

        for l in ti.static(range(1, self.n_mg_levels)):
            for I in ti.grouped(self.mac_alpha[l].data[0]):
                alpha00, alpha01, alpha10, alpha11 = (
                    self.mac_alpha[l - 1].data[0][I[0] * 2, I[1] * 2, I[2] * 2],
                    self.mac_alpha[l - 1].data[0][I[0] * 2, I[1] * 2, I[2] * 2 + 1],
                    self.mac_alpha[l - 1].data[0][I[0] * 2, I[1] * 2 + 1, I[2] * 2],
                    self.mac_alpha[l - 1].data[0][I[0] * 2, I[1] * 2 + 1, I[2] * 2 + 1],
                )
                self.mac_alpha[l].data[0][I] = 0.25 * (alpha00 + alpha01 + alpha10 + alpha11)

            for I in ti.grouped(self.mac_alpha[l].data[1]):
                alpha00, alpha01, alpha10, alpha11 = (
                    self.mac_alpha[l - 1].data[1][I[0] * 2, I[1] * 2, I[2] * 2],
                    self.mac_alpha[l - 1].data[1][I[0] * 2 + 1, I[1] * 2, I[2] * 2],
                    self.mac_alpha[l - 1].data[1][I[0] * 2, I[1] * 2, I[2] * 2 + 1],
                    self.mac_alpha[l - 1].data[1][I[0] * 2 + 1, I[1] * 2, I[2] * 2 + 1],
                )
                self.mac_alpha[l].data[1][I] = 0.25 * (alpha00 + alpha01 + alpha10 + alpha11)

            for I in ti.grouped(self.mac_alpha[l].data[2]):
                alpha00, alpha01, alpha10, alpha11 = (
                    self.mac_alpha[l - 1].data[2][I[0] * 2, I[1] * 2, I[2] * 2],
                    self.mac_alpha[l - 1].data[2][I[0] * 2 + 1, I[1] * 2, I[2] * 2],
                    self.mac_alpha[l - 1].data[2][I[0] * 2, I[1] * 2 + 1, I[2] * 2],
                    self.mac_alpha[l - 1].data[2][I[0] * 2 + 1, I[1] * 2 + 1, I[2] * 2],
                )
                self.mac_alpha[l].data[2][I] = 0.25 * (alpha00 + alpha01 + alpha10 + alpha11)

    @ti.kernel
    def init_cell_type(self):
        """
        cell_type denotes the type of the cell.
        1. FLUID: 6 mac faces has one fluid
        2. SOLID: 6 mac faces has one solid
        3. AIR: no air cell now
        """
        for l in ti.static(range(0, self.n_mg_levels)):
            for i, j, k in self.cell_type[l]:
                if (
                    self.mac_types[l].data[0][i, j, k] == level_set_utils.FLUID
                    or self.mac_types[l].data[0][i + 1, j, k] == level_set_utils.FLUID
                    or self.mac_types[l].data[1][i, j, k] == level_set_utils.FLUID
                    or self.mac_types[l].data[1][i, j + 1, k] == level_set_utils.FLUID
                    or self.mac_types[l].data[2][i, j, k] == level_set_utils.FLUID
                    or self.mac_types[l].data[2][i, j, k + 1] == level_set_utils.FLUID
                ) and (
                    self.mac_alpha[l].data[0][i, j, k] > 0
                    or self.mac_alpha[l].data[0][i + 1, j, k] > 0
                    or self.mac_alpha[l].data[1][i, j, k] > 0
                    or self.mac_alpha[l].data[1][i, j + 1, k] > 0
                    or self.mac_alpha[l].data[2][i, j, k] > 0
                    or self.mac_alpha[l].data[2][i, j, k + 1] > 0
                ):
                    self.cell_type[l][i, j, k] = level_set_utils.FLUID

                else:
                    self.cell_type[l][i, j, k] = level_set_utils.SOLID

    @ti.kernel
    def init_mac_usolid(self):
        """
        mac_usolid denotes the velocity of the solid boundary.
        mac_usolid = 0
        """
        for I in ti.grouped(self.mac_usolid.data[0]):
            if I[0] < 1 and self.boundary_types[0, 0] == level_set_utils.SOLID:
                self.mac_usolid.data[0][I] = 0
            elif I[0] > self.res[0] - 1 and self.boundary_types[0, 1] == level_set_utils.SOLID:
                self.mac_usolid.data[0][I] = 0
            else:
                self.mac_usolid.data[0][I] = 0

        for I in ti.grouped(self.mac_usolid.data[1]):
            if I[1] < 1 and self.boundary_types[1, 0] == level_set_utils.SOLID:
                self.mac_usolid.data[1][I] = 0.2  # TODO: need to be changed
            elif I[1] > self.res[1] - 1 and self.boundary_types[1, 1] == level_set_utils.SOLID:
                self.mac_usolid.data[1][I] = 0
            else:
                self.mac_usolid.data[1][I] = 0

        for I in ti.grouped(self.mac_usolid.data[2]):
            if I[2] < 1 and self.boundary_types[2, 0] == level_set_utils.SOLID:
                self.mac_usolid.data[2][I] = 0
            elif I[2] > self.res[2] - 1 and self.boundary_types[2, 1] == level_set_utils.SOLID:
                self.mac_usolid.data[2][I] = 0
            else:
                self.mac_usolid.data[2][I] = 0

    ############################
    ############################

    def init_control_params(self, params_list):

        # sphere parameters
        self.radius.from_numpy(np.array([self.dx * 10]).astype(np.float32))
        self.center.from_numpy(np.array([1.0, 1.0, 0.4]).astype(np.float32))

        # section controller
        # for i in range(self.controller_num):
        #     self.section_controllers[i].init_weights()

        self.section_controllers[0].init_weights(0.1, 1.00)
        self.section_controllers[1].init_weights(0.5, 0.95)
        self.section_controllers[2].init_weights(0.5, 0.95)

        # orientation parameters
        self.obj_offset.fill(0.0)

        # * constant theta for all objects
        self.obj_thetas.fill(params_list[0])
        # * random theta for all objects
        # random_seed = int(params_list[0])
        # np.random.seed(random_seed)
        # for i in range(self.object_num):
        #     self.obj_thetas[i] = np.random.uniform(-np.pi, np.pi)
        # * load params
        # self.obj_thetas.from_numpy(params_list[0])

        # ? debug: city2
        # self.path_list = [
        #     # 00
        #     "dataset/building11.npy",
        #     "dataset/building6.npy",
        #     "dataset/building2.npy",
        #     "dataset/building3.npy",
        #     # 10
        #     "dataset/building12.npy",
        #     "dataset/building7.npy",
        #     # 01
        #     "dataset/building13.npy",
        #     # 11
        #     "dataset/building8.npy",
        #     "dataset/building4.npy",
        #     "dataset/building1.npy",
        # ]

        # # fmt: off
        # self.obj_centers.from_numpy(
        #     np.array(
        #         [
        #             # * 00
        #             0.6, 0.4, 0.19, # b11
        #             1.0, 0.4, 0.19,
        #             1.4, 0.4, 0.19,
        #             0.4, 0.8, 0.19,
        #             0.8, 0.8, 0.19,
        #             1.2, 0.8, 0.19,
        #             1.6, 0.8, 0.19,
        #             1.5, 1.5, 0.29, # b6
        #             0.3, 1.7, 0.34, # b2
        #             0.7, 1.3, 0.39, # b3
        #             # * 10
        #             2.0, 0.4, 0.19, # b12
        #             2.5, 0.4, 0.19,
        #             3.0, 0.4, 0.19,
        #             3.5, 0.4, 0.19,
        #             2.2, 0.8, 0.19,
        #             2.7, 0.8, 0.19,
        #             3.2, 0.8, 0.19,
        #             3.5, 1.2, 0.19,
        #             3.2, 1.6, 0.19,
        #             2.4, 1.5, 0.34, # b7
        #             # * 01
        #             0.4, 2.4, 0.19, # b13
        #             0.8, 2.4, 0.19,
        #             1.2, 2.4, 0.19,
        #             1.6, 2.4, 0.19,
        #             0.6, 2.8, 0.19,
        #             1.0, 2.8, 0.19,
        #             1.4, 2.8, 0.19,
        #             0.4, 3.2, 0.19,
        #             0.8, 3.2, 0.19,
        #             1.2, 3.2, 0.19,
        #             1.6, 3.2, 0.19,
        #             0.6, 3.6, 0.19,
        #             1.0, 3.6, 0.19,
        #             1.4, 3.6, 0.19,
        #             # * 11
        #             2.2, 3.6, 0.19, # b8
        #             2.7, 3.6, 0.19,
        #             3.2, 3.6, 0.19,
        #             3.7, 3.6, 0.19,
        #             2.4, 3.2, 0.19,
        #             2.9, 3.2, 0.19,
        #             3.4, 3.2, 0.19,
        #             3.7, 2.8, 0.19,
        #             3.4, 2.4, 0.19,
        #             2.8, 2.6, 0.39, # b4
        #             2.2, 2.2, 0.39, # b1
        #         ]
        #     ).astype(np.float32)
        # )
        # self.obj_scales.from_numpy(
        #     np.array(
        #         [
        #             # * 00
        #             0.4, 0.4, 0.4, # b11
        #             0.4, 0.4, 0.4,
        #             0.4, 0.4, 0.4,
        #             0.4, 0.4, 0.4,
        #             0.4, 0.4, 0.4,
        #             0.4, 0.4, 0.4,
        #             0.4, 0.4, 0.4,
        #             0.6, 0.6, 0.6, # b6
        #             0.9, 0.9, 0.7, # b2
        #             0.9, 0.9, 0.8, # b3
        #             # * 10
        #             0.6, 0.6, 0.4, # b12
        #             0.6, 0.6, 0.4,
        #             0.6, 0.6, 0.4,
        #             0.6, 0.6, 0.4,
        #             0.6, 0.6, 0.4,
        #             0.6, 0.6, 0.4,
        #             0.6, 0.6, 0.4,
        #             0.6, 0.6, 0.4,
        #             0.6, 0.6, 0.4,
        #             0.7, 0.7, 0.7, # b7
        #             # * 01
        #             0.4, 0.4, 0.4, # b13
        #             0.4, 0.4, 0.4,
        #             0.4, 0.4, 0.4,
        #             0.4, 0.4, 0.4,
        #             0.4, 0.4, 0.4,
        #             0.4, 0.4, 0.4,
        #             0.4, 0.4, 0.4,
        #             0.4, 0.4, 0.4,
        #             0.4, 0.4, 0.4,
        #             0.4, 0.4, 0.4,
        #             0.4, 0.4, 0.4,
        #             0.4, 0.4, 0.4,
        #             0.4, 0.4, 0.4,
        #             0.4, 0.4, 0.4,
        #             # * 11
        #             0.7, 0.7, 0.4, # b8
        #             0.7, 0.7, 0.4,
        #             0.7, 0.7, 0.4,
        #             0.7, 0.7, 0.4,
        #             0.7, 0.7, 0.4,
        #             0.7, 0.7, 0.4,
        #             0.7, 0.7, 0.4,
        #             0.7, 0.7, 0.4,
        #             0.7, 0.7, 0.4,
        #             0.7, 0.7, 0.8, # b4
        #             1.0, 1.0, 0.8, # b1
        #         ]
        #     ).astype(np.float32)
        # )
        # # fmt: on

        # ? debug: city3
        # self.path_list = [
        #     "dataset/constant2.npy",
        #     "dataset/building11.npy",
        # ]
        # # fmt: off
        # self.obj_centers.from_numpy(
        #     np.array(
        #         [
        #             1.0, 1.0, 0.3, # c2
        #             0.5, 0.6, 0.14, # b11
        #             1.5, 0.6, 0.14,
        #             0.4, 0.9, 0.14,
        #             1.6, 0.9, 0.14,
        #             0.3, 1.2, 0.14,
        #             1.7, 1.2, 0.14,
        #         ]
        #     ).astype(np.float32)
        # )
        # self.obj_scales.from_numpy(
        #     np.array(
        #         [
        #             2.5, 2.0, 0.6, # c2
        #             0.3, 0.3, 0.3, # b11
        #             0.3, 0.3, 0.3,
        #             0.3, 0.3, 0.3,
        #             0.3, 0.3, 0.3,
        #             0.3, 0.3, 0.3,
        #             0.3, 0.3, 0.3,
        #         ]
        #     ).astype(np.float32)
        # )
        # # fmt: on
        # self.obj_thetas[0] = 1.57  # constant2

        # ? debug: city5
        # self.path_list = [
        #     "dataset/building8.npy",
        #     "dataset/building16.npy",
        #     "dataset/building18.npy",
        # ]
        # # fmt: off
        # self.obj_centers.from_numpy(
        #     np.array(
        #         [
        #             0.50, 1.90, 0.09, # b8
        #             0.35, 1.70, 0.09,
        #             0.30, 1.45, 0.09,
        #             0.32, 1.20, 0.09,
        #             0.40, 0.95, 0.09,
        #             0.65, 0.60, 0.14, # b16
        #             0.78, 1.39, 0.70, # b18
        #         ]
        #     ).astype(np.float32)
        # )
        # self.obj_scales.from_numpy(
        #     np.array(
        #         [
        #             0.40, 0.40, 0.20,
        #             0.40, 0.40, 0.20,
        #             0.40, 0.40, 0.20,
        #             0.40, 0.40, 0.20,
        #             0.40, 0.40, 0.20,
        #             0.30, 0.30, 0.30,
        #             0.18, 0.18, 0.18,
        #         ]
        #     ).astype(np.float32)
        # )
        # # fmt: on
        # # constant setting for building16 and building17

        # self.obj_thetas[5] = 1.0  # building16
        # self.obj_thetas[6] = 1.0  # building18

        # ? debug: city6
        self.path_list = [
            "dataset/building8.npy",
            "dataset/building16.npy",
            "dataset/building18.npy",
        ]

        # fmt: off
        self.obj_centers.from_numpy(
            np.array(
                [
                    0.83, 1.90, 0.09, # b8
                    0.73, 1.60, 0.09,
                    0.62, 1.30, 0.09,
                    0.35, 1.15, 0.09,
                    0.28, 1.50, 0.09,
                    0.24, 1.80, 0.09,
                    0.75, 0.40, 0.19, # b16
                    0.25, 0.50, 0.14, # b18
                ]
            ).astype(np.float32)
        )
        self.obj_scales.from_numpy(
            np.array(
                [
                    0.40, 0.40, 0.20,
                    0.40, 0.40, 0.20,
                    0.40, 0.40, 0.20,
                    0.40, 0.40, 0.20,
                    0.40, 0.40, 0.20,
                    0.40, 0.40, 0.20,
                    0.40, 0.40, 0.40,
                    0.30, 0.30, 0.30,                    
                ]
            ).astype(np.float32)
        )
        # fmt: on

        self.obj_thetas[6] = 0.5  # building13
        self.obj_thetas[7] = -1.0  # building18

        # ? debug: city7
        # self.path_list = [
        #     "dataset/building1.npy",
        #     "dataset/building2.npy",
        #     "dataset/building3.npy",
        #     "dataset/building4.npy",
        #     "dataset/building5.npy",
        #     "dataset/building6.npy",
        #     "dataset/building7.npy",
        #     "dataset/building8.npy",
        #     "dataset/building9.npy",
        #     "dataset/building11.npy",
        #     "dataset/building13.npy",
        #     "dataset/building14.npy",
        #     "dataset/building15.npy",
        # ]
        # # fmt: off
        # self.obj_centers.from_numpy(
        #     np.array(
        #         [
        #             1.60, 2.50, 0.49, # b1
        #             1.05, 2.85, 0.44, # b2
        #             1.46, 3.50, 0.49, # b3
        #             2.60, 2.50, 0.39, # b4
        #             2.60, 3.40, 0.49, # b5
        #             2.55, 1.55, 0.34, # b6
        #             3.50, 2.50, 0.39, # b7
        #             3.40, 3.50, 0.29, # b8
        #             3.65, 3.65, 0.44,
        #             3.70, 3.30, 0.39,
        #             0.60, 3.50, 0.49, # b9
        #             2.30, 0.50, 0.19, # b11
        #             2.80, 0.80, 0.19,
        #             3.25, 1.00, 0.19,
        #             2.30, 1.00, 0.19,
        #             3.25, 0.50, 0.19,
        #             3.25, 1.50, 0.19,
        #             3.70, 1.20, 0.19,
        #             3.70, 0.70, 0.19,
        #             3.70, 1.70, 0.19,
        #             0.50, 0.50, 0.19, # b13
        #             0.90, 0.70, 0.19,
        #             1.30, 0.50, 0.19,
        #             1.70, 0.70, 0.19,
        #             1.70, 1.30, 0.19,
        #             1.30, 1.10, 0.19,
        #             0.90, 1.30, 0.19,
        #             0.50, 1.10, 0.19,
        #             1.30, 1.70, 0.19,
        #             0.50, 1.70, 0.19,
        #             0.50, 1.10, 0.19,
        #             0.65, 2.40, 0.19, # b14
        #             0.60, 2.80, 0.19, # b15
        #         ]
        #     ).astype(np.float32)
        # )
        # self.obj_scales.from_numpy(
        #     np.array(
        #         [
        #             1.00, 1.00, 1.00,
        #             0.90, 0.90, 0.90,
        #             1.40, 1.40, 1.00,
        #             0.80, 0.80, 0.80,
        #             1.00, 1.00, 1.00,
        #             0.70, 0.70, 0.70,
        #             0.80, 0.80, 0.80,
        #             0.60, 0.60, 0.60,
        #             0.90, 0.90, 0.90,
        #             0.80, 0.80, 0.80,
        #             1.00, 1.00, 1.00,
        #             0.40, 0.40, 0.40,
        #             0.40, 0.40, 0.40,
        #             0.40, 0.40, 0.40,
        #             0.40, 0.40, 0.40,
        #             0.40, 0.40, 0.40,
        #             0.40, 0.40, 0.40,
        #             0.40, 0.40, 0.40,
        #             0.40, 0.40, 0.40,
        #             0.40, 0.40, 0.40,
        #             0.40, 0.40, 0.40,
        #             0.40, 0.40, 0.40,
        #             0.40, 0.40, 0.40,
        #             0.40, 0.40, 0.40,
        #             0.40, 0.40, 0.40,
        #             0.40, 0.40, 0.40,
        #             0.40, 0.40, 0.40,
        #             0.40, 0.40, 0.40,
        #             0.40, 0.40, 0.40,
        #             0.40, 0.40, 0.40,
        #             0.40, 0.40, 0.40,
        #             0.80, 0.80, 0.80,
        #             1.20, 1.20, 1.00,
        #         ]
        #     ).astype(np.float32)
        # )
        # # fmt: on

    # * Main function
    def init_levelset(self):
        # phi init
        # NOTE: phi cannot be overlayed due to the autograd limitation
        # for i in ti.static(range(self.controller_num)):
        #     self.section_controllers[i].clamp_weights()
        #     self.section_controllers[i].calculate_volume(self.section_controllers[i].volume)
        self.phi.fill(1e12)
        self.phi_constant.fill(1e12)
        self.cell_index.fill(-1)  # empty cell
        # self.init_phi()

        # ? debug: city2
        # self.load_levelset(self.phi0, self.path_list[0])
        # for i in range(7):
        #     self.init_phi(i, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[1])
        # self.init_phi(7, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[2])
        # self.init_phi(8, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[3])
        # self.init_phi(9, self.phi0)

        # self.load_levelset(self.phi0, self.path_list[4])
        # for i in range(9):
        #     self.init_phi(10 + i, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[5])
        # self.init_phi(19, self.phi0)

        # self.load_levelset(self.phi0, self.path_list[6])
        # for i in range(14):
        #     self.init_phi(20 + i, self.phi0)

        # self.load_levelset(self.phi0, self.path_list[7])
        # for i in range(9):
        #     self.init_phi(34 + i, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[8])
        # self.init_phi(43, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[9])
        # self.init_phi(44, self.phi0)

        # ? debug: city3
        # self.load_levelset(self.phi0, self.path_list[0])
        # self.init_phi(0, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[1])
        # for i in range(1, 7):
        #     self.init_phi(i, self.phi0)

        # ? debug: city5
        # # constant background
        # self.load_levelset(self.phi_constant, "dataset/city5.npy")
        # taichi_utils.copy_to(self.phi_constant, self.phi)

        # # building overlay
        # self.load_levelset(self.phi0, self.path_list[0])
        # for i in range(0, 5):
        #     self.init_phi(i, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[1])
        # self.init_phi(5, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[2])
        # self.init_phi(6, self.phi0)

        # ? debug: city6
        # constant background
        self.load_levelset(self.phi_constant, "dataset/city6.npy")
        taichi_utils.copy_to(self.phi_constant, self.phi)

        # building overlay
        self.load_levelset(self.phi0, self.path_list[0])
        for i in range(0, 6):
            self.init_phi(i, self.phi0)
        self.load_levelset(self.phi0, self.path_list[1])
        self.init_phi(6, self.phi0)
        self.load_levelset(self.phi0, self.path_list[2])
        self.init_phi(7, self.phi0)

        # ? debug: city7
        # # constant background
        # self.load_levelset(self.phi_constant, "dataset/city7.npy")
        # taichi_utils.copy_to(self.phi_constant, self.phi)

        # # building overlay
        # self.load_levelset(self.phi0, self.path_list[0])
        # self.init_phi(0, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[1])
        # self.init_phi(1, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[2])
        # self.init_phi(2, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[3])
        # self.init_phi(3, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[4])
        # self.init_phi(4, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[5])
        # self.init_phi(5, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[6])
        # self.init_phi(6, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[7])
        # for i in range(3):
        #     self.init_phi(7 + i, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[8])
        # self.init_phi(10, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[9])
        # for i in range(9):
        #     self.init_phi(11 + i, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[10])
        # for i in range(11):
        #     self.init_phi(20 + i, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[11])
        # self.init_phi(31, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[12])
        # self.init_phi(32, self.phi0)

        # cell normal inti: phi -> cell_normal
        self.init_cell_normal()

        # mac type init: phi -> mac_type
        self.init_mac_type()

        # mac_alpha init: phi -> mac_alpha
        self.init_mac_alpha()

        # cell type init: mac_type -> cell_type
        self.init_cell_type()

        # mac_usolid init
        self.init_mac_usolid()

    def init_levelset_grad(self):
        # mac_alpha.grad -> phi.grad
        self.init_mac_alpha.grad()

        # cell normal.grad -> phi.grad
        self.init_cell_normal.grad()

        # phi.grad -> controller.grad
        # self.init_phi.grad()
        # for i in ti.static(range(self.controller_num)):
        #     self.section_controllers[i].calculate_volume.grad(self.section_controllers[i].volume)

        # ? debug: city2
        # self.load_levelset(self.phi0, self.path_list[9])
        # self.init_phi.grad(44, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[8])
        # self.init_phi.grad(43, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[7])
        # for i in reversed(range(9)):
        #     self.init_phi.grad(34 + i, self.phi0)

        # self.load_levelset(self.phi0, self.path_list[6])
        # for i in reversed(range(14)):
        #     self.init_phi.grad(20 + i, self.phi0)

        # self.load_levelset(self.phi0, self.path_list[5])
        # self.init_phi.grad(19, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[4])
        # for i in reversed(range(9)):
        #     self.init_phi.grad(10 + i, self.phi0)

        # self.load_levelset(self.phi0, self.path_list[3])
        # self.init_phi.grad(9, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[2])
        # self.init_phi.grad(8, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[1])
        # self.init_phi.grad(7, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[0])
        # for i in reversed(range(7)):
        #     self.init_phi.grad(i, self.phi0)

        # ? city3
        # # self.load_levelset(self.phi0, self.path_list[0])
        # # self.init_phi.grad(0, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[1])
        # for i in reversed(range(1, 7)):
        #     self.init_phi.grad(i, self.phi0)

        # ? city5
        # self.load_levelset(self.phi0, self.path_list[2])
        # self.init_phi.grad(6, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[1])
        # self.init_phi.grad(5, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[0])
        # for i in reversed(range(0, 5)):
        #     self.init_phi.grad(i, self.phi0)

        # ? city6
        # building overlay
        self.load_levelset(self.phi0, self.path_list[2])
        self.init_phi.grad(7, self.phi0)
        self.load_levelset(self.phi0, self.path_list[1])
        self.init_phi.grad(6, self.phi0)
        self.load_levelset(self.phi0, self.path_list[0])
        for i in reversed(range(0, 6)):
            self.init_phi.grad(i, self.phi0)

        # ? debug
        # self.load_levelset(self.phi0, self.path_list[0])
        # self.init_phi.grad(0, self.phi0)

        # ? city7
        # self.load_levelset(self.phi0, self.path_list[12])
        # self.init_phi.grad(32, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[11])
        # self.init_phi.grad(31, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[10])
        # for i in reversed(range(11)):
        #     self.init_phi.grad(20 + i, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[9])
        # for i in reversed(range(9)):
        #     self.init_phi.grad(11 + i, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[8])
        # self.init_phi.grad(10, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[7])
        # for i in reversed(range(3)):
        #     self.init_phi.grad(7 + i, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[6])
        # self.init_phi.grad(6, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[5])
        # self.init_phi.grad(5, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[4])
        # self.init_phi.grad(4, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[3])
        # self.init_phi.grad(3, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[2])
        # self.init_phi.grad(2, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[1])
        # self.init_phi.grad(1, self.phi0)
        # self.load_levelset(self.phi0, self.path_list[0])
        # self.init_phi.grad(0, self.phi0)

    # * Gradient
    def clear_grad(self):
        for d in ti.static(range(self.dim)):
            self.mac_alpha[0].data[d].grad.fill(0)
            self.mac_usolid.data[d].grad.fill(0)
        self.phi.grad.fill(0)
        self.cell_normal.grad.fill(0)

        # Sphere parameters
        self.radius.grad.fill(0)

        # Polar controller
        for i in ti.static(range(self.controller_num)):
            self.section_controllers[i].clear_grad()

        # Orientation parameters
        self.obj_offset.grad.fill(0)
        self.obj_thetas.grad.fill(0)

    def get_shape(self):
        # return [self.radius.shape]
        # return sum([self.section_controllers[i].get_shape() for i in range(self.controller_num)], [])
        # return [self.obj_thetas.shape, self.obj_offset.shape]
        return [self.obj_thetas.shape]

    def get_parameter(self):
        # return [self.radius]
        # return sum([self.section_controllers[i].get_parameter() for i in range(self.controller_num)], [])
        # return [self.obj_thetas, self.obj_offset]
        return [self.obj_thetas]

    # * load and save control parameters
    def load_levelset(self, phi, levelset_path):
        levelset = np.load(levelset_path)
        phi.from_numpy(levelset)
        print("Level set loaded from ", levelset_path)

    def load_ckpts(self, ckpt_path):
        ckpt = np.load(ckpt_path)
        self.radius.from_numpy(ckpt["radius"])
        self.center.from_numpy(ckpt["center"])
        self.obj_thetas.from_numpy(ckpt["obj_thetas"])
        self.obj_offset.from_numpy(ckpt["obj_offset"])
        print("Neural level set loaded from ", ckpt_path)
        # for i in range(self.controller_num):
        #     self.section_controllers[i].load_ckpt(ckpt_path.replace(".npz", f"_{i}.npz"))

    def save_ckpts(self, ckpt_path):
        ckpt = {
            "radius": self.radius.to_numpy(),
            "center": self.center.to_numpy(),
            "obj_thetas": self.obj_thetas.to_numpy(),
            "obj_offset": self.obj_offset.to_numpy(),
        }
        np.savez(ckpt_path, **ckpt)
        print("Neural level set saved to ", ckpt_path)
        # for i in range(self.controller_num):
        #     self.section_controllers[i].save_ckpt(ckpt_path.replace(".npz", f"_{i}.npz"))

    def save_levelset(self, base_dir, idx=0):
        # write phi
        write_grid_vtk(
            [self.phi.shape[0], self.phi.shape[1], self.phi.shape[2]],
            self.dx,
            {
                "phi": self.phi,
            },
            base_dir + "/phi_" + str(idx),
        )

        # write cell_type
        # write_grid_vtk(
        #     self.res,
        #     self.dx,
        #     {
        #         "cell_type0": self.cell_type[0],
        #         "cell_noraml": self.cell_normal,
        #         "cell_index": self.cell_index,
        #     },
        #     base_dir + "/cell_" + str(idx),
        # )

        # write mac_type, mac_alpha, mac_usolid
        # write_mac_grid_vtk(
        #     self.res,
        #     self.dx,
        #     [
        #         {
        #             "mac_alpha": self.mac_alpha[0].data[d],
        #             "mac_type": self.mac_types[0].data[d],
        #             "mac_usolid": self.mac_usolid.data[d],
        #         }
        #         for d in range(3)
        #     ],
        #     [base_dir + f"/_mac{d}_" + str(idx) for d in range(3)],
        # )


@ti.data_oriented
class LevelSet:
    def __init__(self, dim, res, dx, real):
        self.dim = dim
        self.res = res
        self.dx = dx
        self.real = real

        self.valid = ti.field(dtype=ti.i32, shape=res)  # indices to the closest points / reuse as visit sign
        self.valid_vis = ti.field(dtype=ti.i32, shape=res)
        self.phi = ti.field(dtype=real, shape=res)
        self.phiPositive = ti.field(dtype=real, shape=res)
        self.phiNegative = ti.field(dtype=real, shape=res)
        self.phi_temp = ti.field(dtype=real, shape=res)
        self.grad_phi = ti.Vector.field(self.dim, dtype=real, shape=res)
        self.grad_phi_temp = ti.Vector.field(self.dim, dtype=real, shape=res)
        self.grad_grad_phi = ti.field(dtype=real, shape=res)
        self.grad_grad_phi_temp = ti.field(dtype=real, shape=res)
        self.particle_levelset_update = ti.field(dtype=ti.i32, shape=res)

        self.eps = 5 * self.dx  # the "thickness" of the interface, O(∆x) and is smaller than the local feature size

    @ti.func
    def theta(self, phi):  # smoothed step Heaviside function
        theta = ti.cast(0, self.real)
        if phi <= -self.eps:
            theta = 0
        elif phi >= self.eps:
            theta = 1
        else:
            theta = 1 / 2 + phi / (2 * self.eps) + 1 / (2 * np.pi) * ti.sin(np.pi * phi / self.eps)
        return theta

    @ti.func
    def delta(self, phi):  # smoothed regular Dirac delta function
        delta = ti.cast(0, self.real)
        if phi <= -self.eps or phi >= self.eps:
            delta = 0
        else:
            delta = (1 + ti.cos(np.pi * phi / self.eps)) / (2 * self.eps)
        return delta

    @ti.func
    def distance_of_aabb(self, x, x0, x1):
        phi = ti.cast(0, self.real)
        if all(x > x0) and all(x < x1):  # (inside)
            phi = (ti.max(x0 - x, x - x1)).max()
        else:  # (outside)
            # Find the closest point (p,q,r) on the surface of the box
            p = ti.zero(x)
            for k in ti.static(range(self.dim)):
                if x[k] < x0[k]:
                    p[k] = x0[k]
                elif x[k] > x1[k]:
                    p[k] = x1[k]
                else:
                    p[k] = x[k]
            phi = (x - p).norm()

        return phi

    @ti.kernel
    def initialize_with_aabb(self, x0: ti.template(), x1: ti.template()):
        for I in ti.grouped(self.phi):
            self.phi[I] = self.distance_of_aabb((I + 0.5) * self.dx, x0, x1)

    @ti.kernel
    def initialize_with_sphere(self, x0: ti.template(), r: ti.template()):
        for I in ti.grouped(self.phi):
            self.phi[I] = ((I + 0.5) * self.dx - x0).norm() - r

    @ti.kernel
    def target_surface(self):
        for I in ti.grouped(self.phi):
            sign_change = False
            est = ti.cast(1e20, self.real)
            for k in ti.static(range(self.dim)):
                for s in ti.static((-1, 1)):
                    offset = ti.Vector.unit(self.dim, k) * s
                    I1 = I + offset
                    if I1[k] >= 0 and I1[k] < self.res[k] and ti.math.sign(self.phi[I]) != ti.math.sign(self.phi[I1]):
                        theta = self.phi[I] / (self.phi[I] - self.phi[I1])
                        est0 = ti.math.sign(self.phi[I]) * theta * self.dx
                        est = est0 if ti.abs(est0) < ti.abs(est) else est
                        sign_change = True

            if sign_change:
                self.phi_temp[I] = est
                self.valid[I] = 0
                self.valid_vis[I] = 0
            else:
                self.phi_temp[I] = ti.cast(1e20, self.real)  # an upper bound for all possible distances

    @ti.func
    def update_from_neighbor(self, I):
        # solve the Eikonal equation
        nb = ti.Vector.zero(self.real, self.dim)
        for k in ti.static(range(self.dim)):
            o = ti.Vector.unit(self.dim, k)
            if I[k] == 0 or (I[k] < self.res[k] - 1 and ti.abs(self.phi_temp[I + o]) < ti.abs(self.phi_temp[I - o])):
                nb[k] = ti.abs(self.phi_temp[I + o])
            else:
                nb[k] = ti.abs(self.phi_temp[I - o])

        # sort
        for i in ti.static(range(self.dim - 1)):
            for j in ti.static(range(self.dim - 1 - i)):
                if nb[j] > nb[j + 1]:
                    nb[j], nb[j + 1] = nb[j + 1], nb[j]

        # (Try just the closest neighbor)
        d = nb[0] + self.dx
        if d > nb[1]:
            # (Try the two closest neighbors)
            d = (1 / 2) * (nb[0] + nb[1] + ti.sqrt(2 * (self.dx**2) - (nb[1] - nb[0]) ** 2))
            if ti.static(self.dim == 3):
                if d > nb[2]:
                    # (Use all three neighbors)
                    d = (1 / 3) * (
                        nb[0]
                        + nb[1]
                        + nb[2]
                        + ti.sqrt(ti.max(0, (nb[0] + nb[1] + nb[2]) ** 2 - 3 * (nb[0] ** 2 + nb[1] ** 2 + nb[2] ** 2 - self.dx**2)))
                    )

        return d

    @ti.kernel
    def distance_to_markers(self, markers: ti.template(), total_mk: ti.template()):
        # (Initialize the arrays near the input geometry)
        for p in range(total_mk[None]):
            I = (markers[p] / self.dx).cast(int)
            d = (markers[p] - (I + 0.5) * self.dx).norm()
            if I[0] >= 0 and I[1] < self.res[0] and I[1] >= 0 and I[1] < self.res[1] and d < self.phi[I]:
                self.phi[I] = d
                self.valid[I] = p

    @ti.kernel
    def correct_levelset(
        self, particle_x: ti.template(), particle_phi: ti.template(), particle_radius: ti.template(), total_particles: ti.template()
    ):
        for I in ti.grouped(self.phi):
            self.phiPositive[I] = self.phi[I]
            self.phiNegative[I] = self.phi[I]
        for p in range(total_particles[None]):
            _sign = ti.math.sign(particle_phi[p])
            tphi = level_set_utils.sample2D(self.phi, particle_x[p] - 0.5)
            radius = particle_radius[p]
            if _sign * tphi < 0 and ti.abs(tphi) > radius:
                I = (particle_x[p] / self.dx).cast(int)
                for i in range(0, 2):
                    for j in range(0, 2):
                        index = [I[0] + i, I[1] + j]
                        self.particle_levelset_update[index] = 1
                        index_position = [(I[0] + i) * self.dx, (I[1] + j) * self.dx]
                        if _sign > 0:
                            self.phiPositive[index] = ti.max(self.phiPositive[index], radius - (particle_x[p] - index_position).norm())
                        else:
                            self.phiNegative[index] = ti.min(self.phiNegative[index], (particle_x[p] - index_position).norm() - radius)
        for I in ti.grouped(self.phi):
            if ti.abs(self.phiPositive[I]) <= ti.abs(self.phiNegative[I]):
                self.phi[I] = self.phiPositive[I]
            else:
                self.phi[I] = self.phiNegative[I]

    @ti.kernel
    def target_minus(self):
        for I in ti.grouped(self.phi):
            self.phi[I] -= 0.99 * self.dx  # the particle radius r (typically just a little less than the grid cell size dx)

        for I in ti.grouped(self.phi):
            sign_change = False
            for k in ti.static(range(self.dim)):
                for s in ti.static((-1, 1)):
                    offset = ti.Vector.unit(self.dim, k) * s
                    I1 = I + offset
                    if I1[k] >= 0 and I1[k] < self.res[k] and ti.math.sign(self.phi[I]) != ti.math.sign(self.phi[I1]):
                        sign_change = True

            if sign_change and self.phi[I] <= 0:
                self.valid[I] = 0
                self.phi_temp[I] = self.phi[I]
            elif self.phi[I] <= 0:
                self.phi_temp[I] = ti.cast(-1, self.real)
            else:
                self.phi_temp[I] = self.phi[I]
                self.valid[I] = 0

    @ti.kernel
    def target_surface_particle(self):
        for I in ti.grouped(self.valid):
            if self.particle_levelset_update[I] == 0:
                self.phi[I] = ti.cast(1e20, self.real)

    @ti.kernel
    def smoothing(self, phi: ti.template(), phi_temp: ti.template()):
        for I in ti.grouped(phi_temp):
            phi_avg = ti.cast(0, self.real)
            tot = ti.cast(0, int)
            for k in ti.static(range(self.dim)):
                for s in ti.static((-1, 1)):
                    offset = ti.Vector.unit(self.dim, k) * s
                    I1 = I + offset
                    if I1[k] >= 0 and I1[k] < self.res[k]:
                        phi_avg += phi_temp[I1]
                        tot += 1

            phi_avg /= tot
            phi[I] = phi_avg if phi_avg < phi_temp[I] else phi_temp[I]

    def computer_grad_2(self, index_x, index_y):
        bound_x, bound_y = self.res
        partial_x = 0
        partial_y = 0
        if index_x > 0 and index_x < bound_x and index_y > 0 and index_y < bound_y:
            partial_x = (self.phi[index_x + 1, index_y] - self.phi[index_x - 1, index_y]) / (2 * self.dx)
            partial_y = (self.phi[index_x, index_y + 1] - self.phi[index_x, index_y - 1]) / (2 * self.dx)
        return ti.Vector([partial_x, partial_y])

    @ti.kernel
    def reset_grad_phi(self):
        for I in ti.grouped(self.grad_phi):
            index_x, index_y = I

            if index_x > 0 and index_x < self.res[0] - 1 and index_y > 0 and index_y < self.res[1] - 1:
                partial_x = (self.phi[index_x + 1, index_y] - self.phi[index_x - 1, index_y]) / (2 * self.dx)
                partial_y = (self.phi[index_x, index_y + 1] - self.phi[index_x, index_y - 1]) / (2 * self.dx)
                self.grad_phi[I] = ti.Vector([partial_x, partial_y])

        for I in ti.grouped(self.grad_phi):
            index_x, index_y = I

            if index_x == 0:
                self.grad_phi[I] = self.grad_phi[index_x + 1, index_y]
            if index_x == index_x - 1:
                self.grad_phi[I] = self.grad_phi[index_x - 1, index_y]
            if index_y == 0:
                self.grad_phi[I] = self.grad_phi[index_x, index_y + 1]
            if index_y == self.res[1] - 1:
                self.grad_phi[I] = self.grad_phi[index_x, index_y - 1]

    @ti.kernel
    def reset_grad_grad_phi(self):
        for I in ti.grouped(self.grad_phi):
            index_x, index_y = I
            bound_x, bound_y = self.res
            if index_x > 0 and index_x < bound_x and index_y > 0 and index_y < bound_y:
                self.grad_grad_phi[I] = (self.grad_phi[index_x + 1, index_y][1] - self.grad_phi[index_x - 1, index_y][1]) / (2 * self.dx)


# J. Sethian. A fast marching level set method for monotonically ad- vancing fronts. Proc. Natl. Acad. Sci., 93:1591–1595, 1996.
@ti.data_oriented
class FastMarchingLevelSet(LevelSet):
    def __init__(self, dim, res, dx, real):
        super().__init__(dim, res, dx, real)

        self.priority_queue = PriorityQueue(dim, res, real)
        self.surface_grid = ti.Vector.field(dim, dtype=ti.i32, shape=reduce(lambda x, y: x * y, res))
        self.total_sg = ti.field(dtype=ti.i32, shape=())

    @ti.func
    def sg_to_pq(self):
        self.priority_queue.clear()
        cnt = 0
        while cnt < self.total_sg[None]:
            I = self.surface_grid[cnt]
            self.priority_queue.push(self.phi_temp[I], I)
            cnt += 1

    @ti.kernel
    def init_queue(self):
        self.total_sg[None] = 0
        for I in ti.grouped(self.valid):
            if self.valid[I] != -1:
                offset = ti.atomic_add(self.total_sg[None], 1)
                self.surface_grid[offset] = I

        self.sg_to_pq()

    @ti.kernel
    def propagate(self):
        while not self.priority_queue.empty():
            I0 = self.priority_queue.top()
            self.priority_queue.pop()

            for k in ti.static(range(self.dim)):
                for s in ti.static((-1, 1)):
                    offset = ti.Vector.unit(self.dim, k) * s
                    I = I0 + offset
                    if I[k] >= 0 and I[k] < self.res[k] and self.valid[I] == -1:
                        d = self.update_from_neighbor(I)
                        if d < ti.abs(self.phi_temp[I]):
                            self.phi_temp[I] = d * ti.math.sign(self.phi[I0])
                        self.valid[I] = 0
                        self.priority_queue.push(ti.abs(self.phi_temp[I]), I)

    def redistance(self):
        self.valid.fill(-1)
        self.target_surface()
        self.init_queue()
        self.propagate()
        self.phi.copy_from(self.phi_temp)
        self.reset_grad_phi()
        self.reset_grad_grad_phi()

    @ti.kernel
    def markers_propagate(self, markers: ti.template(), total_mk: ti.template()):
        while not self.priority_queue.empty():
            I0 = self.priority_queue.top()
            self.priority_queue.pop()

            for k in ti.static(range(self.dim)):
                for s in ti.static((-1, 1)):
                    offset = ti.Vector.unit(self.dim, k) * s
                    I = I0 + offset
                    if I[k] >= 0 and I[k] < self.res[k] and self.valid[I] == -1:

                        for k1 in ti.static(range(self.dim)):
                            for s1 in ti.static((-1, 1)):
                                o = ti.Vector.unit(self.dim, k1) * s1
                                if I[k1] + s1 >= 0 and I[k1] + s1 < self.res[k1] and self.valid[I + o] != -1:
                                    d = (markers[self.valid[I + o]] - (I + 0.5) * self.dx).norm()
                                    if d < self.phi[I]:
                                        self.phi[I] = d
                                        self.valid[I] = self.valid[I + o]

                        self.priority_queue.push(self.phi[I], I)

    @ti.kernel
    def reradius_particle(
        self, particle_x: ti.template(), particle_phi: ti.template(), particle_radius: ti.template(), total_particles: ti.template()
    ):
        for p in range(total_particles[None]):
            _sign = ti.math.sign(particle_phi[p])
            radius = _sign * level_set_utils.sample2D(self.phi, particle_x[p] - 0.5)
            particle_radius[p] = max(0.1 * self.dx, min(radius, 0.5 * self.dx))

    def build_from_markers(self, markers, total_mk):
        self.phi.fill(1e20)
        self.valid.fill(-1)
        self.distance_to_markers(markers, total_mk)
        self.init_queue()
        self.markers_propagate(markers, total_mk)
        self.valid.fill(-1)
        self.target_minus()
        self.init_queue()
        self.propagate()
        self.smoothing(self.phi, self.phi_temp)
        self.smoothing(self.phi_temp, self.phi)
        self.smoothing(self.phi, self.phi_temp)

    def build_from_particles(self, particle_x, particle_phi, particle_radius, total_particles):
        self.particle_levelset_update.fill(0)
        self.correct_levelset(particle_x, particle_phi, particle_radius, total_particles)

        # reinitialization
        self.valid_vis.fill(-1)
        self.valid.fill(-1)
        self.target_surface()
        self.init_queue()
        self.propagate()
        self.phi.copy_from(self.phi_temp)

        self.correct_levelset(particle_x, particle_phi, particle_radius, total_particles)
        self.reradius_particle(particle_x, particle_phi, particle_radius, total_particles)

        self.reset_grad_phi()


# H. Zhao. A fast sweeping method for Eikonal equations. Math. Comp., 74:603–627, 2005.
@ti.data_oriented
class FastSweepingLevelSet(LevelSet):
    def __init__(self, dim, res, dx, real):
        super().__init__(dim, res, dx, real)

        self.repeat_times = 2

    @ti.func
    def propagate_update(self, I, s):
        if self.valid[I] == -1:
            d = self.update_from_neighbor(I)
            if ti.abs(d) < ti.abs(self.phi_temp[I]):
                self.phi_temp[I] = d * ti.math.sign(self.phi[I])
        return s

    @ti.func
    def markers_propagate_update(self, markers, lI, o, s):
        I, offset = ti.Vector(lI), ti.Vector(o)
        if all(I + offset >= 0) and all(I + offset < self.res):
            d = (markers[self.valid[I + offset]] - (I + 0.5) * self.dx).norm()
            if d < self.phi[I]:
                self.phi[I] = d
                self.valid[I] = self.valid[I + o]
        return s

    @ti.kernel
    def propagate(self):
        if ti.static(self.dim == 2):
            for t in ti.static(range(self.repeat_times)):
                for i in range(self.res[0]):
                    j = 0
                    while j < self.res[1]:
                        j += self.propagate_update([i, j], 1)

                for i in range(self.res[0]):
                    j = self.res[1] - 1
                    while j >= 0:
                        j += self.propagate_update([i, j], -1)

                for j in range(self.res[1]):
                    i = 0
                    while i < self.res[1]:
                        i += self.propagate_update([i, j], 1)

                for j in range(self.res[1]):
                    i = self.res[1] - 1
                    while i >= 0:
                        i += self.propagate_update([i, j], -1)

        if ti.static(self.dim == 3):
            for t in ti.static(range(self.repeat_times)):
                for i, j in ti.ndrange(self.res[0], self.res[1]):
                    k = 0
                    while k < self.res[2]:
                        k += self.propagate_update([i, j, k], 1)

                for i, j in ti.ndrange(self.res[0], self.res[1]):
                    k = self.res[2] - 1
                    while k >= 0:
                        k += self.propagate_update([i, j, k], -1)

                for i, k in ti.ndrange(self.res[0], self.res[2]):
                    j = 0
                    while j < self.res[1]:
                        j += self.propagate_update([i, j, k], 1)

                for i, k in ti.ndrange(self.res[0], self.res[2]):
                    j = self.res[1] - 1
                    while j >= 0:
                        j += self.propagate_update([i, j, k], -1)

                for j, k in ti.ndrange(self.res[1], self.res[2]):
                    i = 0
                    while i < self.res[1]:
                        i += self.propagate_update([i, j, k], 1)

                for j, k in ti.ndrange(self.res[1], self.res[2]):
                    i = self.res[0] - 1
                    while i >= 0:
                        i += self.propagate_update([i, j, k], -1)

    def redistance(self):
        self.valid.fill(-1)
        self.target_surface()
        self.propagate()
        self.phi.copy_from(self.phi_temp)
        self.reset_grad_phi()
        self.reset_grad_grad_phi()

    @ti.kernel
    def markers_propagate(self, markers: ti.template(), total_mk: ti.template()):
        if ti.static(self.dim == 2):
            for t in ti.static(range(self.repeat_times)):
                for i in range(self.res[0]):
                    j = 0
                    while j < self.res[1]:
                        j += self.markers_propagate_update(markers, [i, j], [0, 1], 1)

                for i in range(self.res[0]):
                    j = self.res[1] - 1
                    while j >= 0:
                        j += self.markers_propagate_update(markers, [i, j], [0, -1], -1)

                for j in range(self.res[1]):
                    i = 0
                    while i < self.res[1]:
                        i += self.markers_propagate_update(markers, [i, j], [1, 0], 1)

                for j in range(self.res[1]):
                    i = self.res[1] - 1
                    while i >= 0:
                        i += self.markers_propagate_update(markers, [i, j], [-1, 0], -1)

        if ti.static(self.dim == 3):
            for t in ti.static(range(self.repeat_times)):
                for i, j in ti.ndrange(self.res[0], self.res[1]):
                    k = 0
                    while k < self.res[2]:
                        k += self.markers_propagate_update(markers, [i, j, k], [0, 0, 1], 1)

                for i, j in ti.ndrange(self.res[0], self.res[1]):
                    k = self.res[2] - 1
                    while k >= 0:
                        k += self.markers_propagate_update(markers, [i, j, k], [0, 0, -1], -1)

                for i, k in ti.ndrange(self.res[0], self.res[2]):
                    j = 0
                    while j < self.res[1]:
                        j += self.markers_propagate_update(markers, [i, j, k], [0, 1, 0], 1)

                for i, k in ti.ndrange(self.res[0], self.res[2]):
                    j = self.res[1] - 1
                    while j >= 0:
                        j += self.markers_propagate_update(markers, [i, j, k], [0, -1, 0], -1)

                for j, k in ti.ndrange(self.res[1], self.res[2]):
                    i = 0
                    while i < self.res[1]:
                        i += self.markers_propagate_update(markers, [i, j, k], [1, 0, 0], 1)

                for j, k in ti.ndrange(self.res[1], self.res[2]):
                    i = self.res[0] - 1
                    while i >= 0:
                        i += self.markers_propagate_update(markers, [i, j, k], [-1, 0, 0], -1)

    def build_from_markers(self, markers, total_mk):
        self.phi.fill(1e20)
        self.valid.fill(-1)
        self.distance_to_markers(markers, total_mk)
        self.markers_propagate(markers, total_mk)
        self.valid.fill(-1)
        self.target_minus()
        self.propagate()
        self.smoothing(self.phi, self.phi_temp)
        self.smoothing(self.phi_temp, self.phi)
        self.smoothing(self.phi, self.phi_temp)
