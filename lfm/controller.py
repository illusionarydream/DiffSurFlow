import taichi as ti
import numpy as np
from taichi_utils import *
from mac_field import MacField


@ti.data_oriented
class MLP:
    def __init__(
        self,
        dim_list,
        batch_shape,
    ):
        """
        input_data: field, [batch_size, input_dim]
        output_data: field, [batch_size, output_dim]
        dim_list: list, [input_dim, hidden_dim1, hidden_dim2, ..., output_dim]
        """
        # check if dim_list is valid
        print(f"[Controller] Apply MLP Controller")

        self.batch_shape = batch_shape
        self.dim_list = dim_list

        self.batch_dim = len(self.batch_shape)
        self.input_shape = self.batch_shape + (self.dim_list[0],)
        self.output_shape = self.batch_shape + (self.dim_list[-1],)

        self.reset()

    # * initialize weights
    def reset(self):
        # shape field: used for traverse.
        self.__setattr__(
            f"shape_field",
            ti.field(float, shape=self.batch_shape),
        )

        # NN
        for i in range(len(self.dim_list) - 1):
            self.__setattr__(
                f"NN{i + 1}",
                ti.field(float, shape=(self.dim_list[i], self.dim_list[i + 1]), needs_grad=True),
            )

        # bias
        for i in range(len(self.dim_list) - 1):
            self.__setattr__(
                f"bias{i + 1}",
                ti.field(float, shape=(self.dim_list[i + 1]), needs_grad=True),
            )

        # hidden layer
        for i in range(len(self.dim_list) - 2):
            self.__setattr__(
                f"hidden_layer{i + 1}",
                ti.field(float, shape=self.batch_shape + (self.dim_list[i + 1],), needs_grad=True),
            )
            self.__setattr__(
                f"hidden_layer_prime{i + 1}",
                ti.field(float, shape=self.batch_shape + (self.dim_list[i + 1],), needs_grad=True),
            )

    def He_init(self, W):
        """
        Initialize the weights using He initialization.
        """
        W_numpy = (np.random.randn(W.shape[0], W.shape[1]) * np.sqrt(2 / W.shape[0])).astype(np.float32)
        W.from_numpy(W_numpy)

    def Xavier_init(self, W):
        """
        Initialize the weights using Xavier initialization.
        """
        bound = np.sqrt(6) / np.sqrt(W.shape[0] + W.shape[1])
        W_numpy = (np.random.uniform(-bound, bound, W.shape)).astype(np.float32)
        W.from_numpy(W_numpy)

    def init_weights(self):
        # init bias
        for i in range(len(self.dim_list) - 1):
            self.__getattribute__(f"bias{i + 1}").fill(0.0)

        # init weights
        for i in range(len(self.dim_list) - 1):
            W = self.__getattribute__(f"NN{i + 1}")
            # W.fill(0.0)
            self.He_init(W)
            # self.Xavier_init(W)

    # * auxiliary functions
    def get_shape(self):
        """
        Get the shape list of the MLP model.
        """
        shape_list = []
        for i in range(len(self.dim_list) - 1):
            shape_list.append((self.dim_list[i], self.dim_list[i + 1]))
            shape_list.append((self.dim_list[i + 1]))

        return shape_list

    def get_parameter(self):
        """
        Get the parameters of the MLP model.
        """
        params = []
        for i in range(len(self.dim_list) - 1):
            params.append(self.__getattribute__(f"NN{i + 1}"))
            params.append(self.__getattribute__(f"bias{i + 1}"))

        return params

    # * forward and backward pass
    @ti.kernel
    def ReLU(self, x: ti.template(), y: ti.template()):
        for I in ti.grouped(x):
            y[I] = ti.max(x[I], 0.0)

    @ti.kernel
    def sigmoid(self, x: ti.template(), y: ti.template()):
        for I in ti.grouped(x):
            y[I] = 1.0 / (1.0 + ti.exp(-x[I]))

    @ti.kernel
    def FC(self, x: ti.template(), y: ti.template(), W: ti.template(), b: ti.template()):
        """
        x: [batch_size][input_dim]
        y: [batch_size][output_dim]
        W: [input_dim, output_dim]
        """
        for I in ti.grouped(y):
            i = I
            j = I[self.batch_dim]
            y[I] = b[j]
            for k in ti.static(range(W.shape[0])):
                i[self.batch_dim] = k
                y[I] += x[i] * W[k, j]

    def forward(self, x: ti.template(), y: ti.template()):
        """
        x: [batch_size, input_dim]
        y: [batch_size, output_dim]
        """
        # check the shape of x (input)
        assert x.shape == self.input_shape, f"Input shape {x.shape} does not match {self.input_shape}"
        # check the shape of y (output)
        assert y.shape == self.output_shape, f"Output shape {y.shape} does not match {self.output_shape}"

        # input layer
        W = self.__getattribute__(f"NN1")
        b = self.__getattribute__(f"bias1")
        hidden_layer = self.__getattribute__(f"hidden_layer1")
        hidden_layer_prime = self.__getattribute__(f"hidden_layer_prime1")
        # FC layer
        self.FC(x, hidden_layer, W, b)
        self.ReLU(hidden_layer, hidden_layer_prime)

        # intermediate layer
        for i in range(1, len(self.dim_list) - 2):
            # FC layer
            W = self.__getattribute__(f"NN{i + 1}")
            b = self.__getattribute__(f"bias{i + 1}")
            hidden_layer_before = self.__getattribute__(f"hidden_layer_prime{i}")
            hidden_layer = self.__getattribute__(f"hidden_layer{i + 1}")
            hidden_layer_prime = self.__getattribute__(f"hidden_layer_prime{i + 1}")

            self.FC(hidden_layer_before, hidden_layer, W, b)
            self.ReLU(hidden_layer, hidden_layer_prime)

        # output layer
        W = self.__getattribute__(f"NN{len(self.dim_list) - 1}")
        b = self.__getattribute__(f"bias{len(self.dim_list) - 1}")
        hidden_layer_before = self.__getattribute__(f"hidden_layer_prime{len(self.dim_list) - 2}")
        self.FC(hidden_layer_before, y, W, b)

    def backward(self, x: ti.template(), y: ti.template()):
        """
        x: [batch_size, input_dim]
        y: [batch_size, output_dim]
        """
        # output layer
        W = self.__getattribute__(f"NN{len(self.dim_list) - 1}")
        b = self.__getattribute__(f"bias{len(self.dim_list) - 1}")
        hidden_layer_before = self.__getattribute__(f"hidden_layer_prime{len(self.dim_list) - 2}")
        self.FC.grad(hidden_layer_before, y, W, b)

        for i in range(len(self.dim_list) - 2, 1, -1):
            # FC layer
            W = self.__getattribute__(f"NN{i}")
            b = self.__getattribute__(f"bias{i}")
            hidden_layer_before = self.__getattribute__(f"hidden_layer_prime{i - 1}")
            hidden_layer = self.__getattribute__(f"hidden_layer{i}")
            hidden_layer_prime = self.__getattribute__(f"hidden_layer_prime{i}")

            self.ReLU.grad(hidden_layer, hidden_layer_prime)
            self.FC.grad(hidden_layer_before, hidden_layer, W, b)

        # input layer
        W = self.__getattribute__(f"NN1")
        b = self.__getattribute__(f"bias1")
        hidden_layer = self.__getattribute__(f"hidden_layer1")
        hidden_layer_prime = self.__getattribute__(f"hidden_layer_prime1")
        self.ReLU.grad(hidden_layer, hidden_layer_prime)
        self.FC.grad(x, hidden_layer, W, b)

    def clear_grad(self):
        for i in range(len(self.dim_list) - 1):
            self.__getattribute__(f"NN{i + 1}").grad.fill(0.0)
            self.__getattribute__(f"bias{i + 1}").grad.fill(0.0)

        # hidden layer
        for i in range(len(self.dim_list) - 2):
            self.__getattribute__(f"hidden_layer{i + 1}").grad.fill(0.0)
            self.__getattribute__(f"hidden_layer_prime{i + 1}").grad.fill(0.0)

    # * load ckpt and save ckpt
    def load_ckpt(self, ckpt_path):
        """
        Load the checkpoint from the given path.
        """
        ckpt = np.load(ckpt_path)
        for i in range(len(self.dim_list) - 1):
            self.__getattribute__(f"NN{i + 1}").from_numpy(ckpt[f"NN{i + 1}"])
            self.__getattribute__(f"bias{i + 1}").from_numpy(ckpt[f"bias{i + 1}"])
        print(f"Checkpoint loaded from {ckpt_path}")

    def save_ckpt(self, ckpt_path):
        """
        Save the checkpoint to the given path.
        """
        np.savez(
            ckpt_path,
            **{f"NN{i + 1}": self.__getattribute__(f"NN{i + 1}").to_numpy() for i in range(len(self.dim_list) - 1)},
            **{f"bias{i + 1}": self.__getattribute__(f"bias{i + 1}").to_numpy() for i in range(len(self.dim_list) - 1)},
        )
        print(f"Checkpoint saved to {ckpt_path}")


@ti.data_oriented
class Cosine_Controller:
    def __init__(self, dim, DOFs):
        # ! only support 2D batch shape now
        assert dim == 2, "Cosine_Controller only support 2D case now"

        print(f"[Controller] Apply Cosine Controller: {dim} -> {DOFs}")

        self.dim = dim
        self.DOFs = DOFs

        # cosine DOF
        self.A = ti.field(float, shape=(self.dim, DOFs, DOFs), needs_grad=True)

    # * initialize weights
    def init_weights(self):
        self.A.fill(0.0)

    # * auxiliary functions
    def get_shape(self):
        """
        Get the shape list of the MLP model.
        """
        shape_list = [
            (self.dim, self.DOFs, self.DOFs),
        ]

        return shape_list

    def get_parameter(self):
        """
        Get the parameters of the MLP model.
        """
        params = [
            self.A,
        ]

        return params

    # * forward and backward pass
    @ti.func
    def get_cosine_value(self, pos: ti.template(), dim_id: ti.template()):
        """
        pos in [0, 1]^2
        Get the cosine value at pos
        Apply CCT to the position
        """
        value = 0.0
        for i in ti.static(range(self.DOFs)):
            for j in ti.static(range(self.DOFs)):
                value += self.A[dim_id, i, j] * ti.cos((i + 1) * np.pi * pos[0]) * ti.cos((j + 1) * np.pi * pos[1])
        return value

    @ti.kernel
    def forward(self, x: ti.template(), y: ti.template()):
        """
        x: [batch_size, input_dim]
        y: [batch_size, output_dim]
        """
        for I in ti.grouped(x):
            for j in ti.static(range(self.dim)):
                y[I][j] = self.get_cosine_value(x[I], j)

    def backward(self, x: ti.template(), y: ti.template()):
        """
        x: [batch_size, input_dim]
        y: [batch_size, output_dim]
        """
        self.forward.grad(x, y)

    @ti.kernel
    def clear_grad(self):
        self.A.grad.fill(0.0)

    # * load ckpt and save ckpt
    def load_ckpt(self, ckpt_path):
        """
        Load the checkpoint from the given path.
        """
        ckpt = np.load(ckpt_path)
        self.A.from_numpy(ckpt["cosine_dof"])
        print(f"Checkpoint loaded from {ckpt_path}")

    def save_ckpt(self, ckpt_path):
        """
        Save the checkpoint to the given path.
        """
        np.savez(
            ckpt_path,
            cosine_dof=self.A.to_numpy(),
        )
        print(f"Checkpoint saved to {ckpt_path}")


@ti.data_oriented
class Polar_Controller:
    def __init__(self, DOFs=8, target_radius=0.1, needs_grad=True):
        self.DOFs = DOFs
        self.sub_theta = 2 * np.pi / self.DOFs
        self.needs_grad = needs_grad

        # geometry hyperparameters
        self.target_radius = target_radius
        self.static_area = self.DOFs

        # set the control params.
        self.reset()

    def reset(self):
        """
        theta: [0, 2pi/DOFs, 4pi/DOFs, ..., 2pi]
        control_params: [w0, w1, w2, ..., wDOFs]
        """
        self.control_params = ti.field(float, shape=(self.DOFs), needs_grad=self.needs_grad)
        self.area = ti.field(float, shape=(), needs_grad=self.needs_grad)
        self.ratio = ti.field(float, shape=(), needs_grad=self.needs_grad)

    # * initialize weights
    def init_weights(self):
        self.control_params.fill(0.0)

    def clear_grad(self):
        self.control_params.grad.fill(0.0)

        self.area.fill(0.0)
        self.area.grad.fill(0.0)

        self.ratio.fill(0.0)
        self.ratio.grad.fill(0.0)

    # * get phi
    @ti.func
    def sigmoid(self, x, coeff=1.0):
        """
        Sigmoid function
        """
        return 1.0 / (1.0 + ti.exp(-coeff * x))

    @ti.func
    def RBF(self, x, sigma):
        """
        RBF function
        """
        return ti.exp(-((x / sigma) ** 2))

    @ti.func
    def B_spline(self, x):
        """
        3-rd order B-spline function
        """
        result = 0.0
        abs_x = ti.abs(x)
        if abs_x < 1.0:
            result = 0.5 * abs_x**3 - abs_x**2 + 2.0 / 3.0
        elif abs_x < 2.0:
            result = 1.0 / 6.0 * (2.0 - abs_x) ** 3
        return result

    @ti.func
    def get_phi(self, theta: ti.template(), radius: ti.template()):
        """
        theta: interp position, - pi ~ pi
        Get the phi value at theta, apply RBF
        """
        weight_sum = 0.0
        radius_sum = 0.0
        for i in ti.static(range(self.DOFs)):
            # get the angle: - pi ~ pi
            angle = i * self.sub_theta - np.pi
            # get the weight
            dist = ti.abs(theta - angle) / self.sub_theta
            if dist > self.DOFs / 2:
                dist = self.DOFs - dist
            w = self.B_spline(dist)
            weight_sum += w
            # get the control param, here is the sample radius
            r = self.sigmoid(self.control_params[i], 10) * 2 * self.ratio[None]
            # get the value
            radius_sum += w * r

        return radius - radius_sum / weight_sum

    # * auxiliary functions
    def get_shape(self):
        """
        Get the shape list of the MLP model.
        """
        shape_list = [
            (self.DOFs),
        ]

        return shape_list

    def get_parameter(self):
        """
        Get the parameters of the MLP model.
        """
        params = [
            self.control_params,
        ]

        return params

    # * load ckpt and save ckpt
    def load_ckpt(self, ckpt_path):
        """
        Load the checkpoint from the given path.
        """
        ckpt = np.load(ckpt_path)
        self.control_params.from_numpy(ckpt["control_params"])
        print(f"Checkpoint loaded from {ckpt_path}")

    def save_ckpt(self, ckpt_path):
        """
        Save the checkpoint to the given path.
        """
        np.savez(
            ckpt_path,
            control_params=self.control_params.to_numpy(),
        )
        print(f"Checkpoint saved to {ckpt_path}")

    # * other function
    @ti.kernel
    def calculate_area(self):
        """
        The output is not a strict area, but a value proportional to the area
        """
        for i in ti.ndrange(self.DOFs):
            i_ = (i + 1) % self.DOFs
            r1 = self.sigmoid(self.control_params[i], 10) * 2
            r2 = self.sigmoid(self.control_params[i_], 10) * 2
            self.area[None] += r1 * r2

    @ti.kernel
    def calculate_ratio(self):
        self.ratio[None] = ti.sqrt(self.static_area / self.area[None]) * self.target_radius


@ti.data_oriented
class Section_Controller3D:
    def __init__(self, DOFs_section=4, use_mode=2, needs_grad=True):
        """
        x-axis as spindle direction
        use_mode:
        1: for polar controller;
        2: for airfoil controller;
        """
        self.needs_grad = needs_grad
        self.DOFs_section = DOFs_section
        self.sigmoid_coeff = 10.0

        # X direction parameters
        self.x_params = ti.field(float, shape=(2), needs_grad=self.needs_grad)
        self.center_params0 = ti.field(float, shape=(2 * self.DOFs_section))
        self.center_params = ti.field(float, shape=(2 * self.DOFs_section), needs_grad=self.needs_grad)

        # volume
        self.volume = ti.field(float, shape=(), needs_grad=self.needs_grad)
        self.volume_tgt = ti.field(float, shape=())

        # * geometry hyperparameters
        self.use_mode = use_mode
        # ! MODE1: polar controller
        self.DOFs_polar = 1
        self.sub_theta = 2 * np.pi / self.DOFs_polar
        self.polar_params = ti.field(float, shape=(self.DOFs_section * self.DOFs_polar), needs_grad=self.needs_grad)

        # ! MODE2: airfoil controller
        # (t, c, m, p), refer to NACA airfoil
        self.airfoil_params = ti.field(float, shape=(self.DOFs_section * 4), needs_grad=self.needs_grad)
        self.airfoil_params0 = ti.field(float, shape=(self.DOFs_section * 4))

    # * initialize weight
    def init_weights(self, x_start=0.0, x_end=1.0):
        # set section position
        self.x_params.from_numpy(np.array([x_start, x_end], dtype=np.float32))

        if self.use_mode == 1:
            # ! MODE1: set polar params
            # set center paramas
            # fmt: off
            np_params = np.array(
                [0.5, 0.5] * self.DOFs_section,
                dtype=np.float32,
            )
            # fmt: on
            self.center_params.from_numpy(np_params)
            self.center_params0.from_numpy(np_params)

            Ns, Np = self.DOFs_section, self.DOFs_polar
            np_params = np.zeros((Ns * Np), dtype=np.float32)
            radius_list = [1e-6, 0.6, 0.9, 1.0, 1.0, 1.0, 1.0, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.3, 0.1, 1e-6]
            for i in range(self.DOFs_section):
                # np_params[i * Np : (i + 1) * Np] = self.sigmoid_inv(0.02 * i + 0.02, self.sigmoid_coeff)  # 10
                # np_params[i * Np : (i + 1) * Np] = self.sigmoid_inv(0.2 * i + 0.02, self.sigmoid_coeff)  # 2
                np_params[i * Np : (i + 1) * Np] = self.sigmoid_inv(
                    radius_list[i] * 0.07,
                    self.sigmoid_coeff,
                )  # target radius
            self.polar_params.from_numpy(np_params)

        elif self.use_mode == 2:
            # ! MODE2: set airfoil params
            # set center paramas
            # fmt: off
            np_params = np.array(
                [0.4, 0.5] * self.DOFs_section,
                dtype=np.float32,
            )
            # fmt: on
            self.center_params.from_numpy(np_params)
            self.center_params0.from_numpy(np_params)

            # fmt: off
            np_params = np.array(
                [
                    0.15, 0.3, 0.0, 0.5,
                    0.15, 0.1, 0.0, 0.5,
                ],
                dtype=np.float32,
            )
            # fmt: on
            self.airfoil_params.from_numpy(np_params)
            self.airfoil_params0.from_numpy(np_params)

        # calculate the target volume
        self.volume.fill(0.0)
        self.volume_tgt.fill(0.0)
        self.calculate_volume(self.volume_tgt)

    def clamp_weights(self):
        if self.use_mode == 1:
            # ! MODE1: clamp polar params
            pass
        elif self.use_mode == 2:
            # ! MODE2: clamp airfoil params
            for i in range(self.DOFs_section):
                self.airfoil_params[4 * i + 0] = self.clamp(self.airfoil_params[4 * i + 0], 0.05, 0.20)  # thickness
                self.airfoil_params[4 * i + 1] = self.clamp(self.airfoil_params[4 * i + 1], 0.2, 0.7)  # chord length
                self.airfoil_params[4 * i + 2] = self.clamp(self.airfoil_params[4 * i + 2], -0.06, 0.06)  # max camber
                self.airfoil_params[4 * i + 3] = self.clamp(self.airfoil_params[4 * i + 3], 0.3, 0.7)  # camber position

    # * auxiliary functions
    @ti.pyfunc
    def clamp(self, x, min_val, max_val):
        return ti.min(ti.max(x, min_val), max_val)

    @ti.pyfunc
    def sigmoid(self, x, coeff=1.0):
        """
        Sigmoid function
        """
        return 1.0 / (1.0 + ti.exp(-coeff * x))

    @ti.pyfunc
    def sigmoid_inv(self, y, coeff=1.0):
        """
        Inverse Sigmoid function
        """
        return -ti.log(1.0 / y - 1.0) / coeff

    @ti.pyfunc
    def RBF(self, x, sigma):
        """
        RBF function
        """
        return ti.exp(-((x / sigma) ** 2))

    @ti.pyfunc
    def B_spline(self, x, coeff=4.0):
        """
        3-rd order B-spline function
        coeff: control the width of the B-spline
        """
        result = 0.0
        abs_x = ti.abs(x * 4.0 / coeff)
        if abs_x < 1.0:
            result = 0.5 * abs_x**3 - abs_x**2 + 2.0 / 3.0
        elif abs_x < 2.0:
            result = 1.0 / 6.0 * (2.0 - abs_x) ** 3
        return result

    @ti.pyfunc
    def mean_camber_line(self, x, m, p):
        """
        Mean camber line function
        x: normalized in [0, 1]
        m: maximum camber
        p: location of maximum camber
        """
        pc = 0.0
        if x < p:
            pc = m / (p * p) * (2 * p * x - x * x)
        else:
            pc = m / ((1 - p) * (1 - p)) * ((1 - 2 * p) + 2 * p * x - x * x)
        return pc

    @ti.pyfunc
    def thickness_distribution(self, x, t):
        """
        Thickness distribution function
        x: normalized in [0, 1]
        t: maximum thickness
        c: chord length
        """
        return 5 * t * (0.2969 * ti.sqrt(x + 1e-6) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1015 * x**4)

    # * get phi
    @ti.func
    def get_section_phi(self, y, z, section_id):
        """
        Get the phi at the section
        y, z: the position in the section plane

        MODE1: polar controller
        """
        phi = 0.0
        if ti.static(self.use_mode) == 1:
            # ! MODE1: polar controller
            # scale ratio
            ratio = ti.sqrt(self.volume_tgt[None] / (self.volume[None] + 1e-6))
            # get the theta
            yy = y - self.center_params0[2 * section_id]
            zz = z - self.center_params0[2 * section_id + 1]
            theta = ti.atan2(zz, yy)  # ! gradient nan
            radius = ti.sqrt(yy * yy + zz * zz)

            weight_sum = 0.0
            radius_sum = 0.0
            if section_id == 0 or section_id == self.DOFs_section - 1:  # the first and last section should be zero radius
                radius_sum = -0.05  # ! a bit hacky here
                weight_sum = 1.0
            else:
                for i in ti.static(range(self.DOFs_polar)):
                    # get the angle: - pi ~ pi
                    angle = i * self.sub_theta - np.pi
                    # get the weight
                    dist = ti.abs(theta - angle) / self.sub_theta
                    if dist > self.DOFs_polar / 2:
                        dist = self.DOFs_polar - dist
                    w = self.B_spline(dist)
                    weight_sum += w
                    # get the value
                    polar_id = section_id * self.DOFs_polar + i
                    radius_sum += w * self.sigmoid(self.polar_params[polar_id], self.sigmoid_coeff) * ratio

            phi = radius - radius_sum / weight_sum

        elif ti.static(self.use_mode) == 2:
            # ! MODE2: airfoil controller
            # get the theta
            yy = y - self.center_params0[2 * section_id]
            zz = z - self.center_params0[2 * section_id + 1]
            # get airfoil params
            t = self.airfoil_params0[section_id * 4 + 0]  # NOTE: constant thickness
            c = self.airfoil_params0[section_id * 4 + 1]  # NOTE: constant chord length
            m = self.airfoil_params[section_id * 4 + 2]
            p = self.airfoil_params[section_id * 4 + 3]
            # NOTE the same m, p for all sections
            # m = self.airfoil_params[2]
            # p = self.airfoil_params[3]
            # normalized position
            y_ = (yy + c / 2) / c
            if y_ < 0 or y_ > 1:
                phi = ti.max(ti.min(ti.abs(yy + c / 2), ti.abs(yy - c / 2)), ti.abs(zz))
            else:
                # get the camber line and thickness
                yc = self.mean_camber_line(y_, m, p) * c
                yt = self.thickness_distribution(y_, t) * c
                # approximate the normal direction is always vertical
                yu = yc + yt
                yl = yc - yt
                # get phi
                phi = ti.max(yl - zz, zz - yu)

        return phi

    @ti.func
    def get_phi(self, pos: ti.template()):
        """Compute phi value at given position using cubic B-spline interpolation"""
        phi_val = 1.0  # default value if out of range

        if pos[0] >= self.x_params[0] and pos[0] <= self.x_params[1]:
            # normalized distance along x-axis spindle
            sub_x = (self.x_params[1] - self.x_params[0]) / (self.DOFs_section - 1)
            dist = (pos[0] - self.x_params[0]) / sub_x
            base_id = ti.floor(dist)
            t = dist - base_id

            phi_sum = 0.0
            w_sum = 0.0
            for i in ti.static(range(-1, 3)):
                section_id = int(base_id + i)
                if 0 <= section_id < self.DOFs_section:
                    w = self.B_spline(t - i)
                    phi_sum += w * self.get_section_phi(pos[1], pos[2], section_id)
                    w_sum += w
            phi_val = phi_sum / w_sum

        else:
            phi_val = ti.max(pos[0] - self.x_params[1], self.x_params[0] - pos[0])

        return phi_val

    # * calculate volume
    @ti.func
    def calculate_section_area(self, section_id):
        """
        Calculate the area of the section

        MODE1: polar controller
        """
        area = 0.0
        if ti.static(self.use_mode) == 1:
            #! MODE1: polar controller
            for i in ti.static(range(self.DOFs_polar)):
                i_ = (i + 1) % self.DOFs_polar
                r1 = self.sigmoid(self.polar_params[section_id * self.DOFs_polar + i], self.sigmoid_coeff)
                r2 = self.sigmoid(self.polar_params[section_id * self.DOFs_polar + i_], self.sigmoid_coeff)
                area += r1 * r2

        elif ti.static(self.use_mode) == 2:
            #! MODE2: airfoil controller
            area = 0.0  # the area in airfoil is useless

        return area

    @ti.kernel
    def calculate_volume(self, volume: ti.template()):
        for i in range(self.DOFs_section - 1):
            area1 = self.calculate_section_area(i)
            area2 = self.calculate_section_area(i + 1)
            volume[None] += (area1 + area2 + ti.sqrt(area1 * area2)) / 3.0  # h is constant and ignored

    # * gradient descent
    def clear_grad(self):
        self.x_params.grad.fill(0.0)
        self.center_params.grad.fill(0.0)

        # ! MODE1: polar controller
        self.polar_params.grad.fill(0.0)

        # ! MODE2: airfoil controller
        self.airfoil_params.grad.fill(0.0)

        self.volume.fill(0.0)
        self.volume.grad.fill(0.0)

    def get_shape(self):
        """
        Get the shape list of the MLP model.
        """
        if self.use_mode == 1:
            # ! MODE1: polar controller
            shape_list = [
                (self.DOFs_section * self.DOFs_polar),
            ]
        elif self.use_mode == 2:
            # ! MODE2: airfoil controller
            shape_list = [
                (self.DOFs_section * 4),
            ]
        return shape_list

    def get_parameter(self):
        """
        Get the parameters of the MLP model.
        """
        if self.use_mode == 1:
            # ! MODE1: polar controller
            params = [
                self.polar_params,
            ]
        elif self.use_mode == 2:
            # ! MODE2: airfoil controller
            params = [
                self.airfoil_params,
            ]

        return params

    def load_ckpt(self, ckpt_path):
        """
        Load the checkpoint from the given path.
        """
        ckpt = np.load(ckpt_path)
        self.center_params.from_numpy(ckpt["center_params"])
        self.polar_params.from_numpy(ckpt["polar_params"])
        self.airfoil_params.from_numpy(ckpt["airfoil_params"])
        print(f"Checkpoint loaded from {ckpt_path}")

    def save_ckpt(self, ckpt_path):
        """
        Save the checkpoint to the given path.
        """
        np.savez(
            ckpt_path,
            center_params=self.center_params.to_numpy(),
            polar_params=self.polar_params.to_numpy(),
            airfoil_params=self.airfoil_params.to_numpy(),
        )
        print(f"Checkpoint saved to {ckpt_path}")


def main_MLP():
    ti.init(arch=ti.cpu)
    np.random.seed(0)
    dim_list = [16, 32, 32, 2]
    batch_shape = [16, 16]
    iters = 1000
    lr = 3e-2

    # init x and y
    x = ti.Vector.field(dim_list[0], float, shape=batch_shape, needs_grad=True)
    y = ti.Vector.field(dim_list[-1], float, shape=batch_shape, needs_grad=True)
    y_goal = ti.Vector.field(dim_list[-1], float, shape=batch_shape)

    @ti.kernel
    def init_xy():
        for I in ti.grouped(x):
            for i in ti.static(range(dim_list[0] // 4)):
                x[I][4 * i] = ti.sin((I[0] - batch_shape[0] / 2) * np.pi * (2**i) / batch_shape[0])
                x[I][4 * i + 1] = ti.sin((I[1] - batch_shape[1] / 2) * np.pi * (2**i) / batch_shape[1])
                x[I][4 * i + 2] = ti.cos((I[0] - batch_shape[0] / 2) * np.pi * (2**i) / batch_shape[0])
                x[I][4 * i + 3] = ti.cos((I[1] - batch_shape[1] / 2) * np.pi * (2**i) / batch_shape[1])

        for I in ti.grouped(y_goal):
            y_goal[I][0] = I[0] % 2
            y_goal[I][1] = 0

    init_xy()

    # init loss
    loss = ti.field(float, shape=(), needs_grad=True)

    @ti.kernel
    def loss_func(y: ti.template()):
        for I in ti.grouped(y):
            loss[None] += (y[I][0] - y_goal[I][0]) ** 2 + (y[I][1] - y_goal[I][1]) ** 2

    # init MLP
    mlp = MLP(dim_list, batch_shape)
    mlp.init_weights()

    # init optimizer
    from optimizer import AdamOptimizer

    optimizer = AdamOptimizer(mlp.get_shape(), lr=lr)

    # Main Loop
    for i in range(iters):
        with ti.ad.Tape(loss):
            # forward
            mlp.forward(x, y)
            loss_func(y)

        # print loss
        print(f"Loss: {loss[None]}")

        # update weights
        optimizer.step(mlp.get_parameter())

        # clear grad
        mlp.clear_grad()
        optimizer.zero_grad(mlp.get_parameter())

    mlp.forward(x, y)

    y_np = y.to_numpy()
    y_goal_np = y_goal.to_numpy()
    y_res = abs(y_np - y_goal_np)
    # print(y_res)
    # print(y_goal_np)

    # import matplotlib.pyplot as plt

    # # Create a grid to visualize the results
    # fig, ax = plt.subplots()
    # for i in range(batch_shape[0]):
    #     for j in range(batch_shape[1]):
    #         ax.text(j, i, f"({y_res[i, j, 0]:.2f}, {y_res[i, j, 1]:.2f})", ha="center", va="center", fontsize=8)

    # # Set grid and labels
    # ax.set_xticks(range(batch_shape[1]))
    # ax.set_yticks(range(batch_shape[0]))
    # ax.set_xticklabels([])
    # ax.set_yticklabels([])
    # ax.set_xlim(-0.5, batch_shape[1] - 0.5)
    # ax.set_ylim(-0.5, batch_shape[0] - 0.5)
    # ax.invert_yaxis()
    # ax.grid(True)

    # Display the plot
    # plt.title("y_res Grid Visualization")
    # plt.show()

    # mlp.save_ckpt("mlp_ckpt.npz")


def main_Polar():
    ti.init(arch=ti.gpu)

    polar_controller = Polar_Controller(DOFs=20, needs_grad=True)

    init_weights = [0 for _ in range(20)]
    init_weights[0] = -10

    polar_controller.init_weights()
    polar_controller.control_params.from_numpy(np.array(init_weights))

    segments = 120
    r_list = ti.field(float, shape=(segments))
    area = ti.field(float, shape=())

    subtheta = 2 * np.pi / segments

    @ti.kernel
    def assign_r():
        for I in r_list:
            theta = subtheta * I - np.pi
            r_list[I] = polar_controller.get_phi(theta, 0)

    assign_r()
    polar_controller.calculate_area(area)

    # print(r_list.to_numpy() + 0.08)
    print(area[None])


if __name__ == "__main__":
    # main_MLP()
    main_Polar()
