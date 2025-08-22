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
