import taichi as ti
import numpy as np
from taichi_utils import *
from mac_field import MacField


@ti.data_oriented
class MLP:
    def __init__(self, dim_list, batch_shape):
        """
        ! only support 2D batch shape now
        dim_list: [input_dim, hidden_dim, output_dim]
        architecture:
        NN1: input_dim -> hidden_dim
        hidden_dim -- activation function (ReLU) --> hidden_dim'
        NN2: hidden_dim' -> output_dim
        """

        # check if dim_list is valid
        assert len(dim_list) == 3, "dim_list should be of length 3"

        self.batch_shape = batch_shape
        self.input_dim = dim_list[0]
        self.hidden_dim = dim_list[1]
        self.output_dim = dim_list[2]

        self.NN1 = ti.field(float, shape=(self.input_dim, self.hidden_dim), needs_grad=True)
        self.bias1 = ti.field(float, shape=(self.hidden_dim,), needs_grad=True)
        self.NN2 = ti.field(float, shape=(self.hidden_dim, self.output_dim), needs_grad=True)
        self.bias2 = ti.field(float, shape=(self.output_dim,), needs_grad=True)

        self.hidden_layer = ti.field(float, shape=(self.batch_shape[0], self.batch_shape[1], self.hidden_dim), needs_grad=True)
        self.hidden_layer_prime = ti.field(float, shape=(self.batch_shape[0], self.batch_shape[1], self.hidden_dim), needs_grad=True)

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
        x: [batch_size, input_dim]
        y: [batch_size, output_dim]
        W: [input_dim, output_dim]
        """
        for i, j in ti.ndrange(self.batch_shape[0], self.batch_shape[1]):
            for k in range(self.hidden_dim):
                y[i, j, k] = 0.0
                for l in range(self.input_dim):
                    y[i, j, k] += x[i, j, l] * W[l, k]
                y[i, j, k] += b[k]

    def forward(self, x: ti.template(), y: ti.template()):
        """
        x: [batch_size, input_dim]
        y: [batch_size, output_dim]
        """
        # NN1
        self.FC(x, self.hidden_layer, self.NN1, self.bias1)

        # ReLU
        # self.ReLU(self.hidden_layer, self.hidden_layer_prime)
        self.sigmoid(self.hidden_layer, self.hidden_layer_prime)

        # NN2
        self.FC(self.hidden_layer_prime, y, self.NN2, self.bias2)

    # * gradient descent
    @ti.kernel
    def step(self, learning_rate: float):
        for I in ti.grouped(self.NN1):
            self.NN1.grad[I] -= learning_rate * self.NN1.grad[I]
        for I in ti.grouped(self.bias1):
            self.bias1.grad[I] -= learning_rate * self.bias1.grad[I]
        for I in ti.grouped(self.NN2):
            self.NN2.grad[I] -= learning_rate * self.NN2.grad[I]
        for I in ti.grouped(self.bias2):
            self.bias2.grad[I] -= learning_rate * self.bias2.grad[I]

    @ti.kernel
    def clear_grad(self):
        for I in ti.grouped(self.NN1):
            self.NN1.grad[I] = 0.0
        for I in ti.grouped(self.bias1):
            self.bias1.grad[I] = 0.0
        for I in ti.grouped(self.NN2):
            self.NN2.grad[I] = 0.0
        for I in ti.grouped(self.bias2):
            self.bias2.grad[I] = 0.0
        for I in ti.grouped(self.hidden_layer):
            self.hidden_layer.grad[I] = 0.0
        for I in ti.grouped(self.hidden_layer_prime):
            self.hidden_layer_prime.grad[I] = 0.0

    # * load ckpt and save ckpt
    def load_ckpt(self, ckpt_path):
        """
        Load the checkpoint from the given path.
        """
        ckpt = np.load(ckpt_path)
        self.NN1.from_numpy(ckpt["NN1"])
        self.bias1.from_numpy(ckpt["bias1"])
        self.NN2.from_numpy(ckpt["NN2"])
        self.bias2.from_numpy(ckpt["bias2"])
        print(f"Checkpoint loaded from {ckpt_path}")

    def save_ckpt(self, ckpt_path):
        """
        Save the checkpoint to the given path.
        """
        np.savez(
            ckpt_path,
            NN1=self.NN1.to_numpy(),
            bias1=self.bias1.to_numpy(),
            NN2=self.NN2.to_numpy(),
            bias2=self.bias2.to_numpy(),
        )
        print(f"Checkpoint saved to {ckpt_path}")


if __name__ == "__main__":
    ti.init(arch=ti.cpu)
    dim_list = [2, 4, 2]
    batch_shape = [4, 4]
    mlp = MLP(dim_list, batch_shape)

    x = ti.field(float, shape=(batch_shape[0], batch_shape[1], dim_list[0]), needs_grad=True)
    y = ti.field(float, shape=(batch_shape[0], batch_shape[1], dim_list[2]), needs_grad=True)

    mlp.forward(x, y)
    print("Forward pass completed.")

    print("y:", y.to_numpy())
