import numpy as np
import taichi as ti


@ti.data_oriented
class AdamOptimizer_Scalar:
    def __init__(
        self,
        dim=2,
        lr=0.001,
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-8,
    ):
        # Defined specifically.
        self.dim = dim
        self.m = ti.Vector.field(dim, dtype=float, shape=())
        self.v = ti.Vector.field(dim, dtype=float, shape=())

        #  Other hyperparameters
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.t = 0

    def step(self, params: ti.template(), verbose=False):
        if verbose:
            print(f"[Parameter] get the gradient: {params.grad[None]}")

        self.t += 1
        lr_t = self.lr * np.sqrt(1 - self.beta2**self.t) / (1 - self.beta1**self.t)

        # update momentum and variance
        self.m[None] = self.beta1 * self.m[None] + (1 - self.beta1) * params.grad[None]
        self.v[None] = self.beta2 * self.v[None] + (1 - self.beta2) * params.grad[None] ** 2

        m_hat = self.m[None] / (1 - self.beta1**self.t)
        v_hat = self.v[None] / (1 - self.beta2**self.t)

        if self.dim == 1:
            params[None] -= lr_t * m_hat[0] / (ti.sqrt(v_hat[0]) + self.epsilon)
        else:
            for i in range(self.dim):
                params[None][i] -= lr_t * m_hat[i] / (ti.sqrt(v_hat[i]) + self.epsilon)

        if verbose:
            print(f"[Parameter] update the parameter: {params[None]}")

    def zero_grad(self):
        self.m.fill(0)
        self.v.fill(0)


@ti.data_oriented
class AdamOptimizer:
    def __init__(
        self,
        shape_list,
        lr=0.001,
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-8,
    ):
        # Defined specifically.
        self.shape_list = shape_list

        self.m = []
        self.v = []
        for shape in shape_list:
            self.m.append(ti.field(float, shape=shape))
            self.v.append(ti.field(float, shape=shape))

        #  Other hyperparameters
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.t = 0

    @ti.kernel
    def update_params(self, params: ti.template(), lr_t: ti.f32, id: ti.template()):
        for I in ti.grouped(params):
            # update momentum and variance
            self.m[id][I] = self.beta1 * self.m[id][I] + (1 - self.beta1) * params.grad[I]
            self.v[id][I] = self.beta2 * self.v[id][I] + (1 - self.beta2) * params.grad[I] ** 2

            m_hat = self.m[id][I] / (1 - self.beta1**self.t)
            v_hat = self.v[id][I] / (1 - self.beta2**self.t)

            params[I] -= lr_t * m_hat / (ti.sqrt(v_hat) + self.epsilon)

    def step(
        self,
        params_list: list,
    ):
        self.t += 1
        lr_t = self.lr * np.sqrt(1 - self.beta2**self.t) / (1 - self.beta1**self.t)

        for id, params in enumerate(params_list):
            self.update_params(params, lr_t, id)

    def init(self):
        for i in range(len(self.shape_list)):
            self.m[i].fill(0)
            self.v[i].fill(0)

    def zero_grad(self, params_list: list):
        for params in params_list:
            params.grad.fill(0)
